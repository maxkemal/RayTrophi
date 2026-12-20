#pragma once

#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureStorage.h"
#include "VulkanBcMipUpload.h"
#include "PerfProfile.h"

#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace Backend::MaterialUpdates {

using Record = VulkanRT::VkGpuMaterial;
using Core = VulkanRT::VkGpuMaterialCore;
using Ext = VulkanRT::VkGpuMaterialExt;
using Device = VulkanRT::VulkanDevice;

inline bool validPixels(const Texture& texture) {
    return texture.width > 0 && texture.height > 0 &&
           texture.pixels.size() == uint64_t(texture.width) * uint64_t(texture.height);
}

// The two CPU upload paths write uncompressed pixels. Reject the layout
// before packing an entire image (or retrying it in the common resolver).
inline bool canWrite(const VulkanRT::ImageHandle& image, const Texture& texture,
                     uint32_t channels, bool srgb) {
    if (image.width != static_cast<uint32_t>(texture.width) ||
        image.height != static_cast<uint32_t>(texture.height)) {
        return false;
    }
    if (channels == 1) {
        return image.format == (srgb ? VK_FORMAT_R8_SRGB : VK_FORMAT_R8_UNORM);
    }
    if (channels == 2) {
        return image.format == (srgb ? VK_FORMAT_R8G8_SRGB : VK_FORMAT_R8G8_UNORM);
    }
    return image.format == (srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM);
}

// Restrict the fast path to the exact pixel buffer of a generated wet channel.
// The synchronous resolver can also upload unrelated images on the same thread.
struct PaintUpload {
    inline static thread_local const void* pixels = nullptr;
    const void* previous = pixels;

    explicit PaintUpload(const void* data) {
        pixels = data;
    }

    ~PaintUpload() {
        pixels = previous;
    }
};

// Direct paint uploads already have a layer and a valid slot reference.
inline bool needsPacking(const VulkanBackendAdapter& adapter, int64_t first, int64_t end) {
    if (end < first) {
        return true;
    }
    for (auto id = first; id < end; ++id) {
        VulkanRT::ImageHandle image{};
        if (!adapter.tryGetUploadedImageHandle(id, image) || !image.sharedImage) {
            return true;
        }
    }
    return false;
}

// Cold bindings are resolved through the scene texture pool. Publish all the
// new layers together before exposing any of their indices to a draw.
struct Bindings {
    std::array<uint32_t, 10> added{};
    size_t count = 0;

    static bool reject(const char* reason, int type) {
        rtperf::recordFast(std::string("material.slot.reject.") + reason + "." +
                           std::to_string(type), 0.0);
        return false;
    }

    // The resolver retires the old image on a format/extent change. A different
    // material still pointing at that ID would need its own record patched too.
    static bool referencedElsewhere(const std::vector<Record>& records, size_t slot,
                                    uint32_t id) {
        for (size_t i = 0; i < records.size(); ++i) {
            if (i == slot) {
                continue;
            }
            const auto& m = records[i];
            if (id == m.albedo_tex || id == m.normal_tex || id == m.roughness_tex ||
                id == m.metallic_tex || id == m.specular_tex || id == m.emission_tex ||
                id == m.transmission_tex || id == m.opacity_tex || id == m.height_tex ||
                id == m.paint_base_tex) {
                return true;
            }
        }
        return false;
    }

    bool rebind(VulkanBackendAdapter& adapter, Device& device, int64_t nextId,
                const std::vector<Record>& records, size_t slot, Texture& texture,
                TextureType role, bool linear, bool single, uint32_t& id,
                const VulkanRT::ImageHandle& old) {
        const int type = static_cast<int>(role);
        const bool compressed = VulkanBcMip::dxgi(old.format) != 0;
        const bool resized = old.width != static_cast<uint32_t>(texture.width) ||
                             old.height != static_cast<uint32_t>(texture.height);
        if (referencedElsewhere(records, slot, id)) {
            return reject("shared", type);
        }
        if (nextId >= VULKAN_TEXTURE_PURGE_THRESHOLD || count == added.size()) {
            return reject("capacity", type);
        }
        const char* reason = compressed ? "bc" : resized ? "extent" : "format";
        rtperf::recordFast(std::string("material.slot.rebind.") + reason + "." +
                           std::to_string(type), 0.0);
        // Bulk upload holds this guarantee before the resolver destroys a view.
        device.waitIdle();
        if (!resolve(adapter, nextId, reinterpret_cast<int64_t>(&texture), type,
                     linear, single, id)) {
            texture.markVulkanUploadPending();
            return false;
        }
        return true;
    }

    bool resolve(VulkanBackendAdapter& adapter, int64_t nextId, int64_t handle, int type,
                 bool linear, bool single, uint32_t& id) {
        if (nextId >= VULKAN_TEXTURE_PURGE_THRESHOLD ||
            count == added.size()) {
            return reject("capacity", type);
        }
        id = adapter.resolveTextureHandle(handle, type, linear, single);
        if (!id) {
            return reject("resolve", type);
        }
        VulkanRT::ImageHandle image{};
        if (!adapter.tryGetUploadedImageHandle(id, image)) {
            return reject("image", type);
        }
        if (!image.sharedImage) {
            added[count++] = id;
        }
        return true;
    }

    bool ready(VulkanBackendAdapter& adapter, const MaterialTextureStorage::Storage* pages) const {
        for (size_t i = 0; i < count; ++i) {
            VulkanRT::ImageHandle image{};
            if (!pages || !adapter.tryGetUploadedImageHandle(added[i], image) ||
                pages->refFor(image) == MaterialTexturePages::kNoTexture) {
                rtperf::recordFast("material.slot.reject.page", 0.0);
                return false;
            }
        }
        return true;
    }
};

// The CPU shadow is the last successfully submitted table. Compare the exact
// shader records, so a texture pixel change does not rewrite either SSBO.
inline bool patch(Device& device, const Record* old, const Record* next,
                  size_t count, size_t first, size_t previousCount) {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    for (size_t i = 0; i < count; ++i) {
        Core oldCore{}, core{};
        Ext oldExt{}, ext{};
        const bool added = i >= previousCount;
        if (!added) {
            VulkanRT::splitGpuMaterial(old[i], oldCore, oldExt);
        }
        VulkanRT::splitGpuMaterial(next[i], core, ext);
        const bool coreChanged = added || std::memcmp(&oldCore, &core, sizeof(core)) != 0;
        const bool extChanged = added || std::memcmp(&oldExt, &ext, sizeof(ext)) != 0;
        if (!coreChanged && !extChanged) {
            continue;
        }
        if (!cmd) {
            cmd = device.beginSingleTimeCommands();
            if (!cmd) {
                return false;
            }
            // Order against both in-flight readers and earlier transfer writes.
            VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            before.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before,
                                 0, nullptr, 0, nullptr);
        }
        const VkDeviceSize index = first + i;
        if (coreChanged) {
            vkCmdUpdateBuffer(cmd, device.m_materialBuffer.buffer, index * sizeof(core),
                              sizeof(core), &core);
        }
        if (extChanged) {
            vkCmdUpdateBuffer(cmd, device.m_materialExtBuffer.buffer, index * sizeof(ext),
                              sizeof(ext), &ext);
        }
    }
    if (!cmd) {
        RTPERF_FRAME_SCOPE("material.table.unchanged");
        return true;
    }
    RTPERF_FRAME_SCOPE("material.table.patch");
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &after, 0, nullptr, 0, nullptr);
    return device.endSingleTimeCommandsAsync(cmd);
}

inline void syncTable(Device& device, std::vector<Record>& cached,
                      const std::vector<Record>& next) {
    const size_t count = next.size();
    const bool resident = !cached.empty() && device.m_materialCount == cached.size() &&
        device.m_materialBuffer.buffer && device.m_materialExtBuffer.buffer &&
        device.m_materialBuffer.size >= count * sizeof(Core) &&
        device.m_materialExtBuffer.size >= count * sizeof(Ext);
    if (resident && patch(device, cached.data(), next.data(), count, 0, cached.size())) {
        device.m_materialCount = static_cast<uint32_t>(count);
    } else {
        RTPERF_FRAME_SCOPE("material.table.initialize");
        std::vector<Core> core(count);
        std::vector<Ext> ext(count);
        for (size_t i = 0; i < count; ++i) {
            VulkanRT::splitGpuMaterial(next[i], core[i], ext[i]);
        }
        device.updateMaterialBuffer(core.data(), count * sizeof(Core), ext.data(),
                                    count * sizeof(Ext), static_cast<uint32_t>(count));
    }
    cached = next;
}

} // namespace Backend::MaterialUpdates
