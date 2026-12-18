#pragma once

#include <vulkan/vulkan.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace Backend::TransientVfxRaster {

// Static clips retire their initial copy. Streams retain staging and reuse layers.
struct TransientVfxCache {
    VkBuffer staging{};
    VkDeviceMemory host{};
    // Two independent upload ranges. A range becomes writable again only
    // when its submission's command buffer has been reacquired after fence wait.
    VkBuffer uploadRing{};
    VkDeviceMemory ringMemory{};
    uint8_t* mapped{};
    std::array<VkCommandBuffer, 2> owners{};
    uint32_t cursor{};
    uint32_t end{};

    void beginUploads(VkCommandBuffer cmd) {
        cursor = end = 0;
        if (!mapped) {
            return;
        }
        for (uint32_t i = 0; i < owners.size(); ++i) {
            if (!owners[i]) {
                owners[i] = cmd;
                cursor = i * slices;
                end = cursor + slices;
                return;
            }
        }
    }
    VkCommandBuffer uploadCommand{};
    VkDeviceSize stagingBytes{};
    VkImage image{};
    VkDeviceMemory local{};
    VkImageView view{};
    VkImage background{};
    VkDeviceMemory backgroundMemory{};
    VkImageView backgroundView{};
    bool backgroundReady = false;
    VkDeviceSize bytes{};
    uint32_t width{};
    uint32_t slices{};
    uint32_t variants = 1;
    bool library = false;
    bool bc7 = false;
    bool uploaded = false;
    bool placeholder = false;
    bool points = false;
    bool streaming = false;

    VkDeviceSize retireUpload(VkDevice device, VkCommandBuffer acquired) {
        for (auto& owner : owners) {
            if (owner == acquired) {
                owner = VK_NULL_HANDLE;
            }
        }
        if (!uploadCommand || uploadCommand != acquired) {
            return 0;
        }
        const auto released = stagingBytes;
        vkDestroyBuffer(device, staging, nullptr);
        vkFreeMemory(device, host, nullptr);
        staging = VK_NULL_HANDLE;
        host = VK_NULL_HANDLE;
        uploadCommand = VK_NULL_HANDLE;
        stagingBytes = 0;
        bytes -= released;
        return released;
    }

    void clear(VkDevice device) {
        if (mapped) {
            vkUnmapMemory(device, ringMemory);
        }
        vkDestroyBuffer(device, uploadRing, nullptr);
        vkFreeMemory(device, ringMemory, nullptr);
        vkDestroyImageView(device, backgroundView, nullptr);
        vkDestroyImage(device, background, nullptr);
        vkFreeMemory(device, backgroundMemory, nullptr);
        vkDestroyImageView(device, view, nullptr);
        vkDestroyImage(device, image, nullptr);
        vkFreeMemory(device, local, nullptr);
        vkDestroyBuffer(device, staging, nullptr);
        vkFreeMemory(device, host, nullptr);
        *this = {};
    }

    static uint32_t checksum(const uint8_t* src, size_t size) {
        static const auto table = [] {
            std::array<uint32_t, 256> values{};
            for (uint32_t i = 0; i < values.size(); ++i) {
                uint32_t v = i;
                for (unsigned bit = 0; bit < 8; ++bit) {
                    v = (v >> 1) ^ ((v & 1u) ? 0xedb88320u : 0u);
                }
                values[i] = v;
            }
            return values;
        }();
        uint32_t crc = 0xffffffffu;
        for (size_t i = 0; i < size; ++i) {
            crc = table[(crc ^ src[i]) & 255u] ^ (crc >> 8);
        }
        return ~crc;
    }

    const char* load(VkDevice device, VkPhysicalDevice physical, const std::string& dir,
                     VkExtent2D extent, VkFormat colorFormat) {
        constexpr auto mode = std::ios::binary | std::ios::ate;
        const std::filesystem::path shaders(dir);
        auto root = shaders.parent_path();
        if (root.filename() == "source") {
            root = root.parent_path();
        }
        std::ifstream input;
        for (const auto& folder : {root / "assets" / "vfx", shaders}) {
            input.open(folder / "transient_vfx_library.rtvfx", mode);
            library = input.is_open();
            if (!library) {
                input.open(folder / "transient_vfx.rtvfx", mode);
            }
            if (input.is_open()) {
                break;
            }
        }
        if (!input) {
            return "cache_missing";
        }
        const auto length = input.tellg();
        input.seekg(0);
        std::array<uint8_t, 28> header{};
        if (!input.read(reinterpret_cast<char*>(header.data()), 20)) {
            return "cache_header_invalid";
        }
        const std::string magic(reinterpret_cast<const char*>(header.data()), 8);
        if (library ? magic != "RTVFX003" : (magic != "RTVFX001" && magic != "RTVFX002")) {
            return "cache_header_invalid";
        }
        const auto word = [&](size_t offset) {
            uint32_t value = 0;
            for (unsigned i = 0; i < 4; ++i) {
                value |= uint32_t(header[offset + i]) << (8 * i);
            }
            return value;
        };
        width = word(8);
        const uint32_t frames = word(12);
        if (library || magic == "RTVFX002") {
            if (!input.read(reinterpret_cast<char*>(header.data() + 20), 4) || word(20) != 3) {
                return "cache_variants_invalid";
            }
            variants = word(20);
        }
        if (width < 4 || width > 512 || frames < 2 || frames > 80) {
            return "cache_dimensions_invalid";
        }
        if (library) {
            if (width < 128 || width > 256 || width % 8 || frames != 80) {
                return "cache_dimensions_invalid";
            }
            if (!input.read(reinterpret_cast<char*>(header.data() + 24), 4) ||
                (word(24) >> 16) != 7u || (word(24) & 65535u) > 1u) {
                return "cache_unsupported_format_or_flags";
            }
            bc7 = (word(24) & 1u) != 0;
            if (bc7) {
                VkFormatProperties props{};
                vkGetPhysicalDeviceFormatProperties(physical, VK_FORMAT_BC7_UNORM_BLOCK, &props);
                constexpr auto required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                    VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
                if ((props.optimalTilingFeatures & required) != required) {
                    return "cache_bc7_unsupported";
                }
            }
        }
        slices = frames * (library ? 2u : 3u);
        width *= variants;
        const uint32_t size = width * (width / variants) * slices * (bc7 ? 1u : 4u);
        // Early RTVFX002 drafts ended at variants. Final V2 adds two uint16s
        // for pixel format (RGBA8 = 0) and flags (bit 1 = horizontal strips).
        if (magic == "RTVFX002" && length - input.tellg() == std::streamoff(size + 4)) {
            if (!input.read(reinterpret_cast<char*>(header.data() + 24), 4) ||
                word(24) != (2u << 16)) {
                return "cache_unsupported_format_or_flags";
            }
        }
        if (size > 128u * 1024 * 1024 ||
            length - input.tellg() != static_cast<std::streamoff>(size)) {
            return "cache_size_invalid";
        }
        // Avoid reading back write-combined staging memory to compute the CRC.
        std::vector<uint8_t> payload(size);
        if (!input.read(reinterpret_cast<char*>(payload.data()), size) ||
            checksum(payload.data(), size) != word(16)) {
            return "cache_checksum_failed";
        }
        return create(device, physical, payload, extent, colorFormat);
    }

    const char* create(VkDevice device, VkPhysicalDevice physical,
                       const std::vector<uint8_t>& payload, VkExtent2D extent = {},
                       VkFormat colorFormat = VK_FORMAT_UNDEFINED,
                       uint64_t allowance = 0) {
        const size_t size = streaming ? size_t(width) * width * 8 : payload.size();
        const auto textureFormat = points ? VK_FORMAT_R16G16B16A16_SFLOAT :
            (bc7 ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM);
        VkFormatProperties support{};
        vkGetPhysicalDeviceFormatProperties(physical, textureFormat, &support);
        const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            (points ? 0u : VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
        if ((support.optimalTilingFeatures & required) != required) {
            return "vfx_asset_format_unsupported";
        }
        if (points) {
            VkImageFormatProperties limits{};
            const auto usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            if (vkGetPhysicalDeviceImageFormatProperties(
                    physical, textureFormat, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                    usage, 0, &limits) != VK_SUCCESS ||
                width > limits.maxExtent.width || width > limits.maxExtent.height ||
                slices > limits.maxArrayLayers ||
                (streaming ? size * slices : size) > limits.maxResourceSize) {
                return "vfx_asset_image_limits";
            }
        }
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(physical, &props);
        const auto allocate = [&](VkMemoryRequirements req, VkMemoryPropertyFlags flags,
                                  VkDeviceMemory& dest) {
            for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
                if ((req.memoryTypeBits & (1u << i)) == 0 ||
                    (props.memoryTypes[i].propertyFlags & flags) != flags) {
                    continue;
                }
                VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                info.allocationSize = req.size;
                info.memoryTypeIndex = i;
                VkDeviceMemory memory{};
                if (vkAllocateMemory(device, &info, nullptr, &memory) == VK_SUCCESS) {
                    dest = memory;
                    bytes += req.size;
                    return true;
                }
            }
            return false;
        };
        VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer.size = size;
        buffer.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (streaming) {
            buffer.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        }
        if (vkCreateBuffer(device, &buffer, nullptr, &staging) != VK_SUCCESS) {
            return "cache_buffer_failed";
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, staging, &req);
        stagingBytes = req.size;
        constexpr auto visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags flags = streaming ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : visible;
        if (!allocate(req, flags, host) ||
            vkBindBufferMemory(device, staging, host, 0) != VK_SUCCESS) {
            return "cache_staging_failed";
        }
        if (!streaming) {
            void* mapped = nullptr;
            if (vkMapMemory(device, host, 0, size, 0, &mapped) != VK_SUCCESS) {
                return "cache_staging_failed";
            }
            std::memcpy(mapped, payload.data(), size);
            vkUnmapMemory(device, host);
        }
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = textureFormat;
        info.extent = {width, width / variants, 1};
        info.mipLevels = 1;
        info.arrayLayers = slices;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (vkCreateImage(device, &info, nullptr, &image) != VK_SUCCESS) {
            return "cache_image_failed";
        }
        vkGetImageMemoryRequirements(device, image, &req);
        if (!allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, local) ||
            vkBindImageMemory(device, image, local, 0) != VK_SUCCESS) {
            return "cache_memory_failed";
        }
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = info.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, slices};
        if (vkCreateImageView(device, &vi, nullptr, &view) != VK_SUCCESS) {
            return "cache_view_failed";
        }
        if (streaming && bytes + size * slices * owners.size() <= allowance) {
            buffer.size = size * slices * owners.size();
            buffer.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            VkBuffer candidate{};
            if (vkCreateBuffer(device, &buffer, nullptr, &candidate) == VK_SUCCESS) {
                uploadRing = candidate;
                vkGetBufferMemoryRequirements(device, uploadRing, &req);
                void* ptr = nullptr;
                if (bytes + req.size <= allowance && allocate(req, visible, ringMemory) &&
                    vkBindBufferMemory(device, uploadRing, ringMemory, 0) == VK_SUCCESS &&
                    vkMapMemory(device, ringMemory, 0, buffer.size, 0, &ptr) == VK_SUCCESS) {
                    mapped = static_cast<uint8_t*>(ptr);
                } else {
                    vkDestroyBuffer(device, uploadRing, nullptr);
                    uploadRing = VK_NULL_HANDLE;
                    if (ringMemory) {
                        vkFreeMemory(device, ringMemory, nullptr);
                        ringMemory = VK_NULL_HANDLE;
                        bytes -= req.size;
                    }
                }
            }
        }
        if (!extent.width) {
            return nullptr; // The viewport owns a single shared refraction background.
        }
        info.extent = {extent.width, extent.height, 1};
        info.arrayLayers = 1;
        info.format = colorFormat;
        if (vkCreateImage(device, &info, nullptr, &background) != VK_SUCCESS) {
            return "vfx_background_failed";
        }
        vkGetImageMemoryRequirements(device, background, &req);
        if (!allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, backgroundMemory) ||
            vkBindImageMemory(device, background, backgroundMemory, 0) != VK_SUCCESS) {
            return "vfx_background_memory_failed";
        }
        vi.image = background;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = colorFormat;
        vi.subresourceRange.layerCount = 1;
        if (vkCreateImageView(device, &vi, nullptr, &backgroundView) != VK_SUCCESS) {
            return "vfx_background_view_failed";
        }
        return nullptr;
    }

    void upload(VkCommandBuffer cmd) {
        if (streaming || uploaded || !view) {
            return;
        }
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, slices};
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, slices};
        copy.imageExtent = {width, width / variants, 1};
        vkCmdCopyBufferToImage(cmd, staging, image, barrier.newLayout, 1, &copy);
        barrier.oldLayout = barrier.newLayout;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             points ? VK_PIPELINE_STAGE_VERTEX_SHADER_BIT :
                                      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &barrier);
        uploadCommand = cmd;
        uploaded = true;
    }
};
} // namespace Backend::TransientVfxRaster
