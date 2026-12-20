#pragma once

#include "Game/VfxAsset.h"
#include "TransientVfxCache.h"
#include "TransientVfxStream.h"
#include <map>
#include <functional>

namespace Backend::TransientVfxRaster {

struct AssetPool {
    static constexpr uint32_t capacity = 8;
    static constexpr uint64_t budget = 192ull << 20;
    using Asset = Game::TransientVfx::Asset;
    struct Slot {
        std::shared_ptr<const Asset> clip;
        TransientVfxCache texture;
        VkDescriptorSet set{};
        PointStream stream;
        std::array<uint32_t, 80> drawCounts{};
        uint64_t cost() const {
            return texture.bytes + PointStream::cpuBudget(*clip, texture.slices);
        }
    };
    std::map<const Asset*, Slot> slots;
    uint64_t bytes = 0;
    uint64_t gpuBytes = 0;
    bool compact = false;
    std::string issue;

    VkDeviceSize retireUploads(VkDevice device, VkCommandBuffer acquired) {
        VkDeviceSize released = 0;
        for (auto& entry : slots) {
            released += entry.second.texture.retireUpload(device, acquired);
        }
        bytes -= released;
        gpuBytes -= released;
        return released;
    }

    void clear(VkDevice device) {
        for (auto& pair : slots) {
            pair.second.texture.clear(device);
        }
        slots.clear();
        bytes = gpuBytes = 0;
        compact = false;
    }

    static uint64_t estimate(const Asset& clip, uint32_t layers) {
        return clip.stream ? PointStream::cpuBudget(clip, layers) +
                             (layers + 1ull) * clip.edge * clip.edge * 8
                           : 3ull * clip.data.size();
    }

    // Called before command recording. A descriptor is never rewritten in flight.
    template<class Frame>
    void retire(VkDevice device, VkDescriptorPool pool, const Frame& frame,
                const std::function<void()>& drain) {
        std::map<const Asset*, uint64_t> needed;
        bool miss = false;
        for (const auto& instance : frame) {
            const auto* clip = instance.asset.get();
            if (clip && !needed.count(clip)) {
                auto it = slots.find(clip);
                if (it == slots.end()) {
                    miss = true;
                    needed[clip] = estimate(*clip, 4) + (1ull << 20);
                } else {
                    needed[clip] = it->second.cost();
                }
            }
        }
        // Reclaim optional upload ranges and extra layers before refusing a
        // newly visible clip. Leave compact mode for a single active clip.
        uint64_t total = 0;
        for (const auto& entry : needed) {
            total += entry.second;
        }
        if (needed.size() <= 1) {
            compact = false;
        } else if (miss && total > budget) {
            compact = true;
        }

        bool waited = false;
        for (auto it = slots.begin(); it != slots.end();) {
            auto& current = it->second;
            // Only grow after actual projected demand overflowed. Offscreen
            // instances must not repeatedly drain and recreate a small image.
            const bool shrink = compact && current.clip->stream &&
                (current.texture.mapped || current.texture.slices > 4);
            const bool grow = !compact && current.stream.overflow &&
                bytes - current.cost() + estimate(*current.clip, PointStream::maxLayers) +
                    (1ull << 20) <= budget;
            if (!shrink && !grow && (!miss || needed.count(it->first))) {
                ++it;
                continue;
            }
            if (!waited) {
                drain();
                waited = true;
            }
            auto& slot = it->second;
            bytes -= slot.cost();
            gpuBytes -= slot.texture.bytes;
            vkFreeDescriptorSets(device, pool, 1, &slot.set);
            slot.texture.clear(device);
            it = slots.erase(it);
        }
    }

    template<class Resources>
    VkDescriptorSet bind(Resources& r, VkPhysicalDevice physical, VkCommandBuffer cmd,
                         const std::shared_ptr<const Asset>& clip, size_t required = 0) {
        if (auto it = slots.find(clip.get()); it != slots.end()) {
            return it->second.set;
        }
        if (!r.cache.view || (clip->format == 2 && !r.points)) {
            issue = "vfx_asset_pipeline_unavailable";
            return {};
        }
        uint32_t layers = 4;
        if (!compact && clip->stream && required > layers &&
            bytes + estimate(*clip, PointStream::maxLayers) + (1ull << 20) <= budget) {
            layers = PointStream::maxLayers;
        }
        if (slots.size() >= capacity || bytes + estimate(*clip, layers) > budget) {
            issue = "vfx_asset_budget";
            return {};
        }
        auto& slot = slots[clip.get()];
        slot.clip = clip;
        auto& tex = slot.texture;
        tex.width = clip->edge;
        tex.points = clip->format == 2;
        tex.bc7 = clip->format == 1;
        tex.streaming = bool(clip->stream);
        tex.slices = tex.streaming ? layers : clip->frames * (tex.points ? 1 : 2);
        if (tex.points && !tex.streaming) {
            const uint32_t capacity = tex.width * tex.width / 2;
            for (uint32_t frame = 0; frame < clip->frames; ++frame) {
                const auto* base = clip->data.data() + size_t(frame) * capacity * 16;
                auto& count = slot.drawCounts[frame];
                // Trim only trailing inactive half-float radii. Older clips may have holes.
                count = capacity;
                while (count) {
                    const auto* radius = base + (count - 1) * 16 + 6;
                    if (!(radius[1] & 0x80) && (radius[0] || radius[1])) {
                        break;
                    }
                    --count;
                }
            }
        }
        const auto fail = [&](const char* reason) {
            issue = reason;
            tex.clear(r.device);
            slots.erase(clip.get());
            return VkDescriptorSet{};
        };
        const auto allowance = compact ? 0 : budget - bytes - PointStream::cpuBudget(*clip, layers);
        if (const auto problem = tex.create(r.device, physical, clip->data, {},
                                            VK_FORMAT_UNDEFINED, allowance)) {
            return fail(problem);
        }
        if (bytes + slot.cost() > budget) {
            return fail("vfx_asset_budget");
        }
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = r.pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &r.descriptors;
        if (vkAllocateDescriptorSets(r.device, &alloc, &slot.set) != VK_SUCCESS) {
            return fail("vfx_asset_descriptor_failed");
        }
        VkCopyDescriptorSet copies[4]{};
        constexpr uint32_t shared[] = {0, 1, 2, 5};
        for (size_t n = 0; n < 4; ++n) {
            auto& copy = copies[n];
            copy.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            copy.srcSet = r.set;
            copy.dstSet = slot.set;
            copy.srcBinding = copy.dstBinding = shared[n];
            copy.descriptorCount = 1;
        }
        VkDescriptorImageInfo image{tex.points ? r.nearest : r.linear, tex.view,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = slot.set;
        write.dstBinding = 4;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.descriptorCount = 1;
        write.pImageInfo = &image;
        vkUpdateDescriptorSets(r.device, 1, &write, 4, copies);
        tex.upload(cmd);
        bytes += slot.cost();
        gpuBytes += tex.bytes;
        return slot.set;
    }
};
} // namespace Backend::TransientVfxRaster
