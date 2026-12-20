#pragma once

#include "Backend/VulkanBackend.h"
#include "Viewport/RasterViewportFrameRing.h"
#include <array>

namespace Backend {
// Histograms are copied into the acquired frame slot. The frame ring waits
// that slot before prepareRtShadowFrame. The synchronous path drains all slots.
struct RayFusionReceiverDepth {
    static constexpr uint32_t bins = 128;
    static constexpr uint32_t tiles = 8;
    std::array<float, tiles> limits{};
    uint32_t regions = 0;
    uint32_t samples = 0;
    uint32_t overflow = 0;
    static constexpr VkDeviceSize bytes = tiles * bins * 2 * sizeof(uint32_t);
    struct Slot {
        VulkanRT::BufferHandle buffer{};
        const uint32_t* data = nullptr;
        bool pending = false;
    };
    std::array<Slot, RasterViewportFrameRing::kSlotCount> slots{};
    Slot* current = nullptr;
    float radius = 0;

    void begin(VulkanRT::VulkanDevice& device, uint32_t index) {
        radius = 0;
        limits.fill(0);
        regions = samples = overflow = 0;
        current = nullptr;
        if (index >= slots.size()) {
            return;
        }
        auto& slot = slots[index];
        if (!slot.buffer.buffer) {
            VulkanRT::BufferCreateInfo ci{};
            ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
            ci.usage = VulkanRT::BufferUsage::TRANSFER_DST;
            ci.size = bytes;
            slot.buffer = device.createBuffer(ci);
            if (slot.buffer.buffer) {
                slot.data = static_cast<const uint32_t*>(device.mapBuffer(slot.buffer));
            }
        }
        if (!slot.data) {
            return;
        }
        current = &slot;
        if (!slot.pending) {
            return;
        }
        slot.pending = false;
        // One non-sky sample per 8x8 group. The percentile only schedules
        // work. Every current pixel beyond it traces the original scene.
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const auto* data = slot.data + tile * bins * 2;
            uint64_t total = 0;
            for (unsigned i = 0; i < bins; ++i) {
                total += data[i * 2];
                overflow += data[i * 2 + 1];
            }
            samples += static_cast<uint32_t>(total);
            if (total < 64) {
                continue;
            }
            uint64_t prefix = 0;
            for (unsigned i = 0; i + 1 < bins; ++i) {
                prefix += data[i * 2];
                if (prefix * 100 >= total * 97) {
                    limits[tile] = float((i + 1) * 4 + 12);
                    radius = (std::max)(radius, limits[tile]);
                    ++regions;
                    break;
                }
            }
        }
    }

    void copy(VkCommandBuffer cmd, VkBuffer mask, VkDeviceSize offset) {
        if (!current) {
            return;
        }
        VkBufferCopy region{offset, 0, bytes};
        vkCmdCopyBuffer(cmd, mask, current->buffer.buffer, 1, &region);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        current->pending = true;
    }

    void destroy(VulkanRT::VulkanDevice& device) {
        for (auto& slot : slots) {
            if (slot.data) {
                device.unmapBuffer(slot.buffer);
            }
            if (slot.buffer.buffer) {
                device.destroyBuffer(slot.buffer);
            }
            slot = {};
        }
        current = nullptr;
    }
};
}
