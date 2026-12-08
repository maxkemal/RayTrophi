#pragma once

#include "Backend/VulkanBackend.h"
#include "PerfProfile.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>

namespace Backend {

// The viewport has drained readers before the first refit. Record small updates inline so
// a group of deformed meshes waits on one submission instead of one fence per attribute.
class RasterRefitUploads {
public:
    explicit RasterRefitUploads(VulkanRT::VulkanDevice &device) : device_(device) {}
    ~RasterRefitUploads() { flush(); }

    RasterRefitUploads(const RasterRefitUploads &) = delete;
    RasterRefitUploads &operator=(const RasterRefitUploads &) = delete;

    bool firstRefit() { return !std::exchange(started_, true); }

    void finish() { flush(); }

    void upload(const VulkanRT::BufferHandle &buffer, const void *data, uint64_t size,
                uint64_t offset) {
        if (!buffer.buffer || !data || size == 0) {
            return;
        }
        if (size > kBatchBytes || size % 4 != 0 || offset % 4 != 0) {
            flush();
            device_.uploadBuffer(buffer, data, size, offset);
            return;
        }
        if (bytes_ + size > kBatchBytes) {
            flush();
        }
        if (!commands_) {
            commands_ = device_.beginSingleTimeCommands();
            if (!commands_) {
                device_.uploadBuffer(buffer, data, size, offset);
                return;
            }
            // Write-after-read execution barrier: ensures in-flight frame-ring
            // draws on the shared queue finish reading these buffers before
            // vkCmdUpdateBuffer overwrites them, avoiding a CPU drain wait.
            vkCmdPipelineBarrier(commands_,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 0, nullptr);
        }
        if (written_.contains(buffer.buffer)) {
            // A second instance can share this destination with an earlier node.
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            written_.clear();
        }
        written_.insert(buffer.buffer);
        const auto *source = static_cast<const std::byte *>(data);
        constexpr uint64_t kMaxInlineUpdate = 65536;
        for (uint64_t copied = 0; copied < size;) {
            const uint64_t chunk = (std::min)(size - copied, kMaxInlineUpdate);
            vkCmdUpdateBuffer(commands_, buffer.buffer, offset + copied, chunk, source + copied);
            copied += chunk;
        }
        bytes_ += size;
    }

private:
    void barrier(VkPipelineStageFlags stage, VkAccessFlags access) {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        memory.dstAccessMask = access;
        vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_TRANSFER_BIT, stage, 0,
                             1, &memory, 0, nullptr, 0, nullptr);
    }

    void flush() {
        if (!commands_) {
            return;
        }
        RTPERF_FRAME_SCOPE("raster.solid.soa_refit.submit_uploads");
        barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT);
        device_.endSingleTimeCommandsAsync(commands_);
        commands_ = VK_NULL_HANDLE;
        bytes_ = 0;
        written_.clear();
    }

    static constexpr uint64_t kBatchBytes = 1024 * 1024;
    VulkanRT::VulkanDevice &device_;
    VkCommandBuffer commands_ = VK_NULL_HANDLE;
    std::unordered_set<VkBuffer> written_;
    uint64_t bytes_ = 0;
    bool started_ = false;
};

} // namespace Backend
