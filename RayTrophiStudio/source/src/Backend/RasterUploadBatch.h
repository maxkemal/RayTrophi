#pragma once

#include "Backend/VulkanBackend.h"
#include <cstring>
#include <vector>

namespace VulkanRT {

class RasterUploadBatch {
    struct Transfer {
        BufferHandle target;
        VkBufferCopy region;
    };
    VulkanDevice& device;
    std::vector<Transfer> transfers;
    std::vector<uint8_t> bytes;
    static constexpr size_t byteLimit = 8 * 1024 * 1024;
    static constexpr size_t copyLimit = 1024;

public:
    explicit RasterUploadBatch(VulkanDevice& owner) : device(owner) {}

    void upload(const BufferHandle& target, const void* data, size_t size) {
        if (!target.buffer || !data || !size) {
            return;
        }
        if (size > byteLimit || size % 4 || device.canMapBufferMemory(target.memory)) {
            device.uploadBuffer(target, data, size, 0);
            return;
        }
        if (bytes.size() + size > byteLimit || transfers.size() == copyLimit) {
            flush();
        }
        const size_t offset = bytes.size();
        bytes.resize(offset + size);
        std::memcpy(bytes.data() + offset, data, size);
        transfers.push_back({target, {offset, 0, size}});
    }

    void flush() {
        if (transfers.empty()) {
            return;
        }
        BufferCreateInfo info{};
        info.size = bytes.size();
        info.usage = BufferUsage::TRANSFER_SRC;
        info.location = MemoryLocation::CPU_TO_GPU;
        info.initialData = bytes.data();
        auto staging = device.createBuffer(info);
        auto commands = staging.buffer ? device.beginSingleTimeCommands() : VK_NULL_HANDLE;
        if (commands) {
            for (const auto& transfer : transfers) {
                vkCmdCopyBuffer(commands, staging.buffer, transfer.target.buffer, 1,
                                &transfer.region);
            }
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
            vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                 1, &barrier, 0, nullptr, 0, nullptr);
            if (!device.endSingleTimeCommands(commands)) {
                SCENE_LOG_ERROR("[ViewportRaster] Geometry batch submit failed");
            }
        }
        if (staging.buffer) {
            device.destroyBuffer(staging);
        }
        if (!commands) {
            for (const auto& transfer : transfers) {
                device.uploadBuffer(transfer.target, bytes.data() + transfer.region.srcOffset,
                                    transfer.region.size, 0);
            }
        }
        transfers.clear();
        bytes.clear();
    }
};

}
