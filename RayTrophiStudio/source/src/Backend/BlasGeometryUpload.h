#pragma once

#include "Backend/VulkanBackend.h"
#include <cstring>
#include <initializer_list>
#include <vector>

namespace VulkanRT {

class BlasGeometryUpload {
    struct Channel {
        const void* data;
        uint64_t size;
    };

    std::vector<uint32_t> words;

public:
    void prepare(VulkanDevice& device, const BufferHandle& target, bool batched,
                 uint64_t bytes, std::initializer_list<Channel> channels) {
        if (bytes > 8 * 1024 * 1024 || bytes % sizeof(uint32_t) != 0) {
            uint64_t offset = 0;
            for (const auto& channel : channels) {
                if (channel.size) {
                    device.uploadBuffer(target, channel.data, channel.size, offset);
                    offset += channel.size;
                }
            }
            return;
        }
        words.resize(bytes / sizeof(uint32_t));
        auto* destination = reinterpret_cast<unsigned char*>(words.data());
        for (const auto& channel : channels) {
            if (channel.size) {
                std::memcpy(destination, channel.data, channel.size);
                destination += channel.size;
            }
        }
        if (!batched || bytes > 65536) {
            device.uploadBuffer(target, words.data(), bytes, 0);
            words.clear();
        }
    }

    bool inlineCopy() const {
        return !words.empty();
    }

    uint32_t submissionLimit(uint32_t triangles, uint32_t capacity) const {
        return inlineCopy() && triangles <= 512 ? capacity : 4u;
    }

    void record(VkCommandBuffer commands, VkBuffer target) const {
        if (!inlineCopy()) {
            return;
        }
        const VkDeviceSize bytes = words.size() * sizeof(uint32_t);
        vkCmdUpdateBuffer(commands, target, 0, bytes, words.data());
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = target;
        barrier.size = bytes;
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                             0, nullptr, 1, &barrier, 0, nullptr);
    }
};

}
