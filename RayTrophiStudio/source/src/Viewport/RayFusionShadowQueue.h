#pragma once

#include "RayFusionShadowGroups.h"
#include "Backend/VulkanFailureReporting.h"
#include <vulkan/vulkan.h>

namespace Backend {

// Lifetime covers both vkCreateDevice attempts. A dedicated transfer family
// needs ownership transfers. A second queue in the same family only needs a
// semaphore. Never share the presentation queue with the upload producer.
struct ShadowQueues {
    float priority[2]{1.f, 0.5f};
    VkDeviceQueueCreateInfo infos[2]{};
    uint32_t family = UINT32_MAX;
    uint32_t count = 1;

    ShadowQueues(uint32_t main, const std::vector<VkQueueFamilyProperties>& families) {
        infos[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        infos[0].queueFamilyIndex = main;
        infos[0].queueCount = 1;
        infos[0].pQueuePriorities = priority;
        if (!ShadowGroupPlan::width()) {
            return;
        }
        for (uint32_t i = 0; i < families.size(); ++i) {
            const auto flags = families[i].queueFlags;
            if (families[i].queueCount && (flags & VK_QUEUE_TRANSFER_BIT) &&
                !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
                family = i;
                infos[1] = infos[0];
                infos[1].queueFamilyIndex = i;
                infos[1].pQueuePriorities = priority + 1;
                count = 2;
                return;
            }
        }
        if (families[main].queueCount > 1) {
            family = main;
            infos[0].queueCount = 2;
        }
    }

    VkResult create(VkPhysicalDevice gpu, VkDeviceCreateInfo& ci, VkDevice* device) {
        ci.queueCreateInfoCount = count;
        ci.pQueueCreateInfos = infos;
        const auto result = vkCreateDevice(gpu, &ci, nullptr, device);
        if (result == VK_SUCCESS || family == UINT32_MAX) {
            return result;
        }
        family = UINT32_MAX;
        infos[0].queueCount = 1;
        ci.queueCreateInfoCount = 1;
        return vkCreateDevice(gpu, &ci, nullptr, device);
    }
};

// The destination is a fresh exclusive buffer, never a raster allocation.
// Only one group is built per update. Both pools are private to this upload.
struct ShadowTransfer {
    VkDevice device;
    VkCommandPool pools[2]{};
    VkCommandBuffer cmds[2]{};
    VkSemaphore ready{};
    VkFence sent{};
    VkFence done{};

    ~ShadowTransfer() {
        for (auto pool : pools) {
            if (pool) {
                vkDestroyCommandPool(device, pool, nullptr);
            }
        }
        if (sent) {
            vkDestroyFence(device, sent, nullptr);
        }
        if (done) {
            vkDestroyFence(device, done, nullptr);
        }
        if (ready) {
            vkDestroySemaphore(device, ready, nullptr);
        }
    }

    bool begin(unsigned i, uint32_t family) {
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool.queueFamilyIndex = family;
        if (vkCreateCommandPool(device, &pool, nullptr, &pools[i]) != VK_SUCCESS) {
            return false;
        }
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = pools[i];
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        VkCommandBufferBeginInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vkAllocateCommandBuffers(device, &alloc, &cmds[i]) == VK_SUCCESS &&
               vkBeginCommandBuffer(cmds[i], &info) == VK_SUCCESS;
    }

    bool upload(VkQueue producer, uint32_t src, VkQueue consumer, uint32_t dst,
                VkBuffer buffer, const uint32_t* data, VkDeviceSize bytes) {
        VkSemaphoreCreateInfo semaphore{};
        semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFenceCreateInfo fence{};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (!begin(0, src) || !begin(1, dst) ||
            vkCreateSemaphore(device, &semaphore, nullptr, &ready) != VK_SUCCESS ||
            vkCreateFence(device, &fence, nullptr, &sent) != VK_SUCCESS ||
            vkCreateFence(device, &fence, nullptr, &done) != VK_SUCCESS) {
            return false;
        }
        for (VkDeviceSize off = 0; off < bytes; off += 65536) {
            const auto size = (std::min<VkDeviceSize>)(65536, bytes - off);
            vkCmdUpdateBuffer(cmds[0], buffer, off, size, data + off / sizeof(uint32_t));
        }
        if (src != dst) {
            VkBufferMemoryBarrier handoff{};
            handoff.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            handoff.srcQueueFamilyIndex = src;
            handoff.dstQueueFamilyIndex = dst;
            handoff.buffer = buffer;
            handoff.size = bytes;
            handoff.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmds[0], VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                 0, nullptr, 1, &handoff, 0, nullptr);
            handoff.srcAccessMask = 0;
            handoff.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                    VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmds[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 0, 0, nullptr, 1, &handoff, 0, nullptr);
        }
        if (vkEndCommandBuffer(cmds[0]) != VK_SUCCESS ||
            vkEndCommandBuffer(cmds[1]) != VK_SUCCESS) {
            return false;
        }
        VkSubmitInfo signal{};
        signal.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        signal.commandBufferCount = 1;
        signal.pCommandBuffers = &cmds[0];
        signal.signalSemaphoreCount = 1;
        signal.pSignalSemaphores = &ready;
        if (VulkanRT::reportVulkanDeviceFailure(vkQueueSubmit(producer, 1, &signal, sent),
                                                "shadow transfer") != VK_SUCCESS) {
            return false;
        }
        // ALL_COMMANDS also orders the ownership acquire on legacy Vulkan.
        // The BLAS build is submitted next on this same consumer queue.
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        wait.waitSemaphoreCount = 1;
        wait.pWaitSemaphores = &ready;
        wait.pWaitDstStageMask = &stage;
        wait.commandBufferCount = 1;
        wait.pCommandBuffers = &cmds[1];
        if (VulkanRT::reportVulkanDeviceFailure(vkQueueSubmit(consumer, 1, &wait, done),
                                                "shadow acquire") != VK_SUCCESS) {
            VulkanRT::waitFenceBounded(device, sent, "shadow transfer rollback");
            return false;
        }
        const auto acquired = VulkanRT::waitFenceBounded(device, done, "shadow acquire");
        const auto released = VulkanRT::waitFenceBounded(device, sent, "shadow transfer");
        return acquired == VK_SUCCESS && released == VK_SUCCESS;
    }
};
} // namespace Backend
