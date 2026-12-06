#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace VulkanRT {

inline constexpr std::size_t rtFrameCountOffset = 64;
inline constexpr uint32_t rtSecondSampleBit = 0x80000000u;

template <typename Trace>
void recordRtSampleBatch(VkCommandBuffer cmd, VkPipelineLayout layout,
    const std::vector<uint8_t>& pushData, uint32_t samples, Trace trace) {
    constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_RAYGEN_BIT_KHR |
        VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
        VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    if (!pushData.empty()) {
        vkCmdPushConstants(cmd, layout, stages, 0,
            static_cast<uint32_t>(pushData.size()), pushData.data());
    }
    trace();
    if (samples != 2) {
        return;
    }

    // The second ray reads the first ray's accumulation and updates it in place.
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
        VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0, 1, &barrier, 0, nullptr, 0, nullptr);

    uint32_t frameCount = 0;
    std::memcpy(&frameCount, pushData.data() + rtFrameCountOffset, sizeof(frameCount));
    frameCount |= rtSecondSampleBit;
    vkCmdPushConstants(cmd, layout, stages, rtFrameCountOffset, sizeof(frameCount), &frameCount);
    trace();
}

} // namespace VulkanRT
