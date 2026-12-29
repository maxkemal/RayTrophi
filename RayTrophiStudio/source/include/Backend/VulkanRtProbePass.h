#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace VulkanRT {
class VulkanDevice;
}
namespace Backend {
class MaterialPreviewProbeResources;

uint32_t prepareRtProbeField(const void* owner, VulkanRT::VulkanDevice& device,
    std::shared_ptr<MaterialPreviewProbeResources>& field, bool requested);
}

namespace VulkanRT {
inline constexpr uint32_t rtProbeFlagsOffset = 188;
inline constexpr uint32_t rtProbeRead = 1u << 29;
inline constexpr uint32_t rtProbeWrite = 1u << 28;
inline constexpr uint32_t rtProbeBatch = 16;
inline constexpr uint32_t rtProbeSlots = 512;

// Called after binding the camera pipeline. The camera re-pushes its complete
// constants afterwards. No separate descriptor set, CPU readback or queue idle.
inline void recordRtProbePass(VkCommandBuffer cmd, VkPipelineLayout layout,
    const std::vector<uint8_t>& camera, PFN_vkCmdTraceRaysKHR dispatch,
    const VkStridedDeviceAddressRegionKHR& raygen, const VkStridedDeviceAddressRegionKHR& miss,
    const VkStridedDeviceAddressRegionKHR& hit, const VkStridedDeviceAddressRegionKHR& callable) {
    if (camera.size() < rtProbeFlagsOffset + sizeof(uint32_t)) return;
    uint32_t flags = 0;
    std::memcpy(&flags, camera.data() + rtProbeFlagsOffset, sizeof(flags));
    if ((flags & rtProbeWrite) == 0u) return;

    const auto barrier = [cmd]() {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memory.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR |
                                  VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, 0,
                             1, &memory, 0, nullptr, 0, nullptr);
    };
    constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_RAYGEN_BIT_KHR |
        VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
        VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    vkCmdPushConstants(cmd, layout, stages, 0, static_cast<uint32_t>(camera.size()), camera.data());
    barrier();
    for (uint32_t phase : {1u << 27, 1u << 26}) {
        const uint32_t phaseFlags = flags | phase;
        vkCmdPushConstants(cmd, layout, stages, rtProbeFlagsOffset, sizeof(phaseFlags), &phaseFlags);
        dispatch(cmd, &raygen, &miss, &hit, &callable, 64u, rtProbeBatch, 1u);
        barrier();
    }
    vkCmdPushConstants(cmd, layout, stages, rtProbeFlagsOffset, sizeof(flags), &flags);
}
} // namespace VulkanRT
