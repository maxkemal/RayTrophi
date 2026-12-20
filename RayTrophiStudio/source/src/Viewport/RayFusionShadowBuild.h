#pragma once

#include "Backend/VulkanBackend.h"

namespace Backend::ShadowBuild {
inline void barrier(VkCommandBuffer cmd, VkAccessFlags src, VkAccessFlags dst,
                    VkPipelineStageFlags from, VkPipelineStageFlags to) {
    VkMemoryBarrier memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory.srcAccessMask = src;
    memory.dstAccessMask = dst;
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

inline void record(VulkanRT::VulkanDevice& device, VkCommandBuffer cmd, uint32_t count,
                   VkDeviceAddress instances, VkDeviceAddress scratch,
                   VkAccelerationStructureKHR target, VkBuildAccelerationStructureFlagsKHR flags,
                   bool refit = false) {
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    auto& input = geometry.geometry.instances;
    input.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    input.data.deviceAddress = instances;

    VkAccelerationStructureBuildGeometryInfoKHR build{};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = flags;
    build.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                       : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.srcAccelerationStructure = refit ? target : VK_NULL_HANDLE;
    build.dstAccelerationStructure = target;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    build.scratchData.deviceAddress = scratch;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const auto* ranges = &range;
    constexpr auto stage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    constexpr auto write = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    constexpr auto read = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    // Earlier queries finish before an in-place build. Publish instance uploads,
    // preceding BLAS refits and scratch writes on the same graphics queue.
    barrier(cmd, VK_ACCESS_MEMORY_WRITE_BIT, read | write | VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stage);
    device.fpCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &ranges);
    barrier(cmd, write, read | VK_ACCESS_SHADER_READ_BIT, stage, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

// Skin deformation changes BLAS bounds but neither the BLAS addresses nor
// the instance array. Reuse the original CPU-path build inputs and scratch.
inline bool refreshBounds(VulkanRT::VulkanDevice& device, VkCommandBuffer cmd,
                          uint32_t count, uint64_t serial, bool refit = false) {
    const auto& instances = device.m_tlasInstanceBuffer;
    const auto& scratch = device.m_tlasScratchBuffer;
    if (!count || !device.canUpdateTLAS(count) || device.motionInstanceSerial() != serial ||
        !instances.deviceAddress || !scratch.deviceAddress ||
        instances.size < uint64_t(count) * sizeof(VkAccelerationStructureInstanceKHR)) {
        return false;
    }
    record(device, cmd, count, instances.deviceAddress, scratch.deviceAddress,
           device.getTLASHandle(), VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                                   VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, refit);
    return true;
}
} // namespace Backend::ShadowBuild
