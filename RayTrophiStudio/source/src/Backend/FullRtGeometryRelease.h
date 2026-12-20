#pragma once

#include "Backend/VulkanBackend.h"
#include "Backend/VulkanBufferAddressLedger.h"
#include "Backend/VulkanTlasGeneration.h"
#include <set>

namespace Backend::FullRtGeometry {
// The caller owns the entire render list and has already waited for the GPU.
// This is not the borrowed-raster BLAS release path.
inline void releaseBlas(VulkanRT::VulkanDevice& device) {
    // Destroy all existing BLAS (Geometry). Track handles across the WHOLE list:
    // grouped/skinned BLAS metadata can legitimately retain aliases, and freeing an
    // allocation twice is fatal inside the NVIDIA Vulkan driver.
    std::set<VkBuffer> destroyedBlasBuffers;
    std::set<VkDeviceMemory> freedBlasMemories;
    auto destroyOwnedBlasBuffer = [&](VulkanRT::BufferHandle& buffer) {
        if (buffer.buffer && destroyedBlasBuffers.insert(buffer.buffer).second) {
            VulkanRT::BufferLedger::noteDestroyed(device.m_device, buffer.buffer);
            vkDestroyBuffer(device.m_device, buffer.buffer, nullptr);
        }
        if (buffer.memory && freedBlasMemories.insert(buffer.memory).second) {
            device.freeTrackedMemory(buffer.memory);
        }
        buffer = {};
    };

    for (auto& blas : device.m_blasList) {
        if (blas.accel && device.fpDestroyAccelerationStructureKHR) {
            device.fpDestroyAccelerationStructureKHR(device.m_device, blas.accel, nullptr);
        }
        // [FIX] In createBLAS all geometry data is packed into one combined buffer that is
        // stored in vertexBuffer.  normalBuffer / uvBuffer / indexBuffer / materialIndexBuffer
        // are NOT separate allocations — they are aliased views of the same VkBuffer with
        // different deviceAddress offsets.  Calling destroyBuffer on each of them would
        // double-free the same VkBuffer and VkDeviceMemory, causing a read-access-violation
        // inside vkDestroyBuffer.  Solution: zero-out the aliases first so that destroyBuffer
        // sees VK_NULL_HANDLE and skips the Vulkan call, then destroy vertexBuffer once.
        blas.normalBuffer        = {};
        blas.uvBuffer            = {};
        blas.indexBuffer         = {};
        blas.materialIndexBuffer = {};
        blas.pointinessBuffer    = {};
        blas.attribBuffer        = {};
        blas.waterBuffer         = {};
        destroyOwnedBlasBuffer(blas.buffer);       // dedicated AS backing buffer
        // Device-resident geometry (including the GPU hair BLAS) only aliases
        // its source buffer through vertexBuffer. The owner is respectively
        // the device-resident mesh registry or m_hairAabbBuffer; freeing the
        // alias here leaves the owner holding a stale VkBuffer/VkDeviceMemory
        // and the next timeline play/rebuild double-frees it in vkFreeMemory.
        // This must mirror clearHairGeometry()'s ownership rule.
        // Postmortem: docs/VULKAN_HAIR_PAUSE_DOUBLE_FREE_POSTMORTEM.md
        if (!blas.externalGeometry) {
            destroyOwnedBlasBuffer(blas.vertexBuffer); // owned combined geometry buffer
        } else {
            blas.vertexBuffer = {};
        }
        destroyOwnedBlasBuffer(blas.baseVertexBuffer);
        destroyOwnedBlasBuffer(blas.baseNormalBuffer);
        destroyOwnedBlasBuffer(blas.boneIndexBuffer);
        destroyOwnedBlasBuffer(blas.boneWeightBuffer);
        // GPU hair keeps its build/update scratch per BLAS. Unlike the shared
        // batch scratch this allocation is owned by the handle and must die
        // with the acceleration structure.
        destroyOwnedBlasBuffer(blas.skinScratchBuffer);
        destroyOwnedBlasBuffer(blas.persistentBoneMatsBuffer);
        blas.persistentBoneMatsBufSize = 0;
        // ★ Same leak as the other teardown path — see freeSkinningDescriptorSet.
        device.freeSkinningDescriptorSet(blas.skinningDescSet);
    }
    device.m_blasList.clear();
    // A pending compaction names a handle that no longer exists, and
    // Vulkan may hand that handle value to the next BLAS.
    device.m_pendingCompactions.clear();
}

inline void releaseTlas(VulkanRT::VulkanDevice& device) {
    if (device.m_geometryDataBuffer.buffer) {
        device.destroyBuffer(device.m_geometryDataBuffer);
    }

    // Destroy existing TLAS
    if (device.m_tlas.accel && device.fpDestroyAccelerationStructureKHR) {
        device.fpDestroyAccelerationStructureKHR(device.m_device, device.m_tlas.accel, nullptr);
        device.m_tlas.accel = VK_NULL_HANDLE;
        VulkanRT::bumpTlasObjectGeneration();
    }
    device.destroyBuffer(device.m_tlas.buffer);
}
} // namespace Backend::FullRtGeometry
