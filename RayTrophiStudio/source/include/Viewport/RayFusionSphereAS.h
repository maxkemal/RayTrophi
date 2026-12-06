#pragma once

#include "Backend/VulkanBackend.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace RayFusion {

/// 24-bit instanceCustomIndex sentinel written on the procedural sphere TLAS instance
/// and matched in RayFusion rayQueryEXT shaders to distinguish sphere hits from mesh hits.
inline constexpr uint32_t kRayFusionSphereCustomIndex = 0x00FF0000u;

/// 32-byte std430 GPU record matching VulkanProceduralSphereRecord / GLSL RfSphereRecord.
struct alignas(16) RayFusionSphereGpuRecord {
    float center_x = 0.0f;
    float center_y = 0.0f;
    float center_z = 0.0f;
    float radius = 0.0f;
    uint32_t material_id = 0;
    float object_random = 0.0f;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(RayFusionSphereGpuRecord) == 32,
              "RayFusionSphereGpuRecord must be 32 bytes");

/// Manages the RayFusion viewport's procedural AABB sphere BLAS and its backing SSBO.
///
/// Ownership note for RayFusionSceneAS integration:
///   The sphere BLAS is appended to VulkanDevice::m_blasList via createFoamSphereBLAS().
///   RayFusionSceneASResources tracks only its own triangle BLAS range [blasIndices.front()
///   .. blasIndices.back()]. Before destroying or rebuilding triangle BLASes in
///   RayFusionSceneAS.cpp, preserve any tail BLAS whose index equals blasIndex() (alongside
///   hair BLASes) and update setBlasIndex() if m_blasList is compacted/rotated.
class SphereSceneAS {
public:
    SphereSceneAS() = default;
    ~SphereSceneAS() = default;

    SphereSceneAS(const SphereSceneAS&) = delete;
    SphereSceneAS& operator=(const SphereSceneAS&) = delete;

    /// Creates the 32-byte dummy SSBO so ssboBuffer() is always non-null once initialized.
    bool initialize(VulkanRT::VulkanDevice& device);

    /// Uploads records[0..count-1] and builds/rebuilds the procedural AABB BLAS.
    /// Skips GPU work when version == m_version, count == m_count, and resources remain valid.
    bool update(VulkanRT::VulkanDevice& device,
                const RayFusionSphereGpuRecord* records,
                uint32_t count,
                uint64_t version);

    /// Marks the sphere cloud inactive (count = 0) while keeping the dummy SSBO valid.
    void clear(VulkanRT::VulkanDevice& device);

    /// Releases the active/dummy SSBOs and the owned BLAS entry in device.m_blasList.
    void destroy(VulkanRT::VulkanDevice& device);

    bool hasActiveSpheres() const;
    int blasIndex() const;
    uint32_t sphereCount() const;
    uint64_t version() const;

    /// Returns the active sphere SSBO when count > 0, or the 32-byte dummy SSBO otherwise.
    VkBuffer ssboBuffer() const;

    /// Returns active byte size (count * 32) when count > 0, or 32 bytes otherwise.
    VkDeviceSize ssboSize() const;

    /// Appends 1 TLAS instance with identity transform, customIndex = kRayFusionSphereCustomIndex,
    /// and mask = 0xFF when hasActiveSpheres() is true.
    void appendTlasInstance(std::vector<VulkanRT::TLASInstance>& outInstances) const;

    /// Updates the cached m_blasList index if the caller compacts/rotates m_blasList.
    void setBlasIndex(int blasIndex);

private:
    bool hasValidBlas(const VulkanRT::VulkanDevice& device) const;
    void releaseBlas(VulkanRT::VulkanDevice& device);

    VulkanRT::BufferHandle m_dummyBuffer{};
    VulkanRT::BufferHandle m_ssboBuffer{};
    std::vector<VkAabbPositionsKHR> m_scratchAabbs;

    VkAccelerationStructureKHR m_blasHandle = VK_NULL_HANDLE;
    int m_blasIndex = -1;
    uint32_t m_blasCapacity = 0;
    uint32_t m_ssboCapacity = 0;
    uint32_t m_count = 0;
    uint64_t m_version = 0;
};

} // namespace RayFusion
