#pragma once

#include <vulkan/vulkan.h>

#include "Vec3.h"
#include "Viewport/RayFusionViewportPasses.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct InstanceGroup;

namespace VulkanRT {
class VulkanDevice;
} // namespace VulkanRT

namespace RayFusion {

using Backend::RayFusionDrawPush;

/**
 * @brief GPU instance record for analytic RayFusion sphere impostors.
 *
 * Consumed on binding 0 (stride 48, VK_VERTEX_INPUT_RATE_INSTANCE) by
 * material_preview_sphere.vert and material_preview_sphere_shadow.vert.
 */
struct alignas(16) RayFusionSphereInstance {
    float center_x = 0.0f;
    float center_y = 0.0f;
    float center_z = 0.0f;
    float radius = 0.0f;
    float prev_x = 0.0f;
    float prev_y = 0.0f;
    float prev_z = 0.0f;
    float prev_radius = 0.0f;
    uint32_t material_id = 0u;
    float object_random = 0.0f;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(RayFusionSphereInstance) == 48,
              "RayFusionSphereInstance must be 48 bytes");

/**
 * @brief CPU-side snapshot of extracted point-sphere impostors and coarse bounds.
 */
struct SphereCloudSnapshot {
    std::vector<RayFusionSphereInstance> instances;
    Vec3 boundsMin{0.0f, 0.0f, 0.0f};
    Vec3 boundsMax{0.0f, 0.0f, 0.0f};
    uint64_t version = 0;
    bool hasBounds = false;
};

/**
 * @brief Manages host-visible sphere instance storage and RayFusion pipelines
 *        for HDR material shading, camera depth prepass, and shadow atlas pass.
 */
class SphereImpostorRenderer {
public:
    SphereImpostorRenderer() = default;
    ~SphereImpostorRenderer() = default;

    SphereImpostorRenderer(const SphereImpostorRenderer&) = delete;
    SphereImpostorRenderer& operator=(const SphereImpostorRenderer&) = delete;

    /**
     * @brief Upload sphere instance records to a persistently mapped host-visible
     *        vertex buffer, growing on demand (waiting on device only when resizing).
     */
    bool upload(VulkanRT::VulkanDevice& device,
                const RayFusionSphereInstance* data,
                uint32_t count,
                const Vec3& boundsMin,
                const Vec3& boundsMax,
                uint64_t version);

    /**
     * @brief Reset active sphere count and bounds without freeing GPU capacity.
     */
    void clear();

    bool hasSpheres() const { return m_sphereCount > 0u && m_buffer != VK_NULL_HANDLE; }
    uint32_t sphereCount() const { return m_sphereCount; }
    uint64_t version() const { return m_version; }
    bool bounds(Vec3& outMin, Vec3& outMax) const;

    /**
     * @brief Lazily create the HDR Material Preview sphere impostor pipeline.
     */
    bool ensureHdrPipeline(VulkanRT::VulkanDevice& device,
                           VkRenderPass hdrRenderPass,
                           VkPipelineLayout layout,
                           VkSampleCountFlagBits samples,
                           const VkSpecializationInfo* specInfo,
                           const std::string& shaderDir);

    /**
     * @brief Destroy the cached HDR pipeline when material specialization changes.
     */
    void invalidateHdrPipeline(VkDevice device);
    // Pass compatibility changed, but the sphere buffer is still live.
    void invalidateRenderPasses(VkDevice device);

    /**
     * @brief Lazily create the depth-only camera prepass pipeline matching hdrRenderPass.
     */
    bool ensureDepthPrepassPipeline(VulkanRT::VulkanDevice& device,
                                    VkRenderPass hdrRenderPass,
                                    VkPipelineLayout layout,
                                    VkSampleCountFlagBits samples,
                                    const std::string& shaderDir);

    /**
     * @brief Lazily create the shadow atlas pipeline (0 color attachments, depth bias on).
     */
    bool ensureShadowAtlasPipeline(VulkanRT::VulkanDevice& device,
                                   VkRenderPass shadowRenderPass,
                                   VkPipelineLayout layout,
                                   const std::string& shaderDir);

    void recordHdrDraw(VkCommandBuffer cmd,
                       VkPipelineLayout layout,
                       VkDescriptorSet descSet,
                       const RayFusionDrawPush& push) const;

    void recordDepthPrepassDraw(VkCommandBuffer cmd,
                                VkPipelineLayout layout,
                                const RayFusionDrawPush& push) const;

    void recordShadowDraw(VkCommandBuffer cmd,
                          VkPipelineLayout layout,
                          const RayFusionDrawPush& push) const;

    /**
     * @brief Release all owned Vulkan pipelines, buffer, and device memory.
     */
    void destroy(VkDevice device);

private:
    bool ensureBufferCapacity(VulkanRT::VulkanDevice& device, VkDeviceSize requiredBytes);

    VkPipeline m_hdrPipeline = VK_NULL_HANDLE;
    VkRenderPass m_hdrRenderPass = VK_NULL_HANDLE;
    VkPipelineLayout m_hdrLayout = VK_NULL_HANDLE;
    VkSampleCountFlagBits m_hdrSamples = VK_SAMPLE_COUNT_1_BIT;
    uint64_t m_hdrSpecHash = 0;

    VkPipeline m_depthPrepassPipeline = VK_NULL_HANDLE;
    VkRenderPass m_depthPrepassRenderPass = VK_NULL_HANDLE;
    VkPipelineLayout m_depthPrepassLayout = VK_NULL_HANDLE;
    VkSampleCountFlagBits m_depthPrepassSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipeline m_shadowAtlasPipeline = VK_NULL_HANDLE;
    VkRenderPass m_shadowRenderPass = VK_NULL_HANDLE;
    VkPipelineLayout m_shadowLayout = VK_NULL_HANDLE;

    VkBuffer m_buffer = VK_NULL_HANDLE;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    void* m_mappedPtr = nullptr;
    VkDeviceSize m_capacityBytes = 0;
    bool m_hostCoherent = true;

    uint32_t m_sphereCount = 0;
    Vec3 m_boundsMin{0.0f, 0.0f, 0.0f};
    Vec3 m_boundsMax{0.0f, 0.0f, 0.0f};
    bool m_hasBounds = false;
    uint64_t m_version = 0;
};

/**
 * @brief Collect active point-sphere InstanceGroups into a CPU snapshot, expanding
 *        visual children and preserving per-group previous-frame sphere states.
 */
void collectRayFusionSpheres(
    const std::vector<std::shared_ptr<InstanceGroup>>& groups,
    SphereCloudSnapshot& out,
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>>& prevCache);

/**
 * @brief Overload accepting InstanceManager's contiguous InstanceGroup vector.
 */
void collectRayFusionSpheres(
    const std::vector<InstanceGroup>& groups,
    SphereCloudSnapshot& out,
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>>& prevCache);

} // namespace RayFusion
