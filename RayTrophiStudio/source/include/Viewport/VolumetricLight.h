#pragma once
// Realtime light volume of the raster viewport and the Player: the first 250 m
// of air, height fog and dust, lit through the sun's shadow cascades and the
// cloud shadow map (shaders/volumetric_light_*). raster_post.comp puts it in
// place of the same stretch of the aerial froxel, so nothing is counted twice.
//
// One instance: only the viewport's VkDevice rasterises. The path tracer keeps
// its own shadow rays. Design: docs/dev/VOLUMETRIC_LIGHT.md.

#include <cstdint>
#include <memory>
#include <string>
#include <vulkan/vulkan.h>
#include "Vec3.h"

struct AerialFroxelParamsGPU;
namespace VulkanRT { class VulkanDevice; }
namespace Water { struct WaterSkyLighting; }

namespace Backend {

struct VolumetricLightStatus {
    bool available = false;          // pipelines and volumes exist
    bool drawn = false;              // the last viewport frame used the volume
    const char* reason = "no_frame"; // why it was not used
    const char* sun_shadow = "none"; // "atlas" or why the light is unshadowed
    uint32_t cascades = 0;
    bool cloud_shadow = false;
    uint64_t dispatches = 0;
};

class VolumetricLight {
public:
    static VolumetricLight& global();

    // Images exist from here on (raster_post binds one); false = no memory.
    bool ensureImages(VulkanRT::VulkanDevice& device);
    VkImageView integratedView() const;
    VkSampler sampler() const;

    // `light` supplies the cascades, the cloud shadow and the light direction.
    // Records nothing and returns false when the volume does not apply; the
    // caller must then keep the plain aerial froxel.
    bool record(VkCommandBuffer cmd, VulkanRT::VulkanDevice& device, const std::string& shaderDir,
                const AerialFroxelParamsGPU& camera, const Water::WaterSkyLighting& light,
                const Vec3& windDrift);
    void skip(const char* reason);
    void shutdown(VulkanRT::VulkanDevice& device);

    VolumetricLightStatus status() const;

private:
    struct State;
    VolumetricLight();
    ~VolumetricLight();
    std::unique_ptr<State> s;
};

} // namespace Backend
