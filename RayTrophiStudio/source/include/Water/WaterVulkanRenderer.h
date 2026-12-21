#pragma once

#include "Vec3.h"
#include "Water/WaterRtSurface.h"

#include <vulkan/vulkan.h>
#include <cstdint>
#include <memory>
#include <string>

namespace Water {

namespace vkd { struct State; }

// One displaced RT water grid (W3a): the device buffers the RT backend owns
// and the body it shows. The water renderer writes them; the backend refits
// the BLAS built over `positions` (see WaterRtSurface.h for the plan).
struct WaterRtSurfaceTarget {
    VkDeviceAddress restVertices = 0; // WaterClipmapVertex[vertexCount] (+ skirt), static
    VkDeviceAddress positions = 0;    // vec3[vertexCount], BLAS vertex buffer (written)
    VkDeviceAddress restXZ = 0;       // vec2[vertexCount], geometry UV stream (written)
    uint32_t vertexCount = 0;
    WaterRtSurfaceBody body;          // elevation, bounds, wave layers of the body shown
};

// Sky and sun the raster water is lit by (W2a). The SAME inputs RayFusion's
// surfaces read, so a sunset reddens the sea exactly as it reddens the
// terrain: the prefiltered environment (HDRI or the baked Physical Sky,
// MaterialPreviewIbl; equirect, mip 0 = mirror) and the directional light as
// colour x intensity. Before W2a the water drew a hard-coded blue/orange
// gradient and floored the sun at 0.25, so the sea stayed day-blue at dusk.
struct WaterSkyLighting {
    VkImageView envView = VK_NULL_HANDLE; // prefiltered environment; null = no IBL
    VkSampler envSampler = VK_NULL_HANDLE;
    float envIntensity = 1.0f;            // HDRI env_intensity, 1 for the sky bake
    float envRotation = 0.0f;             // radians, as worldDirToUV subtracts it
    float envMaxLod = 8.0f;               // roughness 1 -> this mip
    Vec3 sunDir = Vec3(0.35f, 0.72f, 0.59f); // toward the sun, normalized
    Vec3 sunRadiance = Vec3(0.0f);        // directional colour x intensity (0 = none)
    Vec3 fallbackSky = Vec3(0.0f);        // constant sky radiance when envView is null
    const char* source = "none";          // "ibl" | "color" | "fallback" (water.status)
};

// Last sky the raster water was drawn with (read by water.status).
WaterSkyLighting lastRasterWaterSky();

// Standalone Vulkan compute renderer for Water V4.
// Owns FFT wave/foam GPU images and the underwater meniscus/fog post-process.
// Zero-cost early-out when WaterWorld::global() has no active water bodies.
//
// ★ ONE INSTANCE PER VkDevice. Studio runs the raster viewport and the RT
//   render backend on two separate VulkanDevices; a single global instance
//   bound to the viewport device meant the path tracer never saw a live wave
//   texture (it got the 1x1 fallback, i.e. a flat sea). global() is the
//   viewport's; forRayTracing() is the RT backend's and only does what RT
//   needs (FFT + RT grid displacement; no raster surface, underwater, SWE or
//   wave probe).
class WaterVulkanRenderer {
public:
    static WaterVulkanRenderer& global();
    static WaterVulkanRenderer& forRayTracing();

    bool ensureInitialized(VkDevice device,
                           VkPhysicalDevice physicalDevice,
                           const std::string& shaderDir);

    void shutdown();

    // Dispatches JONSWAP+TMA FFT spectrum -> Radix-2 IFFT -> combine/Jacobian foam
    // for WaterWorld::timeSeconds() (read, never advanced: the app's clock owns
    // time). Skips the FFT when time and layout are unchanged. Call once per
    // recorded viewport frame, before the main HDR render pass begins: it also
    // ticks the frame-fenced retire queue and the wave probe.
    void recordWaveComputePass(VkCommandBuffer cmd, const Vec3& cameraPos);

    // True when the wave buffer is stale (time/layout changed) or a wave probe
    // is waiting: the viewport must keep drawing frames.
    bool wantsFrame() const;

    // Draws the camera-centered 3D clipmap water surface using Single-Layer Water
    // shading (PC: water_raster_slw_frag.spv, Android: mobile variant).
    // Call after the opaque HDR render pass ends (and before underwater/post passes).
    void recordSurfaceDrawPass(VkCommandBuffer cmd,
                               VkImage hdrColorImage,
                               VkImageView hdrColorView,
                               VkImage depthImage,
                               VkImageView depthView,
                               uint32_t width,
                               uint32_t height,
                               const Vec3& cameraPos,
                               const float* viewProj16,
                               const WaterSkyLighting& sky,
                               float nearPlane,
                               float farPlane);

    // Evaluates camera submersion / meniscus and composites water_underwater.spv
    // directly into hdrColorImage (via owned scratch images for Android compatibility).
    // Call before recordRasterPostPass(). Returns true if it dispatched (the
    // camera is under or straddling the surface).
    bool recordUnderwaterPass(VkCommandBuffer cmd,
                              VkImage hdrColorImage,
                              VkImageView hdrColorView,
                              VkImage depthImage,
                              VkImageView depthView,
                              uint32_t width,
                              uint32_t height,
                              const Vec3& cameraPos,
                              float nearPlane,
                              float farPlane);

    // Returns true if the RT fallback textures need a one-time GENERAL transition.
    bool needsRtFallbackInit(VkDevice device) const;

    // Provides always-valid Vulkan descriptors for the RT pipeline's Water V4 slots
    // (Set 0, Bindings 41 = animatedWaves 2DArray, 42 = foam 2DArray,
    //  43 = GpuWaterBodyParams SSBO). When no live simulation has initialized yet,
    // allocates zeroed fallback resources owned by WaterVulkanRenderer and destroyed
    // on shutdown(). Returns active packed body count (0 = inactive).
    uint32_t getRtDescriptors(VkDevice device,
                              VkPhysicalDevice physicalDevice,
                              VkCommandBuffer optionalInitCmd,
                              VkImageView& outAnimatedWavesView,
                              VkImageView& outFoamView,
                              VkSampler& outRepeatSampler,
                              VkBuffer& outBodyParamsBuffer,
                              VkImageView& outShoreFieldView,
                              VkSampler& outShoreSampler);

    VkImageView animatedWavesView() const;
    VkImageView foamView() const;
    bool isReady() const;

    // ── RT surface (W3a, forRayTracing() only) ──────────────────────────────
    // Water time and layout the wave textures hold; NaN / 0 before the first
    // wave pass. The RT backend compares them with WaterWorld to decide
    // whether the trace command buffer needs the water prepass this frame.
    double lastWaveTime() const;
    uint64_t lastWaveLayout() const;
    uint32_t fftResolution() const;
    // Writes the displaced positions and rest XZ of every target from the
    // current wave textures (water_rt_displace.spv). Record AFTER
    // recordWaveComputePass in the same command buffer and BEFORE the BLAS
    // refits; it ends with a compute -> AS build barrier. False when the
    // pipeline is unavailable (shader missing): nothing was recorded.
    bool recordRtSurfacePass(VkCommandBuffer cmd,
                             const Vec3& cameraPos,
                             const WaterRtSurfaceTarget* targets,
                             uint32_t targetCount);
    // Destroys this instance's resources if they live on `device` (the RT
    // backend calls it on its own teardown; a no-op for another device).
    void shutdownIfDevice(VkDevice device);

private:
    explicit WaterVulkanRenderer(bool rayTracingOnly);
    ~WaterVulkanRenderer();
    WaterVulkanRenderer(const WaterVulkanRenderer&) = delete;
    WaterVulkanRenderer& operator=(const WaterVulkanRenderer&) = delete;

    std::unique_ptr<vkd::State> m_state;
    const bool m_rayTracingOnly;
};

} // namespace Water
