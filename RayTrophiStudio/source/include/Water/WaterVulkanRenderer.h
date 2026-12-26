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
    // W2b: the scene's own shadow of that sun. The cascade atlas RayFusion's
    // surfaces read (null = this frame has none) and the cloud shadow map.
    static constexpr uint32_t kMaxSunCascades = 4;
    VkImageView sunShadowAtlas = VK_NULL_HANDLE;
    VkSampler sunShadowSampler = VK_NULL_HANDLE; // depth compare
    uint32_t sunCascadeCount = 0;
    float sunCascadeViewProj[kMaxSunCascades][16] = {}; // column-major, orthographic
    float sunCascadeRect[kMaxSunCascades][4] = {};
    float sunShadowTexel = 0.0f;
    float sunShadowBias = 0.0f;
    float sunShadowNormalOffset = 0.0f;
    const char* sunShadowSource = "none"; // "atlas" or why there is none (water.status)
    VkImageView cloudShadowMap = VK_NULL_HANDLE; // GENERAL layout
    VkSampler cloudShadowSampler = VK_NULL_HANDLE;
    float cloudShadowCenter[2] = {};
    float cloudShadowExtent = 0.0f;       // metres across
};

// Where the surface pass leaves what TAA and FSR need about water (W2b).
// Scene-extent region of images the viewport owns.
struct WaterTemporalTargets {
    VkImageView motionView = VK_NULL_HANDLE;   // RG16F, the scene's motion attachment
    VkImageView reactiveView = VK_NULL_HANDLE; // R8, 0 = no water
    // False when the scene pass left nothing usable in the motion image this
    // frame: the water pass then clears it to "reproject with the camera".
    bool motionHoldsScene = false;
    const float* viewProjUnjittered = nullptr;
    const float* prevViewProjUnjittered = nullptr; // null = no accepted previous frame
};

// What the last raster frame with water did (water.status raster_frame).
struct WaterRasterFrameInfo {
    bool drawn = false;
    bool outOfView = false;      // no water inside the view: the surface pass was skipped
    bool openWaterInView = false; // an ocean or lake is inside the view (terrain may hide it)
    bool wavesHeld = false;      // no ocean/lake pixel on screen: the waves kept their last update
    bool previousFrame = false;  // motion vectors were written against one
    bool motionCleared = false;  // the scene pass had left no motion this frame
    bool depthMerged = false;    // water depth went into the scene depth
    uint32_t riverTriangles = 0;       // ribbons, curtains and spray of every river
    uint32_t riverTrianglesDrawn = 0;  // of those, stretches inside the view
    const char* temporal = "none"; // "fsr" | "taa" | "none": who read them
};

// Last sky the raster water was drawn with (read by water.status).
WaterSkyLighting lastRasterWaterSky();
WaterRasterFrameInfo lastRasterWaterFrame();

// W4a-3 wet sand: what the scene's opaque raster shading needs to read the
// shore field (water_shore_field.glsl waterShoreWetness). `view` is bindable
// once the field texture exists on the device (fixed per device); `active`
// only while a field is baked and its body has surf.
struct SceneShoreBinding {
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    bool active = false;
    float region[4] = {};  // originX, originZ, 1/sizeX, 1/sizeZ
    float wave[4] = {};    // Hb, T, run-up R, water time / T (ShoreWaveParams)
    float elevation = 0.0f;
};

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
    // Call after the opaque HDR render pass ends and BEFORE TAA / FSR, with the
    // frame's jittered viewProj. Returns true if water was drawn, i.e. the
    // motion and reactive targets were written.
    bool recordSurfaceDrawPass(VkCommandBuffer cmd,
                               VkImage hdrColorImage,
                               VkImageView hdrColorView,
                               VkImage depthImage,
                               VkImageView depthView,
                               uint32_t width,
                               uint32_t height,
                               const Vec3& cameraPos,
                               const float* viewProj16,
                               const WaterSkyLighting& sky,
                               const WaterTemporalTargets& temporal,
                               float nearPlane,
                               float farPlane);

    // Writes the depth of the water just drawn into the scene depth (nearer
    // wins). After the Hi-Z build, before TAA / FSR / fog / DoF. Skipped with
    // the camera in or under the water: the underwater pass measures its fog
    // with the scene depth behind the surface. `temporalName` is for status.
    bool recordDepthMerge(VkCommandBuffer cmd,
                          VkImageView depthView,
                          uint32_t width,
                          uint32_t height,
                          const Vec3& cameraPos,
                          float nearPlane,
                          const char* temporalName);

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

    // W4a-3: the shore field for the scene's raster surfaces (global() only;
    // empty for another device or before the texture exists).
    SceneShoreBinding sceneShoreBinding(VkDevice device) const;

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
