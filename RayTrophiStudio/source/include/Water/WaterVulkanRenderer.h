#pragma once

#include "Vec3.h"

#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>

namespace Water {

// Standalone Vulkan compute renderer for Water V4.
// Owns FFT wave/foam GPU images and the underwater meniscus/fog post-process.
// Zero-cost early-out when WaterWorld::global() has no active water bodies.
class WaterVulkanRenderer {
public:
    static WaterVulkanRenderer& global();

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
                               const Vec3& sunDir,
                               float sunIntensity,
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
                              VkBuffer& outBodyParamsBuffer);

    VkImageView animatedWavesView() const;
    VkImageView foamView() const;
    bool isReady() const;

private:
    WaterVulkanRenderer() = default;
    ~WaterVulkanRenderer();
};

} // namespace Water
