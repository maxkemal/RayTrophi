#pragma once

#include <cstdint>

namespace Water {

// 16-byte aligned GPU ABI shared between C++ (WaterCascadeManager) and
// Vulkan shaders (RayTrophiStudio/source/shaders/water/water_common.glsl).
// Keep field order and padding strictly synchronized.

static constexpr uint32_t kMaxWaterCascadeSlices = 12;
static constexpr uint32_t kMaxWaterBodiesGpu = 64;

struct alignas(16) GpuWaterCascadeSlice {
    // xy = snapped world XZ origin (meters), z = world span (meters), w = texel size (meters)
    float originSpanTexel[4] = {0.0f, 0.0f, 2.0f, 2.0f / 256.0f};
    // x = sliceIndex, y = active (1 = dispatch compute, 0 = culled/skip), z = overlappingBodyCount, w = waveBandMin
    uint32_t meta[4] = {0, 0, 0, 0};
};

struct alignas(16) GpuWaterBodyParams {
    // xyz = boundsMin, w = elevation
    float boundsMinElevation[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // xyz = boundsMax, w = defaultDepth
    float boundsMaxDepth[4] = {0.0f, 0.0f, 0.0f, 15.0f};
    // rgb = absorptionRgb, w = absorptionDensity
    float absorption[4] = {0.45f, 0.12f, 0.05f, 0.35f};
    // rgb = scatteringRgb, w = scatteringAnisotropy
    float scattering[4] = {0.04f, 0.18f, 0.24f, 0.55f};
    // x = windSpeedMps, y = windDirectionRad, z = heightScale (1 = physical), w = choppiness
    float waveParams[4] = {8.0f, 0.0f, 0.35f, 1.0f};
    // x = foamAmount, y = jacobianThreshold, z = shoreDistance, w = shoreIntensity
    float foamParams[4] = {0.12f, 0.38f, 2.0f, 0.65f};
    // x = kind (0=Ocean,1=Lake,2=River,3=Volume), y = volumeMode, z = flags (bit0=infinite,bit1=enabled), w = inputPriority
    uint32_t identity[4] = {0, 0, 0, 0};
};

// Push constants for water_fft_spectrum.comp (48 bytes)
struct alignas(16) GpuWaterSpectrumPush {
    uint32_t resolution = 256;
    uint32_t sliceIndex = 0;
    float patchSize = 64.0f;
    float timeSeconds = 0.0f;
    float windSpeedMps = 8.0f;
    float windDirectionRad = 0.0f;
    float fetchKm = 120.0f;
    float depthMeters = 40.0f;
    // 1 = physical JONSWAP/TMA heights. timeSeconds above is already scaled by
    // the body's timeScale and wrapped to [0, kWaterLoopSeconds).
    float heightScale = 1.0f;
    float gravity = 9.81f;
    float kMin = 0.0f;
    float kMax = 1000.0f;
};

// Push constants for water_fft_ifft.comp (16 bytes)
struct alignas(16) GpuWaterIfftPush {
    uint32_t resolution = 256;
    uint32_t stage = 0;
    uint32_t direction = 0; // 0 = horizontal, 1 = vertical
    uint32_t pingPong = 0;
};

// Push constants for water_fft_combine.comp (32 bytes)
struct alignas(16) GpuWaterCombinePush {
    uint32_t resolution = 256;
    uint32_t sliceIndex = 0;
    float patchSize = 64.0f;
    float choppiness = 1.0f;
    float jacobianThreshold = 0.85f;
    float foamDecayRate = 0.45f;
    // Seconds of water time since the previous wave pass. 0 = time held (foam
    // history kept as is), < 0 = discontinuity (scrub/jump): history dropped so
    // the foam is a function of the current time only.
    float deltaTime = 0.016f;
    // This cascade's expected height sigma in metres (CPU spectrum stats).
    // Crest gates are RELATIVE to it: an absolute 0.06 m gate made calm seas
    // foam-free and storms foam everywhere (K3).
    float heightSigma = 0.1f;
};

} // namespace Water
