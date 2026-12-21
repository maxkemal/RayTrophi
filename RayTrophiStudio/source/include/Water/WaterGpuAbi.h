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
    // W4a: originX, originZ, 1/sizeX, 1/sizeZ of the baked shore field this
    // body reads (RT set binding 44); all 0 = no field for this body.
    float shoreRegion[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // W4a surf (ShoreWaveParams): Hb (m), T (s), run-up R (m), water time / T
    float shoreWave[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(GpuWaterBodyParams) == 144, "water_common.glsl GpuWaterBodyParams (std430)");

// Push constants for water_fft_spectrum.comp (32 bytes). Since W1 the
// spectrum itself is built on the CPU (h0 buffer); the shader only animates.
struct alignas(16) GpuWaterSpectrumPush {
    uint32_t resolution = 128;
    uint32_t h0Base = 0;        // first WaterH0Texel of this set/cascade
    float patchSize = 64.0f;
    // Scaled by the set's timeScale and wrapped to [0, kWaterLoopSeconds).
    float timeSeconds = 0.0f;
    float texelShift = 0.25f;   // 0.5 * patchSize / resolution
    float pad[3] = {0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(GpuWaterSpectrumPush) == 32, "water_fft_spectrum.comp push layout");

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

// water_rt_displace.comp (W3a): displaces the RT surface grid of one body.
// The buffers are passed by device address (buffer_reference, scalar):
//   restVertices: vec4 per vertex (x, z, ringIndex, morphFactor), the clipmap + skirt
//   positions:    vec3 per vertex (scalar, stride 12): the BLAS vertex buffer
//   restXZ:       vec2 per vertex: undisplaced world XZ, read by closest-hit
//                 for the per-pixel FFT normal and foam lookups
struct alignas(16) GpuWaterRtDisplacePush {
    uint64_t restVertices = 0;
    uint64_t positions = 0;
    uint64_t restXZ = 0;
    uint64_t pad0 = 0;
    // xy = snapped origin XZ, z = body elevation, w = dominant wavelength (m)
    float originElevation[4] = {};
    // Finite lake bounds: minX, minZ, maxX, maxZ (used when flags bit0)
    float boundsXZ[4] = {};
    // x = vertex count, y = first wave layer, z = flags (bit0 finite lake,
    // bit1 has waves), w = unused
    uint32_t params[4] = {};
    // W4a: shore field region (originX, originZ, 1/sizeX, 1/sizeZ), 0 = none
    float shoreRegion[4] = {};
    // W4a surf (ShoreWaveParams): Hb (m), T (s), run-up R (m), water time / T
    float shoreWave[4] = {};
};
static_assert(sizeof(GpuWaterRtDisplacePush) == 112, "water_rt_displace.comp push layout");

} // namespace Water
