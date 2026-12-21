#ifndef RAYTROPHI_WATER_V4_COMMON_GLSL
#define RAYTROPHI_WATER_V4_COMMON_GLSL

// Shared Water V4 GPU ABI (matches include/Water/WaterGpuAbi.h).
const uint WATER_V4_MAX_CASCADES = 12u;
const uint WATER_V4_MAX_BODIES   = 64u;
const float WATER_V4_PI        = 3.14159265358979323846;
const float WATER_V4_TAU       = 6.28318530717958647692;

struct GpuWaterCascadeSlice {
    vec4 originSpanTexel; // xy = snapped XZ origin, z = span (m), w = texel size (m)
    uvec4 meta;           // x = sliceIndex, y = active, z = overlapCount, w = waveBandMin
};

struct GpuWaterBodyParams {
    vec4 boundsMinElevation; // xyz = boundsMin, w = elevation
    vec4 boundsMaxDepth;     // xyz = boundsMax, w = defaultDepth
    vec4 absorption;         // rgb = absorptionRgb, w = absorptionDensity
    vec4 scattering;         // rgb = scatteringRgb, w = scatteringAnisotropy
    vec4 waveParams;         // x = windSpeed, y = windDirRad, z = heightScale (1 = physical), w = choppiness
    vec4 foamParams;         // x = amount, y = jacobianThreshold, z = shoreDistance, w = shoreIntensity
    uvec4 identity;          // x = kind, y = volumeMode, z = flags, w = priority
    vec4 shoreRegion;        // W4a: shore field originX, originZ, 1/sizeX, 1/sizeZ (0 = none)
    vec4 shoreWave;          // W4a surf: Hb (m), T (s), run-up R (m), water time / T
};

vec2 waterCmul(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

vec2 waterCexp(float angle) {
    return vec2(cos(angle), sin(angle));
}

// Cheap deterministic hash (shading noise; NOT used for wave phases).
float waterHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Wave phases are whole cycles of this period, so water time wraps to
// [0, period) without a seam. Must equal kWaterLoopSeconds (WaterSpectrum.h).
const float WATER_V4_LOOP_SECONDS = 3600.0;

// The wave spectrum lives on the CPU since W1 (WaterSpectrum.cpp,
// WaterWaveSet.cpp): the FFT reads h0 and its loop-quantised frequency from a
// buffer, so the GPU and the CPU wave query animate the same modes.

#endif // RAYTROPHI_WATER_V4_COMMON_GLSL
