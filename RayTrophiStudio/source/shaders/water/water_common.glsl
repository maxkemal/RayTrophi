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
};

vec2 waterCmul(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

vec2 waterCexp(float angle) {
    return vec2(cos(angle), sin(angle));
}

// Deterministic hash for initial Gaussian spectrum phases (no CPU upload needed).
float waterHash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec2 waterGaussian(vec2 seed) {
    float u1 = max(waterHash12(seed), 1e-6);
    float u2 = waterHash12(seed + vec2(17.13, 41.79));
    float r = sqrt(-2.0 * log(u1));
    return r * vec2(cos(WATER_V4_TAU * u2), sin(WATER_V4_TAU * u2));
}

// TMA shallow-water attenuation factor (Kitaigorodskii / Bouws et al.).
float waterTmaFactor(float omega, float depth, float g) {
    float omegaH = omega * sqrt(max(depth, 0.25) / max(g, 0.1));
    if (omegaH <= 1.0) {
        return 0.5 * omegaH * omegaH;
    }
    if (omegaH < 2.0) {
        float t = 2.0 - omegaH;
        return 1.0 - 0.5 * t * t;
    }
    return 1.0;
}

// Wave phases are whole cycles of this period, so water time wraps to
// [0, period) without a seam. Must equal kWaterLoopSeconds (WaterSpectrum.h).
const float WATER_V4_LOOP_SECONDS = 3600.0;

float waterDispersionOmega(float kLen, float depth, float g) {
    return sqrt(g * kLen * tanh(min(kLen * max(depth, 0.25), 20.0)));
}

// Phase of exp(-i omega t) for a loop-quantised omega, in radians [0, TAU).
// timeLoop is the wrapped water time in [0, WATER_V4_LOOP_SECONDS).
float waterLoopPhase(float omega, float timeLoop) {
    float cycles = floor(omega * WATER_V4_LOOP_SECONDS / WATER_V4_TAU + 0.5);
    return WATER_V4_TAU * fract(cycles * (timeLoop / WATER_V4_LOOP_SECONDS));
}

// JONSWAP S(omega) with TMA finite-depth factor (m^2 s).
float waterJonswapTmaOmega(float omega, float windSpeed, float fetchKm, float depth, float g) {
    if (omega <= 1e-6) {
        return 0.0;
    }
    float V = max(windSpeed, 0.5);
    float F = max(fetchKm * 1000.0, 10.0);
    float alpha = 0.076 * pow((V * V) / (F * g), 0.22);
    float omegaP = 22.0 * pow((g * g) / (V * F), 1.0 / 3.0);
    float sigma = (omega <= omegaP) ? 0.07 : 0.09;
    float r = exp(-((omega - omegaP) * (omega - omegaP)) /
                  max(2.0 * sigma * sigma * omegaP * omegaP, 1e-6));
    float jonswap = (alpha * g * g) / max(pow(omega, 5.0), 1e-6)
                  * exp(-1.25 * pow(omegaP / max(omega, 1e-4), 4.0))
                  * pow(3.3, r);
    return jonswap * waterTmaFactor(omega, depth, g);
}

// Directional wavenumber density P(k) in m^4: integral over the k plane is the
// height variance. P = S(omega) * D(theta) * (d omega / d k) / k, with D
// normalised (integral of 0.15 + 0.85 cos^2_+ over theta = 0.725 pi).
// ★ Before W0 this returned S(omega) * D without the Jacobian and with an
//   unnormalised D, so heights were not metres and `amplitude` hid it.
//   CPU twin: waterWaveSpectrumK() in src/Water/WaterSpectrum.cpp.
float waterWaveSpectrumK(vec2 k,
                         float windSpeed,
                         float windDirRad,
                         float fetchKm,
                         float depth,
                         float g) {
    float kLen = length(k);
    if (kLen < 1e-5) {
        return 0.0;
    }
    float omega = waterDispersionOmega(kLen, depth, g);
    if (omega <= 1e-6) {
        return 0.0;
    }
    float kh = min(kLen * max(depth, 0.25), 20.0);
    float sech = 1.0 / cosh(kh);
    float dOmegaDk = g * (tanh(kh) + kh * sech * sech) / (2.0 * omega);

    vec2 windDir = vec2(cos(windDirRad), sin(windDirRad));
    float c = max(dot(k / kLen, windDir), 0.0);
    float spreading = (0.15 + 0.85 * c * c) / (0.725 * WATER_V4_PI);

    // Short-wave capillary damping to prevent aliasing near Nyquist.
    float damping = exp(-kLen * kLen * 0.0004);
    return max(waterJonswapTmaOmega(omega, windSpeed, fetchKm, depth, g) *
               spreading * dOmegaDk / kLen * damping, 0.0);
}

#endif // RAYTROPHI_WATER_V4_COMMON_GLSL
