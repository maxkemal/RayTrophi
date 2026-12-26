#ifndef RAYTROPHI_WATER_V4_RT_SHADE_GLSL
#define RAYTROPHI_WATER_V4_RT_SHADE_GLSL

#include "water_common.glsl"
#include "water_turbidity.glsl"

// Shared physical water shading math consumed by:
//   - PC Vulkan Path Tracer (closesthit.rchit)
//   - PC Raster / RayFusion Single-Layer Water (water_raster_slw.frag)
//   - Android Player fallback (water_raster_slw.frag with WATER_MOBILE_TIER)

vec3 waterBeerLambert(vec3 absorptionRgb, float density, float distanceMeters) {
    vec3 sigmaA = max(absorptionRgb, vec3(0.0)) * max(density, 0.0);
    return exp(-sigmaA * max(distanceMeters, 0.0));
}

float waterHenyeyGreenstein(float cosTheta, float g) {
    float gClamped = clamp(g, -0.95, 0.95);
    float g2 = gClamped * gClamped;
    float denom = max(1.0 + g2 - 2.0 * gClamped * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * WATER_V4_PI * pow(denom, 1.5));
}

float waterFresnelDielectric(float cosTheta, float ior) {
    float f0 = (1.0 - ior) / (1.0 + ior);
    f0 = f0 * f0;
    float x = clamp(1.0 - abs(cosTheta), 0.0, 1.0);
    float x2 = x * x;
    return f0 + (1.0 - f0) * (x2 * x2 * x);
}

// Safe power helper: avoids GLSL/SPIR-V undefined pow(0.0, y) -> NaN.
float waterPow(float x, float y) {
    return pow(max(x, 1e-6), y);
}

// Sanitizes HDR RGB against NaN/Inf/negative values before RGBA16F writes.
vec3 waterSanitizeRgb(vec3 c) {
    vec3 safe = c;
    if (isnan(safe.x) || isinf(safe.x)) safe.x = 0.0;
    if (isnan(safe.y) || isinf(safe.y)) safe.y = 0.0;
    if (isnan(safe.z) || isinf(safe.z)) safe.z = 0.0;
    return clamp(safe, vec3(0.0), vec3(65000.0));
}

// Physically-motivated crest subsurface scattering (sun shining through thin wave peaks).
vec3 waterSubsurfaceScattering(vec3 viewDir,
                               vec3 sunDir,
                               vec3 normal,
                               vec3 scatterRgb,
                               float anisotropy,
                               float crestHeightSigmas) {
    // crestHeightSigmas = surface height / the sea's height sigma, so the same
    // relative crest glows the same in a pond and in a storm.
    float backLight = waterPow(clamp(dot(viewDir, -sunDir), 0.0, 1.0), 3.0);
    float crestMask = clamp(crestHeightSigmas * 0.35 + 0.25, 0.0, 1.5);
    float grazing = clamp(1.0 - abs(dot(normal, viewDir)), 0.0, 1.0);
    float phase = waterHenyeyGreenstein(dot(-viewDir, sunDir), anisotropy);
    return max(scatterRgb, vec3(0.0)) * (backLight * 1.4 + phase * 0.6) * crestMask * (0.4 + 0.6 * grazing);
}

// Dual-octave analytic caustic projection (matches PC + Android without noise lattice seams).
float waterProjectCaustics(vec2 worldXZ, float timeSeconds, float scale, float speed) {
    float s = max(scale, 0.1);
    float t = timeSeconds * speed;
    vec2 p1 = worldXZ * (0.45 * s) + vec2(t * 0.37, -t * 0.29);
    vec2 p2 = worldXZ * (0.83 * s) + vec2(-t * 0.51, t * 0.43);

    float w1 = sin(p1.x + sin(p1.y * 1.3)) * cos(p1.y - cos(p1.x * 1.1));
    float w2 = sin(p2.x - cos(p2.y * 1.2)) * cos(p2.y + sin(p2.x * 1.4));
    float pattern = abs(w1 + w2) * 0.5;
    return waterPow(clamp(1.0 - pattern, 0.0, 1.0), 4.0);
}

// Hash-based Voronoi F1/F2 edge field for natural lacy seafoam & bubbles (zero texture fetch).
vec2 waterFoamHash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float waterVoronoiLace(vec2 uv) {
    vec2 i = floor(uv);
    vec2 f = fract(uv);
    float f1 = 8.0;
    float f2 = 8.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 g = vec2(float(x), float(y));
            vec2 o = waterFoamHash22(i + g);
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return clamp(sqrt(f2) - sqrt(f1), 0.0, 1.0);
}

// Smooth value noise for organic foam breakup (prevents repeating Voronoi spiderweb).
float waterValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = waterHash12(i);
    float b = waterHash12(i + vec2(1.0, 0.0));
    float c = waterHash12(i + vec2(0.0, 1.0));
    float d = waterHash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float waterFoamFbm(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 3; ++i) {
        v += a * waterValueNoise(p);
        p = rot * p * 2.07 + vec2(13.1, 7.7);
        a *= 0.48;
    }
    return v;
}

// Converts raw foam energy (Jacobian crest + shoreline swash + rapids) into organic
// broken whitecap patches and fine bubbly edges (zero uniform spiderweb grid).
float waterCellularFoamMask(vec2 worldXZ, float timeSec, float rawEnergy) {
    float energy = clamp(rawEnergy, 0.0, 1.0);
    if (energy <= 0.04) {
        return 0.0;
    }
#ifdef WATER_MOBILE_TIER
    vec2 mobileUv = vec2(worldXZ.x * 1.45, worldXZ.y * 2.45) + vec2(timeSec * 0.14, -timeSec * 0.06);
    float n = waterValueNoise(mobileUv);
    float patchMask = smoothstep(0.58 - energy * 0.42, 0.82 - energy * 0.22, n);
    return clamp(patchMask * smoothstep(0.05, 0.28, energy), 0.0, 1.0);
#else
    // Fine wind-aligned foam scale (0.2-0.8m streaks/bubbles, never giant 4m clouds).
    vec2 streakPos = vec2(worldXZ.x * 0.85, worldXZ.y * 1.65);
    vec2 drift = vec2(timeSec * 0.16, -timeSec * 0.07);
    vec2 warp = vec2(
        waterValueNoise(streakPos * 0.95 + drift),
        waterValueNoise(streakPos * 0.95 - drift.yx + vec2(5.2, 1.3))
    ) - 0.5;
    vec2 warpedPos = streakPos + warp * 0.85;

    float clumps = waterFoamFbm(warpedPos * 1.35 + drift * 0.8);
    float micro  = waterFoamFbm(warpedPos * 4.40 - drift * 1.1);
    float lace   = 1.0 - smoothstep(0.05, 0.36, waterVoronoiLace(warpedPos * 3.35 + drift * 0.5));

    // Crisp bubbly foam ribbons right on breaking wave ridges.
    float patchBody = smoothstep(0.58 - energy * 0.46, 0.80 - energy * 0.26, clumps * 0.62 + micro * 0.48);
    float bubbleEdge = patchBody * mix(0.68, 1.0, lace * 1.15);
    float denseCore = smoothstep(0.52, 0.88, energy) * smoothstep(0.36, 0.72, micro);
    return clamp(max(bubbleEdge, denseCore) * smoothstep(0.05, 0.25, energy), 0.0, 1.0);
#endif
}

// Water -> Air exact Fresnel including Total Internal Reflection (Snell's Window).
// Returns 1.0 outside the critical angle (~48.6 deg for IOR 1.333).
float waterFresnelInternal(float cosTheta, float ior) {
    float c = clamp(abs(cosTheta), 0.0, 1.0);
    float sinT2 = (ior * ior) * max(1.0 - c * c, 0.0);
    if (sinT2 >= 1.0) {
        return 1.0; // Total Internal Reflection
    }
    float cosT = sqrt(1.0 - sinT2);
    float rs = (ior * c - cosT) / max(ior * c + cosT, 1e-5);
    float rp = (c - ior * cosT) / max(c + ior * cosT, 1e-5);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

// Multi-band capillary ripple normal (consistent with CPU WaterQuery baseline).
vec3 waterEvaluateCapillaryNormal(vec2 worldXZ,
                                  float windDirRad,
                                  float timeSeconds,
                                  float scale,
                                  float strength) {
    if (strength <= 1e-5) {
        return vec3(0.0, 1.0, 0.0);
    }
    float cosD = cos(windDirRad);
    float sinD = sin(windDirRad);
    vec2 d = vec2(cosD, sinD);
    vec2 p = worldXZ * max(scale, 0.25) * 0.15;

    float t = timeSeconds * 1.25;
    float s1 = cos(dot(p, d) - t);
    float s2 = cos(dot(p * 1.73, vec2(-d.y, d.x)) - t * 1.41);
    vec2 slope = (d * s1 + vec2(-d.y, d.x) * (s2 * 0.65)) * strength;
#ifndef WATER_MOBILE_TIER
    float s3 = cos(dot(p * 2.89, normalize(d + vec2(0.45, -0.62))) - t * 1.87);
    slope += normalize(d + vec2(0.45, -0.62)) * (s3 * strength * 0.42);
#endif
    return normalize(vec3(-slope.x, 1.0, -slope.y));
}

// GGX microfacet specular lobe for crisp sun glints over water ripples.
float waterGgxSpecular(vec3 normal, vec3 viewDir, vec3 lightDir, float roughness) {
    vec3 halfSum = viewDir + lightDir;
    float halfLen2 = dot(halfSum, halfSum);
    if (halfLen2 < 1e-6) {
        return 0.0;
    }
    vec3 halfVec = halfSum * inversesqrt(halfLen2);
    float nDotH = max(dot(normal, halfVec), 0.0);
    float nDotV = max(dot(normal, viewDir), 0.001);
    float nDotL = max(dot(normal, lightDir), 0.0);
    float a = max(roughness * roughness, 0.0004);
    float a2 = a * a;
    float denom = nDotH * nDotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(WATER_V4_PI * denom * denom, 1e-6);
    float k = a * 0.5;
    float Gv = nDotV / (nDotV * (1.0 - k) + k);
    float Gl = nDotL / (nDotL * (1.0 - k) + k);
    return (D * Gv * Gl) / max(4.0 * nDotV * nDotL, 1e-4) * nDotL;
}

#endif // RAYTROPHI_WATER_V4_RT_SHADE_GLSL
