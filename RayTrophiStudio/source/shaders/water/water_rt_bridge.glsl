#ifndef RAYTROPHI_WATER_V4_RT_BRIDGE_GLSL
#define RAYTROPHI_WATER_V4_RT_BRIDGE_GLSL

#include "water_rt_shade.glsl"

// Single-source-of-truth Water V4 RT bridge (Set 0, Bindings 41..43).
// Shares the exact live 3-cascade FFT textures and body SSBO with the Raster
// Single-Layer Water renderer. Never include from volume_closesthit.rchit.
layout(set = 0, binding = 41) uniform sampler2DArray uWaterV4AnimatedWaves;
layout(set = 0, binding = 42) uniform sampler2DArray uWaterV4FoamMap;
layout(set = 0, binding = 43, std430) readonly buffer WaterV4BodyBuffer {
    GpuWaterBodyParams bodies[];
} waterV4Bodies;

bool waterV4BodyIsActive(GpuWaterBodyParams b) {
    return (b.identity.z & 2u) != 0u;
}

bool waterV4BodyContainsXZ(GpuWaterBodyParams b, vec2 xz) {
    if ((b.identity.z & 1u) != 0u) {
        return true; // infinite ocean
    }
    return xz.x >= b.boundsMinElevation.x && xz.x <= b.boundsMaxDepth.x &&
           xz.y >= b.boundsMinElevation.z && xz.y <= b.boundsMaxDepth.z;
}

bool waterV4BodyClipsPoint(vec3 p) {
    int n = min(waterV4Bodies.bodies.length(), 16);
    for (int i = 0; i < n; ++i) {
        GpuWaterBodyParams b = waterV4Bodies.bodies[i];
        if (!waterV4BodyIsActive(b)) continue;
        // kind == 3 (Volume) && volumeMode == 5 (Clip)
        if (b.identity.x == 3u && b.identity.y == 5u) {
            if (p.x >= b.boundsMinElevation.x && p.x <= b.boundsMaxDepth.x &&
                p.y >= b.boundsMinElevation.y && p.y <= b.boundsMaxDepth.y &&
                p.z >= b.boundsMinElevation.z && p.z <= b.boundsMaxDepth.z) {
                return true;
            }
        }
    }
    return false;
}

bool waterV4FindBody(vec3 worldPos, out GpuWaterBodyParams outBody) {
    bool found = false;
    uint bestPriority = 0u;
    int n = min(waterV4Bodies.bodies.length(), 16);
    for (int i = 0; i < n; ++i) {
        GpuWaterBodyParams b = waterV4Bodies.bodies[i];
        if (!waterV4BodyIsActive(b)) continue;
        if (b.identity.x == 3u && b.identity.y == 5u) continue;
        if (!waterV4BodyContainsXZ(b, worldPos.xz)) continue;
        if (!found || b.identity.w >= bestPriority) {
            outBody = b;
            bestPriority = b.identity.w;
            found = true;
        }
    }
    return found;
}

vec2 waterV4SampleCascadeSlope(float layer, vec2 worldXZ, float patchSize, float texelStep) {
    vec2 uv = worldXZ / patchSize;
    float hL = textureLod(uWaterV4AnimatedWaves, vec3(uv - vec2(texelStep, 0.0), layer), 0.0).y;
    float hR = textureLod(uWaterV4AnimatedWaves, vec3(uv + vec2(texelStep, 0.0), layer), 0.0).y;
    float hD = textureLod(uWaterV4AnimatedWaves, vec3(uv - vec2(0.0, texelStep), layer), 0.0).y;
    float hU = textureLod(uWaterV4AnimatedWaves, vec3(uv + vec2(0.0, texelStep), layer), 0.0).y;
    float worldDelta = 2.0 * texelStep * patchSize;
    return vec2(hL - hR, hD - hU) / max(worldDelta, 1e-3);
}

// Evaluates 3-cascade live FFT surface normal for RT hits (matches Raster SLW).
vec3 waterV4EvaluateNormal(vec2 worldXZ, float viewDist, float timeSec, vec3 fallbackNormal) {
    float res = max(float(textureSize(uWaterV4AnimatedWaves, 0).x), 1.0);
    if (res <= 2.0) {
        return fallbackNormal; // 1x1 dummy fallback bound
    }
    float texelStep = 1.0 / res;
    float detailMask = exp(-viewDist * 0.015);
    float midMask    = exp(-viewDist * 0.004);
    float swellMask  = exp(-viewDist * 0.0008);

    vec2 slope0 = waterV4SampleCascadeSlope(0.0, worldXZ, 16.0,  texelStep) * detailMask;
    vec2 slope1 = waterV4SampleCascadeSlope(1.0, worldXZ, 64.0,  texelStep) * midMask;
    vec2 slope2 = waterV4SampleCascadeSlope(2.0, worldXZ, 256.0, texelStep) * swellMask;
    vec3 rippleN = waterEvaluateCapillaryNormal(worldXZ, 0.25, timeSec * 1.2, 22.0, 0.045 * detailMask);
    // Physical slope since W0 (heights are metres); the x1.75 fudge is gone.
    // RT hits the flat water mesh, so worldXZ is already the rest position.
    vec2 totalSlope = (slope0 + slope1 + slope2) + (rippleN.xz / max(rippleN.y, 0.1));
    return normalize(vec3(totalSlope.x, 1.0, totalSlope.y));
}

float waterV4SampleFoamEnergy(vec2 worldXZ, float timeSec, float foamAmount) {
    float res = max(float(textureSize(uWaterV4FoamMap, 0).x), 1.0);
    if (res <= 2.0 || foamAmount <= 0.001) {
        return 0.0;
    }
    float f0 = textureLod(uWaterV4FoamMap, vec3(worldXZ / 16.0,  0.0), 0.0).r;
    float f1 = textureLod(uWaterV4FoamMap, vec3(worldXZ / 64.0,  1.0), 0.0).r;
    float f2 = textureLod(uWaterV4FoamMap, vec3(worldXZ / 256.0, 2.0), 0.0).r;
    float raw = max(max(f0, f1), f2);
    if (isnan(raw) || isinf(raw)) {
        return 0.0;
    }
    return waterCellularFoamMask(worldXZ, timeSec, clamp(raw, 0.0, 1.0) * foamAmount);
}

// Applies physical Beer-Lambert + Henyey-Greenstein underwater scatter along
// the primary ray when the camera is submerged inside an active Water V4 body.
vec3 waterV4ApplyUnderwaterMedia(vec3 radiance, vec3 camPos, vec3 rayDir, float hitDist) {
    if (waterV4BodyClipsPoint(camPos)) {
        return radiance;
    }
    GpuWaterBodyParams body;
    if (!waterV4FindBody(camPos, body)) {
        return radiance;
    }
    float surfaceY = body.boundsMinElevation.w;
    if (camPos.y >= surfaceY) {
        return radiance;
    }
    float dist = clamp(hitDist, 0.0, 2000.0);
    vec3 transmittance = waterBeerLambert(body.absorption.rgb, body.absorption.w, dist);
    float upGlow = clamp(rayDir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 scatter = body.scattering.rgb * (0.35 + 0.65 * upGlow);
    // Single attenuation: radiance * T + inscatter * (1 - T) (was radiance * T^2, B8).
    return waterSanitizeRgb(radiance * transmittance + scatter * (vec3(1.0) - transmittance));
}

#endif // RAYTROPHI_WATER_V4_RT_BRIDGE_GLSL