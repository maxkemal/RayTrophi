#ifndef RAYTROPHI_WATER_V4_RT_BRIDGE_GLSL
#define RAYTROPHI_WATER_V4_RT_BRIDGE_GLSL

#include "water_rt_shade.glsl"

// Single-source-of-truth Water V4 RT bridge (Set 0, Bindings 41..44).
// Shares the exact live 3-cascade FFT textures and body SSBO with the Raster
// Single-Layer Water renderer. Never include from volume_closesthit.rchit.
layout(set = 0, binding = 41) uniform sampler2DArray uWaterV4AnimatedWaves;
layout(set = 0, binding = 42) uniform sampler2DArray uWaterV4FoamMap;
layout(set = 0, binding = 43, std430) readonly buffer WaterV4BodyBuffer {
    GpuWaterBodyParams bodies[];
} waterV4Bodies;
// W4a baked shore field (region per body: GpuWaterBodyParams.shoreRegion).
layout(set = 0, binding = 44) uniform sampler2D uWaterV4ShoreField;
#include "water_shore_field.glsl"

bool waterV4BodyIsActive(GpuWaterBodyParams b) {
    return (b.identity.z & 2u) != 0u;
}

// Body the shore field belongs to (the only one with a shore region), or -1.
int waterV4ShoreBodySlot() {
    int n = min(waterV4Bodies.bodies.length(), 16);
    for (int i = 0; i < n; ++i) {
        GpuWaterBodyParams b = waterV4Bodies.bodies[i];
        if (waterV4BodyIsActive(b) && b.shoreRegion.z > 0.0 && b.shoreWave.y > 0.0) {
            return i;
        }
    }
    return -1;
}

// W4a-3 wet sand on any opaque surface the swash reaches (water_shore_field.glsl).
void waterV4ApplyShoreWetness(vec3 hitPos, float footprint, vec3 macroNormal, inout vec3 N,
                              inout vec3 albedo, inout float roughness) {
    int slot = waterV4ShoreBodySlot();
    if (slot < 0) {
        return;
    }
    GpuWaterBodyParams b = waterV4Bodies.bodies[slot];
    WaterShoreSample shore = waterSampleShore(uWaterV4ShoreField, b.shoreRegion, hitPos.xz);
    WaterShoreWet wet = waterShoreWetness(shore, hitPos.xz, b.shoreWave,
                                          hitPos.y - b.boundsMinElevation.w, footprint);
    waterApplyShoreWet(wet, macroNormal, N, albedo, roughness);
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

// First texture layer of the body's wave set (identity.z bits 4..7, W1).
float waterV4WaveLayerBase(GpuWaterBodyParams b) {
    return float(((b.identity.z >> 4u) & 15u) * 4u);
}

// Evaluates the 4-cascade live FFT surface normal for RT hits (matches Raster SLW).
vec3 waterV4EvaluateNormal(vec2 worldXZ, float viewDist, float timeSec, vec3 fallbackNormal,
                           float layerBase) {
    float res = max(float(textureSize(uWaterV4AnimatedWaves, 0).x), 1.0);
    if (res <= 2.0) {
        return fallbackNormal; // 1x1 dummy fallback bound
    }
    float texelStep = 1.0 / res;
    float detailMask = exp(-viewDist * 0.015);
    float midMask    = exp(-viewDist * 0.004);
    float swellMask  = exp(-viewDist * 0.0008);
    float longMask   = exp(-viewDist * 0.0002);

    vec2 slope0 = waterV4SampleCascadeSlope(layerBase + 0.0, worldXZ, 16.0,   texelStep) * detailMask;
    vec2 slope1 = waterV4SampleCascadeSlope(layerBase + 1.0, worldXZ, 64.0,   texelStep) * midMask;
    vec2 slope2 = waterV4SampleCascadeSlope(layerBase + 2.0, worldXZ, 256.0,  texelStep) * swellMask;
    vec2 slope3 = waterV4SampleCascadeSlope(layerBase + 3.0, worldXZ, 1024.0, texelStep) * longMask;
    vec3 rippleN = waterEvaluateCapillaryNormal(worldXZ, 0.25, timeSec * 1.2, 22.0, 0.045 * detailMask);
    // Physical slope since W0 (heights are metres); the x1.75 fudge is gone.
    // RT hits the flat water mesh, so worldXZ is already the rest position.
    vec2 totalSlope = (slope0 + slope1 + slope2 + slope3) + (rippleN.xz / max(rippleN.y, 0.1));
    return normalize(vec3(totalSlope.x, 1.0, totalSlope.y));
}

float waterV4SampleFoamEnergy(vec2 worldXZ, float timeSec, float foamAmount, float layerBase) {
    float res = max(float(textureSize(uWaterV4FoamMap, 0).x), 1.0);
    if (res <= 2.0 || foamAmount <= 0.001) {
        return 0.0;
    }
    float f0 = textureLod(uWaterV4FoamMap, vec3(worldXZ / 16.0,  layerBase + 0.0), 0.0).r;
    float f1 = textureLod(uWaterV4FoamMap, vec3(worldXZ / 64.0,  layerBase + 1.0), 0.0).r;
    float f2 = textureLod(uWaterV4FoamMap, vec3(worldXZ / 256.0, layerBase + 2.0), 0.0).r;
    float raw = max(max(f0, f1), f2);
    if (isnan(raw) || isinf(raw)) {
        return 0.0;
    }
    return waterCellularFoamMask(worldXZ, timeSec, clamp(raw, 0.0, 1.0) * foamAmount);
}

// ── Underwater medium (W3a) ────────────────────────────────────────────────
// raygen tracks WHICH body the path is inside (slot into the body SSBO, -1 =
// air) and integrates every segment it travels inside it; the RT surface
// toggles it on refraction (PL_WATER_V4_CROSSED). This replaced the
// primary-only waterV4ApplyUnderwaterMedia, which fogged the camera ray once
// and left every reflected, refracted and bounced underwater segment clear.

// Ocean or lake slot whose surface could contain this point (highest
// priority), or -1. Rivers and volumes have no RT surface to leave through.
int waterV4FindSurfaceBodySlot(vec3 worldPos) {
    int best = -1;
    uint bestPriority = 0u;
    int n = min(waterV4Bodies.bodies.length(), 16);
    for (int i = 0; i < n; ++i) {
        GpuWaterBodyParams b = waterV4Bodies.bodies[i];
        if (!waterV4BodyIsActive(b)) continue;
        if (b.identity.x > 1u) continue; // 0 Ocean, 1 Lake
        if (!waterV4BodyContainsXZ(b, worldPos.xz)) continue;
        if (best < 0 || b.identity.w >= bestPriority) {
            best = i;
            bestPriority = b.identity.w;
        }
    }
    return best;
}

// Surface height of a body at an XZ (undisplaced lookup, as the raster's
// camera test: horizontal chop moves it a fraction of a metre).
float waterV4SurfaceHeightAt(GpuWaterBodyParams b, vec2 xz) {
    float h = b.boundsMinElevation.w;
    float res = max(float(textureSize(uWaterV4AnimatedWaves, 0).x), 1.0);
    if (res <= 2.0) {
        return h;
    }
    float lb = waterV4WaveLayerBase(b);
    h += textureLod(uWaterV4AnimatedWaves, vec3(xz / 16.0,   lb + 0.0), 0.0).y +
         textureLod(uWaterV4AnimatedWaves, vec3(xz / 64.0,   lb + 1.0), 0.0).y +
         textureLod(uWaterV4AnimatedWaves, vec3(xz / 256.0,  lb + 2.0), 0.0).y +
         textureLod(uWaterV4AnimatedWaves, vec3(xz / 1024.0, lb + 3.0), 0.0).y;
    return h;
}

// Body the camera starts inside, or -1 (above every surface, or in a clip volume).
int waterV4CameraMediumSlot(vec3 camPos) {
    if (waterV4BodyClipsPoint(camPos)) {
        return -1;
    }
    int slot = waterV4FindSurfaceBodySlot(camPos);
    if (slot < 0) {
        return -1;
    }
    GpuWaterBodyParams b = waterV4Bodies.bodies[slot];
    return camPos.y < waterV4SurfaceHeightAt(b, camPos.xz) ? slot : -1;
}

// One underwater segment of length `dist` along `dir`: the transmittance
// multiplies the path throughput, the in-scatter is added (weighted by the
// throughput BEFORE the segment): radiance * T + inscatter * (1 - T).
void waterV4MediumSegment(int slot, vec3 origin, vec3 dir, float dist,
                          out vec3 transmittance, out vec3 inscatter) {
    transmittance = vec3(1.0);
    inscatter = vec3(0.0);
    if (slot < 0 || slot >= waterV4Bodies.bodies.length()) {
        return;
    }
    GpuWaterBodyParams b = waterV4Bodies.bodies[slot];
    float d = clamp(dist, 0.0, 2000.0);
    float amount = float(b.identity.z >> 16u) / 65535.0;
    if (amount > 0.0) {
        waterSediment(origin + dir * (0.5 * min(d, 32.0)), uWaterV4ShoreField,
                      b.shoreRegion, b.shoreWave, amount, b.boundsMaxDepth.w,
                      b.boundsMinElevation.w, b.waveParams.xy, b.waveParams.w,
                      b.absorption.rgb, b.scattering.rgb);
    }
    transmittance = waterBeerLambert(b.absorption.rgb, b.absorption.w, d);
    float upGlow = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 scatter = b.scattering.rgb * (0.35 + 0.65 * upGlow);
    inscatter = waterSanitizeRgb(scatter * (vec3(1.0) - transmittance));
}

#endif // RAYTROPHI_WATER_V4_RT_BRIDGE_GLSL