#ifndef RAYTROPHI_WATER_V4_DYNAMIC_GLSL
#define RAYTROPHI_WATER_V4_DYNAMIC_GLSL

#include "water_common.glsl"

// W4b dynamic waves: wakes, footsteps and impacts on a world-locked grid
// around the camera (include/Water/WaterDynamicWaves.h, water_dynamic_step.comp).
//
// The grid is TOROIDAL: world cell w lives in texel (w mod RES), so a REPEAT
// sampler reads it at uv = worldXZ / SPAN with no origin and the window
// scrolls with the camera without copying anything. Only the cells inside
// the current window [origin, origin + RES) are meaningful; the step shader
// zeroes the ones that just scrolled in, and a sponge band damps the edge.
// Texel = (height offset m, vertical velocity m/s, foam 0..1, 0).
//
// Must equal kWaterDynamicRes / kWaterDynamicCellMeters / kWaterDynamicSpongeCells.
const int   WATER_DYN_RES = 256;
const float WATER_DYN_CELL = 0.25;
const float WATER_DYN_SPAN = 64.0;            // RES * CELL
const float WATER_DYN_SPONGE_CELLS = 12.0;    // damped band at the window edge

struct WaterDynamicSample {
    float height;  // m, already faded by the window weight
    vec2 grad;     // dh/dx, dh/dz
    float foam;    // 0..1
};

// 1 inside the window, 0 in the sponge band. The window is centred on the
// camera's cell (within one cell of the camera).
float waterDynamicWindowWeight(vec2 xz, vec2 cameraXZ) {
    vec2 d = abs(xz - cameraXZ);
    float m = max(d.x, d.y);
    float halfSpan = WATER_DYN_SPAN * 0.5;
    float inner = halfSpan - WATER_DYN_SPONGE_CELLS * WATER_DYN_CELL;
    return 1.0 - smoothstep(inner, halfSpan - 2.0 * WATER_DYN_CELL, m);
}

// Height only (vertex displacement).
float waterDynamicHeight(sampler2D dyn, vec2 xz, vec2 cameraXZ) {
    float w = waterDynamicWindowWeight(xz, cameraXZ);
    if (w <= 0.0) {
        return 0.0;
    }
    float h = textureLod(dyn, xz / WATER_DYN_SPAN, 0.0).x;
    return (isnan(h) || isinf(h)) ? 0.0 : h * w;
}

// Height, slope and foam (fragment).
WaterDynamicSample waterDynamicSample(sampler2D dyn, vec2 xz, vec2 cameraXZ) {
    WaterDynamicSample o;
    o.height = 0.0;
    o.grad = vec2(0.0);
    o.foam = 0.0;
    float w = waterDynamicWindowWeight(xz, cameraXZ);
    if (w <= 0.0) {
        return o;
    }
    vec2 uv = xz / WATER_DYN_SPAN;
    float e = 1.0 / float(WATER_DYN_RES);
    vec4 c = textureLod(dyn, uv, 0.0);
    float hx1 = textureLod(dyn, uv + vec2(e, 0.0), 0.0).x;
    float hx0 = textureLod(dyn, uv - vec2(e, 0.0), 0.0).x;
    float hz1 = textureLod(dyn, uv + vec2(0.0, e), 0.0).x;
    float hz0 = textureLod(dyn, uv - vec2(0.0, e), 0.0).x;
    vec2 g = vec2(hx1 - hx0, hz1 - hz0) / (2.0 * WATER_DYN_CELL);
    if (any(isnan(c)) || any(isinf(c)) || any(isnan(g)) || any(isinf(g))) {
        return o;
    }
    o.height = c.x * w;
    o.grad = g * w;
    o.foam = clamp(c.z, 0.0, 1.0) * w;
    return o;
}

// ─── Rain rings (analytic: world position x water time, no history) ───
// Drops land in jittered cells of three overlapping lattices; each cell
// holds at most one ring per cycle, alive with probability `intensity`.
// The ring is a single crest-trough (sin over a 1 - x^2 window) expanding
// to ~0.4 of the cell while its amplitude fades. Returns dh/dx, dh/dz.
const float WATER_RAIN_RING_AMP = 0.0025;   // m

float waterRainHash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

vec2 waterRainRippleGrad(vec2 xz, float t, float intensity) {
    vec2 g = vec2(0.0);
    if (intensity <= 0.0) {
        return g;
    }
    for (int layer = 0; layer < 3; ++layer) {
        float fl = float(layer);
        float cellSize = 0.42 + 0.16 * fl;
        vec2 p = xz / cellSize + vec2(0.37, 0.71) * fl;
        vec2 cell = floor(p);
        float period = 0.85 + 0.15 * fl;
        float cyc = t / period + waterRainHash(vec3(cell, fl));
        float cycle = floor(cyc);
        float phase = cyc - cycle;
        if (waterRainHash(vec3(cell + 17.0, cycle + fl * 31.0)) > intensity) {
            continue;
        }
        vec2 center = cell + 0.3 + 0.4 * vec2(waterRainHash(vec3(cell, cycle + 3.1)),
                                              waterRainHash(vec3(cell + 5.0, cycle + 7.3)));
        vec2 d = p - center;
        float r = length(d);
        float width = 0.07;
        float x = (r - phase * 0.42) / width;
        if (abs(x) >= 1.0 || r < 1e-4) {
            continue;
        }
        float env = (1.0 - phase) * (1.0 - phase);
        float dhdx = WATER_RAIN_RING_AMP * env *
                     (WATER_V4_PI * cos(WATER_V4_PI * x) * (1.0 - x * x) - 2.0 * x * sin(WATER_V4_PI * x));
        g += (d / r) * (dhdx / (width * cellSize));
    }
    return g;
}

#endif // RAYTROPHI_WATER_V4_DYNAMIC_GLSL
