#ifndef WEATHER_SURFACE_FIELD_GLSL
#define WEATHER_SURFACE_FIELD_GLSL
#include "WeatherSurfaceFlow.glsl"

// Shared raster/RT decoder. The field is world anchored and sampled only at
// ground height, so standing water cannot climb furniture or a bridge deck.
// The height tolerance grows with the cell spacing: a 2 m cell on a 10 deg
// slope already differs by ~0.35 m from its neighbour, so the fixed
// 0.12..0.34 m band dropped whole cells to the fallback along iso-height
// lines -- hard-edged contour bands on sloped snow (RoadValley, 2026-12-16).
// The 0.1 m near level keeps the tight band (furniture, bridge decks).
vec4 fieldTap(int id, float y, float spacing, vec4 fallback) {
    int index = 4 + 2 * id;
    float height = uintBitsToFloat(FIELD_WORD(index + 1));
    float slack = 0.5 * spacing;
    float support = 1.0 - smoothstep(0.12 + slack, 0.34 + 1.5 * slack, abs(y - height));
    return mix(fallback, unpackUnorm4x8(FIELD_WORD(index)), support);
}

vec4 fieldLevel(vec3 pos, vec2 center, int dim, int base, float spacing, vec4 fallback) {
    vec2 uv = pos.xz / spacing - floor(center / spacing) + float(dim / 2) - 0.5;
    ivec2 cell = clamp(ivec2(floor(uv)), ivec2(0), ivec2(dim - 2));
    vec2 f = clamp(uv - vec2(cell), 0.0, 1.0);
    // C1 weights: plain bilinear is continuous but its slope breaks at every
    // cell edge, and lit snow showed those creases as straight, world-aligned
    // blocks across the road (0.5 m / 2 m levels, RoadValley 2026-12-16).
    vec2 w = f * f * (3.0 - 2.0 * f);
    int i = base + cell.y * dim + cell.x;
    vec4 aa = fieldTap(i, pos.y, spacing, fallback);
    vec4 ab = fieldTap(i + 1, pos.y, spacing, fallback);
    vec4 ba = fieldTap(i + dim, pos.y, spacing, fallback);
    vec4 bb = fieldTap(i + dim + 1, pos.y, spacing, fallback);
    vec4 a = mix(aa, ab, w.x);
    vec4 b = mix(ba, bb, w.x);
    if (base == 0 && WEATHER_DATA.state.y == 2) {
        // Exact gradient of the same smoothed patch (dw/df = 6 f (1 - f)).
        vec2 dw = 6.0 * f * (1.0 - f);
        float dx = mix(ab.z - aa.z, bb.z - ba.z, w.y) * dw.x;
        float dz = (b.z - a.z) * dw.y;
        weatherTrackSlope = vec2(dx, dz) * (0.045 / spacing)
            * (1.0 - smoothstep(2.35, 2.95, length(pos.xz - center)));
    }
    return mix(a, b, w.y);
}

vec4 localSurface(vec3 pos, vec2 center, float distanceM, vec4 globalCover) {
    if (distanceM >= 28.0) return globalCover;
    vec4 local;
    if (distanceM < 2.95) {
        local = fieldLevel(pos, center, 64, 0, 0.10, globalCover);
        if (distanceM < 2.35) return local;
        vec4 mid = fieldLevel(pos, center, 40, 4096, 0.50, globalCover);
        return mix(local, mid, smoothstep(2.35, 2.95, distanceM));
    }
    if (distanceM < 9.0) {
        local = fieldLevel(pos, center, 40, 4096, 0.50, globalCover);
        if (distanceM < 7.0) return local;
        vec4 farCover = fieldLevel(pos, center, 32, 5696, 2.0, globalCover);
        return mix(local, farCover, smoothstep(7.0, 9.0, distanceM));
    }
    local = fieldLevel(pos, center, 32, 5696, 2.0, globalCover);
    return mix(local, globalCover, smoothstep(20.0, 28.0, distanceM));
}

#include "WeatherSurfaceImpact.glsl"

// World-space impact sites on the actual shaded receiver. Each cell gets a
// short crown followed by an expanding, damped normal wave on standing water.
void rainImpact(vec3 pos, float time, float rate, float fade, float pool,
                inout vec3 normal, inout float roughness) {
    vec2 site;
    float age, phase;
    if (!rainEvent(pos.xz, time, rate, site, age, phase)) return;
    vec2 offset = pos.xz - site;
    float radius = length(offset);
    vec2 radial = offset / max(radius, 0.0001);
    float front = radius - (0.008 + age * 0.33);
    if (front > 0.026 || front < -0.060) return;
    float ring = exp(-abs(front + 0.008) * 57.0) * sin(front * 205.0);
    float splash = (1.0 - smoothstep(0.010, 0.023, abs(front))) *
                   (1.0 - smoothstep(0.0, 0.13, age));
    fade *= (1.0 - smoothstep(0.24, 0.46, age)) *
            (1.0 - smoothstep(0.155, 0.171, radius));
    float wave = fade * (ring * (0.42 + 0.36 * pool) + 0.63 * splash);
    normal = normalize(normal + vec3(radial.x, 0.0, radial.y) * wave);
    roughness = mix(roughness, 0.055, fade * max(splash, abs(ring) * 0.75));
}

void rainFilm(vec3 pos, vec3 support, float distanceM, float rate, float wet, float water,
              inout vec3 normal, inout float roughness) {
    float pool = smoothstep(0.035, 0.27, water) * smoothstep(0.87, 0.995, support.y);
    normal = normalize(mix(normal, vec3(0, 1, 0), pool * 0.88));
    roughness = mix(roughness, 0.046, pool);
    if (rate <= 0.0 || distanceM > 9.0) return;
    float fade = 1.0 - smoothstep(5.0, 9.0, distanceM);
    if (support.y > 0.58) {
        rainImpact(pos, FIELD_TIME, rate, fade, pool, normal, roughness);
    } else if (support.y > -0.15 && wet > 0.04) {
        vec3 down = vec3(0, -1, 0) + support.y * support;
        float slope = length(down);
        float scale = surfaceFlowScale(0.38, slope, 1.0, wet, 1.0 / 60.0);
        vec3 q = pos - down * (FIELD_TIME * 0.42 * scale);
        float streak = pd_vnoise3(q * vec3(32.0, 2.5, 32.0));
        float amount = smoothstep(0.60, 0.82, streak) * fade * surfaceFlowAlpha(scale, 1.0);
        roughness = mix(roughness, 0.03, min(1.0, amount * 5.0));
        normal = normalize(normal + down * amount * 0.65);
    }
}
#endif
