#ifndef RAYTROPHI_WATER_V4_SHORE_FIELD_GLSL
#define RAYTROPHI_WATER_V4_SHORE_FIELD_GLSL

// W4a: the baked shore field (WaterShoreBake.cpp -> WaterShoreField), shared
// by the raster surface (vertex + fragment) and the RT path.
// Texel = (depth m, signed distance to land m (<0 water), shore normal xz).
// region = (originX, originZ, 1/sizeX, 1/sizeZ); 1/size = 0 means no field.
// The grid is NODE-centred (node i at origin + i*cell): map world to texel
// centres so a node's value is read exactly at its position.


struct WaterShoreSample {
    float valid;     // 1 inside a bound field, 0 elsewhere (no shore info)
    float depth;     // still-water depth to the bed, 0 on land
    float ground;    // ground height above still water: > 0 land, < 0 sea bed
    float sdf;       // distance to the waterline, negative over water
    vec2 normal;     // toward deeper water
};

// Texel x is SIGNED (WaterShoreBake): water depth over water, minus the ground
// height above the still level on land (capped at the bake band).
WaterShoreSample waterSampleShore(sampler2D field, vec4 region, vec2 worldXZ) {
    WaterShoreSample s;
    s.valid = 0.0;
    s.depth = 1e4;
    s.ground = -1e4;
    s.sdf = -1e4;
    s.normal = vec2(0.0);
    if (region.z <= 0.0 || region.w <= 0.0) {
        return s;
    }
    vec2 t = (worldXZ - region.xy) * region.zw;
    if (any(lessThan(t, vec2(0.0))) || any(greaterThan(t, vec2(1.0)))) {
        return s;
    }
    vec2 size = vec2(textureSize(field, 0));
    vec2 uv = (t * (size - 1.0) + 0.5) / size;
    vec4 v = textureLod(field, uv, 0.0);
    if (any(isnan(v)) || any(isinf(v))) {
        return s;
    }
    s.valid = 1.0;
    s.depth = max(v.x, 0.0);
    s.ground = -v.x;
    s.sdf = v.y;
    s.normal = v.zw;
    return s;
}

// Share of the open-sea wave a column of `depth` metres can carry: a wave
// breaks once its height passes ~0.78 depth (McCowan), so the amplitude
// (half the height) is capped at 0.39 depth. `amplitude` is the local
// displacement magnitude the open sea would have here.
float waterShoalLimit(float depth, float amplitude) {
    return clamp(0.39 * depth / max(amplitude, 1e-3), 0.0, 1.0);
}

// ─── Surf and swash (W4a) ─────────────────────────────────────────────────
// wave (per body, from its sea state on the CPU, WaterShoreBake.cpp
// shoreWaveParams): x = breaker height Hb (m), y = wave period T (s),
// z = run-up height R (m), w = WATER time / T (wrapped on the CPU; the RT
// camera clock is wall time, so the phase comes from the water clock).
// x/y/z = 0: no surf.
// Every wave is a bore that runs in at sqrt(g h_b), climbs the beach in the
// first quarter of its period and drains back for the rest; wave groups make
// every wave a different size. The phase depends on the distance to the
// waterline, so the same wave breaks offshore, then runs up the sand.

float waterSurfHash(float n) {
    return fract(sin(n * 127.1 + 311.7) * 43758.5453);
}

struct WaterSurf {
    float level;   // water level rise above still water (m)
    float phase;   // 0..1 inside the current wave, 0 = the bore arrives
    float amp;     // this wave's size, 0.5..1 of the largest
    float uprush;  // 1 while the swash climbs, 0 while it drains
};

WaterSurf waterSurfAt(WaterShoreSample f, vec2 xz, vec4 wave) {
    WaterSurf s;
    s.level = 0.0;
    s.phase = 0.5;
    s.amp = 0.0;
    s.uprush = 0.0;
    if (f.valid < 0.5 || wave.y <= 0.0 || wave.z <= 0.0) {
        return s;
    }
    float T = max(wave.y, 2.0);
    float c = sqrt(9.81 * max(wave.x / 0.78, 0.3));
    // Along-shore scatter: neighbouring stretches of beach are not in step.
    float scatter = 0.35 * (sin(dot(xz, vec2(0.021, 0.013))) +
                            sin(dot(xz, vec2(-0.008, 0.017)) + 1.7));
    float p = wave.w - f.sdf / (c * T) + scatter;
    float idx = floor(p);
    float ph = p - idx;
    float group = 0.5 + 0.5 * sin(idx * 0.9 + 1.3);
    s.amp = mix(0.5, 1.0, 0.6 * group + 0.4 * waterSurfHash(idx));
    s.phase = ph;
    s.uprush = 1.0 - smoothstep(0.18, 0.3, ph);
    float rise = smoothstep(0.0, 0.25, ph);
    float drain = pow(clamp(1.0 - (ph - 0.25) / 0.75, 0.0, 1.0), 1.6);
    float shape = ph < 0.25 ? rise : drain;
    // Only near the waterline: out to where the waves break, and up the
    // beach as far as a run-up can reach.
    float hb = max(wave.x / 0.78, 0.3);
    float offshore = 1.0 - smoothstep(0.5 * hb, 1.5 * hb, f.depth);
    // A low basin far behind the dunes must not flood with every wave.
    float reach = clamp(20.0 * wave.z, 5.0, 40.0);
    float inland = 1.0 - smoothstep(0.7 * reach, reach, f.sdf);
    s.level = wave.z * s.amp * shape * offshore * inland;
    return s;
}

// Shore foam energy (0..1, before the cellular mask): ONE formula for raster
// and RT. `column` = water surface height minus the ground under it (m),
// `aa` = the pixel footprint in metres, so no foam band is ever thinner than
// a pixel (sub-pixel lines shimmered under TAA jitter).
//   * bores: the breaking crest and its whitewater, moving shoreward
//   * swash front: the thin edge where the run-up meets the sand
//   * contact ring: where still water meets land deeper than the surf
//     (a pillar, a rock in deep water, a quay)
// outWaveDamping: share of the open-sea crest foam left over the shallows.
float waterShoreFoamEnergy(WaterShoreSample f, WaterSurf surf, vec4 wave, vec2 xz, float t,
                           float column, float aa, float shoreDistance, float shoreIntensity,
                           out float outWaveDamping) {
    float hb = max(wave.x / 0.78, 0.3);
    outWaveDamping = smoothstep(0.0, hb, f.depth);
    if (f.valid < 0.5) {
        outWaveDamping = 1.0;
        return 0.0;
    }
    // Breaking zone: depth below the breaking depth, fading in over it.
    float breakZone = (1.0 - smoothstep(0.7 * hb, 1.2 * hb, f.depth)) * step(f.sdf, 0.0);
    float crest = 1.0 - smoothstep(0.0, 0.08, surf.phase);
    float whitewater = exp(-surf.phase * 5.0) * 0.65;
    float bores = breakZone * max(crest, whitewater) * surf.amp * clamp(wave.x * 2.0, 0.0, 1.0);
    // Swash front: water present but thin; bright while climbing, lace while draining.
    float frontWidth = max(0.03 + 0.03 * wave.z, 2.0 * aa);
    float front = (1.0 - smoothstep(0.0, frontWidth, column)) * mix(0.45, 1.0, surf.uprush);
    // Contact ring around land in water deeper than the surf.
    float swash = 0.5 + 0.5 * sin(t * 1.7 + dot(xz, vec2(0.37, 0.29)));
    float ringWidth = max(mix(0.35, 0.9, swash) * max(shoreDistance * 0.25, 0.4), 2.0 * aa);
    // Water side only (on land -sdf < 0 and the ring painted the whole swash
    // sheet white, 2026-12-21), and only where the bed is deep right at the
    // edge: on a surf beach the swash front owns the waterline.
    float deepEdge = wave.z > 0.0 ? smoothstep(0.25 * hb, 0.6 * hb, f.depth) : 1.0;
    float ring = (1.0 - smoothstep(0.0, ringWidth, -f.sdf)) * step(f.sdf, 0.0) * deepEdge * 0.9;
    return clamp(max(max(bores, front), ring) * shoreIntensity, 0.0, 1.0);
}

// Water edge opacity from the WORLD column, not the depth buffer: the
// screen-space thickness changed with the TAA jitter at a near-coplanar
// shoreline and the edge flickered (2026-12-21).
float waterShoreEdgeAlpha(float column, float aa) {
    return smoothstep(0.0, 0.03 + 2.0 * aa, column);
}

#endif // RAYTROPHI_WATER_V4_SHORE_FIELD_GLSL
