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

// Wave count at this point: whole numbers are bores arriving. The phase
// lags with the distance to the waterline (a bore runs in at sqrt(g h_b)).
float waterSurfCount(WaterShoreSample f, vec2 xz, vec4 wave) {
    float T = max(wave.y, 2.0);
    float c = sqrt(9.81 * max(wave.x / 0.78, 0.3));
    // Along-shore scatter: neighbouring stretches of beach are not in step.
    float scatter = 0.35 * (sin(dot(xz, vec2(0.021, 0.013))) +
                            sin(dot(xz, vec2(-0.008, 0.017)) + 1.7));
    return wave.w - f.sdf / (c * T) + scatter;
}

// Size of wave number `idx`, 0.5..1 of the largest: wave groups plus a
// per-wave scatter.
float waterSurfWaveAmp(float idx) {
    float group = 0.5 + 0.5 * sin(idx * 0.9 + 1.3);
    return mix(0.5, 1.0, 0.6 * group + 0.4 * waterSurfHash(idx));
}

// Crest level (m above still water) the largest wave reaches here. Only
// near the waterline: out to where the waves break, and up the beach as far
// as a run-up can reach.
float waterSurfReach(WaterShoreSample f, vec4 wave) {
    float hb = max(wave.x / 0.78, 0.3);
    float offshore = 1.0 - smoothstep(0.5 * hb, 1.5 * hb, f.depth);
    // A low basin far behind the dunes must not flood with every wave.
    float reach = clamp(20.0 * wave.z, 5.0, 40.0);
    float inland = 1.0 - smoothstep(0.7 * reach, reach, f.sdf);
    return wave.z * offshore * inland;
}

// Share of the crest level inside one wave: up in the first quarter of the
// period, a slow drain for the rest.
float waterSurfShape(float ph) {
    float rise = smoothstep(0.0, 0.25, ph);
    float drain = pow(clamp(1.0 - (ph - 0.25) / 0.75, 0.0, 1.0), 1.6);
    return ph < 0.25 ? rise : drain;
}

WaterSurf waterSurfAt(WaterShoreSample f, vec2 xz, vec4 wave) {
    WaterSurf s;
    s.level = 0.0;
    s.phase = 0.5;
    s.amp = 0.0;
    s.uprush = 0.0;
    if (f.valid < 0.5 || wave.y <= 0.0 || wave.z <= 0.0) {
        return s;
    }
    float p = waterSurfCount(f, xz, wave);
    float idx = floor(p);
    float ph = p - idx;
    s.amp = waterSurfWaveAmp(idx);
    s.phase = ph;
    s.uprush = 1.0 - smoothstep(0.18, 0.3, ph);
    s.level = waterSurfReach(f, wave) * s.amp * waterSurfShape(ph);
    return s;
}

// ─── Wet sand (W4a-3) ─────────────────────────────────────────────────────
// Where the swash has been, and how long ago. The surf is deterministic in
// (position, water time), so the history needs no texture: look back over
// the last waves at this point and find the newest one whose crest topped
// it. Same answer in raster, RT, the first frame of an offline render and
// the CPU mirror (WaterShoreline.cpp waterShoreWetness).
//   moisture: 0 dry .. 1 saturated (darkens the albedo)
//   film:     1 while a water sheet still covers the grains (gloss, flat)
// `height` = the shaded point above still water (m), `aa` = its footprint (m)
// so the edge of the wet line never gets thinner than a pixel.
struct WaterShoreWet {
    float moisture;
    float film;
};

const int WATER_WET_LOOKBACK = 8;           // waves looked back over
const float WATER_WET_FILM_SECONDS = 3.0;   // sheet drains into the sand
const float WATER_WET_DRY_SECONDS = 45.0;   // fresh swash fades to the damp band
const float WATER_WET_DAMP = 0.55;          // below the highest run-up line

WaterShoreWet waterShoreWetness(WaterShoreSample f, vec2 xz, vec4 wave, float height, float aa) {
    WaterShoreWet w;
    w.moisture = 0.0;
    w.film = 0.0;
    if (f.valid < 0.5 || wave.y <= 0.0 || wave.z <= 0.0) {
        return w;
    }
    float L = waterSurfReach(f, wave);
    if (height <= 0.0 && f.sdf <= 0.0) {
        // Below the still level on the sea side: under water all along.
        w.moisture = 1.0;
        w.film = 1.0;
        return w;
    }
    float edge = max(0.02, aa);
    if (L <= 1e-3 || height > L + edge + 0.25 + 0.1 * wave.z) {
        return w;
    }
    // Saturated beach under the highest run-up line, capillary fringe above.
    float damp = WATER_WET_DAMP * (1.0 - smoothstep(0.0, 0.15 + 0.1 * wave.z, height - L));
    float T = max(wave.y, 2.0);
    float p = waterSurfCount(f, xz, wave);
    float base = floor(p);
    float ph = p - base;
    float fresh = 0.0;
    float film = 0.0;
    for (int k = 0; k < WATER_WET_LOOKBACK; ++k) {
        float top = L * waterSurfWaveAmp(base - float(k));
        float over = top - height;
        if (over <= -edge) {
            continue;
        }
        // Soft edge: a crest a footprint short of the point still marks it.
        float reached = smoothstep(-edge, edge, over);
        float r = clamp(height / max(top, 1e-4), 0.0, 1.0);
        // Inverse of the smoothstep rise and of the drain in waterSurfShape.
        float phIn = 0.25 * (0.5 - sin(asin(1.0 - 2.0 * r) / 3.0));
        float phOut = 0.25 + 0.75 * (1.0 - pow(r, 1.0 / 1.6));
        if (k == 0 && ph < phIn) {
            continue;   // this wave has not reached it yet
        }
        if (k == 0 && ph < phOut) {
            fresh = reached;   // under the swash right now
            film = reached;
            break;
        }
        float dry = (ph + float(k) - phOut) * T;
        fresh = reached * exp(-dry / WATER_WET_DRY_SECONDS);
        film = reached * exp(-dry / WATER_WET_FILM_SECONDS);
        break;
    }
    w.moisture = max(damp, mix(WATER_WET_DAMP, 1.0, fresh) * step(1e-4, fresh));
    w.film = film;
    return w;
}

// Wet look of a porous surface (sand, soil, rock): water in the pores
// darkens it (light is trapped by internal reflection, Lekner & Dorf 1988)
// and smooths it; a standing film is glossy and fills the micro relief.
void waterApplyShoreWet(WaterShoreWet w, vec3 macroNormal, inout vec3 N, inout vec3 albedo,
                        inout float roughness) {
    if (w.moisture <= 0.0 && w.film <= 0.0) {
        return;
    }
    albedo *= 1.0 - 0.5 * clamp(w.moisture, 0.0, 1.0);
    roughness = mix(roughness, roughness * 0.6, clamp(w.moisture, 0.0, 1.0));
    roughness = mix(roughness, 0.05, 0.9 * clamp(w.film, 0.0, 1.0));
    N = normalize(mix(N, macroNormal, clamp(w.film, 0.0, 1.0)));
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
