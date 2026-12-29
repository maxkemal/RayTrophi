// cloud_rt.glsl -- Vulkan RT cloud reference (docs/dev/ATMOSPHERE_CLOUDS.md §3.1).
//
// Clouds are not geometry: they are solved where a ray leaves the scene
// (miss.rmiss) by volumetric path tracing through the cloud field of
// cloud_common.glsl -- delta tracking for free flights, ratio tracking for
// transmittance, sun NEE at every scattering event, the sky picked up where a
// scattered path escapes, Jendersie-d'Eon phase. No artistic multipliers:
// silver lining, dark bases and overcast grey come out of the transport.
//
// Surfaces receive the cloud shadow through cloudSunTransmittance() in their
// directional-light NEE (closesthit), so ground and sky agree by construction.
//
// Bindings (RT set 0): 30-34 = cloud_common.glsl block, 35 = majorant map.
//
// Includer contract:
//   - always: nothing (the field + tracking need only bindings 30-35)
//   - CLOUD_RT_LIGHTING defined: `worldData` (VkWorldDataExtended) and
//     `atmosphereLUTs` declared before the include, and the includer
//     implements `vec3 cloudSkyAmbient(vec3 dir)` (sky radiance WITHOUT the
//     sun disk -- the sun arrives through NEE).

#ifndef CLOUD_RT_GLSL
#define CLOUD_RT_GLSL

// RT defaults; cloud_raster.comp (RayFusion) overrides all three.
#ifndef CLOUD_SET
#define CLOUD_SET 0
#endif
#ifndef CLOUD_BINDING_BASE
#define CLOUD_BINDING_BASE 30
#endif
#ifndef CLOUD_MAJORANT_BINDING
#define CLOUD_MAJORANT_BINDING 35
#endif
#ifndef CLOUD_CELL_BINDING
#define CLOUD_CELL_BINDING 36
#endif
#ifndef CLOUD_VOLUME_BINDING
#define CLOUD_VOLUME_BINDING 37
#endif
#include "cloud_common.glsl"
#include "cloud_cirrus_shape.glsl"

layout(set = CLOUD_SET, binding = CLOUD_MAJORANT_BINDING) uniform sampler2D cloudMajorantMap;

const float CLOUD_RT_MAX_DIST = 1000000.0; // tall storm/cirrus horizons exceed 200 km
const int   CLOUD_RT_TRACK_BUDGET = 2048;   // tentative collisions + segments per tracking
// 3 layers x (up to) 2 shell pieces, plus the storm column in the (up to 4)
// altitude gaps between them, 2 pieces each.
const int   CLOUD_RT_MAX_INTERVALS = 14;

bool cloudRtEnabled()        { return (int(cloudParams.misc.w + 0.5) & 1) != 0; }
bool cloudRtSecondaryFull()  { return (int(cloudParams.misc.w + 0.5) & 2) != 0; }
int  cloudRtMaxBounces()     { return max(1, int(cloudParams.misc.z + 0.5)); }

// PCG hash stream, private to the cloud tracker (the path's own seed is not
// advanced: the tracker's sample count varies per pixel).
float cloudRand(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return float(w) * (1.0 / 4294967296.0);
}

uint cloudSeed(uint a, vec3 p) {
    uvec3 q = floatBitsToUint(p);
    uint h = a ^ (q.x * 73856093u) ^ (q.y * 19349663u) ^ (q.z * 83492791u);
    h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u;
    return h;
}

// Ray/sphere around the planet centre. Planet-scale radii make the textbook
// b^2 - c form cancel catastrophically in float, so c is formed as
// (|oc| - r)(|oc| + r) and the roots through the stable quadratic.
vec2 cloudSphere(vec3 o, vec3 d, float r) {
    // Planet-scale terms are expanded around the scene origin instead of
    // forming oc = o - center (components ~6.4e6 m, float step 0.5 m). The
    // old discriminant r^2 - |oc - b d|^2 turned that 0.5 m into +-2 km of
    // noise in sqrt(h) for rays grazing a shell, and the shell boundary
    // flickered row by row: a band of horizontal stripes across the cloud
    // just above the view direction tangent to the cloud base (2026-10-13).
    // Here only b*b - c cancels, and c is the same for every pixel of a view.
    float Rc = -cloudPlanetCenter().y;
    float b = dot(o, d) + Rc * d.y;
    float c = dot(o, o) + 2.0 * Rc * o.y + (Rc - r) * (Rc + r);
    float h = b * b - c;
    if (h < 0.0) return vec2(1.0, -1.0);
    float s = sqrt(h);
    float tBig = (b > 0.0) ? (-b - s) : (-b + s);
    float tSmall = (abs(tBig) > 1e-6) ? c / tBig : 0.0;
    return vec2(min(tBig, tSmall), max(tBig, tSmall));
}

// Pieces of [tMin, tLimit] between the spheres at altitudes lo and hi.
void cloudShellPieces(vec3 o, vec3 d, float tMin, float tLimit, float lo, float hi, int li,
                      inout vec3 iv[CLOUD_RT_MAX_INTERVALS], inout int n) {
    float R = cloudParams.wind.z;
    vec2 a = cloudSphere(o, d, R + hi);
    if (a.x > a.y || a.y <= tMin) return;
    float s0 = max(a.x, tMin);
    float s1 = min(a.y, tLimit);
    vec2 b = cloudSphere(o, d, R + lo);
    bool inner = b.x <= b.y && b.y > 0.0;
    if (!inner) {
        if (s1 > s0 && n < CLOUD_RT_MAX_INTERVALS) iv[n++] = vec3(s0, s1, float(li));
    } else {
        float e0 = min(b.x, s1);
        if (e0 > s0 && n < CLOUD_RT_MAX_INTERVALS) iv[n++] = vec3(s0, e0, float(li));
        float e1 = max(b.y, s0);
        if (s1 > e1 && n < CLOUD_RT_MAX_INTERVALS) iv[n++] = vec3(e1, s1, float(li));
    }
}

// Ray range [t0, t1] over the storm cell map's square (xz), dilated by the
// largest lean cloudShellShear can give a lookup (3 km x 1.6 x 1.6 |shear|).
// t1 < t0 = the ray misses it.
vec2 cloudStormMapSpan(vec3 o, vec3 d, float tLimit) {
    float halfSize = 0.5 / max(cloudParams.storms.z, 1e-9) + 7680.0 * length(cloudParams.precip2.zw);
    vec2 lo = cloudParams.storms.xy - halfSize;
    vec2 hi = cloudParams.storms.xy + halfSize;
    vec2 inv = 1.0 / mix(d.xz, vec2(1e-8), lessThan(abs(d.xz), vec2(1e-8)));
    vec2 ta = (lo - o.xz) * inv, tb = (hi - o.xz) * inv;
    vec2 tn = min(ta, tb), tf = max(ta, tb);
    return vec2(max(max(tn.x, tn.y), 0.0), min(min(tf.x, tf.y), tLimit));
}

// Segments of [0, tLimit] inside each enabled layer's shell, sorted by start.
// .x = t0, .y = t1, .z = layer index. The storm column (layer 3) spans the
// troposphere and overlaps the authored layers; it gets intervals only in
// the altitude gaps between them, and inside a layer's interval that layer's
// density carries the column too (cloudLayerDensityResolved). The intervals
// never overlap: tracking and front-to-back compositing stay exact.
int cloudIntervals(vec3 o, vec3 d, float tLimit, out vec3 iv[CLOUD_RT_MAX_INTERVALS]) {
    int n = 0;
    float R = cloudParams.wind.z;
    // The ground occludes the shell behind it.
    vec2 g = cloudSphere(o, d, R);
    if (g.x <= g.y && g.x > 0.0) tLimit = min(tLimit, g.x);
    vec2 ranges[3];
    int nr = 0;
    for (int li = 0; li < 3; ++li) {
        CloudLayerG L = cloudParams.layers[li];
        if (L.b.w < 0.5 || L.b.x <= 0.0 || L.a.z <= 0.0) continue;
        ranges[nr++] = vec2(L.a.x, L.a.x + L.a.y);
        cloudShellPieces(o, d, 0.0, tLimit, L.a.x, L.a.x + L.a.y, li, iv, n);
    }
    if (cloudShellActive()) {
        // Layers never overlap each other (validateClouds): sort by base and
        // walk the gaps of the column's span.
        for (int i = 1; i < nr; ++i) {
            vec2 k = ranges[i];
            int j = i - 1;
            while (j >= 0 && ranges[j].x > k.x) { ranges[j + 1] = ranges[j]; --j; }
            ranges[j + 1] = k;
        }
        CloudLayerG S = cloudParams.layers[3];
        float lo = S.a.x;
        // Cell volume boxes reach below the column (room for the lowered
        // base and scud, packCloudVolumes); they all share that bottom.
        if (cloudVolumesActive()) lo = min(lo, cloudParams.volumeSlots[0].a.y);
        float top = S.a.x + S.a.y;
        // The column draws nothing outside the cell map square (dilated by
        // the largest shear lean). Unclipped, a near-horizontal ray carried
        // a ~400 km column interval: the budget stretched the step to ~460 m
        // and dense cloud showed constant-altitude bands (2026-10-14).
        vec2 span = cloudStormMapSpan(o, d, tLimit);
        for (int i = 0; i <= nr && span.y > span.x; ++i) {
            float hi = i < nr ? min(ranges[i].x, top) : top;
            if (hi > lo) cloudShellPieces(o, d, span.x, span.y, lo, hi, 3, iv, n);
            if (i < nr) lo = max(lo, ranges[i].y);
        }
    }
    // Local fog (slot 4): the map square x the band, an axis-aligned box in
    // scene coordinates (the fog lies on the flat scene, not the sphere).
    if (cloudFogActive() && n < CLOUD_RT_MAX_INTERVALS) {
        CloudLayerG F = cloudParams.layers[4];
        float size = 1.0 / cloudParams.fog.z;
        vec3 bmin = vec3(cloudParams.fog.x, F.g.x, cloudParams.fog.y);
        vec3 bmax = vec3(cloudParams.fog.x + size, F.g.y, cloudParams.fog.y + size);
        vec3 inv = 1.0 / mix(d, vec3(1e-8), lessThan(abs(d), vec3(1e-8)));
        vec3 ta = (bmin - o) * inv, tb = (bmax - o) * inv;
        vec3 tn = min(ta, tb), tf = max(ta, tb);
        float t0 = max(max(tn.x, tn.y), max(tn.z, 0.0));
        float t1 = min(min(tf.x, tf.y), min(tf.z, tLimit));
        if (t1 > t0) iv[n++] = vec3(t0, t1, 4.0);
    }
    for (int i = 1; i < n; ++i) {
        vec3 k = iv[i];
        int j = i - 1;
        while (j >= 0 && iv[j].x > k.x) { iv[j + 1] = iv[j]; --j; }
        iv[j + 1] = k;
    }
    return n;
}

// Tile length in metres: one majorant fetch bounds a segment this long.
float cloudTileWorld() {
    return 1.0 / max(cloudParams.weather.x * float(textureSize(cloudMajorantMap, 0).x), 1e-9);
}

// Segment length for which ONE majorant fetch is still a bound. The map holds
// the max over the 3x3 tiles around the start tile, so the lookup (ray travel
// plus the wind-shear shift, cloudShear) may wander at most one tile. Shear
// shifts the lookup by up to 5.12*|shear| m per metre of altitude gained (the
// quadratic lean x its 1.6 modulation x the 1.6 curl scale), so a steep ray
// in wind left the neighbourhood and was clipped along straight tile edges.
float cloudSegmentLen(vec3 p, vec3 d) {
    float tile = cloudTileWorld();
    float sh = length(cloudParams.precip2.zw);
    if (sh <= 0.0) return tile;
    float dy = abs(dot(normalize(p - cloudPlanetCenter()), d));
    float travel = sqrt(max(1.0 - dy * dy, 0.0)) + 5.12 * sh * dy;
    return tile / max(travel, 1.0);
}

// Upper bound of cloudLayerDensity() on a segment <= one tile starting at p:
// density <= local coverage * extinction (cloud_common.glsl), and the map
// holds the max coverage input over the 3x3-tile neighbourhood.
float cloudLayerMajorant(int li, vec3 p) {
    // Local fog: the map's maximum envelope (cloudFogDensity never exceeds it).
    if (li == 4) return cloudParams.layers[4].b.x;
    // The column alone (layer 3), or inside a layer's interval added to it.
    // Near a cell volume the column is bounded by its constant extinction
    // (both the volume and the shell outside the box stay below it); the box
    // is dilated by the 1.5 tiles a segment can travel from p.
    float shellMaj = cloudShellMajorant(p);
    if (cloudVolumesActive() && cloudVolumeNear(p, cloudAltitude(p), 1.5 * cloudTileWorld()))
        shellMaj = max(shellMaj, cloudParams.layers[3].b.x);
    if (li == 3) return shellMaj;
    CloudLayerG L = cloudParams.layers[li];
    p = cloudShear(L, p, cloudAltitude(p));
    vec2 uv = cloudWeatherUV(L, p);
    ivec2 sz = textureSize(cloudMajorantMap, 0);
    ivec2 tx = ivec2(floor(fract(uv) * vec2(sz))) % sz;
    float m = min(1.0, texelFetch(cloudMajorantMap, tx, 0).r + 0.004);
    // Interpolated linked density can exceed the active region's own knobs.
    // Bound by the group's largest coverage and extinction; interpolation
    // is convex and weather coordinates are those of the active region.
    if (L.d.z > 0.5 && L.d.w > 0.5) {
        for (int i = 0; i < 3; ++i) {
            CloudLayerG member = cloudParams.layers[i];
            if (member.b.w < 0.5 || member.d.z < 0.5 || member.d.w != L.d.w) continue;
            L.a.z = max(L.a.z, member.a.z);
            L.b.x = max(L.b.x, member.b.x);
        }
    }
    float cov = clamp(cloudRemap(m, 1.0 - L.a.z, 1.0, 0.0, 1.0), 0.0, 1.0);
    // Storm cells raise the cover; their map carries its own dilated bound.
    // With the column on they do not (the column draws them instead).
    if (!cloudShellActive() || cloudVolumesActive()) cov = max(cov, cloudStormCellAt(p).a);
    return cov * L.b.x + shellMaj;
}

// Delta tracking. True = a real collision at distance tHit in layer layerHit.
// False with tHit < 0 means the work cap was reached, not escape to clear sky.
bool cloudFreeFlight(vec3 o, vec3 d, float tLimit, inout uint rng, out float tHit, out int layerHit) {
    tHit = 0.0;
    layerHit = 0;
    vec3 iv[CLOUD_RT_MAX_INTERVALS];
    int n = cloudIntervals(o, d, tLimit, iv);
    int budget = CLOUD_RT_TRACK_BUDGET;
    for (int k = 0; k < n; ++k) {
        int li = int(iv[k].z);
        float t = iv[k].x;
        float tEnd = iv[k].y;
        while (t < tEnd && budget > 0) {
            float sEnd = min(t + cloudSegmentLen(o + d * t, d), tEnd);
            float maj = cloudLayerMajorant(li, o + d * t);
            --budget;
            if (maj <= 0.0) { t = sEnd; continue; }
            // Memoryless: restarting at the segment end is exact.
            for (;;) {
                t -= log(1.0 - cloudRand(rng)) / maj;
                if (t >= sEnd) { t = sEnd; break; }
                if (budget <= 0) { tHit = -1.0; return false; }
                --budget;
                vec3 p = o + d * t;
                float dens = cloudLayerDensity(li, p, cloudAltitude(p), true);
                if (cloudRand(rng) * maj < dens) {
                    tHit = t;
                    layerHit = li;
                    return true;
                }
            }
        }
        if (t < tEnd) { tHit = -1.0; return false; }
    }
    return false;
}

// Ratio tracking with Russian roulette on the running estimate. Unbiased
// transmittance of the cloud field along [0, tLimit] unless the hard work cap
// truncates it; capped paths use conservative zero rather than leak sky light.
float cloudTransmittance(vec3 o, vec3 d, float tLimit, inout uint rng) {
    vec3 iv[CLOUD_RT_MAX_INTERVALS];
    int n = cloudIntervals(o, d, tLimit, iv);
    if (n == 0) return 1.0;
    float T = 1.0;
    int budget = CLOUD_RT_TRACK_BUDGET;
    for (int k = 0; k < n; ++k) {
        int li = int(iv[k].z);
        float t = iv[k].x;
        float tEnd = iv[k].y;
        while (t < tEnd && budget > 0) {
            float sEnd = min(t + cloudSegmentLen(o + d * t, d), tEnd);
            float maj = cloudLayerMajorant(li, o + d * t);
            --budget;
            if (maj <= 0.0) { t = sEnd; continue; }
            for (;;) {
                t -= log(1.0 - cloudRand(rng)) / maj;
                if (t >= sEnd) { t = sEnd; break; }
                // Unknown remaining extinction cannot be published as clear
                // sky. Conservative truncation is dark-biased only on cap hits.
                if (budget <= 0) return 0.0;
                --budget;
                vec3 p = o + d * t;
                T *= 1.0 - cloudLayerDensity(li, p, cloudAltitude(p), true) / maj;
                if (T < 0.1) {
                    if (cloudRand(rng) > 0.5) return 0.0;
                    T *= 2.0;
                }
            }
        }
        if (t < tEnd) return 0.0;
    }
    return T;
}

bool cloudRtReference() { return (int(cloudParams.misc.w + 0.5) & 4) != 0; }
int  cloudRtSteps()     { return clamp(int(cloudParams.weather.w + 0.5), 16, 1024); }

// Optical depth along [0, tLimit] by a jittered fixed-count march (base
// shape, cheap). Bounded cost; accumulation removes the jitter.
float cloudOpticalDepth(vec3 o, vec3 d, float tLimit, int steps, float jitter, bool detail) {
    vec3 iv[CLOUD_RT_MAX_INTERVALS];
    int n = cloudIntervals(o, d, tLimit, iv);
    float tau = 0.0;
    for (int k = 0; k < n; ++k) {
        int li = int(iv[k].z);
        float len = iv[k].y - iv[k].x;
        int ns = clamp(int(float(steps) * min(1.0, len / max(cloudParams.layers[li].a.y, 1.0))), 2, steps);
        float dt = len / float(ns);
        for (int i = 0; i < ns; ++i) {
            vec3 p = o + d * (iv[k].x + (float(i) + jitter) * dt);
            tau += cloudLayerDensity(li, p, cloudAltitude(p), detail) * dt;
        }
    }
    return tau;
}

// Surface NEE: transmittance of the cloud field toward a directional light.
float cloudSunTransmittance(vec3 p, vec3 wi, uint seed) {
    if (!cloudRtEnabled() || wi.y <= -0.2) return 1.0;
    uint rng = cloudSeed(seed ^ 0x9e3779b9u, p);
    if (cloudRtReference()) return cloudTransmittance(p, wi, CLOUD_RT_MAX_DIST, rng);
    return exp(-cloudOpticalDepth(p, wi, CLOUD_RT_MAX_DIST, 24, cloudRand(rng), false));
}

#include "cloud_lightning.glsl"

#ifdef CLOUD_RT_LIGHTING

#ifdef CLOUD_SEPARATE_FLASH_HISTORY
// The same march integrates flash energy, but only stable cloud radiance is
// accumulated in RayFusion history. No extra field samples or buffers.
vec3 cloudFlashInscatter = vec3(0.0);
#endif

// Mixture of the two HG lobes of the Jendersie-d'Eon fit as the sampling
// density; the full phase (HG + Draine) is the target, the ratio is ~1.
vec3 cloudSampleHG(vec3 w, float g, float u1, float u2) {
    float cosT;
    if (abs(g) < 1e-3) {
        cosT = 1.0 - 2.0 * u1;
    } else {
        float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        cosT = clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    }
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = 2.0 * CLOUD_PI * u2;
    vec3 t = normalize(abs(w.y) < 0.999 ? cross(w, vec3(0.0, 1.0, 0.0)) : cross(w, vec3(1.0, 0.0, 0.0)));
    vec3 b = cross(w, t);
    return normalize(sinT * cos(phi) * t + sinT * sin(phi) * b + cosT * w);
}

// Returns the new direction and the phase / pdf weight.
vec3 cloudSamplePhase(int li, float diameterUm, vec3 w, inout uint rng, out float weight) {
    float phaseOverride = cloudParams.layers[li].e.w;
    if (phaseOverride <= 0.99) {
        float u1 = cloudRand(rng);
        float u2 = cloudRand(rng);
        weight = 1.0;
        return cloudSampleHG(w, phaseOverride, u1, u2);
    }
    CloudPhaseFit f = cloudPhaseFit(diameterUm);
    float u0 = cloudRand(rng), u1 = cloudRand(rng), u2 = cloudRand(rng);
    vec3 nd = cloudSampleHG(w, u0 < f.wD ? f.gD : f.gHG, u1, u2);
    float mu = dot(w, nd);
    float pdf = (1.0 - f.wD) * cloudPhaseHG(f.gHG, mu) + f.wD * cloudPhaseHG(f.gD, mu);
    weight = cloudLayerPhase(li, diameterUm, mu) / max(pdf, 1e-8);
    return nd;
}

vec3 cloudTransmittanceLUT(float altitude, float cosZenith) {
    if (worldData.w._pad5 == 0) return vec3(1.0);
    float u = (max(cosZenith, 0.01) + 0.2) / 1.2;
    float v = clamp(altitude / max(1.0, worldData.w.atmosphereHeight), 0.0, 1.0);
    return texture(atmosphereLUTs[0], vec2(u, v)).rgb;
}

// Sun irradiance arriving at a cloud point, before cloud self-shadowing.
// Same scale as the directional "Sun" light (irradiance = sun_intensity), so
// clouds and the ground they shade stay in one exposure; the atmosphere
// transmittance at the cloud's own altitude reddens it at low sun.
vec3 cloudSunIrradiance(vec3 p, vec3 sunDir) {
    vec3 up = normalize(p - cloudPlanetCenter());
    float cosS = dot(up, sunDir);
    if (cosS < -0.05) return vec3(0.0);
    float horizon = smoothstep(-0.05, 0.02, cosS);
    return cloudTransmittanceLUT(cloudAltitude(p), cosS) * worldData.w.sunIntensity * horizon;
}

// Atmosphere between the camera and a cloud at distance t (Bruneton ratio of
// two transmittance-LUT lookups; clamped because the LUT is not exact for
// downward rays).
vec3 cloudAerialTransmittance(vec3 o, vec3 d, float t) {
    vec3 p = o + d * t;
    vec3 upO = normalize(o - cloudPlanetCenter());
    vec3 upP = normalize(p - cloudPlanetCenter());
    vec3 tO = cloudTransmittanceLUT(cloudAltitude(o), dot(upO, d));
    vec3 tP = cloudTransmittanceLUT(cloudAltitude(p), dot(upP, d));
    return clamp(tO / max(tP, vec3(1e-4)), vec3(0.0), vec3(1.0));
}

vec3 cloudSkyAmbient(vec3 dir);

// Aerial perspective: radiance of the AIR between the viewer and a cloud. The
// sky texel below the horizon is the ground (miss path: the scene's ground
// colour), so seen from above every shadowed cloud below the horizon turned
// brown and every one above it sky blue -- a colour line at the horizon
// (2026-10-14). The air light comes from the near-horizontal sky.
vec3 cloudAerialSky(vec3 d) {
    return cloudSkyAmbient(normalize(vec3(d.x, max(d.y, 0.03), d.z) + vec3(1e-4, 0.0, 0.0)));
}

// ── Production marcher (Schneider 2015/2022 "Nubis", Hillaire 2016) ────────
#ifdef CLOUD_FOG_TERRAIN
// Premultiplied camera-side fog, before the distant rain curtain. Private
// per invocation. The raster sky and the surface pass each trace one ray.
vec4 frontFog = vec4(0.0, 0.0, 0.0, 1.0);
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
vec3 frontFogFlash = vec3(0.0);
#endif

// Below the deck the emitter is the lit cloud base. The channel glow is
// radiance inside the cloud and cannot be used as local fog emission.
vec3 rasterFlashScatter(vec3 p, vec4 activity) {
#ifdef CLOUD_NEAR_SHELTER
    if (nearUnderRoof(p)) return vec3(0.0);
#endif
    vec3 incident = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        CloudFlashLightG light = cloudParams.flash[i];
        if (light.position.w <= 0.0) continue;
        float activeWeight = activity[int(light.radiance.w + 0.5) & 3];
        if (activeWeight <= 0.0) continue;
        vec3 wi;
        vec3 E = cloudFlashIrradiance(light, p, vec3(0.0), wi);
        if (wi.y <= 0.0 || !any(greaterThan(E, vec3(0.0)))) continue;

        // Integrate only the incoming leg. The view march supplies the
        // outgoing transmittance. Bias the fog taps towards the ground so
        // a thin bank is sampled even under a high cloud base.
        float path = length(light.position.xyz - p);
        float tau = 0.0;
        if (cloudFogActive() && p.y < cloudParams.layers[4].g.y) {
            float span = min(path, (cloudParams.layers[4].g.y - p.y) / max(wi.y, 1e-5));
            float unused;
            tau += span * (0.25 * cloudFogDensity(p + wi * (0.125 * span), false, unused) +
                           0.75 * cloudFogDensity(p + wi * (0.625 * span), false, unused));
        }
        if (cloudParams.precip.x > 0.0 && cloudParams.precip.y > 0.0) {
            float unused;
            tau += path * cloudPrecipDensityLod(p + wi * (0.5 * path), 0.0, unused);
        }
        incident += E * (activeWeight * exp(-tau));
    }
    return incident * (1.0 / (4.0 * CLOUD_PI));
}

// Trace the local height field from the scattering point. Increase the
// penumbra with distance to soften the coarse weather map's horizon.
float fogTerrainSun(vec3 p, vec3 sun) {
    float visible = 1.0;
    for (float metres = 16.0; metres <= 2048.0; metres *= 2.0) {
        vec3 q = p + metres * sun;
        vec2 uv = (q.xz - cloudParams.fog.xy) * cloudParams.fog.z;
        if (any(lessThan(uv, vec2(0))) || any(greaterThan(uv, vec2(1)))) continue;
        float softness = 1.0 + metres * 0.015;
        float clearance = q.y - cloudFogMapAt(q).w;
        visible = min(visible, smoothstep(-softness, softness, clearance));
    }
    return visible;
}
#endif

// One jittered march per sample: adaptive steps (fine in cloud, coarse and
// map-skipped in empty sky, growing with distance), energy-conserving step
// integration, 6-sample light march toward the sun, multiple scattering by
// Wrenninge octaves, height-graded sky ambient. Bounded cost; the octave
// constants are what the reference path tracer calibrates.
const int   CLOUD_MS_OCTAVES = 3;
#ifdef CLOUD_B1_CALIBRATED
// Fitted by scripts/test/calibrate_cloud_lighting.py against MC slab reference
// (45/10/3 deg sun, fair-weather cumulus + overcast; all 6 cases improved -7.6%..-65.9%).
const float CLOUD_MS_A = 0.669;    // scattering per octave
const float CLOUD_MS_B = 0.331;    // extinction per octave (light reaches deeper)
const float CLOUD_MS_C = 0.331;    // phase anisotropy per octave
const float CLOUD_DIFF_AMP = 1.028;
const float CLOUD_DIFF_K = 0.079;
const float CLOUD_POWDER_AMP = 0.347;
const float CLOUD_POWDER_K = 118.0;
#else
const float CLOUD_MS_A = 0.5;    // scattering per octave
const float CLOUD_MS_B = 0.5;    // extinction per octave (light reaches deeper)
const float CLOUD_MS_C = 0.5;    // phase anisotropy per octave
const float CLOUD_DIFF_AMP = 0.5;
const float CLOUD_DIFF_K = 0.1;
const float CLOUD_POWDER_AMP = 0.6;
const float CLOUD_POWDER_K = 80.0;
#endif

// Cirrus (ice, 8-12 km): an optically thin sheet on its own shell. Streaks
// stretched along the wind, single scattering with a forward ice lobe (HG
// g = 0.75) + sky ambient; it sits behind the volumetric layers, so it is
// attenuated by what the march left in T.
void cloudCirrus(vec3 o, vec3 d, float tLimit, vec3 sunDir, float mu, vec3 ambTop,
                 inout vec3 inscatter, inout float T) {
    if (cloudParams.cirrus.x < 0.5 || cloudParams.cirrus.w <= 0.0 || T <= 0.0) return;
    vec2 hit = cloudSphere(o, d, cloudParams.wind.z + cloudParams.cirrus.y);
    float t = hit.x > 0.0 ? hit.x : hit.y;
    if (t <= 0.0 || t > tLimit) return;
    vec2 g = cloudSphere(o, d, cloudParams.wind.z);
    if (g.x <= g.y && g.x > 0.0 && g.x < t) return;     // behind the ground
    vec3 p = o + d * t;
    vec2 wdir = cloudParams.cirrusDirection.xy;
    vec2 xz = p.xz - cloudParams.wind.xy;
    // Open-ended wisps share two existing reads. Smooth gradient warp avoids
    // the cusp-shaped bends produced by using cellular distance as a spine.
    vec2 st = vec2(dot(xz, wdir), dot(xz, vec2(-wdir.y, wdir.x))) *
              cloudParams.misc.x;
    vec3 phase = cloudShapePhase(2);
    float evo = cloudParams.weather.z;
    vec4 n = textureLod(cloudBaseNoise,
                        vec3(st.x * 0.23, 0.37, st.y * 0.75) + phase +
                        vec3(evo * 0.08, 0.0, evo * 0.12), 0.0);
    float bend = (n.a - 0.5) * 0.65;
    float trail = st.y + bend;
    vec4 n2 = textureLod(cloudDetailNoise,
                         vec3(st.x * 0.35 + (n.a - 0.5) * 0.2,
                              0.61 + (n.a - 0.5) * 0.35,
                              trail * 3.0) + phase + vec3(evo * 0.15), 0.0);
    float cov = cloudCirrusWisps(n, n2);
    if (cov <= 0.0) return;
    // Slant path through a thin sheet: optical depth grows toward the horizon.
    vec3 up = normalize(p - cloudPlanetCenter());
    float tau = cloudParams.cirrus.w * cov / max(abs(dot(up, d)), 0.08);
    float a = 1.0 - exp(-tau);
    vec3 Es = cloudSunIrradiance(p, sunDir);
    float iceG = cloudParams.scatterAlbedo.w <= 0.99 ?
                 cloudParams.scatterAlbedo.w : 0.75;
    vec3 L = cloudParams.scatterAlbedo.rgb *
             (Es * cloudPhaseHG(iceG, mu) + ambTop) + cloudParams.emissionSource.rgb;
    vec3 Tap = cloudAerialTransmittance(o, d, t);
    inscatter += T * a * (L * Tap + cloudAerialSky(d) * (vec3(1.0) - Tap));
    T *= 1.0 - a;
}

const float kPrecipMaxDist = 40000.0;
void cloudPrecipMarch(vec3 o, vec3 d, float tLimit, int steps, uint seed, inout vec3 inscatter, inout float T,
                      inout float depth);

// Work level of the next march. 0 = camera / RayFusion sky (full lighting),
// 1 = a path's secondary ray (reflections, sky light reaching the ground):
// its result is averaged over the hemisphere by the surface it lights, so it
// gets base-shape density, a two-tap light march, sparse ambient occlusion
// and an earlier cut-off. Under a sky-wide storm every bounce ray climbs into
// the cloud: that, not the camera ray, was the cost that exploded.
int cloudMarchLod = 0;
#ifdef CLOUD_SHARE_SHAFT_SUN
// Private to a single invocation (one 2x2 quad). Cache only the first
// direct sun transmittance. Do not move its reference point on a hit.
// The same-frame A/B probe toggles useSunShare and reads reusedSun.
// Both are optimized away in the normal shader.
bool useSunShare = true;
bool reusedSun = false;
vec4 rainSun = vec4(0.0, 0.0, 0.0, -1.0);
#endif

void cloudMarchLimited(vec3 o, vec3 d, float tLimit, int steps, uint seed,
                out vec3 inscatter, out float T, out float depth) {
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
    cloudFlashInscatter = vec3(0.0);
#endif
    uint rng = cloudSeed(seed ^ 0x51ed270bu, o + d);
    vec4 lightningActivity = cloudLightningActivities();
#ifdef CLOUD_FOG_TERRAIN
    // Per MARCH, not per invocation: cloud_scene.comp marches up to four
    // pixels per thread (2x2 quad), and a pixel whose fog interval does not
    // start inside the near range would otherwise composite its rain behind
    // the previous pixel's fog (2026-12-15).
    frontFog = vec4(0.0, 0.0, 0.0, 1.0);
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
    frontFogFlash = vec3(0.0);
#endif
#endif
    inscatter = vec3(0.0);
    T = 1.0;
    depth = -1.0;
    vec3 iv[CLOUD_RT_MAX_INTERVALS];
    int n = cloudIntervals(o, d, tLimit, iv);
    // Empty liquid intervals may still contain cirrus or precipitation.
    if (n == 0 && (cloudParams.cirrus.x < 0.5 || cloudParams.cirrus.w <= 0.0) &&
        cloudParams.precip.x <= 0.0) return;

    vec3 sunDir = normalize(worldData.w.sunDir);
    float mu = dot(d, sunDir);
    // Sky ambient = the hemisphere, not the zenith texel: zenith and four
    // horizon azimuths averaged, the same for every view direction. The
    // zenith alone is deep blue and painted every shadowed cloud underside
    // saturated navy; the horizon read along the VIEW azimuth copied the sky
    // gradient behind a tower onto its shadowed side, which then looked
    // see-through and followed the sun around (2026-10-14).
    // In a curtain-only segment cloudPrecipMarch computes its own sky.
    // Avoid five sky reads and one ground transmittance lookup. Keep the
    // original single call site for the large precipitation routine.
    bool lightClouds = n > 0 || (cloudParams.cirrus.x >= 0.5 && cloudParams.cirrus.w > 0.0);
    vec3 ambZenith = !lightClouds ? vec3(0.0) : cloudSkyAmbient(vec3(0.0, 1.0, 0.0));
    vec3 ambHpx = !lightClouds ? vec3(0.0) : cloudSkyAmbient(normalize(vec3(1.0, 0.15, 0.0)));
    vec3 ambHnx = !lightClouds ? vec3(0.0) : cloudSkyAmbient(normalize(vec3(-1.0, 0.15, 0.0)));
    vec3 ambHpz = !lightClouds ? vec3(0.0) : cloudSkyAmbient(normalize(vec3(0.0, 0.15, 1.0)));
    vec3 ambHnz = !lightClouds ? vec3(0.0) : cloudSkyAmbient(normalize(vec3(0.0, 0.15, -1.0)));
    vec3 ambTop = 0.5 * ambZenith + 0.125 * (ambHpx + ambHnx + ambHpz + ambHnz);
#ifdef CLOUD_B1_RIM
    // Split horizon ambient into sun-side and anti-sun-side using existing reads (zero extra LUT fetches).
    vec2 sunHz = normalize(sunDir.xz + vec2(1e-5, 0.0));
    float wpx = max(sunHz.x, 0.0), wnx = max(-sunHz.x, 0.0);
    float wpz = max(sunHz.y, 0.0), wnz = max(-sunHz.y, 0.0);
    float wSum = max(wpx + wnx + wpz + wnz, 1e-4);
    vec3 ambSunSide = 0.4 * ambZenith + 0.6 * (ambHpx * wpx + ambHnx * wnx + ambHpz * wpz + ambHnz * wnz) / wSum;
    vec3 ambAntiSun = 0.4 * ambZenith + 0.6 * (ambHpx * wnx + ambHnx * wpx + ambHpz * wnz + ambHnz * wpz) / wSum;
#endif
    // Light from below = the GROUND, not the sky LUT's below-horizon texel
    // (which can be as bright as the sky and whitened cloud bases). Lambert
    // ground, albedo 0.25, lit by sky + sun; the sun part is shadowed per
    // sample by the cloud column above (see groundSun below).
    const float kGroundAlbedo = 0.25;
    vec3 ambBottom = kGroundAlbedo * ambTop;
    vec3 groundSun = n == 0 ? vec3(0.0) :
                     kGroundAlbedo / CLOUD_PI * worldData.w.sunIntensity *
                     cloudTransmittanceLUT(cloudAltitude(o), sunDir.y) * max(sunDir.y, 0.0);
#ifdef CLOUD_STABLE_SKY
    // Keep the view and light quadrature coherent across interleave phases.
    // The density field still evolves and advects with the wind.
    const float jitter = 0.5;
#else
    float jitter = cloudRand(rng);
#endif
    float depthW = 0.0, depthSum = 0.0;
#ifdef CLOUD_STABLE_SKY
    vec2 upperDepth = vec2(0.0);
#endif
    bool secondary = cloudMarchLod != 0;
    int budget = secondary ? steps * 2 : max(16, steps * 2);
    // A sample this deep behind the cloud adds < this fraction of the pixel.
    float cutoff = secondary ? 0.03 : 0.025;
    // Night (or the sun below the horizon): the light march has nothing to
    // carry; the flash and the ambient light the cloud. Skip it outright.
    bool sunUp = worldData.w.sunIntensity > 1e-5 && sunDir.y > -0.1;

    for (int k = 0; k < n && budget > 0; ++k) {
        int li = int(iv[k].z);
        CloudLayerG L = cloudParams.layers[li];
        vec3 Es = vec3(-1.0);
        // Reserve bounded work for later regions. As a region nears its work
        // limit, complete it with coarser steps instead of exposing an abrupt
        // unprocessed tail as clear sky. The global step budget is unchanged.
        int reserve = (n - k - 1) * 8;
        float thick = max(L.a.y, 1.0);
        bool column = li == 3;
        bool fogLayer = li == 4;
        // Fog: a thin band crossed nearly horizontally; >= 40 m steps that
        // grow faster with distance (a 1 km band at 128 steps would ask for
        // 15 m steps over kilometres of ground). Its shape cell is 700 m
        // (175 m vertically): 20 m steps, refined to 25 m inside, gave a
        // camera inside the fog ~150 lit samples per ray and doubled the
        // frame (2026-10-15).
        float growth = fogLayer ? 1000.0 : 5000.0;
        // Fine step: the shell in `steps` samples; it grows with distance so
        // horizon clouds do not eat the budget. The storm column is
        // troposphere-deep: step it like a 3 km layer, not like 12 km.
        float baseDt = min(thick, column ? 3000.0 : thick) / float(steps) * 2.0;
        if (fogLayer) baseDt = max(baseDt, 40.0);
        // Phase lobes for this layer.
        float ph[CLOUD_MS_OCTAVES];
        float pIso = 1.0 / (4.0 * CLOUD_PI);
        float full = cloudLayerPhase(li, L.b.y, mu);
#ifdef CLOUD_FOG_TERRAIN
        // The raster fog march treats the sun as a point. The droplet fit's
        // narrow diffraction peak then lights even a short camera segment
        // like the solar disk, and is repeated in the multiple-scattering
        // octaves. Roll off only the excess over isotropic scattering in
        // both sky and finite rays. Keep extinction and the disk unchanged.
        if (fogLayer) {
            float excess = max(full - pIso, 0.0);
            float shoulder = 1.5 * pIso;
            full = min(full, pIso) + shoulder * (excess / (shoulder + excess));
        }
#endif
        for (int oc = 0; oc < CLOUD_MS_OCTAVES; ++oc)
            ph[oc] = mix(pIso, full, pow(CLOUD_MS_C, float(oc)));

        float t = iv[k].x;
        float tEnd = iv[k].y;
        float dt = baseDt * (1.0 + t / growth);
        // Jitter the start by a fraction of the step the march will REALLY
        // take: on a long interval the budget's completion step, not dt, sets
        // the spacing, and a dt-sized jitter sampled the same depths every
        // frame -- bands of constant altitude that accumulation never removed.
#if defined(CLOUD_SCENE_FOG_MIDPOINT) || defined(CLOUD_STABLE_SKY)
        // Keep the entire first fog interval on both sides of the skyline.
        // A jittered start can skip most of a thin band on steep sky rays.
        if (!fogLayer)
#endif
        {
            t += max(dt, (tEnd - t) / float(max(budget - reserve, 1))) * jitter;
        }
        // Ambient occlusion varies slowly: refreshed every `aoEvery` lit
        // samples once the view is mostly occluded (and on secondary rays).
        float tauTop = 0.0, tauBot = 0.0;
        int aoTick = 0;
        // Local fog: its light (sun through the clouds above, sky / ground
        // occlusion) changes over hundreds of metres, while the band is
        // stepped every ~20 m over kilometres of the map box. Every fog
        // sample ran the full 7-tap light march and 2 AO taps through the
        // storm clouds: ~80-100 ms of a RayFusion frame (2026-10-15, storm
        // scene, post-rain mist). The light is reused within fogReuseM.
        vec3 fogLitAt = vec3(0.0);
        float fogLitTau = 0.0;
        bool fogLitValid = false;
#ifdef CLOUD_REUSE_FAR_SUN
        // One previous sample, local to this ray and this layer interval.
        // The three near taps (0..280 m) still resolve the local silhouette.
        bool farSunValid = false;
        float farSunT = 0.0;
        float farSunTau = 0.0;
#endif
#ifdef CLOUD_FOG_TERRAIN
        float terrainLight = 1.0;
        vec3 fogFlash = vec3(0.0);
#endif
        while (t < tEnd && budget > reserve) {
#ifdef CLOUD_REUSE_FAR_SUN
            // Consume the entry even when this step skips empty space.
            bool adjacentSun = farSunValid && t - farSunT <= 64.0;
            farSunValid = false;
#endif
            int remaining = budget - reserve;
            --budget;
            dt = baseDt * (1.0 + t / growth);
            float completionStep = (tEnd - t) / float(remaining);
            vec3 p = o + d * t;
            if (cloudLayerMajorant(li, p) <= 0.0) {
                // Only this segment is certified empty by the neighbourhood
                // majorant. A distance-grown dt can exceed it and erase the
                // next cloud along straight map-tile boundaries.
                float safeSkip = min(cloudSegmentLen(p, d), tEnd - t);
                if (completionStep <= safeSkip) {
                    t += safeSkip;
                    continue;
                }
                // At the budget tail use a coarse density sample instead of
                // applying the empty-region proof beyond its valid support.
                dt = max(dt, completionStep);
                p = o + d * min(t + completionStep * 0.5, tEnd);
            }
#if defined(CLOUD_SCENE_FOG_MIDPOINT) || defined(CLOUD_STABLE_SKY)
            if (fogLayer) {
                float span = min(max(dt, completionStep), tEnd - t);
                p = o + d * (t + 0.5 * span);
            }
#endif
            float alt = cloudAltitude(p);
            // Detailed evaluation already rejects empty base shape before
            // erosion. Avoid solving all storm cells twice at the same point.
            // Detail erosion only shapes edges the viewer can still see: once
            // T is small the rest of the pixel cannot show it (Nubis LOD).
            bool wantDetail = !secondary && T > 0.28;
#ifdef CLOUD_STABLE_SKY
            // Fade erosion as a cloud-target pixel grows past the authored
            // detail scale. Preserve macro density, fog and the SDF shell.
            float footprint = 2.0 * worldData.camPos.w * t / max(float(worldData.info.y), 1.0);
            float farLod = (fogLayer || column || cloudShellActive() || L.d.z > 0.5) ? 0.0 :
                           smoothstep(0.6, 1.4, footprint * L.c.y);
            wantDetail = wantDetail && farLod < 1.0;
#endif
            float cheap;
            cloudVolumeLastSdf = 1e6;
            float sigma = cloudLayerDensityResolved(li, p, alt, wantDetail, cheap);
#ifdef CLOUD_STABLE_SKY
            if (wantDetail && cloudVolumeLastSdf >= 0.0) sigma = mix(sigma, cheap, farLod);
#endif
            if (cheap <= 0.0) {
                float skip = max(dt, completionStep);
                // Inside a cell volume's box the signed distance proves the
                // way empty (minus the detail dent and a voxel of filtering).
                // Column intervals only: a layer interval also holds the
                // layer's own cloud, which the distance knows nothing about.
                if (li == 3 && cloudVolumeLastSdf < 1e5) {
                    float voxel = max(cloudParams.layers[3].a.y, cloudParams.volumeSlots[0].b.x) /
                                  max(cloudParams.volume.y, 1.0);
                    skip = max(skip, cloudVolumeLastSdf - kCloudVolumeDentMaxM - voxel);
                }
                t += min(skip, tEnd - t);
                continue;
            }
            // The light march below overwrites it: keep this sample's own.
            float volSdf = cloudVolumeLastSdf;
            // Inside cloud: finer steps (vertical structure), >= 25 m.
            // Deep in (low T) the remaining samples matter little: longer
            // steps, the integration below is energy-conserving per step.
            float deepGrow = 1.0 + 2.5 * (1.0 - smoothstep(0.05, 0.45, T));
            if (secondary) deepGrow *= 2.0;
            // Fog is a smooth medium: no in-cloud refinement.
            float stepLen = fogLayer ? min(max(dt * deepGrow, completionStep), tEnd - t)
                                     : min(max(max(dt * 0.6 * deepGrow, 48.0), completionStep), tEnd - t);
            if (sigma > 0.0) {
                if (Es.r < 0.0) Es = cloudSunIrradiance(p, sunDir);
                // Light march: 6 samples doubling from 40 m (2.5 km), detail
                // in the first 3 -- the gaps between turrets are tens of
                // metres, a thickness-relative first step jumped over them --
                // plus one far base-shape sample for the rest of a tall tower.
                // LOD: 6 taps while the sample is clearly visible, fewer as T
                // falls (secondary: 2). The last tap stretches to the same
                // 2520 m, so the total path is unchanged -- only resolution.
                float tau = 0.0;
#ifdef CLOUD_B1_RIM
                float rimTauNear = 0.0;
#endif
                bool fogReuse = fogLayer && fogLitValid &&
                                distance(p, fogLitAt) < max(150.0, 0.05 * t);
                if (fogReuse) {
                    tau = fogLitTau;
                } else if (sunUp) {
                    int lightTaps = secondary ? 2 : (T > 0.45 ? 4 : (T > 0.18 ? 2 : 1));
                    // Fog: DETERMINISTIC taps, base shape only. A low sun's
                    // path runs kilometres through the band (tau ~ 7), so
                    // exp(-tau) of a randomly placed tap swung from dark to
                    // fully lit: bright speckles on sunlit fog, frozen in
                    // RayFusion's opaque-pixel pass, which has no temporal
                    // history (2026-10-15). The fog is smooth: midpoint
                    // quadrature has nothing to alias.
                    bool lightDetail = !secondary && T > 0.55 && !fogLayer;
                    float lt = 0.0;
#ifdef CLOUD_STABLE_SKY
                    lightDetail = lightDetail && farLod < 1.0;
#endif
#ifdef CLOUD_REUSE_FAR_SUN
                    // Only the six-tap layout has a matching far quadrature.
                    bool shareTail = lightDetail && lightTaps == 6;
                    bool reuseTail = shareTail && adjacentSun;
                    float nearTau = 0.0;
#endif
                    for (int j = 0; j < lightTaps; ++j) {
#ifdef CLOUD_REUSE_FAR_SUN
                        if (j == 3 && shareTail) {
                            nearTau = tau;
                            if (reuseTail) break;
                        }
#endif
                        float seg = (j == lightTaps - 1) ? 2520.0 - lt : 40.0 * pow(2.0, float(j));
                        // Stratify the existing light samples to soften fixed
                        // quadrature bands without adding another shaft march.
#ifdef CLOUD_STABLE_SKY
                        const float lj = 0.5;
#else
                        float lj = fogLayer ? 0.5 : mix(0.2, 0.8, cloudRand(rng));
#endif
                        vec3 q = p + sunDir * (lt + seg * lj);
                        float dTap = cloudDensity(q, lightDetail && j < 2 && j < lightTaps - 1) * seg;
                        tau += dTap;
#ifdef CLOUD_B1_RIM
                        if (j < 3) rimTauNear += dTap;
#endif
                        lt += seg;
                        if (tau > 4.0) break;
                    }
#ifdef CLOUD_REUSE_FAR_SUN
                    if (reuseTail) {
                        tau += farSunTau;
                    } else
#endif
                    if (tau <= 3.0 && T > 0.18) {
                        vec3 q = p + sunDir * (lt + 1500.0);
                        tau += cloudDensity(q, false) * 3000.0;
#ifdef CLOUD_REUSE_FAR_SUN
                        if (shareTail) {
                            farSunTau = max(0.0, tau - nearTau);
                            farSunT = t;
                            farSunValid = true;
                        }
#endif
                    }
                }
                float h = clamp((alt - L.a.x) / thick, 0.0, 1.0);
                // Sky ambient, occluded by the cloud above / below (two cheap
                // base-shape samples). Without this the ambient term is the
                // same at every depth and a thick cloud reads as flat white.
                vec3 upN = normalize(p - cloudPlanetCenter());
                float dTop = thick * (1.0 - h), dBot = thick * h;
                if (L.d.z > 0.5) {
                    dTop = max(L.g.x + L.g.y - alt, 0.0);
                    dBot = max(alt - L.g.x, 0.0);
                }
                // The column crosses every layer: occlusion from all of them,
                // over the column's own span -- also for a column sample met
                // inside a layer's interval. Measured over the layer alone,
                // the part of a tower inside the low layer saw nothing of
                // the tower above it and was drawn as a bright white skirt
                // with a hard line at the layer top.
                bool inColumn = column ||
                                (cloudShellActive() && cloudStormCellAt(p).r > 0.2);
                if (inColumn) {
                    CloudLayerG S = cloudParams.layers[3];
                    // One tap each way; capped so a single dense tap kilometres
                    // up does not black out the tower's sunlit flank.
                    dTop = min(max(S.a.x + S.a.y * cloudParams.storms2.y - alt, 0.0), 3000.0);
                    dBot = min(max(alt - S.a.x, 0.0), 3000.0);
                }
                // Fog: the sky light comes through the clouds above it, not
                // through the fog band: one tap up to the lowest cloud base.
                if (fogLayer) {
                    dTop = clamp(2.0 * (cloudParams.layers[0].a.x - alt) + 400.0, 400.0, 1500.0);
                    dBot = min(max(p.y - cloudFogMapAt(p).w, 0.0), 200.0);
                }
                bool allLayers = L.d.z > 0.5 || inColumn || fogLayer;
                int aoEvery = secondary ? 4 : (T > 0.25 ? 1 : 2);
                // Sky share of the hemisphere the sample faces, and how open
                // its surface is (1 = no crevice). Layers start evenly split.
                float skyShare = 0.5, openness = 1.0;
                // Sky radiance seen by this sample: the hemisphere mean, or
                // where the surface's facing is known, half of it from the
                // sky around its normal. A shadowed wall faces AWAY from the
                // sun and sees the darker sky behind the viewer, not the bright
                // sun-side horizon the mean includes (the backlit towers read
                // as pale as the sky behind them, 2026-10-14).
                vec3 skyAmb = ambTop;
#ifdef CLOUD_B1_RIM
                // Sun-side vs anti-sun-side hemisphere split (zero extra LUT reads).
                if (!fogLayer) {
                    float sunSideMix = smoothstep(-0.35, 0.35, mu);
                    skyAmb = mix(ambAntiSun, ambSunSide, sunSideMix);
                }
#endif
                if (volSdf < 0.0) {
                    // Inside a cell volume the signed distance IS the depth
                    // the sky light diffuses through, from every side. The
                    // vertical taps made a tower's side wall dark: the tower
                    // above it hid the zenith, although the wall sees the
                    // sky sideways -- every bubble waist went navy.
                    tauTop = tauBot = cloudParams.layers[3].b.x * (-volSdf) * 1.5;
                    // Near the surface the facing decides it: a crown sees the
                    // sky, an overhang the ground, a crevice between bubbles
                    // little of either. Dense cloud is opaque within metres,
                    // so the shadowed side is drawn by this term alone; as a
                    // flat half-sky colour it had no relief at all. Primary
                    // rays while visible: 6 atlas reads, refreshed per sample.
                    if (!secondary && T > 0.15 && volSdf > -400.0) {
                        vec3 nV = cloudVolumeNormal(p, 120.0);
                        skyShare = 0.5 + 0.5 * dot(nV, upN);
                        openness = cloudVolumeOpenness(p, nV, volSdf);
                        vec3 nSky = nV - upN * min(dot(nV, upN), 0.0) + upN * 0.2;
                        skyAmb = 0.5 * (ambTop + cloudSkyAmbient(normalize(nSky)));
                    }
                } else if (volSdf < 1e5 && !column) {
                    // Layer cloud beside a volume (inside its box): only the
                    // layer itself occludes the vertical taps. With the
                    // volume in them a tap 1.5 km up landed in the tower
                    // (sigma x 3 km ~ 800), the sky light died and the deck
                    // around every storm was drawn in ground brown -- a dark
                    // band at the deck top. The tower's share of the sky
                    // instead falls with the distance to it.
                    if (aoTick++ % aoEvery == 0) {
                        vec3 qt = p + upN * (dTop * 0.5), qb = p - upN * (dBot * 0.5);
                        float unused;
                        tauTop = cloudLayerOwnDensity(li, qt, cloudAltitude(qt), false, unused) * dTop;
                        tauBot = cloudLayerOwnDensity(li, qb, cloudAltitude(qb), false, unused) * dBot;
                    }
                    openness = 1.0 - 0.35 * (1.0 - smoothstep(0.0, 3000.0, volSdf));
                } else if (fogReuse) {
                    // tauTop / tauBot of the sample the light was taken at.
                } else if (aoTick++ % aoEvery == 0) {
                    vec3 qt = p + upN * (dTop * 0.5), qb = p - upN * (dBot * 0.5);
                    tauTop = (allLayers ? cloudDensity(qt, false) :
                              cloudLayerDensity(li, qt, cloudAltitude(qt), false)) * dTop;
                    tauBot = (allLayers ? cloudDensity(qb, false) :
                              cloudLayerDensity(li, qb, cloudAltitude(qb), false)) * dBot;
                    if (fogLayer) {
                        // Fog barely absorbs: its own depth REDISTRIBUTES the
                        // sky light, it does not remove it. Counted as an
                        // occluder it held unlit fog at ~0.4 x the sky -- as
                        // dark as the terrain inside it, which then stayed
                        // readable through the fog (2026-10-15). Only the
                        // clouds above / below occlude the fog's ambient.
                        float unusedFog;
                        tauTop = max(tauTop - cloudFogDensity(qt, false, unusedFog) * dTop, 0.0);
                        tauBot = max(tauBot - cloudFogDensity(qb, false, unusedFog) * dBot, 0.0);
                    }
                }
                if (fogLayer && !fogReuse) {
#ifdef CLOUD_FOG_TERRAIN
                    // Rain between the fog and cloud base also shadows the
                    // sunlight. Sample the mean shaft, never individual drops.
                    if (sunUp && cloudParams.precip.x > 0.0 && cloudParams.precip.y > 0.0) {
                        float path = clamp((cloudParams.layers[0].a.x - alt) /
                                           max(sunDir.y, 0.05), 0.0, kPrecipMaxDist);
                        float unusedForward;
                        tau += path * cloudPrecipDensityLod(
                            p + sunDir * (0.5 * path), 0.0, unusedForward);
                    }
                    if (sunUp) terrainLight = fogTerrainSun(p, sunDir);
#endif
                    fogLitAt = p;
                    fogLitTau = tau;
                    fogLitValid = true;
                }
                // Infer a weak facing cue from the two existing optical depths.
                // Open crowns see more sky, sheltered bases more ground.
                // Keep SDF normals authoritative and leave fog unchanged.
                if (!fogLayer && volSdf >= 0.0) {
                    float facing = (tauBot - tauTop) / (2.0 + tauTop + tauBot);
                    skyShare += 0.16 * facing;
                }
                // The ground under this cloud sits in the cloud's own shadow:
                // approximate by the sun transmittance of this column.
                // The base sees a wide patch of ground, most of it outside
                // this cloud's shadow: floor of 0.35 on the shadowing.
                vec3 below = ambBottom + groundSun * (0.35 + 0.65 * exp(-tau));
#ifdef CLOUD_FOG_TERRAIN
                // The ground immediately below local fog shares its shadow.
                if (fogLayer) below = ambBottom + groundSun * terrainLight * exp(-tau);
#endif
                // Occlusion of the ambient by diffusion, not Beer: light
                // multiply-scattered through a thick cloud falls ~1/(1+k tau)
                // (k ~ 0.75 (1 - g)), so a tower's interior is dim grey, not
                // the exp(-tau) = 0 that left only the zenith colour.
                vec3 amb = openness * (skyShare * skyAmb / (1.0 + 0.2 * tauTop) +
                                       (1.0 - skyShare) * below / (1.0 + 0.2 * tauBot));
                vec3 S = vec3(0.0);
                float a = 1.0, b = 1.0;
                float meanAlbedo = dot(L.e.rgb, vec3(1.0 / 3.0));
                // What a crevice sees instead of the sky is the cloud around
                // it: grey interreflection, brighter where the sun reaches.
                // Keeps shadowed relief neutral grey rather than sky-blue.
                amb += (1.0 - openness) * Es * pIso * 0.3 * meanAlbedo *
                       (0.2 + 0.8 * exp(-0.125 * tau));
                for (int oc = 0; oc < CLOUD_MS_OCTAVES; ++oc) {
                    S += a * Es * exp(-tau * b) * ph[oc];
                    a *= CLOUD_MS_A * meanAlbedo;
                    b *= CLOUD_MS_B;
                }
                // Diffusion tail of the sun light (Faz 3e): the octaves above
                // are exp(-tau/8) at best and die inside a cumulonimbus; real
                // multiple scattering carries sunlight through it as
                // ~1/(1 + k tau). Weighted in only where the octaves have
                // faded, so thin cloud is unchanged.
                S += Es * pIso * CLOUD_DIFF_AMP * (1.0 - exp(-0.125 * tau)) /
                     (1.0 + CLOUD_DIFF_K * tau) * meanAlbedo * meanAlbedo * meanAlbedo;
                // "Powder" (Schneider 2015): thin sunward edges have little
                // in-scattered light yet, so crevices and turret rims darken
                // and towers separate. Faded toward the sun (silver lining).
                float powder = 1.0 - exp(-sigma * CLOUD_POWDER_K);
#ifdef CLOUD_B1_RIM
                // Rim term from near sun optical depth (j < 3). Lifts sunlit
                // turret edges while relaxing powder on the same band so the
                // two effects never double-darken.
                float rimMask = exp(-rimTauNear * 0.65) * (1.0 - exp(-sigma * 60.0)) *
                                smoothstep(-0.1, 0.75, mu);
                float powderWeight = CLOUD_POWDER_AMP * (0.5 - 0.5 * mu) * (1.0 - 0.7 * rimMask);
                S *= mix(1.0, powder, powderWeight);
                S += Es * pIso * (0.45 * rimMask * meanAlbedo);
#else
                S *= mix(1.0, powder, CLOUD_POWDER_AMP * (0.5 - 0.5 * mu));
#endif
#ifdef CLOUD_FOG_TERRAIN
                if (fogLayer) {
                    // Use the same local illumination on both sides of the
                    // skyline. Sky and ground already supply diffuse fill;
                    // cloud silver lining and diffusion would add it again.
                    S = Es * (full * exp(-tau) * terrainLight);
                }
#endif
                // Ambient: sky radiance scattered isotropically, dimmed by
                // the cloud above/below (cheap: height gradient).
                S += amb;
                S = S * L.e.rgb + L.f.rgb;
                vec3 flash;
#ifdef CLOUD_FOG_TERRAIN
                if (fogLayer) {
                    if (!fogReuse && any(greaterThan(lightningActivity, vec4(0.0)))) {
                        fogFlash = rasterFlashScatter(p, lightningActivity) * L.e.rgb;
                    }
                    flash = fogFlash;
                } else
#endif
                {
                    flash = cloudLightningSource(p, lightningActivity, !secondary);
                }
                // Energy-conserving integration over the step (Hillaire 2016).
                float Ts = exp(-sigma * stepLen);
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
                cloudFlashInscatter += T * flash * (1.0 - Ts);
#else
                S += flash;
#endif
                inscatter += T * S * (1.0 - Ts);
                depthSum += t * T * (1.0 - Ts);
#ifdef CLOUD_STABLE_SKY
                if (!fogLayer) upperDepth += vec2(t, 1.0) * (T * (1.0 - Ts));
#endif
                depthW += T * (1.0 - Ts);
                T *= Ts;
                if (T < cutoff) { T = 0.0; break; }
            }
            t += stepLen;
        }
#ifdef CLOUD_FOG_TERRAIN
        if (k == 0 && fogLayer && iv[k].x <= cloudNearPrecipRange()) {
            frontFog = vec4(inscatter, T);
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
            frontFogFlash = cloudFlashInscatter;
#endif
        }
#endif
        if (T <= 0.0) break;
    }
    if (depthW > 1e-4) {
        depth = depthSum / depthW;
        vec3 Tap = cloudAerialTransmittance(o, d, depth);
        vec3 air = cloudAerialSky(d) * (vec3(1.0) - Tap);
        inscatter = inscatter * Tap + air * (1.0 - T);
#ifdef CLOUD_FOG_TERRAIN
        frontFog.rgb = frontFog.rgb * Tap + air * (1.0 - frontFog.a);
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
        frontFogFlash *= Tap;
#endif
#endif
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
        cloudFlashInscatter *= Tap;
#endif
    }
    cloudCirrus(o, d, tLimit, sunDir, mu, ambTop, inscatter, T);
#ifdef CLOUD_STABLE_SKY
    // A nearby veil must not drag distant cloud edges at its wind parallax.
    // Preserve the combined optical depth for aerial lighting above. Only
    // steer the history lookup when a visible cloud contributes to this ray.
    if (upperDepth.y > 0.001) {
        float visible = smoothstep(0.001, 0.04, upperDepth.y);
        depth = mix(depth, upperDepth.x / upperDepth.y, visible);
    }
#endif
    cloudPrecipMarch(o, d, tLimit, steps, seed, inscatter, T, depth);
}

void cloudMarch(vec3 o, vec3 d, int steps, uint seed,
                out vec3 inscatter, out float T, out float depth) {
    cloudMarchLimited(o, d, CLOUD_RT_MAX_DIST, steps, seed, inscatter, T, depth);
}

// Precipitation shafts in front of the clouds (§3.1): the part of the ray
// under layer 0's base, within kPrecipMaxDist. Light = sun through the cloud
// column above (cheap base-shape optical depth) with a mild forward lobe for
// rain, isotropic snow, plus the sky / ground ambient the base lets through.
// Shafts hang below the base: seen from below they are in front of the
// cloud they fall from, from above behind it. Every ray that carries clouds
// gets the shafts: sky rays (miss shader, RayFusion sky layer) and finite
// segments in front of a surface (cloud_hit_segment RT, cloud_scene.comp
// RayFusion), so a shaft hangs in front of a mountain and ends on it.
void cloudPrecipMarch(vec3 o, vec3 d, float tLimit, int steps, uint seed, inout vec3 inscatter, inout float T,
                      inout float depth) {
    if (cloudParams.precip.x <= 0.0 || cloudParams.precip.y <= 0.0) return;
    CloudLayerG L = cloudParams.layers[0];
    if (L.b.w < 0.5) return;
    float R = cloudParams.wind.z;
    float tEnd = min(kPrecipMaxDist, tLimit);
    float t0 = 0.0;
    // A ray that met a surface ends the shaft there (terrain, even below
    // y = 0). A ray that met NOTHING ends at the implied scene ground (altitude
    // offset), not sea level; a camera under it (no terrain, y < 0) starts
    // where the ray climbs out -- looking down it sees no rain instead of
    // 40 km of it.
    if (tLimit >= CLOUD_RT_MAX_DIST * 0.999) {
        vec2 g = cloudSphere(o, d, R + cloudParams.wind.w);
        if (cloudAltitude(o) < cloudParams.wind.w) {
            if (g.x > g.y || g.y <= 0.0) return;
            t0 = g.y;
        } else if (g.x <= g.y && g.x > 0.0) {
            tEnd = min(tEnd, g.x);
        }
    }
    vec2 b = cloudSphere(o, d, R + L.a.x);
    bool fromAbove = cloudAltitude(o) >= L.a.x;
    // From above the curtain lies behind the cloud: an opaque cloud hides it.
    if (fromAbove && T < 0.01) return;
    if (fromAbove) {           // above the base: enter at it
        if (b.x > b.y || b.x <= 0.0) return;
        t0 = b.x;
        tEnd = min(tEnd, b.y);
    } else if (b.x <= b.y && b.y > 0.0) {
        tEnd = min(tEnd, b.y);                 // below: leave through it
    }
    // A camera ray's first metres belong to the near drops (near_precip.glsl):
    // their mean coverage IS this curtain's optical depth there, so the
    // curtain starts where they end -- counted once.
    if (cloudMarchLod == 0 && !fromAbove) t0 = max(t0, cloudNearPrecipRange());
    if (tEnd <= t0) return;
#ifdef CLOUD_FOG_TERRAIN
    // From below the curtain is composited behind the camera-side fog
    // (frontFog.a); behind an opaque bank it adds < 1 %: skip the march.
    if (!fromAbove && frontFog.a < 0.01) return;
#endif

    uint rng = cloudSeed(seed ^ 0x2c1b3c6du, o + d * 3.0);
    vec3 sunDir = normalize(worldData.w.sunDir);
    float mu = dot(d, sunDir);
    // Phase per sample from the form mix: isotropic snow .. half forward lobe
    // (rain, hail).
    float pIso = 1.0 / (4.0 * CLOUD_PI);
    float pFwd = cloudPhaseHG(0.6, mu);
    vec3 ambTop = cloudSkyAmbient(normalize(vec3(0.0, 1.0, 0.0) + d * 0.2));
    vec3 Es = vec3(-1.0);
    bool secondary = cloudMarchLod != 0;
    // Cost (2026-10-13, storm scene with stratiform rain everywhere): the
    // curtain took RT from 400 to 1600 ms per sample. Secondary rays (every
    // bounce segment) only carry the curtain into indirect light: 8 samples,
    // no streaks, one sun estimate. Camera rays: at most 48 samples with
    // deterministic quadrature (opaque raster pixels have no such history), and no
    // more than one per ~80 m of
    // the segment -- the shafts' finest structure is the ~110 m streak
    // octave, and a camera -> ground segment of 200 m took the same 48 heavy
    // samples as a 40 km sky ray (2026-10-14, storm scene at 178 mm/h:
    // the curtain was ~210 of 340 ms per RayFusion frame).
    float len = tEnd - t0;
#ifdef CLOUD_PRECIP_SHORT_SEGMENT
    // Raster opaque pixels (cloud_scene.comp): a camera -> ground segment
    // shorter than ~600 m lies where `detail` is 0 (smoothstep from 240 m),
    // so the curtain there is the smooth shaft envelope; the 6-sample floor
    // re-evaluated it six times per anchor (2026-12-15: ~2.7 ms of rain at
    // 720p, RoadValley 48.6 mm/h). One sample per 80 m, at least 2.
    // Under 200 m the envelope is linear along the ray: its midpoint is enough.
    int minSamples = len < 200.0 ? 1 : (len < 600.0 ? 2 : 6);
#else
    int minSamples = 6;
#endif
#ifdef CLOUD_PRECIP_SHORT_SEGMENT
    float spacing = len < 200.0 ? 200.0 : 80.0;
#else
    const float spacing = 80.0;
#endif
    int n = secondary ? 8 : clamp(int(ceil(len / spacing)), minSamples, clamp(steps / 3, 16, 48));
    // Lit cloud bases light the curtain during a flash.
    vec4 flashActivity = cloudFlashAny() ? cloudLightningActivities() : vec4(0.0);
    bool flashOn = any(greaterThan(flashActivity, vec4(0.0)));
    // The sun's optical depth through the column above changes slowly along
    // the ray: one estimate serves every sample within `refresh` metres (the
    // per-sample 4-step march was the most expensive part of the curtain).
    // Far shafts (dt > 400 m) are a veil: 2 steps.
    float shade = 1.0;
    vec3 shadeAt = vec3(0.0);
    bool shadeValid = false;
    // Stable camera quadrature; secondary rays retain stochastic sample points.
    float jitter = secondary ? cloudRand(rng) : 0.5;
    vec3 pin = vec3(0.0);
#ifdef CLOUD_FOG_TERRAIN
    vec3 shaftFlash = vec3(0.0);
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
    vec3 rainFlash = vec3(0.0);
#endif
#endif
#ifdef CLOUD_FOG_TERRAIN
    // The camera's own shade is measured once per cloud update with 48 steps
    // (nearStateCompute). It serves the samples within the same refresh radius
    // as any other estimate; otherwise every pixel marches the storm above.
    if (!secondary && !fromAbove && cloudParams.nearState.state[0].x > 0.0) {
        shade = cloudParams.nearState.state[0].w;
        shadeAt = o;
        shadeValid = true;
        if (flashOn) shaftFlash = rasterFlashScatter(o + d * min(t0 + 0.5 * len, 125.0), flashActivity);
    }
#endif
    float pT = 1.0, dSum = 0.0, dW = 0.0;
    for (int i = 0; i < n; ++i) {
        // Randomize the sample, never the interval boundaries: the old
        // shifted boundaries omitted the first len*(jitter/n)^2 metres.
        float u0 = float(i) / float(n);
        float u1 = float(i + 1) / float(n);
        float ta = t0 + len * u0 * u0;
        float tb = t0 + len * u1 * u1;
        float dt = tb - ta;
        if (dt <= 0.0) continue;
        float sampleDistance = mix(ta, tb, jitter);
        vec3 p = o + d * sampleDistance;
        // Far sky segments average unresolved streaks into their mean veil.
        float forward;
        // Inside a shaft its fine modulation must not become a noisy screen
        // veil. Near individual particles already supply resolved detail;
        // the curtain keeps its mean extinction and gains structure gradually.
        float detail = secondary ? 0.0 :
            (1.0 - smoothstep(120.0, 600.0, dt)) *
            smoothstep(240.0, 1200.0, sampleDistance);
        float sigma = cloudPrecipDensityLod(p, detail, forward);
        if (sigma <= 0.0) continue;
        float ph = mix(pIso, pFwd, forward);
        if (Es.r < 0.0) Es = cloudSunIrradiance(p, sunDir);
        bool far = dt > 400.0;
        // The shade is the cloud SHADOW on the shaft: it changes over
        // hundreds of metres, so it is refreshed by distance, not per sample
        // (every 2nd sample x every cloud interval x 4 steps was hundreds of
        // density evaluations per pixel). Secondary rays: one estimate.
        // 0.4 t: on a 40 km sky ray (quadratic spacing) a 0.15 t radius
        // re-marched nearly every far sample.
        float refresh = max(250.0, 0.4 * ta);
        if (!shadeValid || (!secondary && distance(p, shadeAt) > refresh)) {
#ifdef CLOUD_SHARE_SHAFT_SUN
            bool eligible = useSunShare && !shadeValid && !secondary && !far &&
                            !flashOn && !fromAbove && sampleDistance <= 80.0;
            vec3 delta = p - rainSun.xyz;
            if (eligible && rainSun.w >= 0.0 && dot(delta, delta) <= 8.0 * 8.0) {
                shade = rainSun.w;
                reusedSun = true;
            } else {
                float tauSun = cloudOpticalDepth(p, sunDir, CLOUD_RT_MAX_DIST,
                                                 (secondary || far) ? 2 : 4, jitter, false);
                shade = exp(-tauSun);
                if (eligible) rainSun = vec4(p, shade);
            }
#else
            float tauSun = cloudOpticalDepth(p, sunDir, CLOUD_RT_MAX_DIST,
                                             (secondary || far) ? 2 : 4, jitter, false);
            shade = exp(-tauSun);
#endif
#ifdef CLOUD_FOG_TERRAIN
            if (flashOn) shaftFlash = rasterFlashScatter(p, flashActivity);
#endif
            shadeAt = p;
            shadeValid = true;
        }
        // Under a cloud the sky above is mostly blocked (scaled with the sun
        // shade as a proxy); ~0.125 of it comes back off the ground.
        vec3 S = Es * shade * ph + ambTop * (0.275 + 0.35 * shade);
        float Ts = exp(-sigma * dt);
#ifdef CLOUD_FOG_TERRAIN
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
        // Keep transient shaft light out of the sky's temporal history.
        rainFlash += pT * shaftFlash * 0.95 * (1.0 - Ts);
#else
        S += shaftFlash;
#endif
#else
        if (flashOn) S += cloudFlashMediumLight(p, flashActivity) * (1.0 / (4.0 * CLOUD_PI));
#endif
        pin += pT * S * 0.95 * (1.0 - Ts);
        dSum += sampleDistance * pT * (1.0 - Ts);
        dW += pT * (1.0 - Ts);
        pT *= Ts;
        if (pT < 0.01) break;
    }
    if (dW <= 1e-4) return;
    float pd = dSum / dW;
    vec3 Tap = cloudAerialTransmittance(o, d, pd);
    pin = pin * Tap + cloudAerialSky(d) * (vec3(1.0) - Tap) * (1.0 - pT);
    // From below the shaft is in front of the cloud; from above, behind it.
    if (fromAbove) inscatter += T * pin;
#ifdef CLOUD_FOG_TERRAIN
    // Insert rain between near fog and upper clouds. The original integral
    // already includes frontFog, so only the remainder receives pT.
    else inscatter = frontFog.rgb + frontFog.a * pin + pT * (inscatter - frontFog.rgb);
#else
    else inscatter = pin + pT * inscatter;
#endif
#ifdef CLOUD_SEPARATE_FLASH_HISTORY
#ifdef CLOUD_FOG_TERRAIN
    rainFlash *= Tap;
    if (fromAbove) {
        cloudFlashInscatter += T * rainFlash;
    } else {
        cloudFlashInscatter = frontFogFlash + frontFog.a * rainFlash +
                              pT * (cloudFlashInscatter - frontFogFlash);
    }
#else
    if (!fromAbove) {
        cloudFlashInscatter *= pT;
    }
#endif
#endif
    T *= pT;
    if (depth < 0.0 || pd < depth) depth = pd;
}

// One path-traced estimate of the clouds along a ray that left the scene
// (REFERENCE mode, quality.rt_reference_path_trace).
//   inscatter = light scattered toward the viewer by the clouds (aerial
//               perspective applied), T = cloud transmittance (multiplies
//               the sky behind), depth = first-collision distance (-1 none).
void cloudRenderLimited(vec3 o, vec3 d, float tLimit, bool cameraRay, uint seed,
                 out vec3 inscatter, out float T, out float depth) {
    if (!cloudRtReference()) {
        // Secondary rays: half the steps (reflections, sky light on the ground).
        int steps = cloudRtSteps();
        cloudMarchLod = cameraRay ? 0 : 1;
        cloudMarchLimited(o, d, tLimit, cameraRay ? steps : max(16, steps / 2),
                          seed, inscatter, T, depth);
        cloudMarchLod = 0;
        return;
    }
    uint rng = cloudSeed(seed, o + d);
    vec4 lightningActivity = cloudLightningActivities();
    inscatter = vec3(0.0);
    depth = -1.0;
    T = cloudTransmittance(o, d, tLimit, rng);

    // Secondary rays: capped walk until the cloud-aware sky panorama (3c)
    // replaces it; quality.rt_secondary_full_march lifts the cap. The cap is
    // a named bias: fewer orders of scattering = darker clouds seen in
    // reflections and in the sky light reaching the ground.
    int maxB = cloudRtMaxBounces();
    if (!cameraRay && !cloudRtSecondaryFull()) maxB = min(maxB, 3);

    vec3 sunDir = normalize(worldData.w.sunDir);
    vec3 pos = o;
    vec3 dir = d;
    vec3 thr = vec3(1.0);
    for (int b = 0; b < maxB; ++b) {
        float t;
        int li;
        if (!cloudFreeFlight(pos, dir, b == 0 ? tLimit : CLOUD_RT_MAX_DIST, rng, t, li)) {
            // Escaped after scattering: the sky it sees lights the cloud.
            if (b > 0 && t >= 0.0) inscatter += thr * cloudSkyAmbient(dir);
            break;
        }
        pos += dir * t;
        if (b == 0) depth = t;
        // Emission is a source per optical-depth event; absorption reduces
        // the scattering throughput before both NEE and continuation.
        inscatter += thr * (cloudParams.layers[li].f.rgb +
                           cloudLightningSource(pos, lightningActivity, true));
        thr *= cloudParams.layers[li].e.rgb;
        if (max(thr.r, max(thr.g, thr.b)) <= 0.0) break;
        float dUm = cloudParams.layers[li].b.y;
        // Sun NEE (single-scattering albedo of water droplets ~1 in the visible).
        vec3 Es = cloudSunIrradiance(pos, sunDir);
        if (max(Es.r, max(Es.g, Es.b)) > 0.0) {
            float Ts = cloudTransmittance(pos, sunDir, CLOUD_RT_MAX_DIST, rng);
            inscatter += thr * Es * Ts * cloudLayerPhase(li, dUm, dot(dir, sunDir));
        }
        float w;
        dir = cloudSamplePhase(li, dUm, dir, rng, w);
        thr *= w;
        if (b >= 3) {
            float q = clamp(max(thr.r, max(thr.g, thr.b)), 0.05, 1.0);
            if (cloudRand(rng) > q) break;
            thr /= q;
        }
    }
    if (depth > 0.0) {
        // Haze between the viewer and the cloud: the transmittance ratio dims
        // the cloud, and the sky's own in-scatter (no sun disk) fills in the
        // part of the view the cloud covers.
        vec3 Tap = cloudAerialTransmittance(o, d, depth);
        inscatter = inscatter * Tap + cloudAerialSky(d) * (vec3(1.0) - Tap) * (1.0 - T);
    }
    // Cirrus uses the same bounded thin-sheet model in both renderer modes.
    // It is not part of the liquid-cloud random walk. Previously selecting
    // reference transport omitted this existing authored layer altogether.
    if (cloudParams.cirrus.x >= 0.5 && cloudParams.cirrus.w > 0.0) {
        vec3 horiz = normalize(vec3(d.x, 0.08, d.z) + vec3(1e-4, 0.0, 0.0));
        vec3 ambTop = 0.5 *
            (cloudSkyAmbient(normalize(vec3(0.0, 1.0, 0.0) + d * 0.2)) +
             cloudSkyAmbient(horiz));
        cloudCirrus(o, d, tLimit, sunDir, dot(d, sunDir), ambTop, inscatter, T);
    }
    // The authored curtain remains the same bounded approximation when the
    // liquid-cloud reference transport is selected.
    cloudPrecipMarch(o, d, tLimit, cloudRtSteps(), seed, inscatter, T, depth);
}

void cloudRender(vec3 o, vec3 d, bool cameraRay, uint seed,
                 out vec3 inscatter, out float T, out float depth) {
    cloudRenderLimited(o, d, CLOUD_RT_MAX_DIST, cameraRay, seed, inscatter, T, depth);
}

#endif // CLOUD_RT_LIGHTING

#endif // CLOUD_RT_GLSL
