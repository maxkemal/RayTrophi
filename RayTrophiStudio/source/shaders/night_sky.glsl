// Moon disc, stars and Milky Way of the physical sky. Shared by rt_sky.glsl
// (Vulkan RT) and material_preview_sky.frag (RayFusion).
//
// Only the sharp part lives here and only camera rays draw it. The smooth part
// (moonlit air, airglow) is in the sky-view LUT, so ambient, clouds, fog and
// rough reflections get it without noise.
//
// Every value is computed in C++ (Backend/NightSkyGPU.h). Callers skip all of
// this while night.moon.w is 0, i.e. by day.
#ifndef NIGHT_SKY_GLSL
#define NIGHT_SKY_GLSL

struct NightSkyData {
    vec4 moon;   // direction, angular radius (0 = day)
    vec4 disc;   // full-lit disc radiance rgb, glow strength relative to the sun
    vec4 sun;    // true sun direction, weight of the sun corona
    vec4 stars;  // direction of right ascension 0, star radiance scale
    vec4 pole;   // celestial north pole, Milky Way radiance scale
};

uint nightHash(uint x) {
    x = x * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}
float nightUnit(inout uint h) {
    h = nightHash(h);
    return float(h >> 8u) * (1.0 / 16777216.0);
}

float nightLattice(ivec3 c) {
    uint h = nightHash(uint(c.x) ^ nightHash(uint(c.y) ^ nightHash(uint(c.z))));
    return float(h >> 8u) * (1.0 / 16777216.0);
}
float nightNoise(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    vec4 a = vec4(nightLattice(i), nightLattice(i + ivec3(1, 0, 0)),
                  nightLattice(i + ivec3(0, 1, 0)), nightLattice(i + ivec3(1, 1, 0)));
    vec4 b = vec4(nightLattice(i + ivec3(0, 0, 1)), nightLattice(i + ivec3(1, 0, 1)),
                  nightLattice(i + ivec3(0, 1, 1)), nightLattice(i + ivec3(1, 1, 1)));
    vec4 z = mix(a, b, f.z);
    vec2 y = mix(z.xy, z.zw, f.y);
    return mix(y.x, y.y, f.x);
}

// Same curve as extinction() in src/Atmosphere/NightSky.cpp; 0 under the horizon.
vec3 nightExtinction(float sine) {
    float s = max(sine, 0.0);
    float airMass = 1.0 / (s + 0.025 * exp(-11.0 * s));
    return exp(-vec3(0.045, 0.09, 0.18) * airMass) * smoothstep(-0.012, 0.004, sine);
}

// One star per cell of an equi-angular cube grid, kept `INSET` away from the
// cell border so its footprint never crosses into a cell that does not test it.
vec3 nightStarLayer(vec3 q, float sigma, int cells, float chance, float faintest,
                    float brightest, uint layer) {
    const float INSET = 0.15;
    vec3 a = abs(q);
    int axis = a.x >= a.y && a.x >= a.z ? 0 : (a.y >= a.z ? 1 : 2);
    vec3 r = axis == 0 ? q : (axis == 1 ? q.yzx : q.zxy); // r.x is the major axis
    vec2 g = (atan(r.yz / abs(r.x)) * (4.0 / 3.14159265359) * 0.5 + 0.5) * float(cells);
    ivec2 cell = clamp(ivec2(floor(g)), ivec2(0), ivec2(cells - 1));
    uint h = nightHash(uint(cell.x) + uint(cell.y) * 4096u +
                       uint(axis * 2 + (r.x > 0.0 ? 1 : 0)) * 16777216u + layer * 134217728u);
    if (nightUnit(h) > chance) return vec3(0.0);

    float u = nightUnit(h);
    float v = nightUnit(h);
    vec2 at = (vec2(cell) + INSET + (1.0 - 2.0 * INSET) * vec2(u, v)) / float(cells);
    vec2 t = tan((at * 2.0 - 1.0) * (3.14159265359 * 0.25));
    vec3 star = normalize(vec3(sign(r.x), t));
    float margin = INSET * (1.5707963 / float(cells)) * 0.7;
    vec3 offset = star - normalize(r);
    float d2 = dot(offset, offset);
    if (d2 >= margin * margin) return vec3(0.0);

    // Counts grow by 10^(0.5 m), as in the real sky.
    float m = max(faintest + 2.0 * log2(max(nightUnit(h), 1e-6)) * 0.30103, brightest);
    float hue = nightUnit(h);
    vec3 tint = hue < 0.5 ? mix(vec3(1.0, 0.76, 0.55), vec3(1.0), hue * 2.0)
                          : mix(vec3(1.0), vec3(0.72, 0.84, 1.0), hue * 2.0 - 1.0);
    // Flux 1 at magnitude 0 spread over the footprint; 0.3 per magnitude
    // instead of 0.4, because a display cannot hold the real range.
    float peak = exp2(-0.3 * m * 3.321928) / (6.2831853 * sigma * sigma);
    float window = 1.0 - smoothstep(0.5, 1.0, d2 / (margin * margin));
    return tint * (peak * exp(-0.5 * d2 / (sigma * sigma)) * window);
}

vec3 nightMilkyWay(vec3 q) {
    const vec3 GALACTIC_POLE = vec3(-0.86766, -0.19808, 0.45601);
    const vec3 GALACTIC_CENTRE = vec3(-0.05495, -0.87341, -0.48389);
    float b = dot(q, GALACTIC_POLE);
    if (abs(b) > 0.6) return vec3(0.0);
    float core = dot(q, GALACTIC_CENTRE) * 0.5 + 0.5;
    core *= core;
    vec3 warp = q + 0.09 * vec3(nightNoise(q * 7.0 + 11.0), nightNoise(q * 7.0 + 23.0), nightNoise(q * 7.0 + 37.0));
    float cloud = nightNoise(warp * 6.0) * 0.45 + nightNoise(warp * 14.0 + 7.0) * 0.28 +
                  nightNoise(warp * 31.0 + 3.0) * 0.17 + nightNoise(warp * 67.0 + 5.0) * 0.10;
    cloud = smoothstep(0.22, 0.78, cloud);
    float width = mix(0.10, 0.20, core);
    float band = exp(-b * b / (width * width)) * (0.35 + 1.3 * core * core) * (0.25 + 1.4 * cloud);
    float rift = nightNoise(warp * 9.0 + 51.0) * 0.6 + nightNoise(warp * 24.0 + 13.0) * 0.4;
    float lane = (b + 0.05 - 0.10 * nightNoise(warp * 4.0 + 71.0)) / (0.02 + 0.05 * rift);
    float dust = exp(-lane * lane) * smoothstep(0.30, 0.62, rift);
    return mix(vec3(0.78, 0.86, 1.0), vec3(1.0, 0.88, 0.74), core * core) * (band * (1.0 - 0.75 * dust));
}

// Radiance of the moon disc and its coverage of what lies behind (a).
vec4 nightMoonDisc(NightSkyData n, vec3 dir, float pixelAngle) {
    float radius = n.moon.w;
    if (dot(dir, n.moon.xyz) < cos(radius + 2.0 * pixelAngle)) return vec4(0.0);
    vec3 right = cross(n.moon.xyz, n.pole.xyz);
    right = dot(right, right) > 1e-6 ? normalize(right) : vec3(1.0, 0.0, 0.0);
    vec3 up = cross(right, n.moon.xyz);
    vec2 p = vec2(dot(dir, right), dot(dir, up)) / sin(radius);
    float r = length(p);
    float soft = max(0.7 * pixelAngle / radius, 0.01);
    float cover = 1.0 - smoothstep(1.0 - soft, 1.0 + soft, r);
    if (cover <= 0.0) return vec4(0.0);

    p /= max(r, 1.0);
    vec3 local = vec3(p, sqrt(max(1.0 - dot(p, p), 0.0))); // z toward the viewer
    vec3 normal = right * local.x + up * local.y - n.moon.xyz * local.z;
    // The lunar surface scatters back: nearly flat brightness up to a sharp edge.
    float lit = pow(clamp(dot(normal, n.sun.xyz), 0.0, 1.0), 0.45);
    vec3 bent = local + 0.35 * vec3(nightNoise(local * 3.1 + 5.0), nightNoise(local * 3.1 + 17.0), 0.0);
    float sea = nightNoise(bent * 1.9 + vec3(4.7, 1.3, 9.1)) * 0.55 +
                nightNoise(bent.zxy * 4.3 + vec3(2.2, 8.4, 0.6)) * 0.28 +
                nightNoise(bent.yzx * 10.7 + 3.0) * 0.17;
    float tone = mix(1.0, 0.55, smoothstep(0.40, 0.62, sea)) *
                 (0.88 + 0.24 * nightNoise(bent * 21.0));
    float newness = 0.5 + 0.5 * dot(n.moon.xyz, n.sun.xyz); // the earth is full at new moon
    vec3 shade = vec3(lit) + vec3(0.016, 0.020, 0.027) * newness;
    return vec4(n.disc.rgb * (tone * shade), 1.0) * cover;
}

// Stars, Milky Way and moon disc toward `dir`, added over the smooth sky.
// pixelAngle: angle of one pixel, radians.
vec3 nightSharpSky(NightSkyData n, vec3 dir, float pixelAngle) {
    if (dir.y < -0.012) return vec3(0.0);
    vec4 moon = nightMoonDisc(n, dir, pixelAngle);
    vec3 sum = vec3(0.0);
    if (moon.a < 1.0 && max(n.stars.w, n.pole.w) > 0.0) {
        vec3 q = vec3(dot(dir, n.stars.xyz), dot(dir, cross(n.stars.xyz, n.pole.xyz)), dot(dir, n.pole.xyz));
        float sigma = clamp(0.7 * pixelAngle, 0.00035, 0.0016);
        sum = (nightStarLayer(q, sigma, 28, 0.2, 4.0, -1.2, 0u) +
               nightStarLayer(q, sigma, 72, 0.36, 6.5, 4.0, 1u)) * n.stars.w +
              nightMilkyWay(q) * n.pole.w;
        sum *= 1.0 - moon.a;
    }
    return (sum + moon.rgb) * nightExtinction(dir.y);
}

#endif // NIGHT_SKY_GLSL
