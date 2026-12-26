// Reserved flat varying on the snow pass. Ordinary object random values are [0,1].
const float POWDER_TAG = -8192.0;

// Far contacts use the same heel and toe profile as the geometric stamp.
// Each half-metre bin references at most two marks regardless of trail age.
void powderTrail(vec3 p, inout vec3 n, inout vec3 color, inout float roughness) {
    if (!FIELD_READY || cloudShadowFrame.surfaceField.length() < 16304 ||
        FIELD_WORD(13454) != 16304u || FIELD_WORD(13455) == 0u ||
        WEATHER_DATA.surface.y < 0.01 || n.y < 0.45) return;
    vec2 rel = p.xz - uintBitsToFloat(uvec2(FIELD_WORD(0), FIELD_WORD(1)));
    float dist2 = dot(rel, rel);
    if (dist2 < 4.0 || dist2 >= 64.0) return;
    ivec2 bin = ivec2(floor(rel * 2.0)) + 16;
    if (any(greaterThanEqual(uvec2(bin), uvec2(32)))) return;
    uint pair = FIELD_WORD(15504 + bin.y * 16 + bin.x / 2) >> (16 * (bin.x & 1));
    if ((pair & 255u) == 0u) return;
    float fade = smoothstep(2.0, 2.6, sqrt(dist2)) * (1.0 - smoothstep(6.8, 8.0, sqrt(dist2)));
    fade *= weatherSurfaceFrozenShare(p) * clamp(WEATHER_DATA.surface.y * 4.0, 0.0, 1.0);
    for (int i = 0; i < 2; ++i, pair >>= 8) {
        int id = int(pair & 255u) - 1;
        if (id < 0 || id >= 96) return;
        int start = 16016 + id * 3;
        uint xy = FIELD_WORD(start);
        if (abs(p.y - uintBitsToFloat(FIELD_WORD(start + 1))) > 0.18) continue;
        vec2 offset = rel - (vec2(xy & 65535u, xy >> 16) - 32768.0) * 0.001;
        uint info = FIELD_WORD(start + 2);
        vec2 forward = (vec2(info & 255u, (info >> 8) & 255u) - 128.0) / 127.0;
        vec2 side = vec2(forward.y, -forward.x);
        float along = dot(offset, forward);
        float crosswise = dot(offset, side) / 0.071;
        float toe = (along - 0.060) / 0.104;
        float heel = (along + 0.091) / 0.065;
        float front = toe * toe + crosswise * crosswise;
        float back = heel * heel + 1.35 * crosswise * crosswise;
        float r = min(front, back);
        if (r >= 1.48) continue;
        float strength = fade * float(info >> 16) / 204.0;
        float core = strength * (1.0 - smoothstep(0.55, 1.3, r));
        vec2 inward = side * crosswise + forward * (front < back ? toe : heel);
        n = normalize(n - vec3(inward.x, 0.0, inward.y) * strength *
                      (0.52 * (1.0 - smoothstep(0.85, 1.48, r))));
        color *= 1.0 - 0.27 * core;
        roughness = mix(roughness, 0.52, core);
        return;
    }
}

void preparePowder(inout GpuMaterial m) {
    m.flags = 0u;
    m.albedo_tex = m.roughness_tex = m.normal_tex = m.metallic_tex = 0u;
    m.emission_tex = m.opacity_tex = m.transmission_tex = m.specular_tex = 0u;
    m.paint_base_tex = 0u;
    m.albedo_r = 0.79;
    m.albedo_g = 0.85;
    m.albedo_b = 0.91;
    m.roughness = 0.76;
    m.specular = 0.25;
    m.ior = 1.31;
    m.dispersion = 0.0;
    m.opacity = 1.0;
    m.metallic = m.transmission = m.translucent = m.clearcoat = 0.0;
    m.emission_strength = m.emission_r = m.emission_g = m.emission_b = 0.0;
}

// Smooth, world-locked grain. Attenuate before individual crystals become subpixel.
void powderGrain(vec3 p, vec3 support, inout vec3 n, inout float roughness) {
    vec2 uv = vec2(p.x + p.y * 0.53, p.z - p.y * 0.76) * 105.0;
    vec3 dx = MP_WORLD_DX, dy = MP_WORLD_DY;
    vec2 gx = vec2(dx.x + dx.y * 0.53, dx.z - dx.y * 0.76) * 105.0;
    vec2 gy = vec2(dy.x + dy.y * 0.53, dy.z - dy.y * 0.76) * 105.0;
    float weight = 1.0 - smoothstep(0.35, 1.25, length(abs(gx) + abs(gy)));
    n = normalize(support);
    if (weight <= 0.0) return;
    vec2 f = fract(uv);
    f = f * f * (3.0 - 2.0 * f);
    vec2 cell = floor(uv);
    vec4 h = fract((dot(cell, vec2(0.1031, 0.11369)) +
                    vec4(0.0, 0.1031, 0.11369, 0.21679)) * 0.97);
    h = fract(h * (h + 33.33) * 31.71);
    vec2 g = vec2(mix(h.y - h.x, h.w - h.z, f.y),
                  mix(h.z - h.x, h.w - h.y, f.x));
    g *= 4.0 * f * (1.0 - f);
    n = normalize(n + vec3(g.x, 0.0, g.y) * (weight * 0.14));
    float grain = mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
    roughness -= weight * 0.30 * smoothstep(0.66, 0.96, grain);
}

vec3 powderDiffuse(float cosine) {
    const vec3 wrap = vec3(0.18, 0.24, 0.32);
    vec3 spread = max(vec3(cosine) + wrap, vec3(0.0)) / ((1.0 + wrap) * (1.0 + wrap));
    return mix(vec3(max(cosine, 0.0)), spread, 0.32);
}
