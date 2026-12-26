// Shared by material preview and Vulkan closest-hit. No new descriptor or sampler.
// Slots 0..7 share the same policy. Keep original coordinates and sampler at zero.
struct TerrainProjection {
    vec3 p;
    vec3 dx;
    vec3 dy;
    vec3 axes;
    float distant;
    float remote;
    bool enabled;
};

TerrainProjection terrainProject(uint mask, vec2 uv, vec3 position, vec3 normal,
                                 vec3 dx, vec3 dy, float distanceM) {
    float size = max(float(mask >> 16u), 1.0);
    vec3 p = vec3(uv.x, -position.y / size, uv.y);
    dx.y /= -size;
    dy.y /= -size;
    vec3 axes = vec3(0, 1, 0);
    if ((mask & 64u) != 0u) {
        vec3 w = abs(normal);
        w *= w;
        w *= w;
        axes = mix(axes, w / max(dot(w, vec3(1)), 1e-6),
                   1.0 - smoothstep(0.45, 0.85, abs(normal.y)));
    }
    float distant = (mask & 32u) != 0u ? smoothstep(25.0, 110.0, distanceM) : 0.0;
    // Beyond a few hundred metres even the large repeat averages out to one flat tone.
    float remote = (mask & 32u) != 0u ? smoothstep(150.0, 600.0, distanceM) : 0.0;
    return TerrainProjection(p, dx, dy, axes, distant, remote, (mask & 112u) != 0u);
}

vec4 terrainFetch(uint tex, vec2 uv, vec2 dx, vec2 dy) {
#ifdef TERRAIN_RAY
    return texture(materialTextures[nonuniformEXT(int(tex))], uv);
#else
    return sampleMaterialTextureGrad(tex, uv, dx, dy);
#endif
}

vec4 terrainPlane(uint tex, vec2 uv, vec2 dx, vec2 dy, float distant, float remote) {
    // The fine repeat hands over to the huge one, so far ground still costs two fetches.
    vec4 fine = vec4(0);
    if (remote < 1.0) fine = terrainFetch(tex, uv, dx, dy);
    if (distant <= 0.0) return fine;
    if (remote > 0.0) {
        const float huge = 0.0471;
        fine = mix(fine, terrainFetch(tex, uv * huge + vec2(0.71, 0.23), dx * huge, dy * huge), remote);
    }
    const float scale = 0.217;
    vec4 large = terrainFetch(tex, uv * scale + vec2(0.37, 0.61), dx * scale, dy * scale);
    return mix(fine, large, 0.52 * distant);
}

vec4 terrainRead(uint tex, Material m, TerrainProjection p, float repeat,
                 vec2 original, vec2 dx, vec2 dy) {
    if (!p.enabled)
        return terrainFetch(tex, original, dx, dy);
    vec2 scale = vec2(m.uv_scale_x, m.uv_scale_y);
    scale = mix(scale, vec2(1), equal(scale, vec2(0)));
    vec2 offset = vec2(m.uv_offset_x, m.uv_offset_y);
    vec2 tiling = vec2(m.uv_tiling_x, m.uv_tiling_y);
    tiling = mix(tiling, vec2(1), equal(tiling, vec2(0)));
    float angle = radians(m.uv_rotation_degrees);
    mat2 rot = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
    vec4 sum = vec4(0);
    for (int axis = 0; axis < 3; ++axis) {
        if (p.axes[axis] <= 0.0) continue;
        vec2 q = axis == 0 ? p.p.zy : axis == 1 ? p.p.xz : p.p.xy;
        vec2 gx = axis == 0 ? p.dx.zy : axis == 1 ? p.dx.xz : p.dx.xy;
        vec2 gy = axis == 0 ? p.dy.zy : axis == 1 ? p.dy.xz : p.dy.xy;
        vec2 st = (rot * ((q * repeat - 0.5) * scale) + 0.5 + offset) * tiling;
        sum += p.axes[axis] * terrainPlane(tex, st, rot * (gx * repeat * scale) * tiling,
                                         rot * (gy * repeat * scale) * tiling, p.distant, p.remote);
    }
    return sum;
}

// Mean colour of a layer map: its last mip.
vec3 terrainTone(uint tex) {
#ifdef TERRAIN_RAY
    return textureLod(materialTextures[nonuniformEXT(int(tex))], vec2(0.5), 16.0).rgb;
#else
    return sampleMaterialTextureGrad(tex, vec2(0.5), vec2(1, 0), vec2(0, 1)).rgb;
#endif
}

// The colour map decides the tone, the scan keeps its own light and dark. Mixing in a
// flat colour used to erase that share of every stone, crack and blade.
vec3 terrainTint(vec3 scan, vec3 mean, vec3 tint, float amount) {
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float detail = clamp(dot(scan, luma) / max(dot(mean, luma), 0.004), 0.35, 2.2);
    return mix(scan, tint * detail, amount);
}

float terrainRelief(Material m, TerrainProjection p, float repeat) {
#ifdef TERRAIN_RAY
    if (int(m.height_tex) <= 0) return 0.5;
#else
    if (!validTexture(m.height_tex)) return 0.5;
#endif
    vec2 scale = repeat * vec2(m.uv_scale_x, m.uv_scale_y);
    vec2 uv = p.p.xz * scale + vec2(m.uv_offset_x, m.uv_offset_y);
    return clamp(terrainRead(m.height_tex, m, p, repeat, uv, p.dx.xz * scale,
                             p.dy.xz * scale).r, 0.0, 1.0);
}

float terrainScore(float weight, float h) {
    // Preserve zero support and sharpen the crossing without quantising the edge.
    return weight * weight * exp2(5.0 * (h - 0.5));
}
