#ifndef WEATHER_SHELTER_GLSL
#define WEATHER_SHELTER_GLSL
// A dedicated data material shares the existing linear texture path on Vulkan
// and Android. No extra descriptor, shadow pass or per-frame height upload.
#ifdef WEATHER_SHELTER_PREVIEW
bool weatherSkyExposed(vec3 position) {
#else
bool weatherReachesSurface(vec3 position) {
    if (!weatherSurfaceActive()) return false;
#endif
#ifdef WEATHER_SHELTER_PREVIEW
    int slot = int(WEATHER_DATA.flags.y) - 1;
    if (slot < 0) return true;
    if (slot >= materials.length()) return false;
    Material field = materials[slot];
#else
    int slot = int(cloudParams.layers[0].f.w) - 1;
    if (slot < 0) return true;
    if (slot >= materials.m.length()) return false;
    Material field = materials.m[slot];
#endif
    vec2 uv = position.xz * vec2(field.uv_scale_x, field.uv_scale_y)
                       + vec2(field.uv_offset_x, field.uv_offset_y);
    if (any(lessThan(uv, vec2(0))) || any(greaterThanEqual(uv, vec2(1)))) return true;
    // Sample the exact pixel centre. Linear filtering across roof boundaries
    // would interpolate the high and low bytes against empty texels.
    uv = (floor(uv * 512.0) + 0.5) / 512.0;
    uint tex = field.roughness_tex;
#ifdef WEATHER_SHELTER_PREVIEW
    if (!materialTextureValid(tex)) return false;
    vec3 rgb = sampleMaterialTextureLod(tex, uv, 0.0).rgb;
#else
    if (int(tex) <= 0) return false;
    vec3 rgb = textureLod(materialTextures[nonuniformEXT(tex)], uv, 0.0).rgb;
#endif
    uvec3 bytes = uvec3(round(rgb * 255.0));
    if (bytes.b != 73u) return false;
    uint code = bytes.r + 256u * bytes.g;
    return code == 0u || position.y + 0.065 >= float(code) / 128.0 - 128.0;
}
#ifdef WEATHER_SHELTER_PREVIEW
bool weatherReachesSurface(vec3 position) {
    return weatherSurfaceActive() && weatherSkyExposed(position);
}
#endif
#endif
