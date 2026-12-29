// Screen GI storage ABI, shared by the trace, temporal and filter passes and the
// raster consumer. Mirrored by kGiHeader/kGiPixel in ScreenGi.cpp.
#ifndef SCREEN_GI_PIXEL_GLSL
#define SCREEN_GI_PIXEL_GLSL
// Every GI buffer starts with a 32 byte header:
//   uvec4 meta  (magic "SGI3", trace width, trace height, resolution scale)
//   vec4  gate  (x: world size of a full-res pixel per unit of camera distance,
//                y: the same size for an orthographic camera)
struct GiPixel {
    vec4 light;       // rgb radiance estimate, w = share of samples that shaded
    vec3 position;    // world position of the full-res pixel that was traced
    uint normal;      // its geometric normal, octahedral snorm2x16
    vec2 visibility;  // x = sky visibility, y = verdict share (0 = not measured)
    uint history;     // half2x16(frames accumulated, fast luminance)
    float depth;      // device depth of the traced pixel, 1 = no surface
};
uint giPackNormal(vec3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    vec2 e = n.xy;
    if (n.z < 0.0)
        e = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return packSnorm2x16(e);
}
vec3 giUnpackNormal(uint p) {
    vec2 e = unpackSnorm2x16(p);
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0)
        v.xy = (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return normalize(v);
}
float giLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
#endif
