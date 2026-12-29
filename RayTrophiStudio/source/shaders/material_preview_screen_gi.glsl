#include "screen_gi_pixel.glsl"
layout(set=0,binding=24,std430) readonly buffer ScreenGi {
    uvec4 screenGiMeta; // magic, trace width, trace height, resolution scale
    vec4 screenGiGate;  // full-res pixel footprint: x per unit distance, y orthographic
    GiPixel screenGiPixels[];
};
// Surface identity: a GI texel belongs to this fragment only when the fragment
// lies on the tangent plane of the traced pixel, within a few pixels of it, with
// a compatible normal. Radiance and visibility use the SAME gate, so neither
// reads a measurement the other one rejects. A blade in front of the ground
// fails the plane test and keeps the established ambient instead.
struct ScreenGiSample {
    vec3 irradiance;
    float confidence;
    float skyVisibility;
    float visibilityShare; // 0 = no verdict
};
float screenGiSurfaceWeight(GiPixel s, vec3 normal, float footprint, float tolerance) {
    if (s.depth >= 1.0) return 0.0;
    vec3 sampleNormal = giUnpackNormal(s.normal);
    float facing = dot(normal, sampleNormal);
    if (facing < 0.5) return 0.0;
    vec3 delta = vWorldPos - s.position;
    float plane = abs(dot(sampleNormal, delta));
    if (plane > tolerance) return 0.0;
    vec3 view = normalize(pc.cameraPos.xyz - vWorldPos);
    float reach = footprint * float(screenGiMeta.w) * 3.0 /
                  max(abs(dot(sampleNormal, view)), 0.15) + tolerance;
    if (dot(delta, delta) > reach * reach) return 0.0;
    float f2 = facing * facing;
    return (1.0 - 0.75 * plane / tolerance) * f2 * f2;
}
bool sampleScreenGiSurface(vec3 normal, out ScreenGiSample outSample) {
    outSample = ScreenGiSample(vec3(0.0), 0.0, 1.0, 0.0);
    if (screenGiMeta.x != 0x53474933u || (vMaterialID & 0x80000000u) != 0u) return false;
    int scale = max(int(screenGiMeta.w), 1);
    ivec2 size = ivec2(screenGiMeta.yz);
    ivec2 pixel = ivec2(MP_FRAG_COORD.xy);
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, size * scale))) return false;
    float dist = length(vWorldPos - pc.cameraPos.xyz);
    float footprint = screenGiGate.x * dist + screenGiGate.y;
    // Second term: D32 depth precision of the traced position (1 cm near plane).
    float tolerance = footprint * 1.5 + dist * dist * 1.5e-5 + 0.002;
    vec2 g = (vec2(pixel) + 0.5) / float(scale) - 0.5;
    ivec2 base = ivec2(floor(g));
    vec2 f = g - vec2(base);
    vec3 color = vec3(0.0);
    float confidence = 0.0, colorWeight = 0.0, weightSum = 0.0, vis = 0.0, visWeight = 0.0;
    // Bilinear over the four surrounding texels; where none of them is this
    // surface (thin geometry), search the 3x3 around the pixel's own texel.
    for (int pass = 0; pass < 2; ++pass) {
        int count = pass == 0 ? 4 : 9;
        if (pass == 1 && (weightSum > 1e-5 || scale == 1)) break;
        for (int k = 0; k < count; ++k) {
            ivec2 q = pass == 0 ? base + ivec2(k & 1, k >> 1)
                                : pixel / scale + ivec2(k % 3 - 1, k / 3 - 1);
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) continue;
            float bilinear = pass == 0
                ? ((k & 1) == 0 ? 1.0 - f.x : f.x) * ((k >> 1) == 0 ? 1.0 - f.y : f.y)
                : 1.0;
            if (bilinear <= 0.0) continue;
            GiPixel s = screenGiPixels[uint(q.y) * screenGiMeta.y + uint(q.x)];
            float w = bilinear * screenGiSurfaceWeight(s, normal, footprint, tolerance);
            if (w <= 0.0) continue;
            weightSum += w;
            color += s.light.rgb * s.light.w * w;
            colorWeight += s.light.w * w;
            confidence += s.light.w * w;
            if (s.visibility.y > 0.0) { vis += s.visibility.x * w; visWeight += w; }
        }
    }
    if (weightSum <= 1e-5) return false;
    if (colorWeight > 0.0) {
        outSample.irradiance = color / colorWeight;
        outSample.confidence = clamp(confidence / weightSum, 0.0, 1.0);
    }
    if (visWeight > 0.0) {
        outSample.skyVisibility = clamp(vis / visWeight, 0.0, 1.0);
        outSample.visibilityShare = visWeight / weightSum;
    }
    return true;
}
