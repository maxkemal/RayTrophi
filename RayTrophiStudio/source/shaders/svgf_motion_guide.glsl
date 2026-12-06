#ifndef SVGF_MOTION_GUIDE_GLSL
#define SVGF_MOTION_GUIDE_GLSL

// Primary-hit metadata bits 25..30 carry the resolved narrow specular response.
// The payload size and existing material, ray and skin flags stay unchanged.
const uint SVGF_GLOSS_SHIFT = 25u;
const uint SVGF_GLOSS_MASK = 63u;

uint svgfPackGloss(float roughness, float metallic, float specular,
                   float clearcoat, float clearcoatRoughness) {
    float base = (1.0 - smoothstep(0.12, 0.55, roughness)) *
        smoothstep(0.015, 0.18, max(metallic, specular));
    float coat = (1.0 - smoothstep(0.08, 0.42, clearcoatRoughness)) *
        smoothstep(0.02, 0.45, clearcoat);
    return uint(round(max(base, coat) * float(SVGF_GLOSS_MASK))) << SVGF_GLOSS_SHIFT;
}

// Existing motion readers test geometric rejection at 0.5.
// Rejected pixels stay 1; accepted pixels use [0, 0.25] for the gloss guide.
float svgfEncodeMotionW(bool rejected, uint primaryMeta) {
    uint gloss = (primaryMeta >> SVGF_GLOSS_SHIFT) & SVGF_GLOSS_MASK;
    return rejected ? 1.0 : 0.25 * float(gloss) / float(SVGF_GLOSS_MASK);
}

#endif
