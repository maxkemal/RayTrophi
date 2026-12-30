#ifndef MATERIAL_PREVIEW_OPACITY_GLSL
#define MATERIAL_PREVIEW_OPACITY_GLSL

#ifndef PREVIEW_CUTOUT_MIP_COVERAGE_SCALE
#define PREVIEW_CUTOUT_MIP_COVERAGE_SCALE 0.25
#endif

// Reserved diagnostic clone flag; only these viewport shaders consume bit 27.
// Stable screen-space stochastic coverage lets ordinary depth select the
// nearest surviving anatomical layer. Skin and muscle use independent masks,
// unlike the single opaque-snapshot optical transmission replay.
const uint PREVIEW_ANATOMY_XRAY = 1u << 27u;
bool previewAnatomyXray(GpuMaterial mat) {
    return (mat.flags & PREVIEW_ANATOMY_XRAY) != 0u;
}
float previewAnatomyCoverage(float opacity) {
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uint salt = uint(round(clamp(opacity, 0.0, 1.0) * 255.0));
    uint h = pixel.x * 0x9e3779b9u ^ pixel.y * 0x85ebca6bu ^ salt * 0xc2b2ae35u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    // 24 bits convert exactly to float, deterministic across the camera/id
    // and main fragment passes. Surviving pixels are opaque, not glass.
    float threshold = float(h & 0x00ffffffu) * (1.0 / 16777216.0);
    return threshold < opacity ? 1.0 : 0.0;
}

float previewSurfaceOpacity(GpuMaterial mat, vec2 uv, vec2 uvDx, vec2 uvDy, bool impostor) {
    // Proxies carry a single representative UV, not an alpha silhouette.
    if (impostor) return 1.0;
    float opacity = clamp(mat.opacity, 0.0, 1.0);
    if (previewAnatomyXray(mat)) return previewAnatomyCoverage(opacity);
    if (validTexture(mat.opacity_tex)) {
        vec4 texel = sampleMaterialTextureGrad(mat.opacity_tex, uv, uvDx, uvDy);
        bool useAlpha = (mat.flags & 256u) != 0u || mat.opacity_tex == mat.albedo_tex;
        float alpha = useAlpha ? texel.a : texel.r;
        // Coverage-preserving alpha test (Golus "Anti-aliased Alpha Test").
        // Box-filtered mips average thin blade/needle tips with transparent
        // texels, so a minified tip falls under the 0.5 cut and pops in and out
        // as the mip level drifts with camera motion. Scaling alpha with the
        // mip level restores the coverage the base level had. It is applied in
        // the shared function, so the depth prepass and shadow passes stay
        // bit-consistent with the main pass for the same derivatives.
        if ((mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u) {
            vec2 sizePx = materialTextureSizePx(mat.opacity_tex);
            vec2 dx = uvDx * sizePx;
            vec2 dy = uvDy * sizePx;
            float lx = dot(dx, dx);
            float ly = dot(dy, dy);
            // Anisotropic filtering (8x) selects the level from the minor axis.
            float majorSq = max(lx, ly);
            float minorSq = max(min(lx, ly), majorSq * (1.0 / 64.0));
            float mipLevel = max(0.0, 0.5 * log2(max(minorSq, 1e-8)));
            alpha *= 1.0 + mipLevel * PREVIEW_CUTOUT_MIP_COVERAGE_SCALE;
        }
        opacity *= alpha;
        if (opacity < 0.1) opacity = 0.0;
    }
    return materialCoverageOpacity(opacity, (mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u);
}
#endif
