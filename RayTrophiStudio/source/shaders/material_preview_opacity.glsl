#ifndef MATERIAL_PREVIEW_OPACITY_GLSL
#define MATERIAL_PREVIEW_OPACITY_GLSL

#ifndef PREVIEW_CUTOUT_MIP_COVERAGE_SCALE
#define PREVIEW_CUTOUT_MIP_COVERAGE_SCALE 0.25
#endif

float previewSurfaceOpacity(GpuMaterial mat, vec2 uv, vec2 uvDx, vec2 uvDy, bool impostor) {
    // Proxies carry a single representative UV, not an alpha silhouette.
    if (impostor) return 1.0;
    float opacity = clamp(mat.opacity, 0.0, 1.0);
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
