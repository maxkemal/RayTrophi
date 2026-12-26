// Only included by the raster mesh consumer, never volume/SDF ray marching.
layout(set=0, binding=23, std430) readonly buffer RtScreenShadow {
    uvec4 rtShadowMeta;     // magic, width, height, PRIMARY scene-light index
    // Each covered scene light owns one bit in every pixel. Directional,
    // point, spot and area lights no longer share one directional visibility.
    uvec4 rtShadowCoverage; // x = sahne isigi bit maskesi, y = dunya gunesi
    uvec2 rtShadowPixels[];  // blocked-light bits, camera depth bits
};
// Depth is affine on a projected receiver triangle. Accept opposite samples
// only as a pair, so a silhouette cannot donate a shadow from the background.
// Work on a single light bit, never on the integer mask as a scalar.
float rtReceiverVisibility(ivec2 pixel, uint bit, float depth, float center) {
    ivec2 size = ivec2(rtShadowMeta.yz);
    if (any(lessThan(pixel, ivec2(1))) || any(greaterThanEqual(pixel, size - 1))) {
        return center;
    }
    int index = pixel.y * size.x + pixel.x;
    // Load each pair once. On a uniform mask the answer is independent of
    // which pairs pass depth rejection, including the case of zero valid pairs.
    uvec2 left = rtShadowPixels[index - 1];
    uvec2 right = rtShadowPixels[index + 1];
    uvec2 up = rtShadowPixels[index - size.x];
    uvec2 down = rtShadowPixels[index + size.x];
    uvec2 nw = rtShadowPixels[index - size.x - 1];
    uvec2 se = rtShadowPixels[index + size.x + 1];
    uvec2 ne = rtShadowPixels[index - size.x + 1];
    uvec2 sw = rtShadowPixels[index + size.x - 1];
    uint unionBits = left.x | right.x | up.x | down.x | nw.x | se.x | ne.x | sw.x;
    uint sharedBits = left.x & right.x & up.x & down.x & nw.x & se.x & ne.x & sw.x;
    if (center == 1.0 ? (unionBits & bit) == 0u : (sharedBits & bit) != 0u) {
        return center;
    }
    float maxStep = max(8e-7, 0.05 * (1.0 - depth));
    float weight = 0.0;
    float total = 0.0;
    int opposed = 0;
    int aligned = 0;
    for (int k = 0; k < 4; ++k) {
        uvec2 a = k == 0 ? left : (k == 1 ? up : (k == 2 ? nw : ne));
        uvec2 b = k == 0 ? right : (k == 1 ? down : (k == 2 ? se : sw));
        float za = uintBitsToFloat(a.y);
        float zb = uintBitsToFloat(b.y);
        float stepZ = max(abs(za - depth), abs(zb - depth));
        if (!(za >= 0.0 && za < 1.0 && zb >= 0.0 && zb < 1.0 &&
              stepZ <= maxStep && abs((za - depth) + (zb - depth)) <= 4e-7 + 0.04 * stepZ)) {
            continue;
        }
        float va = (a.x & bit) == 0u ? 1.0 : 0.0;
        float vb = (b.x & bit) == 0u ? 1.0 : 0.0;
        float w = k < 2 ? 1.0 : 0.5;
        total += w * (va + vb);
        weight += 2.0 * w;
        if (va == vb) {
            if (va == center) ++aligned;
            else ++opposed;
        }
    }
    if (weight == 0.0) return center;
    // An isolated outlier is unlike a narrow branch with aligned neighbours.
    // Preserve line contrast and limit smoothing along connected shadow edges.
    // Only replace a singleton when all eight samples passed the plane test
    // and disagree. Retain the previous blend for partial support and lines.
#ifndef RT_SHADOW_REFERENCE_FILTER
    if (opposed == 4) return 1.0 - center;
#endif
    float amount = opposed >= 3 && aligned == 0 ? 0.9 : 0.45;
    return mix(center, total / weight, amount);
}

bool rtScreenShadow(uint light, out float visibility) {
    visibility = 1.0;
    if ((vMaterialID & 0x80000000u) != 0u) return false;
    if (rtShadowMeta.x != 0x52545349u) return false;
    // Scene lights only; the Physical Sky sun is no longer a light of its own
    // (rtShadowCoverage.y stays 0, kept so the buffer layout does not move).
    bool covered = light < 32u && (rtShadowCoverage.x & (1u << light)) != 0u;
    if (!covered) return false;
    ivec2 pixel = ivec2(MP_FRAG_COORD.xy);
    if (any(lessThan(pixel, ivec2(0))) ||
        any(greaterThanEqual(pixel, ivec2(rtShadowMeta.yz)))) return false;
    uvec2 sampleValue = rtShadowPixels[uint(pixel.y)*rtShadowMeta.y+uint(pixel.x)];
    // Transparent replay, impostors and uncovered prepass surfaces use the atlas.
    // ★★★★★ Bu esik ~2 ULP'dir, yani derinlik on gecisi ile ana gecisin
    //   gl_Position'i BIT BAZINDA esit olmak zorundadir. Iki vertex shader da
    //   `invariant gl_Position` ve AYNI ifade ile yazilmistir; birini degistirip
    //   otekini birakmak bu satiri sessizce her fragman icin false yapar ve
    //   cascade'i devretmis bir isik tamamen aydinlik kalir.
    float sampleDepth = uintBitsToFloat(sampleValue.y);
    if (sampleDepth >= 1.0 || abs(sampleDepth-MP_FRAG_COORD.z) > 2e-7) return false;
    float center = (sampleValue.x & (1u << light)) != 0u ? 0.0 : 1.0;
    visibility = rtReceiverVisibility(pixel, 1u << light, sampleDepth, center);
    return true;
}
