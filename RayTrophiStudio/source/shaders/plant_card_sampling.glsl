#ifndef RT_PLANT_CARD_SAMPLING_GLSL
#define RT_PLANT_CARD_SAMPLING_GLSL
#include "plant_card_id.glsl"

// Take the same local texel in the next tile. Never interpolate UV across
// the atlas seam, including the last column and the 315 -> 0 degree wrap.
vec2 plantNextUV(uint id, vec2 uv) {
    uint a = (id >> 16u) & 7u;
    uint b = (a + 1u) & 7u;
    vec2 tileA = vec2(a & 3u, a >> 2u);
    vec2 tileB = vec2(b & 3u, b >> 2u);
    return uv + (tileB - tileA) * vec2(0.25, 0.5);
}

// Cap the footprint at the eight-texel gutter. Use identical gradients for
// alpha, colour, camera depth and shadows, even under strong minification.
void plantCardGradients(uint id, inout vec2 dx, inout vec2 dy) {
    if (!isPlantCard(id)) return;
    vec2 scale = vec2(384.0, 192.0);
    float major = max(length(dx * scale), length(dy * scale));
    float limit = 8.0 / max(8.0, major);
    dx *= limit;
    dy *= limit;
}

float previewCardOpacity(uint id, GpuMaterial mat, vec2 uv, vec2 dx, vec2 dy,
                         bool ribbon, out float colourWeight) {
    colourWeight = 0.0;
    float a = previewSurfaceOpacity(mat, uv, dx, dy, ribbon);
    uint quantized = (id >> 19u) & 1023u;
    if (!isPlantCard(id) || quantized == 0u) return a;

    float t = float(quantized) / 1023.0;
    float b = previewSurfaceOpacity(mat, plantNextUV(id, uv), dx, dy, false);
    // Both samples are cutouts. Where they agree, blend only the colours.
    // At silhouette edges, dissolve coverage with a stable card-space pattern
    // so a missing leaf cannot tint its neighbour or switch the whole crown.
    if (a == b) {
        colourWeight = t;
        return a;
    }
    // Keep the mask attached to the plant. A full atlas texel becomes a
    // conspicuous square when a card is magnified or casts a close shadow.
    vec2 cell = floor(fract(uv * vec2(4.0, 2.0)) * 768.0);
    float threshold = fract(52.9829189 * fract(dot(cell, vec2(0.06711056, 0.00583715))));
    colourWeight = t > threshold ? 1.0 : 0.0;
    return colourWeight > 0.0 ? b : a;
}

vec4 previewCardAlbedo(uint id, uint tex, vec2 uv, vec2 dx, vec2 dy, float t) {
    if (t == 0.0) return sampleMaterialTextureGrad(tex, uv, dx, dy);
    vec4 next = sampleMaterialTextureGrad(tex, plantNextUV(id, uv), dx, dy);
    if (t == 1.0) return next;
    return mix(sampleMaterialTextureGrad(tex, uv, dx, dy), next, t);
}
#endif
