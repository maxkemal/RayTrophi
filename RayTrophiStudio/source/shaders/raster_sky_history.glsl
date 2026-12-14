#ifndef RT_RASTER_SKY_HISTORY
#define RT_RASTER_SKY_HISTORY

// The TAA resolve is also the RGBA16F input to post. Keep depth in alpha
// for ordinary pixels. Mixed sky silhouettes need both the last surface
// depth and temporal sky coverage. Use finite half codes [2,65504], outside
// normal opacity/depth. Always read this channel with texelFetch, never filter it.
// 112 logarithmic depth bins x 2 current layers x 64 coverage values.
// (1,2) stores a log depth for geometry behind thin foreground geometry.
// Restrict this mode to distances beyond 10 m, where every possible pair
// is inside the motion AOV's 0.001 device-depth tolerance.
struct SkyHistory {
    float surface;
    float coverage;
    bool sky;
};

SkyHistory readSkyHistory(float alpha) {
    if (alpha <= 1.0) {
        return SkyHistory(alpha, float(alpha >= 1.0), alpha >= 1.0);
    }
    if (alpha < 2.0) {
        return SkyHistory(1.0 - exp2(-9.95 - (alpha - 1.0) * 14.1), 0.0, false);
    }
    uint code = (packHalf2x16(vec2(alpha, 0.0)) & 0xffffu) - 0x4000u;
    float surface = 1.0 - exp2(-6.5 - float(code >> 7u) * (17.5 / 111.0));
    return SkyHistory(surface, float(code & 63u) / 63.0, (code & 64u) != 0u);
}

float skyHistoryDepth(float alpha) {
    if (alpha <= 1.0) return alpha;
    SkyHistory h = readSkyHistory(alpha);
    return h.sky ? 1.0 : h.surface;
}

float writeSkyHistory(float depth, float previous, float still) {
    bool sky = depth >= 1.0;
    // Keep the raw depth for very close objects and for ordinary surfaces.
    // A D32 depth above 0.99975 would otherwise round to sky in RGBA16F.
    if (depth < 0.99) return depth;
    if (previous < 1.0 && depth < 0.999) return depth;
    if (sky && previous == 1.0) return 1.0;
    SkyHistory h = readSkyHistory(previous);
    float surface = sky ? h.surface : depth;
    if (surface < 0.99 || surface >= 1.0) return depth;
    // Reset on motion or invalid history. Advance at least one quantization
    // step toward the current layer so a disocclusion always settles.
    float weight = mix(1.0, 0.033, still);
    float remaining = abs(float(sky) - h.coverage) * 63.0;
    uint left = uint(max(0.0, round(remaining) - max(1.0, round(remaining * weight))));
    uint cover = sky ? 63u - left : left;
    if (sky && cover >= 63u) return 1.0;
    if (!sky && cover == 0u && depth >= 0.999) {
        float target = -log2(1.0 - depth);
        if (previous > 1.0 && previous < 2.0) {
            float prior = 9.95 + (previous - 1.0) * 14.1;
            // At a stationary gap between tree and ridge the foreground and
            // background both have depth. Do not alternate their full fog.
            if (abs(prior - target) > 0.075) {
                target = mix(target, prior, 0.92 * still);
            }
        }
        return clamp(1.0 + (target - 9.95) / 14.1, 1.0009765625, 1.9990234375);
    }
    if (!sky && cover == 0u && depth < 0.99975) return depth;
    float z = (-log2(1.0 - surface) - 6.5) * (111.0 / 17.5);
    uint bin = uint(clamp(round(z), 0.0, 111.0));
    uint code = (bin << 7u) | (sky ? 64u : 0u) | cover;
    return unpackHalf2x16(0x4000u + code).x;
}
#endif
