#ifndef NATIVE_AA_SHADING_HISTORY_GLSL
#define NATIVE_AA_SHADING_HISTORY_GLSL

const uint SHADING_CAPTURE = 1u;
const uint SHADING_COMPARE = 2u;

float nativeAaLuma(ivec2 p) {
    return dot(max(imageLoad(rawImage, p).rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}

bool shadingPixelInBounds(ivec2 p) {
    return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(uvec2(p), pc.extent.xy));
}

bool reprojectedLightChange(ivec2 p, vec4 motion, float material, float luma, out float delta) {
    if (motion.w >= 0.5 || motion.z >= 0.25) {
        return false;
    }
    ivec2 previous = ivec2(floor(vec2(p) + 0.5 + motion.xy + pc.jitterDelta));
    if (!shadingPixelInBounds(previous) || imageLoad(oldPositionImage, previous).w != material) {
        return false;
    }
    float previousLuma = imageLoad(oldLumaImage, previous).r;
    delta = (luma - previousLuma) / max(max(luma, previousLuma), 0.05);
    return true;
}

// T&C weakens FSR's history locks without using the reactive mask to discard
// ordinary temporal antialiasing. Require coherent changes on a tracked
// surface so an isolated 1 spp outlier does not destabilize the result.
float nativeAaShadingChange(ivec2 p, vec4 position, vec4 motion, float luma) {
    float change;
    if (position.w < 2.0 || !reprojectedLightChange(p, motion, position.w, luma, change)) {
        return 0.0;
    }
    float gloss = clamp(motion.w * 4.0, 0.0, 1.0);
    float threshold = mix(0.48, 0.30, gloss);
    if (abs(change) <= threshold) {
        return 0.0;
    }

    float direction = sign(change);
    float worldPixel = pc.origin.w * length(position.xyz - pc.origin.xyz);
    float maxStep = max(0.02, 4.0 * worldPixel);
    const ivec2 steps[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    int agreement = 0;
    for (int i = 0; i < 4; ++i) {
        ivec2 q = p + steps[i];
        if (!shadingPixelInBounds(q)) continue;
        vec4 neighbor = imageLoad(positionImage, q);
        if (neighbor.w != position.w || distance(neighbor.xyz, position.xyz) > maxStep) continue;
        float neighborChange;
        if (reprojectedLightChange(q, imageLoad(motionImage, q), position.w,
                                  nativeAaLuma(q), neighborChange) &&
            direction * neighborChange > 0.65 * threshold) {
            ++agreement;
            if (agreement == 2) break;
        }
    }
    if (agreement < 2 && (agreement == 0 || gloss < 0.65 || abs(change) < 0.70)) {
        return 0.0;
    }
    return 0.7 * smoothstep(threshold, threshold + 0.30, abs(change));
}

#endif
