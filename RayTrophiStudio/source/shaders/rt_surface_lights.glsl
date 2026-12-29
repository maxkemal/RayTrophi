#ifndef RT_SURFACE_LIGHTS_GLSL
#define RT_SURFACE_LIGHTS_GLSL

// Surface NEE evaluates every unshadowed directional fill and one sample
// from the remaining lights. The PMF below contains only the latter set.
struct RtSurfaceLights {
    uint fillMask;
    int nextTailFill;
    int lastTailFill;
    int sampled;
    float samplePdf;
    // Second class of a split first hit (-1 = none).
    int sampledLocal;
    float samplePdfLocal;
};

const int RT_SURFACE_FILL_MASK_BITS = 32;
const float RT_LIGHT_CLASS_FLOOR = 0.1;
const float RT_LIGHT_CLASS_CEILING = 0.2;

bool rtDirectionalLight(int index) {
    return int(lights.l[index].position.w + 0.5) == 1;
}

bool rtSurfaceFill(int index) {
    return rtDirectionalLight(index) && lights.l[index].area_u.w >= 0.5;
}

// Single-pass weighted reservoir sampling shared by surface NEE
// (excludeFills = true) and pick_smart_light_gl (excludeFills = false).
// Zero-energy lights are skipped without altering light array indices.
// Each eligible light's weight is evaluated at most once per hit.
// RNG usage: 1 draw per eligible light after the first in its class
// (directional or local), plus 1 draw when both classes are non-empty.
void rtSelectLightClasses(
    vec3 hitPos,
    bool excludeFills,
    inout uint seed,
    out int dirIdx,
    out float dirWeight,
    out float dirSum,
    out int localIdx,
    out float localWeight,
    out float localSum,
    out uint fillMask,
    out int nextTailFill,
    out int lastTailFill
) {
    int count = int(cam.lightCount);
    fillMask = 0u;
    nextTailFill = count;
    lastTailFill = -1;

    dirIdx = -1;
    dirWeight = 0.0;
    dirSum = 0.0;

    localIdx = -1;
    localWeight = 0.0;
    localSum = 0.0;

    for (int i = 0; i < count; ++i) {
        if (rtDirectionalLight(i)) {
            float w = smart_light_radiance_gl(i);
            if (w <= 0.0) continue;
            if (excludeFills && lights.l[i].area_u.w >= 0.5) {
                if (i < RT_SURFACE_FILL_MASK_BITS) {
                    fillMask |= 1u << uint(i);
                } else {
                    nextTailFill = min(nextTailFill, i);
                    lastTailFill = i;
                }
                continue;
            }
            dirSum += w;
            if (dirIdx < 0 || min(rnd(seed), 0.99999994) * dirSum < w) {
                dirIdx = i;
                dirWeight = w;
            }
        } else {
            float w = smart_light_weight_gl(i, hitPos);
            if (w <= 0.0) continue;
            localSum += w;
            if (localIdx < 0 || min(rnd(seed), 0.99999994) * localSum < w) {
                localIdx = i;
                localWeight = w;
            }
        }
    }

}

int rtSelectWeightedLight(
    vec3 hitPos,
    bool excludeFills,
    inout uint seed,
    out float pdfOut,
    out uint fillMask,
    out int nextTailFill,
    out int lastTailFill
) {
    pdfOut = 0.0;
    int dirIdx, localIdx;
    float dirWeight, dirSum, localWeight, localSum;
    rtSelectLightClasses(hitPos, excludeFills, seed, dirIdx, dirWeight, dirSum,
                         localIdx, localWeight, localSum,
                         fillMask, nextTailFill, lastTailFill);

    bool hasDir = (dirIdx >= 0 && dirSum > 0.0);
    bool hasLocal = (localIdx >= 0 && localSum > 0.0);
    if (!hasDir && !hasLocal) {
        return -1;
    }
    if (hasDir && !hasLocal) {
        pdfOut = dirWeight / dirSum;
        return dirIdx;
    }
    if (!hasDir && hasLocal) {
        pdfOut = localWeight / localSum;
        return localIdx;
    }

    float rawDirProb = dirSum / (dirSum + localSum);
    float dirProb = clamp(rawDirProb, RT_LIGHT_CLASS_FLOOR, RT_LIGHT_CLASS_CEILING);
    if (min(rnd(seed), 0.99999994) < dirProb) {
        pdfOut = dirProb * (dirWeight / dirSum);
        return dirIdx;
    }
    pdfOut = (1.0 - dirProb) * (localWeight / localSum);
    return localIdx;
}

RtSurfaceLights beginRtSurfaceLights(vec3 hitPos, inout uint seed) {
    RtSurfaceLights selection;
    selection.sampled = rtSelectWeightedLight(
        hitPos,
        true,
        seed,
        selection.samplePdf,
        selection.fillMask,
        selection.nextTailFill,
        selection.lastTailFill
    );
    selection.sampledLocal = -1;
    selection.samplePdfLocal = 0.0;
    return selection;
}

// First hit: one directional AND one local light, each with its own class
// probability. The single-pick version gives the sun at most 0.2, so a sunlit
// pixel jumps between 0 and 5x from frame to frame; accumulation hides that,
// a moving camera does not. Costs one more shadow ray where both classes exist.
RtSurfaceLights beginRtSurfaceLightsSplit(vec3 hitPos, inout uint seed) {
    RtSurfaceLights selection;
    int dirIdx, localIdx;
    float dirWeight, dirSum, localWeight, localSum;
    rtSelectLightClasses(hitPos, true, seed, dirIdx, dirWeight, dirSum,
                         localIdx, localWeight, localSum,
                         selection.fillMask, selection.nextTailFill, selection.lastTailFill);
    selection.sampled = dirSum > 0.0 ? dirIdx : -1;
    selection.samplePdf = dirSum > 0.0 ? dirWeight / dirSum : 0.0;
    selection.sampledLocal = localSum > 0.0 ? localIdx : -1;
    selection.samplePdfLocal = localSum > 0.0 ? localWeight / localSum : 0.0;
    return selection;
}

bool nextRtSurfaceLight(inout RtSurfaceLights selection, out int index, out float pdf) {
    if (selection.fillMask != 0u) {
        index = findLSB(selection.fillMask);
        selection.fillMask &= selection.fillMask - 1u;
        pdf = 1.0;
        return true;
    }

    // Keep the full light range. Beyond the mask, only the gap between two
    // known fills needs checking, and the last fill never needs reclassification.
    if (selection.nextTailFill <= selection.lastTailFill) {
        index = selection.nextTailFill++;
        while (selection.nextTailFill < selection.lastTailFill &&
               !(rtSurfaceFill(selection.nextTailFill) &&
                 smart_light_radiance_gl(selection.nextTailFill) > 0.0)) {
            ++selection.nextTailFill;
        }
        pdf = 1.0;
        return true;
    }
    if (selection.sampled >= 0) {
        index = selection.sampled;
        pdf = selection.samplePdf;
        selection.sampled = -1;
        return true;
    }
    index = selection.sampledLocal;
    pdf = selection.samplePdfLocal;
    selection.sampledLocal = -1;
    return index >= 0;
}

#endif
