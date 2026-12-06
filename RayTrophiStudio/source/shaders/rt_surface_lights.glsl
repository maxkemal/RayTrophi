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
};

const int RT_SURFACE_FILL_MASK_BITS = 32;

bool rtDirectionalLight(int index) {
    return int(lights.l[index].position.w + 0.5) == 1;
}

bool rtSurfaceFill(int index) {
    return rtDirectionalLight(index) && lights.l[index].area_u.w >= 0.5;
}

RtSurfaceLights beginRtSurfaceLights(vec3 hitPos, inout uint seed) {
    int count = int(cam.lightCount);
    RtSurfaceLights selection = RtSurfaceLights(0u, count, -1, -1, 0.0);
    int remaining = 0;
    int directional = 0;
    int firstRemaining = -1;
    for (int i = 0; i < count; ++i) {
        if (rtSurfaceFill(i)) {
            if (i < RT_SURFACE_FILL_MASK_BITS) {
                selection.fillMask |= 1u << uint(i);
            } else {
                selection.nextTailFill = min(selection.nextTailFill, i);
                selection.lastTailFill = i;
            }
        } else {
            if (remaining == 0) firstRemaining = i;
            ++remaining;
            if (rtDirectionalLight(i)) ++directional;
        }
    }
    if (remaining == 0) return selection;
    float rng = min(rnd(seed), 0.99999994);
    if (remaining == 1) {
        selection.sampled = firstRemaining;
        selection.samplePdf = 1.0;
        return selection;
    }

    float directionalProbability = float(directional) / float(remaining);
    if (rng < directionalProbability) {
        int ordinal = min(int(rng * float(remaining)), directional - 1);
        for (int i = 0; i < count; ++i) {
            if (rtDirectionalLight(i) && !rtSurfaceFill(i)) {
                if (ordinal == 0) {
                    selection.sampled = i;
                    selection.samplePdf = 1.0 / float(remaining);
                    return selection;
                }
                --ordinal;
            }
        }
        return selection;
    }

    int localCount = remaining - directional;
    if (localCount == 0) return selection;
    float reach = 1.0 - directionalProbability;
    float localRng = (rng - directionalProbability) / reach;
    float totalWeight = 0.0;
    for (int i = 0; i < count; ++i) {
        // The shared weight is zero for all directional lights, including fills.
        totalWeight += smart_light_weight_gl(i, hitPos);
    }
    if (totalWeight < 1e-6) {
        int ordinal = min(int(localRng * float(localCount)), localCount - 1);
        for (int i = 0; i < count; ++i) {
            if (!rtDirectionalLight(i)) {
                if (ordinal == 0) {
                    selection.sampled = i;
                    selection.samplePdf = reach / float(localCount);
                    return selection;
                }
                --ordinal;
            }
        }
        return selection;
    }

    float threshold = localRng * totalWeight;
    float accumulated = 0.0;
    for (int i = 0; i < count; ++i) {
        float weight = smart_light_weight_gl(i, hitPos);
        if (weight <= 0.0) continue;
        accumulated += weight;
        // Keep the last eligible light for the floating-point upper edge.
        selection.sampled = i;
        selection.samplePdf = reach * weight / totalWeight;
        if (threshold < accumulated) break;
    }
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
               !rtSurfaceFill(selection.nextTailFill)) {
            ++selection.nextTailFill;
        }
        pdf = 1.0;
        return true;
    }
    index = selection.sampled;
    pdf = selection.samplePdf;
    selection.sampled = -1;
    return index >= 0;
}

#endif
