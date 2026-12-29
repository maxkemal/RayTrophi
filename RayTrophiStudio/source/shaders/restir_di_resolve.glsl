// DI is shaded in closest-hit. Never add a second colour estimate here.
#ifdef DI_TEMPORAL
shared uint totals[3];
void main() {
    uint lane = gl_LocalInvocationIndex;
    if (lane < 3u) totals[lane] = 0u;
    barrier();
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (giInside(p)) {
        uint i = giIndex(p);
        uint tag = currentGi[i].normalWeightMeta.y;
        uint m = (tag >> 16) & 31u;
        if (m > 0u) atomicAdd(totals[0], 1u);
        if (m > 1u) atomicAdd(totals[(tag & GI_FRESH) == 0u ? 1 : 2], 1u);
        currentGi[i].normalWeightMeta.y = (tag & 0xffffffu & ~(31u << 16)) |
                                         (min(m, gi.temporalMMax) << 16);
    }
    barrier();
    if (lane == 0u) {
        atomicAdd(giStats.candidates, totals[0]);
        atomicAdd(giStats.temporalAccepted, totals[1]);
        atomicAdd(giStats.spatialAccepted, totals[2]);
    }
}
#else
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (!giInside(p)) return;
    uint i = giIndex(p);
    GiPacked s = currentGi[i];
    // Alternate same-pixel and neighbourhood proposals without another
    // raygen fetch. The next receiver validates and reweights the proposal.
    uint seed = i * 747796405u + gi.frame;
    if (gi.spatialSamples > 0u && giRandom(seed) < 0.5) {
        float angle = giRandom(seed) * 2.0 * GI_PI;
        ivec2 q = p + ivec2(round(vec2(cos(angle), sin(angle)) * float(gi.spatialSamples)));
        if (giInside(q)) {
            GiPacked other = currentGi[giIndex(q)];
            if (((other.normalWeightMeta.y ^ s.normalWeightMeta.y) & 65535u) == 0u &&
                ((other.normalWeightMeta.y >> 16) & 31u) != 0u) {
                s = other;
                s.normalWeightMeta.y |= GI_FRESH;
            }
        }
    }
    historyGi[i] = s;
}
#endif
