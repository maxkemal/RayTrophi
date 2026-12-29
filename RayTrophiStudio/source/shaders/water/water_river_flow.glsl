#ifndef RT_RIVER_FLOW_GLSL
#define RT_RIVER_FLOW_GLSL
// Ripples and foam carried by the flow, in river space (m downstream, m across).
// Dual phase (Vlachos 2010): each phase drifts with the local velocity for
// one cycle and restarts while the other carries the picture, so a velocity
// that varies across the river never stretches the pattern.
// Short: beside a rock the speed changes within a metre, and a long cycle drew
// the foam out into feathers there.
const float RIVER_FLOW_CYCLE = 1.2;

struct RiverPhases {
    vec2 offset0;  // m
    vec2 offset1;
    float blend;   // weight of phase 1
};

RiverPhases riverPhases(vec2 velocity, float timeSec) {
    RiverPhases o;
    float p0 = fract(timeSec / RIVER_FLOW_CYCLE);
    float p1 = fract(timeSec / RIVER_FLOW_CYCLE + 0.5);
    o.blend = abs(0.5 - p0) * 2.0;
    // Centred on half a cycle: the pattern is undistorted at full weight.
    o.offset0 = velocity * (p0 - 0.5) * RIVER_FLOW_CYCLE;
    o.offset1 = velocity * (p1 - 0.5) * RIVER_FLOW_CYCLE + vec2(-3.7, 1.9);
    return o;
}

// Input detail slopes and footprint come from the active rendering path.
vec2 riverFlowSlope(RiverPhases ph, vec2 slope, vec2 uv0, vec2 uv1,
                    vec2 dx0, vec2 dy0, vec2 dx1, vec2 dy1, vec3 inFlowDir,
                    float speed, float depth, float waterfall, float turbulence,
                    vec2 pileSlope, out vec2 T, out float agitation,
                    out float shoal, out float riffle, out float line) {
    // Two uncorrelated phases average flat half-way: keep the ripples as tall.
    slope *= inversesqrt(max(1.0 - 2.0 * ph.blend * (1.0 - ph.blend), 0.25));
    // Still pools are nearly glass, fast and broken water stands up.
    agitation = clamp(turbulence * 0.8 + smoothstep(0.4, 3.0, speed) * 0.35, 0.0, 1.0);
    // Froude number separates broken shallows from quiet, deep reaches.
    float bedDepth = max(depth, 0.0);
    float froude = speed * inversesqrt(9.81 * max(bedDepth, 0.025));
    float moving = smoothstep(0.12, 0.70, speed);
    shoal = moving * smoothstep(0.28, 1.05, froude) *
                  (1.0 - smoothstep(0.20, 1.10, bedDepth)) * (1.0 - waterfall);
    // Filter the two advected phases independently before the phase wrap.
    vec2 k = vec2(19.0, 4.5);
    vec2 span = vec2(abs(dot(dx0,k)) + abs(dot(dy0,k)),
                     abs(dot(dx1,k)) + abs(dot(dy1,k)));
    vec2 resolved = 1.0 - smoothstep(vec2(1.2), vec2(3.14), span);
    // Bent by the ripple texture: a bare sine draws straight rungs across the bed.
    vec2 rippleDir = slope / max(length(slope), 1e-4);
    float bent = 9.0 * dot(slope, vec2(1.0, 0.7));
    vec2 crest = sin(vec2(dot(uv0,k), dot(uv1,k)) + bent);
    riffle = mix(crest.x * resolved.x, crest.y * resolved.y, ph.blend);
    line = mix(smoothstep(0.78, 0.99, crest.x) * resolved.x,
                     smoothstep(0.78, 0.99, crest.y) * resolved.y, ph.blend);
    line *= smoothstep(0.15, 0.75, rippleDir.y); // short broken crests, not full-width lines
    slope *= mix(0.025, 0.17, agitation) * mix(0.22, 1.0, moving);
    slope += vec2(0.065, 0.016) * (riffle * shoal);
    slope += pileSlope;

    // River space -> world XZ. These slopes used to be read as world X and Z,
    // so the ripples of a river flowing along Z ran across it.
    T = inFlowDir.xz;
    float tLen = length(T);
    T = tLen > 1e-3 ? T / tLen : vec2(1.0, 0.0);
    vec2 worldSlope = T * slope.x + vec2(-T.y, T.x) * slope.y;

    // Where the river runs downhill its surface is tilted: a rapid mirrored the
    // sky as if it were level.
    worldSlope += T * (clamp(inFlowDir.y / max(tLen, 0.1), -2.0, 2.0) * (1.0 - waterfall));

    return worldSlope;
}

float riverFoamEnergy(float foamPotential, float bankDist, float speed,
                      float foamAmount, bool hasFlow) {
    float energy = foamPotential;
    if (!hasFlow) {
        float bankFoam = (1.0 - smoothstep(0.0, 0.22, bankDist)) * 0.65;
        energy = max(max(energy, smoothstep(1.8, 4.5, speed) * 0.75), bankFoam);
    }
    energy = clamp(energy * clamp(0.5 + foamAmount * 2.0, 0.0, 1.5), 0.0, 1.0);

    return energy;
}

float riverSurfaceRoughness(float agitation, float waterfall) {
    return mix(mix(0.03, 0.09, agitation), 0.20, waterfall);
}
#endif
