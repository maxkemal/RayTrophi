#version 450
// W2b: writes the water's own depth into the scene depth, after the Hi-Z
// pyramid was built (submerged objects must not be culled by the surface
// above them) and before TAA / FSR / fog / DoF read it. The depth test
// (LESS) keeps whichever is nearer.
layout(set = 0, binding = 0) uniform sampler2D uWaterDepth;
void main() {
    float d = texelFetch(uWaterDepth, ivec2(gl_FragCoord.xy), 0).r;
    if (d >= 1.0) {
        discard;
    }
    gl_FragDepth = d;
}
