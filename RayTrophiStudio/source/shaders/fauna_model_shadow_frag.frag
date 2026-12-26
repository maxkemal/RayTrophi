#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#include "fauna_atlas.glsl"
#include "fauna_coverage.glsl"

layout(location=0) in vec2 uv;
layout(location=1) flat in uvec4 atlas;

void main() {
    vec2 dx = dFdx(uv), dy = dFdy(uv);
    if (atlas.z == 0u) return;
    float alpha = membraneAlpha(CoatTable(atlas.xy), atlas.z, uv, dx, dy);
    if (alpha < 1.0 && membraneNoise(uvec2(gl_FragCoord.xy), 0u, atlas.w) >= alpha) discard;
}
