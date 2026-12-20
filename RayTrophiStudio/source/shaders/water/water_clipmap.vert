#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_common.glsl"

layout(location = 0) in vec2 inLocalXZ;
layout(location = 1) in float inRingIndex;
layout(location = 2) in float inMorphFactor;

// 3-layer REPEAT Texture2DArray:
//   layer 0 = 16m  detail cascade
//   layer 1 = 64m  mid wave cascade
//   layer 2 = 256m long swell cascade
layout(set = 0, binding = 0) uniform sampler2DArray uAnimatedWaves;

layout(push_constant) uniform ClipmapPush {
    mat4 viewProj;
    vec4 cameraPosElevation; // xyz = camera world pos, w = base water elevation
    vec4 cascadeOriginSpan;  // xy = snapped origin XZ, z = unused, w = displacement scale
} pc;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec2 outWaveUV;
layout(location = 2) out float outWaveHeight;
layout(location = 3) out float outCrestFoam;
// 1 when the CAMERA is below the displaced surface at its own XZ. The fragment
// shader picks the underside path from this, not from dot(normal, view): a
// steep crest seen at grazing angle from above is not "underwater" (K2).
layout(location = 4) flat out float outCameraBelowSurface;

void main() {
    vec2 baseWorldXZ = pc.cascadeOriginSpan.xy + inLocalXZ;
    float camDist = length(baseWorldXZ - pc.cameraPosElevation.xz);

    // Distance fade prevents aliasing on distant clipmap vertices.
    float detailFade = exp(-camDist * 0.015);
    float midFade    = exp(-camDist * 0.004);

    vec4 w0 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 16.0,  0.0), 0.0) * detailFade;
    vec4 w1 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 64.0,  1.0), 0.0) * midFade;
    vec4 w2 = textureLod(uAnimatedWaves, vec3(baseWorldXZ / 256.0, 2.0), 0.0);

    vec3 disp = w0.xyz + w1.xyz + w2.xyz;
    // Keep displacement strictly continuous across clipmap ring seams.
    // Scaling by inMorphFactor (1.0 -> 0.85) previously opened a 15% tear at every ring edge.
    float dispScale = pc.cascadeOriginSpan.w;

    vec3 displaced = vec3(
        baseWorldXZ.x + disp.x * dispScale,
        pc.cameraPosElevation.w + disp.y * dispScale,
        baseWorldXZ.y + disp.z * dispScale
    );

    outWorldPos = displaced;
    outWaveUV = baseWorldXZ / 64.0;
    outWaveHeight = disp.y * dispScale;
    outCrestFoam = clamp(max(max(w0.w, w1.w), w2.w), 0.0, 1.0);

    // Surface height at the camera (undisplaced lookup; horizontal chop moves
    // it by a fraction of a metre, far inside the meniscus band).
    vec2 camXZ = pc.cameraPosElevation.xz;
    float camWave = textureLod(uAnimatedWaves, vec3(camXZ / 16.0, 0.0), 0.0).y +
                    textureLod(uAnimatedWaves, vec3(camXZ / 64.0, 1.0), 0.0).y +
                    textureLod(uAnimatedWaves, vec3(camXZ / 256.0, 2.0), 0.0).y;
    outCameraBelowSurface =
        (pc.cameraPosElevation.y < pc.cameraPosElevation.w + camWave * dispScale) ? 1.0 : 0.0;
    gl_Position = pc.viewProj * vec4(displaced, 1.0);
}
