#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_dynamic.glsl"
#include "water_fall.glsl"

layout(location = 0) in vec4 inPosAlong;       // xyz = world pos, w = along distance (m)
layout(location = 1) in vec4 inFlowCross;      // xyz = flow tangent, w = cross UV (0..1)
layout(location = 2) in vec4 inHydrology;      // x = depth, y = speed, z = foamPotential, w = waterfallFactor
layout(location = 3) in vec4 inSection;        // x = river width (m), y = along / river length, z = seconds since the lip, w = metres fallen

layout(push_constant) uniform RiverPush {
    mat4 viewProj;
    vec4 timeParams; // x = timeSeconds (wrapped), y = waveAmp, z = mean river speed (m/s), w = flow field bound
    vec4 cameraDyn;  // xy = camera world XZ, z = dynamic waves live, w = camera world Y
} pc;

// W6a flow field (WaterRiverFlow.h), x = downstream, y = across.
// Layer 1: height offset (m), turbulence.
layout(set = 0, binding = 4) uniform sampler2DArray uRiverFlow;
// W4b dynamic waves (wakes, impacts), world-locked around the camera.
layout(set = 0, binding = 5) uniform sampler2D uDynamicWaves;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out float outAlong;
layout(location = 2) out vec3 outFlowDir;
layout(location = 3) out float outCrossUV;
layout(location = 4) out vec4 outHydrology;
layout(location = 5) out vec4 outSection;      // inSection

void main() {
    vec3 pos = inPosAlong.xyz;
    float timeSec = pc.timeParams.x;
    float rapid = smoothstep(0.25, 1.0, inHydrology.z);
    float bankMask = sin(clamp(inFlowCross.w, 0.0, 1.0) * 3.14159265);

    // Subtle analytic undulation, zero at the banks. ★ One speed for the whole
    // river: time * a speed that varies along it shears the phase without
    // bound, and the waves got shorter the longer the clock ran.
    float wave = sin(inPosAlong.w * 1.4 - timeSec * max(pc.timeParams.z, 0.2) * 2.1 + inFlowCross.w * 3.0)
               * pc.timeParams.y * (0.25 + 0.75 * rapid) * bankMask;
    // The water stands up in front of a rock and dips behind it.
    if (pc.timeParams.w > 0.5) {
        wave += textureLod(uRiverFlow, vec3(inSection.y, inFlowCross.w, 1.0), 0.0).x;
    }
    if (pc.cameraDyn.z > 0.5) {
        wave += waterDynamicHeight(uDynamicWaves, pos.xz, pc.cameraDyn.xy) * bankMask;
    }
    // A fall keeps its ballistic line: lifting a steep sheet slides it along itself.
    float fall = clamp(inHydrology.w, 0.0, 1.0);
    pos.y += wave * (1.0 - fall);
    // It bulges off that line as it breaks up, so it has an outline of its own.
    if (fall > 0.0) {
        float len = length(inFlowCross.xz);
        vec2 ahead = len > 1e-4 ? inFlowCross.xz / len : vec2(1.0, 0.0);
        vec3 down = normalize(inFlowCross.xyz);
        vec3 away = normalize(vec3(-ahead.x * down.y, length(down.xz), -ahead.y * down.y));
        float grow = smoothstep(0.0, 4.0, inSection.w);
        float across = (inFlowCross.w - 0.5) * inSection.x;
        pos += away * (waterFallBulge(across, inSection.z, timeSec) * fall * (0.03 + 0.22 * grow) *
                       smoothstep(0.0, 0.5, inSection.w));
    }

    outWorldPos = pos;
    outAlong = inPosAlong.w;
    outFlowDir = normalize(inFlowCross.xyz);
    outCrossUV = inFlowCross.w;
    outHydrology = inHydrology;
    outSection = inSection;
    gl_Position = pc.viewProj * vec4(pos, 1.0);
}
