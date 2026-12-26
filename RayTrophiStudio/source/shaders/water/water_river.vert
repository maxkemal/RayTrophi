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
layout(location = 6) out vec2 outWaveDispVel;  // x = clamped height offset (m), y = vertical wave velocity (m/s)

void main() {
    vec3 pos = inPosAlong.xyz;
    float timeSec = pc.timeParams.x;
    float cross01 = clamp(inFlowCross.w, 0.0, 1.0);
    float edge01 = min(cross01, 1.0 - cross01);
    float bankMask = sin(cross01 * 3.14159265);
    float bankTaper = smoothstep(0.0, 0.14, edge01);
    float rapid = smoothstep(0.25, 1.0, inHydrology.z);

    vec3 camPos = vec3(pc.cameraDyn.x, pc.cameraDyn.w, pc.cameraDyn.y);
    float camDist = length(pos - camPos);
    float fineFade = 1.0 - smoothstep(35.0, 85.0, camDist);
    float flowFade = 1.0 - smoothstep(90.0, 140.0, camDist);

    float localDepth = max(inHydrology.x, 0.0);
    float localSpeed = max(inHydrology.y, 0.0);
    float flowHeight = 0.0;
    float turbulence = 0.35;
    if (pc.timeParams.w > 0.5) {
        vec4 f0 = textureLod(uRiverFlow, vec3(inSection.y, cross01, 0.0), 0.0);
        vec4 f1 = textureLod(uRiverFlow, vec3(inSection.y, cross01, 1.0), 0.0);
        localSpeed = length(f0.xy);
        localDepth = max(f0.z, 0.0);
        flowHeight = f1.x;
        turbulence = clamp(f1.y, 0.0, 1.0);
    }

    // Subtle analytic undulation, zero at the banks. ★ One speed for the whole
    // river: time * a speed that varies along it shears the phase without
    // bound, and the waves got shorter the longer the clock ran.
    float baseOmega = max(pc.timeParams.z, 0.2) * 2.1;
    float basePhase = inPosAlong.w * 1.4 - timeSec * baseOmega + cross01 * 3.0;
    float baseAmp = pc.timeParams.y * (0.25 + 0.75 * rapid) * bankMask * fineFade;
    float wave = sin(basePhase) * baseAmp;
    float waveVelY = -cos(basePhase) * baseOmega * baseAmp;

    // Stationary standing waves anchored in fast shallow rapids (Froude number).
    float froude = localSpeed * inversesqrt(9.81 * max(localDepth, 0.025));
    float standingEnv = smoothstep(0.35, 1.15, froude) *
                        (1.0 - smoothstep(0.35, 1.60, localDepth)) *
                        clamp(turbulence * 1.15 + rapid * 0.45, 0.0, 1.0) *
                        bankTaper * fineFade;
    float stSpace = sin(inPosAlong.w * 2.6 + cross01 * 6.2831853);
    float stPhase = inPosAlong.w * 1.15 - timeSec * 0.65;
    float stAmp = pc.timeParams.y * 0.85 * standingEnv;
    wave += stSpace * cos(stPhase) * stAmp;
    waveVelY += stSpace * sin(stPhase) * 0.65 * stAmp;

    // Bow-wave pile-up in front of rocks and trough behind them; pinned at bank edges.
    wave += flowHeight * smoothstep(0.0, 0.08, edge01) * flowFade;
    if (pc.cameraDyn.z > 0.5) {
        wave += waterDynamicHeight(uDynamicWaves, pos.xz, pc.cameraDyn.xy) * bankMask * fineFade;
    }

    // Never dip below the river bed; keep crests physically bounded.
    float minDisp = -max(localDepth - 0.015, 0.0);
    float maxDisp = max(0.35, localDepth * 0.85 + 0.18);
    float clampedWave = clamp(wave, minDisp, maxDisp);
    // Zero vertical velocity when clamped tightly against the bed.
    if (clampedWave <= minDisp + 1e-4 || clampedWave >= maxDisp - 1e-4) {
        waveVelY = 0.0;
    }

    // A fall keeps its ballistic line: lifting a steep sheet slides it along itself.
    float fall = clamp(inHydrology.w, 0.0, 1.0);
    pos.y += clampedWave * (1.0 - fall);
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
    outWaveDispVel = vec2(clampedWave * (1.0 - fall), waveVelY * (1.0 - fall));
    gl_Position = pc.viewProj * vec4(pos, 1.0);
}
