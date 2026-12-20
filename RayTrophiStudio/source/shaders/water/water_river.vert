#version 450

layout(location = 0) in vec4 inPosAlong;       // xyz = world pos, w = along distance (m)
layout(location = 1) in vec4 inFlowCross;      // xyz = flow tangent, w = cross UV (0..1)
layout(location = 2) in vec4 inHydrology;      // x = depth, y = speed, z = foamPotential, w = waterfallFactor

layout(push_constant) uniform RiverPush {
    mat4 viewProj;
    vec4 timeParams; // x = timeSeconds (wrapped), y = waveAmp, z = pad, w = pad
} pc;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out float outAlong;
layout(location = 2) out vec3 outFlowDir;
layout(location = 3) out float outCrossUV;
layout(location = 4) out vec4 outHydrology;

void main() {
    vec3 pos = inPosAlong.xyz;
    float timeSec = pc.timeParams.x;
    float speed = max(inHydrology.y, 0.2);
    float rapid = smoothstep(0.25, 1.0, inHydrology.z);
    float bankMask = sin(clamp(inFlowCross.w, 0.0, 1.0) * 3.14159265);

    // Subtle analytic river surface undulation (zero mesh tearing at banks).
    float wave = sin(inPosAlong.w * 1.4 - timeSec * speed * 2.1 + inFlowCross.w * 3.0)
               * pc.timeParams.y * (0.25 + 0.75 * rapid) * bankMask;
    pos.y += wave;

    outWorldPos = pos;
    outAlong = inPosAlong.w;
    outFlowDir = normalize(inFlowCross.xyz);
    outCrossUV = inFlowCross.w;
    outHydrology = inHydrology;
    gl_Position = pc.viewProj * vec4(pos, 1.0);
}
