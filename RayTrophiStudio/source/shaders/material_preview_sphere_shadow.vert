#version 450

// Per-instance attributes (binding 0, stride 48, VK_VERTEX_INPUT_RATE_INSTANCE)
layout(location = 0) in vec4 inCenterRadius;

layout(location = 0) noperspective out vec3 vSphereNear;
layout(location = 1) noperspective out vec3 vSphereFar;
layout(location = 2) flat out vec4 vSphereCenterRadius;

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;

    uvec4 materialMeta;
} pc;

void main() {
    vSphereCenterRadius = inCenterRadius;

    if (inCenterRadius.w <= 0.0) {
        vSphereNear = vec3(0.0);
        vSphereFar = vec3(0.0);
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec2 lower = vec2(1.0);
    vec2 upper = vec2(-1.0);
    float minDepth = 1.0;
    bool crossesEye = false;
    bool anyInFront = false;
    for (int i = 0; i < 8; ++i) {
        vec3 corner = vec3((i & 1) != 0 ? 1.0 : -1.0,
                           (i & 2) != 0 ? 1.0 : -1.0,
                           (i & 4) != 0 ? 1.0 : -1.0);
        vec4 clip = pc.viewProj * vec4(inCenterRadius.xyz + corner * inCenterRadius.w, 1.0);
        crossesEye = crossesEye || clip.w <= 0.00001;
        anyInFront = anyInFront || clip.w > 0.00001;
        if (clip.w > 0.00001) {
            float invW = 1.0 / clip.w;
            lower = min(lower, clip.xy * invW);
            upper = max(upper, clip.xy * invW);
            minDepth = min(minDepth, clip.z * invW);
        }
    }
    if (crossesEye) {
        lower = vec2(-1.0);
        upper = vec2(1.0);
        minDepth = 0.0;
    }
    lower = clamp(lower, vec2(-1.0), vec2(1.0));
    upper = clamp(upper, vec2(-1.0), vec2(1.0));
    minDepth = clamp(minDepth - 1e-4, 0.0, 1.0);

    const vec2 corners[6] = vec2[6](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
                                   vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
    vec2 ndc = mix(lower, upper, corners[gl_VertexIndex]);
    mat4 inverseVP = inverse(pc.viewProj);
    vec4 nearPoint = inverseVP * vec4(ndc, 0.0, 1.0);
    vec4 farPoint = inverseVP * vec4(ndc, 0.9999, 1.0);
    vSphereNear = nearPoint.xyz / nearPoint.w;
    vSphereFar = farPoint.xyz / farPoint.w;
    gl_Position = anyInFront ? vec4(ndc, minDepth, 1.0) : vec4(2.0, 2.0, 0.0, 1.0);
}
