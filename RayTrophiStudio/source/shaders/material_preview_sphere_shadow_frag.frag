#version 450
precision highp float;
layout(depth_greater) out float gl_FragDepth;

layout(location = 0) noperspective in vec3 vSphereNear;
layout(location = 1) noperspective in vec3 vSphereFar;
layout(location = 2) flat in vec4 vSphereCenterRadius;

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;

    uvec4 materialMeta;
} pc;

void main() {
    vec3 direction = normalize(vSphereFar - vSphereNear);
    vec3 offset = vSphereNear - vSphereCenterRadius.xyz;
    float b = dot(offset, direction);
    float r = vSphereCenterRadius.w;
    float c = dot(offset, offset) - r * r;
    float disc = b * b - c;
    if (disc < 0.0) {
        discard;
    }
    float sqrtDisc = sqrt(disc);
    float t = -b - sqrtDisc;
    if (t < 0.0) {
        t = -b + sqrtDisc;
    }
    if (t < 0.0) {
        discard;
    }
    vec3 hitPos = vSphereNear + direction * t;
    vec4 clip = pc.viewProj * vec4(hitPos, 1.0);
    float depth = clip.z / clip.w;
    if (clip.w <= 0.0 || depth < 0.0 || depth > 1.0) {
        discard;
    }
    gl_FragDepth = max(depth, gl_FragCoord.z);
}
