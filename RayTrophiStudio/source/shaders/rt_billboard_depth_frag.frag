#version 450

layout(set = 0, binding = 0, rgba32f) uniform readonly image2D firstHitImage;
layout(location = 0) in vec2 vUV;
layout(push_constant) uniform Push {
    mat4 viewProjection;
    uvec4 extent; // RT render xy, overlay target zw
} pc;

void main() {
    ivec2 source = min(ivec2(vUV * vec2(pc.extent.xy)), ivec2(pc.extent.xy) - 1);
    vec4 hit = imageLoad(firstHitImage, source);
    if (hit.w <= 0.0) {
        discard;
    }
    vec4 clip = pc.viewProjection * vec4(hit.xyz, 1.0);
    if (clip.w <= 0.0) {
        discard;
    }
    gl_FragDepth = clamp(clip.z / clip.w, 0.0, 1.0);
}
