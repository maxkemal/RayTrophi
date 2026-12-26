// Shared by the fauna_insect and fauna_animal shaders. Mirrors GpuFrame in
// src/Fauna/Render/InsectRender.cpp (std140); change both together.
#define FAUNA_MAX_LOOKS 64
#define FAUNA_MAX_ANIMALS 32

#include "fauna_shape.glsl"

struct InsectLook {
    vec4 body;  // rgb, length (m)
    vec4 wing;  // rgb, body width (m)
    vec4 edge;  // rgb, wing length (m)
    vec4 glow;  // rgb, wing width (m)
    vec4 shape; // x = wing pairs, y = 1 for clear membranes
};

layout(set = 0, binding = 0, std140) uniform Frame {
    mat4 viewProj;
    mat4 sunCascade[4];
    vec4 sunCascadeRect[4];
    vec4 sunShadow;   // cascade count, atlas texel, depth bias, normal offset
    vec4 skyEnv;      // intensity, rotation, max lod, 1 when the map is bound
    vec4 skyFallback; // rgb
    vec4 sunDir;      // toward the sun
    vec4 sunRadiance; // rgb; w = 1: the target is display encoded
    vec4 eye;         // xyz; w = pixels per metre at 1 m
    InsectLook looks[FAUNA_MAX_LOOKS];
    BeastLook beasts[FAUNA_MAX_ANIMALS];
    mat4 motionCurrent;
    mat4 motionPrevious;
    vec4 previousEye;
} frame;

// RG16F. Sky clears to +65504 and static geometry can write -65504.
const vec2 faunaUnknown = vec2(-32768.0, 0.0);
vec2 faunaDelta(vec4 now, vec4 old) {
    if (now.w <= 1e-6 || old.w <= 1e-6) {
        return faunaUnknown;
    }
    return clamp(0.5 * (old.xy / old.w - now.xy / now.w), vec2(-100), vec2(100));
}

vec3 encode(vec3 c) {
    return frame.sunRadiance.w > 0.5 ? pow(c / (1.0 + c), vec3(1.0 / 2.2)) : c;
}

#ifdef FAUNA_LIGHT
layout(set = 0, binding = 1) uniform sampler2D uSkyEnv;
layout(set = 0, binding = 2) uniform sampler2DShadow uSunShadowAtlas;

vec3 skyRadiance(vec3 d) {
    if (frame.skyEnv.w < 0.5) return max(frame.skyFallback.rgb, vec3(0.0));
    vec2 uv = vec2(fract((atan(d.z, d.x) - frame.skyEnv.y) / (2.0 * PI) + 0.5),
                   acos(clamp(d.y, -1.0, 1.0)) / PI);
    vec3 c = textureLod(uSkyEnv, uv, frame.skyEnv.z).rgb;
    return any(isnan(c)) || any(isinf(c)) ? vec3(0.0) : max(c, vec3(0.0)) * frame.skyEnv.x;
}

// One tap: what asks is smaller than a shadow texel or a vertex of something small.
float sunVisibility(vec3 P) {
    int count = min(int(frame.sunShadow.x + 0.5), 4);
    float texel = frame.sunShadow.y;
    for (int k = 0; k < count; ++k) {
        mat4 m = frame.sunCascade[k];
        vec4 rect = frame.sunCascadeRect[k];
        vec3 ndc = (m * vec4(P + vec3(0.0, frame.sunShadow.w, 0.0), 1.0)).xyz;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.02))) || any(greaterThan(uv, vec2(0.98))) ||
            ndc.z <= 0.0 || ndc.z >= 1.0) continue;
        vec2 at = clamp(rect.xy + uv * rect.zw, rect.xy + 0.5 * texel, rect.xy + rect.zw - 0.5 * texel);
        return textureLod(uSunShadowAtlas, vec3(at, ndc.z - frame.sunShadow.z), 0.0);
    }
    return 1.0;
}
#endif
