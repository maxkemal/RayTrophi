#version 450
#extension GL_GOOGLE_include_directive : require
#include "fauna_common.glsl"

layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec3 vAlbedo;
layout(location = 2) in vec3 vLocal;
layout(location = 3) in vec3 vSun;
layout(location = 4) flat in vec3 vSkyUp;
layout(location = 5) flat in vec3 vSkyDown;
layout(location = 6) flat in vec2 vKind;
layout(location = 0) out vec4 outColor;

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise(vec3 p) {
    vec3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

layout(location=11) in vec4 motionNow;
layout(location=12) in vec4 motionOld;
layout(location=1) out vec2 outMotion;

void main() {
    outMotion = faunaDelta(motionNow, motionOld);
    if (vKind.x > 0.5) { // blended as target * (1 - alpha)
        float r2 = dot(vLocal.xy, vLocal.xy);
        if (r2 >= 1.0) discard;
        outColor = vec4(0.0, 0.0, 0.0, vKind.y * 0.8 * (1.0 - r2) * (1.0 - r2));
        return;
    }
    vec3 n = normalize(vNormal);
    // Hair lies along the body: long in z, fine across. Fades before it turns into sparkle.
    float pixel = length(fwidth(vLocal));
    float fur = noise(vLocal * vec3(240.0, 240.0, 45.0)) - 0.5;
    float patches = noise(vLocal * 7.0) - 0.5;
    vec3 albedo = vAlbedo * (1.0 + 0.5 * fur * (1.0 - smoothstep(0.002, 0.008, pixel)) + 0.25 * patches);
    float ndl = dot(n, frame.sunDir.xyz);
    float direct = max((ndl + 0.15) / 1.15, 0.0); // hair lets light around the edge
    vec3 sky = mix(vSkyDown, vSkyUp, 0.5 + 0.5 * n.y);
    outColor = vec4(encode(min(albedo * (sky + vSun * direct / PI), vec3(200.0))), 1.0);
}
