#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#include "fauna_common.glsl"
#include "fauna_atlas.glsl"
#include "fauna_coverage.glsl"
#include "fauna_wing.glsl"
layout(location=7) in vec2 vUv;
layout(location=10) flat in vec3 vTint;
layout(location=8) flat in uvec4 vAtlas;

layout(location=0) in vec3 vNormal;
layout(location=1) in vec3 vAlbedo;
layout(location=2) in vec3 vView;
layout(location=3) in vec3 vSun;
layout(location=4) flat in vec3 vSkyUp;
layout(location=5) flat in vec3 vSkyDown;
layout(location=6) in vec2 vSurface;
layout(location=0) out vec4 outColor;

layout(location=11) in vec4 motionNow;
layout(location=12) in vec4 motionOld;
layout(location=1) out vec2 outMotion;

void main() {
    outMotion = faunaDelta(motionNow, motionOld);
    vec3 n = normalize(vNormal);
    vec3 albedo = vAlbedo;
    vec2 dx = dFdx(vUv), dy = dFdy(vUv);
    vec3 edgeA = -dFdx(vView), b = -dFdy(vView);
    if (vAtlas.z != 0u) {
        CoatTable t = CoatTable(vAtlas.xy);
        float alpha = membraneAlpha(t, vAtlas.z, vUv, dx, dy);
        if (alpha < 1.0 && membraneNoise(uvec2(gl_FragCoord.xy), uint(frame.sunDir.w),
                                         vAtlas.w) >= alpha) discard;
        coatShade(t, vAtlas.z, vUv, dx, dy, edgeA, b, dx, dy, albedo, n);
        albedo *= mix(vec3(1), vTint, t.data[t.header[0]+vAtlas.z+1] == 0u ? 0.25 : 1.0);
    } else {
        albedo *= vTint;
    }
    vec3 v = normalize(vView);
    if (dot(n, v) < 0.0) n = -n;
    vec3 sky = mix(vSkyDown, vSkyUp, 0.5 + 0.5 * n.y);
    vec3 h = normalize(v + frame.sunDir.xyz);
    float ndl = max(dot(n, frame.sunDir.xyz), 0.0);
    float ndh = max(dot(n, h), 0.0);
    float a = max(0.04, vSurface.x * vSurface.x);
    float d = ndh * ndh * (a * a - 1.0) + 1.0;
    float spec = 0.04 * a * a / (4.0 * PI * d * d);
    vec3 lit = sky * albedo + vSun * ndl * (albedo / PI + spec);
    float back = max(-dot(n, frame.sunDir.xyz), 0.0);
    lit += vSun * back * wingTransmission(albedo, vSurface.y, frame.sunDir.y) / PI;
    outColor = vec4(encode(min(lit, vec3(200.0))), 1.0);
}
