#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#include "fauna_common.glsl"
#include "fauna_atlas.glsl"
layout(location=7) in vec2 vUv;
layout(location=10) flat in vec3 vTint;
layout(location=8) flat in uvec3 vAtlas;

layout(location=0) in vec3 vNormal;
layout(location=1) in vec3 vAlbedo;
layout(location=2) in vec3 vView;
layout(location=3) in vec3 vSun;
layout(location=4) flat in vec3 vSkyUp;
layout(location=5) flat in vec3 vSkyDown;
layout(location=6) in float vRoughness;
layout(location=0) out vec4 outColor;

layout(location=9) in vec3 vShell;

vec3 cellHash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(.1031,.1030,.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yzz) * q.zyx);
}

// Cell position and height are anchored to UV0, not the screen or the clock.
float coverage(vec2 uv, float h) {
    vec2 p = uv * 620.0;
    float aa = clamp(length(fwidth(p)) * 0.35, 0.01, 0.48);
    float best = 4.0;
    float top = 1.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 cell = vec2(x,y);
            vec3 r = cellHash(floor(p) + cell);
            vec2 delta = cell + r.xy - fract(p);
            if (dot(delta,delta) < best) {
                best = dot(delta,delta);
                top = 0.4 + 0.6 * r.z;
            }
        }
    }
    float radius = 0.62 * pow(max(0.0,1.0-h/top),0.6);
    return (1.0 - smoothstep(radius-aa,radius+aa,sqrt(best))) * smoothstep(0.0,aa,radius);
}

layout(location=1) out vec2 outMotion;

void main() {
    outMotion = faunaUnknown;
    vec3 n = normalize(vNormal);
    vec3 albedo = vAlbedo;
    vec2 dx = dFdx(vUv), dy = dFdy(vUv);
    vec3 edgeA = -dFdx(vView), b = -dFdy(vView);
    float alpha = coverage(vUv,vShell.x) * vShell.y * smoothstep(0.0015,0.003,vShell.z);
    if (alpha < 0.003) discard;
    if (vAtlas.z != 0u) {
        CoatTable t = CoatTable(vAtlas.xy);
        coatShade(t, vAtlas.z, vUv, dx, dy, edgeA, b, dx, dy, albedo, n);
        albedo *= mix(vec3(1), vTint, t.data[t.header[0]+vAtlas.z+1] == 0u ? 0.25 : 1.0);
    } else {
        albedo *= vTint;
    }
    vec3 v = normalize(vView);
    albedo *= 0.55 + 0.6 * vShell.x;
    if (dot(n, v) < 0.0) n = -n;
    vec3 sky = mix(vSkyDown, vSkyUp, 0.5 + 0.5 * n.y);
    vec3 h = normalize(v + frame.sunDir.xyz);
    float ndl = max(dot(n, frame.sunDir.xyz), 0.0);
    float ndh = max(dot(n, h), 0.0);
    float a = max(0.04, vRoughness * vRoughness);
    float d = ndh * ndh * (a * a - 1.0) + 1.0;
    float spec = 0.04 * a * a / (4.0 * PI * d * d);
    vec3 lit = sky * albedo + vSun * ndl * (albedo / PI + spec);
    outColor = vec4(encode(min(lit, vec3(200.0))), alpha);
}
