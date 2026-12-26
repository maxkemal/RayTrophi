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
layout(location=11) in vec3 vGrain;

vec3 cellHash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(.1031,.1030,.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yzz) * q.zyx);
}

// Cell position and height are anchored to UV0, not the screen or the clock.
// 2x2 jittered grid with cell jitter in [0.15, 0.85]: nearest strand within
// radius <= 0.62 is guaranteed inside the 2x2 neighborhood (4 taps vs 9).
float coverage(vec2 uv, float h, vec2 dx, vec2 dy) {
    vec2 p = uv * 620.0;
    vec2 fw = (abs(dx) + abs(dy)) * 620.0;
    float aa = clamp(length(fw) * 0.35, 0.01, 0.48);
    vec2 baseCell = floor(p - 0.5);
    vec2 fracP = p - baseCell;
    float best = 4.0;
    float top = 1.0;
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            vec2 cell = vec2(float(x), float(y));
            vec3 r = cellHash(baseCell + cell);
            vec2 delta = cell + (0.15 + 0.70 * r.xy) - fracP;
            float d2 = dot(delta, delta);
            if (d2 < best) {
                best = d2;
                top = 0.4 + 0.6 * r.z;
            }
        }
    }
    float taper = 1.0 - h / top;
    if (taper <= 0.0) return 0.0;
    float radius = 0.62 * sqrt(taper);
    float outer = radius + aa;
    if (best >= outer * outer) return 0.0;
    return (1.0 - smoothstep(radius - aa, outer, sqrt(best))) * smoothstep(0.0, aa, radius);
}

layout(location=1) out vec2 outMotion;

void main() {
    outMotion = faunaUnknown;
    vec2 dx = dFdx(vUv), dy = dFdy(vUv);
    vec3 edgeA = -dFdx(vView), b = -dFdy(vView);
    float shellMask = vShell.y * smoothstep(0.0015, 0.003, vShell.z);
    if (shellMask < 0.003) discard;
    float alpha = coverage(vUv, vShell.x, dx, dy) * shellMask;
    if (alpha < 0.003) discard;

    vec3 n = normalize(vNormal);
    vec3 albedo = vAlbedo;
    if (vAtlas.z != 0u) {
        CoatTable t = CoatTable(vAtlas.xy);
        coatShade(t, vAtlas.z, vUv, dx, dy, edgeA, b, dx, dy, albedo, n);
        albedo *= mix(vec3(1.0), vTint, t.data[t.header[0] + vAtlas.z + 1u] == 0u ? 0.25 : 1.0);
    } else {
        albedo *= vTint;
    }
    vec3 v = normalize(vView);
    // F3: undercoat (warm, dense dark roots) -> overcoat (crisp guard-hair tips).
    float hLayer = vShell.x;
    vec3 undercoat = albedo * vec3(0.52, 0.46, 0.40);
    vec3 overcoat = albedo * vec3(1.12, 1.10, 1.06);
    albedo = mix(undercoat, overcoat, smoothstep(0.0, 0.85, hLayer));
    if (dot(n, v) < 0.0) n = -n;
    vec3 sky = mix(vSkyDown, vSkyUp, 0.5 + 0.5 * n.y);
    vec3 sunL = frame.sunDir.xyz;
    vec3 halfVec = normalize(v + sunL);
    float ndl = max(dot(n, sunL), 0.0);
    // Soft wrapped diffuse for deep fur scattering + grazing rim translucency.
    float wrapNdl = clamp((dot(n, sunL) + 0.35) / 1.35, 0.0, 1.0);
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float rim = pow(1.0 - ndv, 3.0) * (0.25 + 0.75 * hLayer);
    float backScatter = pow(clamp(dot(v, -sunL), 0.0, 1.0), 3.0) * rim * 0.45;
    // Kajiya-Kay directional strand specular along hair flow tangent vGrain.
    vec3 tangent = normalize(vGrain + n * (0.15 * hLayer));
    float tdh = dot(tangent, halfVec);
    float sinTH = sqrt(max(0.0, 1.0 - tdh * tdh));
    float specExp = mix(24.0, 72.0, 1.0 - clamp(vRoughness, 0.0, 1.0));
    float hairSpec = pow(sinTH, specExp) * (0.035 + 0.045 * hLayer) * ndl;
    vec3 lit = sky * albedo * (1.0 + 0.25 * rim) +
               vSun * (albedo * ((wrapNdl / PI) + backScatter) + vec3(hairSpec));
    outColor = vec4(encode(min(lit, vec3(200.0))), alpha);
}
