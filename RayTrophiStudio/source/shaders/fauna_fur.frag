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
// Coarse 2x2 Voronoi macro-clumps pull fine strands into soft tufts as h grows,
// while the fine 2x2 jittered grid renders individual tapered strands (8 taps total).
vec2 coverage(vec2 uv, float h, vec2 dx, vec2 dy) {
    // Macro-clump layer (natural fur tufts).
    const float clumpFreq = 90.0;
    vec2 cp = uv * clumpFreq;
    vec2 cBase = floor(cp - 0.5);
    vec2 cFrac = cp - cBase;
    float cBest = 4.0;
    vec2 clumpVec = vec2(0.0);
    float clumpTop = 1.0;
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            vec2 cell = vec2(float(x), float(y));
            vec3 r = cellHash(cBase + cell + vec2(17.3, 41.9));
            vec2 delta = cell + (0.20 + 0.60 * r.xy) - cFrac;
            float d2 = dot(delta, delta);
            if (d2 < cBest) {
                cBest = d2;
                clumpVec = delta;
                clumpTop = 0.78 + 0.37 * r.z;
            }
        }
    }

    // Pull fine strands softly toward the nearest clump center near the tips.
    vec2 strandUv = uv + clumpVec * (h * h * 0.0022);
    const float strandFreq = 640.0;
    vec2 p = strandUv * strandFreq;
    vec2 fw = (abs(dx) + abs(dy)) * strandFreq;
    float aa = clamp(length(fw) * 0.35, 0.01, 0.48);
    vec2 baseCell = floor(p - 0.5);
    vec2 fracP = p - baseCell;
    float best = 4.0;
    float top = 1.0;
    float seed = 0.5;
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            vec2 cell = vec2(float(x), float(y));
            vec3 r = cellHash(baseCell + cell);
            vec2 delta = cell + (0.15 + 0.70 * r.xy) - fracP;
            float d2 = dot(delta, delta);
            if (d2 < best) {
                best = d2;
                top = clamp((0.38 + 0.62 * r.z) * clumpTop, 0.22, 1.0);
                seed = r.z;
            }
        }
    }
    float taper = 1.0 - h / top;
    if (taper <= 0.0) return vec2(0.0, seed);
    // Bolster the innermost shell slightly to keep silhouettes dense at close range.
    float baseBoost = mix(1.12, 1.0, smoothstep(0.0, 0.22, h));
    float radius = 0.62 * sqrt(taper) * baseBoost;
    float outer = radius + aa;
    if (best >= outer * outer) return vec2(0.0, seed);
    float cov = (1.0 - smoothstep(radius - aa, outer, sqrt(best))) * smoothstep(0.0, aa, radius);
    return vec2(cov, seed);
}

layout(location=1) out vec2 outMotion;

void main() {
    outMotion = faunaUnknown;
    vec2 dx = dFdx(vUv), dy = dFdy(vUv);
    vec3 edgeA = -dFdx(vView), b = -dFdy(vView);
    float shellMask = vShell.y * smoothstep(0.0015, 0.003, vShell.z);
    if (shellMask < 0.003) discard;
    vec2 covSeed = coverage(vUv, vShell.x, dx, dy);
    float alpha = covSeed.x * shellMask;
    if (alpha < 0.003) discard;
    float strandSeed = covSeed.y;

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
    float hLayer = vShell.x;
    // F3 polish: deep root occlusion + undercoat -> guard-hair variation.
    float rootAO = mix(0.28, 1.0, pow(max(hLayer, 0.0), 0.70));
    float strandVar = mix(0.86, 1.14, strandSeed);
    vec3 undercoat = albedo * vec3(0.48, 0.42, 0.36);
    vec3 overcoat = albedo * vec3(1.14, 1.11, 1.06) * strandVar;
    vec3 furAlbedo = mix(undercoat, overcoat, smoothstep(0.0, 0.82, hLayer)) * rootAO;

    if (dot(n, v) < 0.0) n = -n;
    vec3 sky = mix(vSkyDown, vSkyUp, 0.5 + 0.5 * n.y);
    vec3 sunL = frame.sunDir.xyz;
    vec3 halfVec = normalize(v + sunL);
    float ndl = max(dot(n, sunL), 0.0);
    // Soft wrapped diffuse for deep fur scattering + grazing rim translucency.
    float wrapNdl = clamp((dot(n, sunL) + 0.35) / 1.35, 0.0, 1.0);
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float rim = pow(1.0 - ndv, 3.0) * (0.25 + 0.75 * hLayer) * mix(0.55, 1.0, rootAO);
    float backScatter = pow(clamp(dot(v, -sunL), 0.0, 1.0), 3.0) * rim * 0.48;

    // Dual-lobe Kajiya-Kay (Marschner-inspired R primary + tinted TRT secondary sheen).
    vec3 tangent = normalize(vGrain + n * (0.12 * hLayer));
    float smoothFactor = 1.0 - clamp(vRoughness, 0.0, 1.0);
    vec3 t1 = normalize(tangent - n * (0.10 - 0.14 * strandSeed));
    float tdh1 = dot(t1, halfVec);
    float sinTH1 = sqrt(max(0.0, 1.0 - tdh1 * tdh1));
    float specExp1 = mix(32.0, 96.0, smoothFactor);
    float specR = pow(sinTH1, specExp1) * (0.04 + 0.055 * hLayer) * ndl;

    vec3 t2 = normalize(tangent + n * 0.18);
    float tdh2 = dot(t2, halfVec);
    float sinTH2 = sqrt(max(0.0, 1.0 - tdh2 * tdh2));
    float specExp2 = mix(14.0, 36.0, smoothFactor);
    float specTRT = pow(sinTH2, specExp2) * (0.045 + 0.06 * hLayer) * ndl;

    vec3 hairSpec = (vec3(specR) + albedo * specTRT) * mix(0.45, 1.0, rootAO);
    vec3 lit = sky * furAlbedo * (1.0 + 0.28 * rim) +
               vSun * (furAlbedo * ((wrapNdl / PI) + backScatter) + hairSpec);
    outColor = vec4(encode(min(lit, vec3(200.0))), alpha);
}
