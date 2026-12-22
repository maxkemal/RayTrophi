#ifndef RAYTROPHI_WATER_SHADOW_GLSL
#define RAYTROPHI_WATER_SHADOW_GLSL

// Sun visibility on the water (W2b): the SAME cascade atlas and cloud shadow
// map RayFusion's surfaces read (material_preview_shadow_data.glsl,
// previewCloudShadow), so a tree's shadow runs on from the bank over the water.
//
// Requires uSunShadowAtlas (sampler2DShadow), uCloudShadow (sampler2D) and the
// members of water_frame_block.glsl in `pc`. WATER_SHADOW_ONE_TAP: spray.

float waterCascadeTap(vec4 rect, vec2 uv, float refDepth, float texel) {
    vec2 lo = rect.xy + 0.5 * texel;
    vec2 hi = rect.xy + rect.zw - 0.5 * texel;
#if defined(WATER_SHADOW_ONE_TAP) || defined(WATER_MOBILE_TIER)
    return textureLod(uSunShadowAtlas, vec3(clamp(rect.xy + uv * rect.zw, lo, hi), refDepth), 0.0);
#else
    // Separable [1 2 1] in four hardware comparisons (sunFilterAxis).
    vec2 p = (rect.xy + uv * rect.zw) / texel - 0.5;
    vec2 base = floor(p) + 0.5;
    vec2 f = p - floor(p);
    vec2 w0 = 3.0 - 2.0 * f;
    vec2 w1 = 1.0 + 2.0 * f;
    vec2 o0 = -1.0 + (2.0 - f) / w0;
    vec2 o1 = 1.0 + f / w1;
    float lit = 0.0;
    lit += w0.x * w0.y * textureLod(uSunShadowAtlas, vec3(clamp((base + vec2(o0.x, o0.y)) * texel, lo, hi), refDepth), 0.0);
    lit += w1.x * w0.y * textureLod(uSunShadowAtlas, vec3(clamp((base + vec2(o1.x, o0.y)) * texel, lo, hi), refDepth), 0.0);
    lit += w0.x * w1.y * textureLod(uSunShadowAtlas, vec3(clamp((base + vec2(o0.x, o1.y)) * texel, lo, hi), refDepth), 0.0);
    lit += w1.x * w1.y * textureLod(uSunShadowAtlas, vec3(clamp((base + vec2(o1.x, o1.y)) * texel, lo, hi), refDepth), 0.0);
    return lit / 16.0;
#endif
}

float waterSceneSunVisibility(vec3 P, vec3 sunDir) {
    int count = min(int(pc.sunShadow.x + 0.5), 4);
    if (count <= 0) {
        return 1.0;
    }
    float texel = pc.sunShadow.y;
    // The surface counts as level: the waves' own tilt would only move the
    // receiver by centimetres and make the shadow edge crawl.
    float ndl = clamp(sunDir.y, 0.0, 1.0);
    float sinT = sqrt(max(1.0 - ndl * ndl, 0.0));
    float tanT = min(sinT / max(ndl, 0.05), 4.0);
    float lit = 0.0;
    float remaining = 1.0;
    for (int k = 0; k < count; ++k) {
        mat4 m = pc.sunCascade[k];
        vec4 rect = pc.sunCascadeRect[k];
        float perMetreX = length(vec3(m[0].x, m[1].x, m[2].x));
        float perMetreZ = length(vec3(m[0].z, m[1].z, m[2].z));
        float texelWorld = 2.0 * texel / max(perMetreX * rect.z, 1e-10);
        // Orthographic: w = 1.
        vec3 ndc = (m * vec4(P + vec3(0.0, pc.sunShadow.w + texelWorld * sinT, 0.0), 1.0)).xyz;
        vec2 uv = ndc.xy * 0.5 + 0.5;
        vec2 margin = min(uv, 1.0 - uv);
        // A tile extruded toward the sun keeps its world-space bias (sunDepthScale).
        float zScale = min(1.0, 4.0 * perMetreZ / max(perMetreX, 1e-10));
        float edge = min(min(margin.x, margin.y), min(ndc.z, 1.0 - ndc.z) / zScale);
        if (edge <= 0.0) continue;
        float weight = smoothstep(0.0, 0.06, edge);
        float bias = pc.sunShadow.z * max(0.25, 1.0 - ndl) * zScale + texelWorld * 0.5 * tanT * perMetreZ;
        lit += remaining * weight * waterCascadeTap(rect, uv, ndc.z - bias, texel);
        remaining *= 1.0 - weight;
        if (weight >= 1.0) break;
    }
    return lit + remaining; // past the last cascade: unshadowed, as the terrain is
}

float waterCloudSunVisibility(vec3 P, vec3 sunDir) {
    if (pc.cloudShadow.w < 0.5 || sunDir.y <= 0.02) {
        return 1.0;
    }
    // Where this point's sun ray crosses y = 0, the map's plane.
    vec2 g = P.xz - sunDir.xz * (P.y / sunDir.y);
    vec2 uv = (g - pc.cloudShadow.xy) * pc.cloudShadow.z + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0;
    }
    return textureLod(uCloudShadow, uv, 0.0).r;
}

float waterSunVisibility(vec3 P, vec3 sunDir) {
    if (sunDir.y <= -0.02) {
        return 1.0; // waterSunRadiance is already zero
    }
    return waterSceneSunVisibility(P, sunDir) * waterCloudSunVisibility(P, sunDir);
}

#endif // RAYTROPHI_WATER_SHADOW_GLSL
