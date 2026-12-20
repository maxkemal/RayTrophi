#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_rt_shade.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in float inAlong;
layout(location = 2) in vec3 inFlowDir;
layout(location = 3) in float inCrossUV;
layout(location = 4) in vec4 inHydrology; // x = depth, y = speed, z = foamPotential, w = waterfallFactor

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;
layout(set = 0, binding = 1) uniform sampler2D uSceneDepth;

layout(std140, set = 0, binding = 2) uniform RiverParams {
    vec4 cameraPosTime;      // xyz = camera world pos, w = time seconds (wrapped)
    vec4 sunDirIntensity;    // xyz = normalized dir to sun, w = sun intensity
    vec4 absorptionDensity;  // rgb = absorptionRgb, w = absorptionDensity
    vec4 scatteringAniso;    // rgb = scatteringRgb, w = scatteringAnisotropy
    vec4 screenInvSizeDepth; // xy = 1/screenSize, z = nearPlane, w = farPlane
    vec4 foamShoreParams;    // x = foamAmount, y = shoreDistance, z = shoreIntensity, w = roughness
    vec4 clipMeta;           // x = clipCount (0..4)
    vec4 lakeBoundsMin;
    vec4 lakeBoundsMax;
    vec4 clipBounds[8];
} pc;

bool isInsideClipVolume(vec3 worldPos) {
    int count = int(pc.clipMeta.x + 0.5);
    for (int i = 0; i < 4; ++i) {
        if (i >= count) break;
        vec3 bmin = pc.clipBounds[i * 2].xyz;
        vec3 bmax = pc.clipBounds[i * 2 + 1].xyz;
        if (worldPos.x >= bmin.x && worldPos.x <= bmax.x &&
            worldPos.y >= bmin.y && worldPos.y <= bmax.y &&
            worldPos.z >= bmin.z && worldPos.z <= bmax.z) {
            return true;
        }
    }
    return false;
}

layout(location = 0) out vec4 outColor;

// Dual-phase analytic flow normal (Vlachos 2010 spirit: zero UV stretching over time).
vec2 evaluateRiverFlowSlope(vec2 riverUV, float speed, float timeSec, float cycleSec) {
    float cycle = max(cycleSec, 0.25);
    float p0 = fract(timeSec / cycle);
    float p1 = fract(timeSec / cycle + 0.5);
    float blend = abs(0.5 - p0) * 2.0;

    float travel = max(speed, 0.2) * cycle;
    vec2 uv0 = vec2(riverUV.x - p0 * travel, riverUV.y);
    vec2 uv1 = vec2(riverUV.x - p1 * travel, riverUV.y);

    float s0 = cos(uv0.x * 2.1 + sin(uv0.y * 3.4)) * 0.14 +
               cos(uv0.x * 4.7 - uv0.y * 5.2) * 0.08;
    float s1 = cos(uv1.x * 2.1 + sin(uv1.y * 3.4)) * 0.14 +
               cos(uv1.x * 4.7 - uv1.y * 5.2) * 0.08;
    float t0 = cos(uv0.y * 3.9 - uv0.x * 1.8) * 0.12;
    float t1 = cos(uv1.y * 3.9 - uv1.x * 1.8) * 0.12;
    return mix(vec2(s0, t0), vec2(s1, t1), blend);
}

void main() {
    if (isInsideClipVolume(inWorldPos)) {
        discard;
    }

    float depth = max(inHydrology.x, 0.0);
    float speed = max(inHydrology.y, 0.1);
    float foamPotential = clamp(inHydrology.z, 0.0, 1.0);
    float waterfall = clamp(inHydrology.w, 0.0, 1.0);
    float timeSec = pc.cameraPosTime.w;

    vec3 toCam = pc.cameraPosTime.xyz - inWorldPos;
    vec3 viewDir = toCam / max(length(toCam), 1e-4);
    float sunLen2 = dot(pc.sunDirIntensity.xyz, pc.sunDirIntensity.xyz);
    vec3 sunDir = (sunLen2 > 1e-6)
        ? (pc.sunDirIntensity.xyz * inversesqrt(sunLen2))
        : vec3(0.35, 0.72, 0.59);

    // River ribbon UV: along downstream (m) x cross channel (m).
    vec2 riverUV = vec2(inAlong, (inCrossUV - 0.5) * 8.0);
    vec2 flowSlope = evaluateRiverFlowSlope(riverUV, speed, timeSec, 2.2);
    vec3 normal = normalize(vec3(-flowSlope.x, 1.0, -flowSlope.y));

    // Align base normal slightly with waterfall sheet slope.
    if (waterfall > 0.05) {
        vec3 fallNormal = normalize(vec3(-inFlowDir.z, 0.15, inFlowDir.x));
        normal = normalize(mix(normal, vec3(0.0, 1.0, 0.0), 0.15));
        normal = normalize(mix(normal, normalize(normal + fallNormal * 0.5), waterfall * 0.4));
    }

    vec2 screenUV = gl_FragCoord.xy * pc.screenInvSizeDepth.xy;
    vec2 refractUV = clamp(screenUV + normal.xz * 0.014, vec2(0.001), vec2(0.999));
    vec3 bedColor = waterSanitizeRgb(texture(uSceneColor, refractUV).rgb);

    // Physical Beer-Lambert absorption based on river hydrology depth.
    vec3 trans = waterBeerLambert(pc.absorptionDensity.rgb, pc.absorptionDensity.w, depth);
    vec3 scatter = pc.scatteringAniso.rgb * (0.35 + 0.65 * max(sunDir.y, 0.0));
    // Single attenuation: bed * T + inscatter * (1 - T) (was bed * T^2, B8).
    vec3 refracted = bedColor * trans + scatter * (vec3(1.0) - trans);

    // Fresnel + sky gradient + crisp sun highlight.
    float fresnel = waterFresnelDielectric(dot(normal, viewDir), 1.333);
    vec3 reflDir = reflect(-viewDir, normal);
    vec3 skyColor = mix(vec3(0.14, 0.28, 0.46), vec3(0.58, 0.75, 0.90),
                        clamp(1.0 - abs(reflDir.y), 0.0, 1.0));
    float spec = waterGgxSpecular(normal, viewDir, sunDir, mix(0.03, 0.16, waterfall));
    vec3 color = mix(refracted, skyColor * max(pc.sunDirIntensity.w, 0.35), fresnel)
               + vec3(spec * pc.sunDirIntensity.w * 2.0);

    // Bank proximity + rapids + waterfall aerated whitewater sheet via Voronoi lace.
    float bankDist = min(inCrossUV, 1.0 - inCrossUV) * 2.0; // 0 = bank, 1 = center
    float bankFoam = (1.0 - smoothstep(0.0, 0.22, bankDist)) * 0.65;
    float rapidEnergy = max(foamPotential, smoothstep(1.8, 4.5, speed) * 0.75);
    float sheetStreak = 0.5 + 0.5 * sin(inAlong * 4.5 - timeSec * speed * 4.2 + inCrossUV * 18.0);
    float fallFoam = waterfall * mix(0.55, 1.0, sheetStreak);

    vec2 advectPos = vec2(inAlong - timeSec * speed * 0.65, riverUV.y);
    float foamMask = waterCellularFoamMask(advectPos, timeSec,
                                           max(max(bankFoam, rapidEnergy), fallFoam));

    vec3 foamColor = vec3(0.92, 0.96, 0.99) * (0.45 + 0.55 * max(sunDir.y, 0.0));
    color = mix(color, foamColor, foamMask);

    // Soft bank alpha feathering.
    float edgeAlpha = mix(smoothstep(0.0, 0.12, bankDist), 0.88, waterfall);
    outColor = vec4(waterSanitizeRgb(color), edgeAlpha);
}
