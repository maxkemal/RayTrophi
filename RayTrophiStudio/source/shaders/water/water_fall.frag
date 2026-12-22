#version 450
#extension GL_GOOGLE_include_directive : enable

// W6b: torn outer curtain and spray of a waterfall, blended over the ribbon.
// No depth writes: the hardware test against the ribbon hides what is behind it.

#define WATER_SHADOW_ONE_TAP // many layers of spray: one comparison each
#include "water_rt_shade.glsl"
#include "water_river_common.glsl"
#define WATER_FALL_SHADING
#include "water_fall.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) flat in float inKind;
layout(location = 2) in vec4 inA;
layout(location = 3) in vec4 inB;
layout(location = 4) in vec4 inC;

layout(location = 0) out vec4 outColor;
// Blended with MAX (see createSlwPipelineAndPass); the pipeline masks the
// motion attachment, spray keeps the motion of what is behind it.
layout(location = 2) out float outReactive;

void main() {
    // Derivatives first: they are undefined once a neighbour was discarded.
    vec2 gAcross = vec2(dFdx(inC.x), dFdy(inC.x));
    vec2 gFlight = vec2(dFdx(inA.w), dFdy(inA.w));
    vec2 gx = dFdx(inA.xy), gy = dFdy(inA.xy);

    float tolerance;
    float gap = riverSceneGap(tolerance);
    if (gap < -tolerance || isInsideClipVolume(inWorldPos)) {
        discard;
    }
    float timeSec = pc.cameraPosTime.w;
    vec3 toCam = pc.cameraPosTime.xyz - inWorldPos;
    float viewDist = max(length(toCam), 1e-4);
    vec3 viewDir = toCam / viewDist;
    float sunLen2 = dot(pc.sunDirIntensity.xyz, pc.sunDirIntensity.xyz);
    vec3 sunDir = sunLen2 > 1e-6 ? pc.sunDirIntensity.xyz * inversesqrt(sunLen2) : vec3(0.35, 0.72, 0.59);
    gWaterSunVisibility = waterSunVisibility(inWorldPos, sunDir);
    vec3 sunRad = waterSunRadiance(sunDir);
    vec3 ambient = waterSkyAmbient();
    // Drops scatter forward: spray glows when the sun is behind it. The
    // isotropic part stands for light bounced many times inside the cloud.
    float phase = waterHenyeyGreenstein(-dot(viewDir, sunDir), 0.62);
    vec3 sprayLight = ambient * 0.9 + sunRad * (0.16 + 0.55 * phase);

    if (inKind < 0.5) {
        // Loose strands in front of the main sheet, none while it is closed.
        WaterFallSheet s = waterFallSheet(inC.x * 1.13 + 7.0, inA.w * 0.97, inB.w, inC.z, timeSec, viewDist, gAcross, gFlight);
        float edge = 1.0 - abs(inC.x) / max(inC.y, 1e-3);
        float cover = smoothstep(0.50, 0.72, s.density) * s.torn;
        cover *= smoothstep(0.0, 0.22, edge + (s.density - 0.5) * 0.3);
        float alpha = cover * 0.8 * smoothstep(-tolerance, 0.10, gap);
        if (alpha < 0.01) {
            discard;
        }
        vec3 side = normalize(cross(inA.xyz, inB.xyz));
        vec3 n = normalize(inB.xyz + side * s.slope.x - inA.xyz * s.slope.y);
        if (dot(n, viewDir) < 0.0) n = -n;
        // Wrapped diffuse: a strand is a bundle of drops, not a wall.
        float wrap = clamp(dot(n, sunDir) * 0.6 + 0.4, 0.0, 1.0);
        vec3 color = ambient * 0.9 + sunRad * (wrap / WATER_V4_PI + 0.35 * phase);
        color *= 0.60 + 0.45 * s.froth;
        outColor = vec4(waterSanitizeRgb(color), alpha);
        outReactive = alpha * 0.6;
        return;
    }

    vec2 p = inA.xy;
    float r2 = dot(p, p);
    if (r2 >= 1.0 || inA.w <= 0.002) {
        discard;
    }
    float body = (1.0 - r2) * (1.0 - r2);
    bool splash = inKind > 1.5;
#ifdef WATER_MOBILE_TIER
    float n = 0.6;
#else
    // Eats holes into the disc so that it reads as spray, not as a ball.
    vec2 q = p * (splash ? 3.6 : 1.7) + inB.z * 91.0;
    float n = waterFallNoise(q + inA.z * 1.3) * 0.62 + waterFallNoise(q * 2.7 - inA.z) * 0.38;
    if (splash) {
        // Drops and ligaments: the lace of the foam, seen against the air.
        float k = 0.16;
        float drops = textureGrad(uWaterDetail, p * k + inB.z * 7.0, gx * k, gy * k).r;
        n = n * 0.55 + drops * 0.45;
    }
#endif
    float holes = splash ? smoothstep(0.38, 0.75, n + body * 0.25) : smoothstep(0.10, 0.85, n + body * 0.3);
    float soft = inB.y * (splash ? 0.4 : 0.8);
    float alpha = inA.w * body * holes;
    alpha *= smoothstep(0.0, max(soft, 0.05), gap);
    // The pool cuts the cards along a line without this.
    alpha *= smoothstep(-0.02, max(0.35 * inB.y, 0.08), inWorldPos.y - inB.x);
    if (alpha < 0.004) {
        discard;
    }
    vec3 color = sprayLight;
#ifndef WATER_MOBILE_TIER
    if (!splash) {
        // Bow in the haze, 40.6 (violet) to 42.4 degrees (red) from the antisolar point.
        float deg = degrees(acos(clamp(dot(-viewDir, -sunDir), -1.0, 1.0)));
        vec3 d = (vec3(deg) - vec3(42.2, 41.5, 40.7)) / vec3(0.75, 0.7, 0.75);
        color += sunRad * exp(-d * d) * 0.12;
    }
#endif
    outColor = vec4(waterSanitizeRgb(color), alpha);
    outReactive = alpha * 0.6;
}
