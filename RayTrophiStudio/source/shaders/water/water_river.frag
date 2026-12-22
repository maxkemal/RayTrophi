#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_rt_shade.glsl"
#include "water_dynamic.glsl"
#include "water_river_common.glsl"
#include "water_fall.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in float inAlong;
layout(location = 2) in vec3 inFlowDir;
layout(location = 3) in float inCrossUV;
layout(location = 4) in vec4 inHydrology; // x = depth, y = speed, z = foamPotential, w = waterfallFactor
layout(location = 5) in vec4 inSection;   // x = width (m), y = along / river length, z = seconds since the lip, w = metres fallen

// W6a flow field baked from the bed and the rocks (WaterRiverFlow.h), x =
// downstream, y = across. Layer 0: velocity along, across (m/s), depth (m),
// foam. Layer 1: height offset (m), turbulence.
layout(set = 0, binding = 4) uniform sampler2DArray uRiverFlow;
// W4b dynamic waves around the camera (wakes, impacts).
layout(set = 0, binding = 5) uniform sampler2D uDynamicWaves;

layout(location = 0) out vec4 outColor;
#include "water_temporal.glsl"

// Ripples carried by the flow, in river space (m downstream, m across).
// Dual phase (Vlachos 2010): each phase drifts with the local velocity for
// one cycle and restarts while the other carries the picture, so a velocity
// that varies across the river never stretches the pattern.
const float RIVER_FLOW_CYCLE = 2.2;

vec2 riverRippleSlope(vec2 p, float detail) {
    // Slow warp: without it the few sines line up into a visible lattice.
    p += 0.7 * vec2(sin(p.y * 0.73 + p.x * 0.31), sin(p.x * 0.57 - p.y * 0.41 + 1.3));
    vec2 s = vec2(cos(p.x * 2.1 + sin(p.y * 3.4)) * 0.14 + cos(p.x * 4.7 - p.y * 5.2) * 0.08,
                  cos(p.y * 3.9 - p.x * 1.8) * 0.12);
#ifndef WATER_MOBILE_TIER
    if (detail > 0.0) {
        vec2 q = p + 0.35 * vec2(sin(p.y * 2.3 + 1.7), sin(p.x * 1.9));
        s += detail * vec2(cos(q.x * 11.3 + q.y * 3.1) + cos(q.x * 17.9 - q.y * 9.7),
                           cos(q.y * 12.7 - q.x * 4.3) + cos(q.y * 19.1 + q.x * 7.9)) * 0.045;
    }
#endif
    return s;
}

struct RiverPhases {
    vec2 offset0;  // m
    vec2 offset1;
    float blend;   // weight of phase 1
};

RiverPhases riverPhases(vec2 velocity, float timeSec) {
    RiverPhases o;
    float p0 = fract(timeSec / RIVER_FLOW_CYCLE);
    float p1 = fract(timeSec / RIVER_FLOW_CYCLE + 0.5);
    o.blend = abs(0.5 - p0) * 2.0;
    // Centred on half a cycle: the pattern is undistorted at full weight.
    o.offset0 = velocity * (p0 - 0.5) * RIVER_FLOW_CYCLE;
    o.offset1 = velocity * (p1 - 0.5) * RIVER_FLOW_CYCLE + vec2(-3.7, 1.9);
    return o;
}

void main() {
    float occlTolerance;
    float sceneGap = riverSceneGap(occlTolerance);
    if (sceneGap < -occlTolerance || isInsideClipVolume(inWorldPos)) {
        discard;
    }
    float riverThicknessFade = smoothstep(0.0, 0.12 + occlTolerance * 2.0, max(sceneGap, 0.0));

    float depth = max(inHydrology.x, 0.0);
    vec2 velocity = vec2(max(inHydrology.y, 0.1), 0.0);  // m/s downstream, across
    float foamPotential = clamp(inHydrology.z, 0.0, 1.0);
    float waterfall = clamp(inHydrology.w, 0.0, 1.0);
    float turbulence = 0.35;
    vec2 pileSlope = vec2(0.0);                          // d(height)/d(along, across)
    bool hasFlow = pc.dynMeta.z > 0.5;
    float width = max(inSection.x, 0.25);
    if (hasFlow) {
        vec2 fuv = vec2(inSection.y, inCrossUV);
        vec4 f0 = textureLod(uRiverFlow, vec3(fuv, 0.0), 0.0);
        velocity = f0.xy;
        depth = f0.z;
        foamPotential = clamp(f0.w, 0.0, 1.0);
        vec2 px = 1.0 / vec2(textureSize(uRiverFlow, 0).xy);
        turbulence = textureLod(uRiverFlow, vec3(fuv, 1.0), 0.0).y;
        float ha = textureLod(uRiverFlow, vec3(fuv + vec2(px.x, 0.0), 1.0), 0.0).x -
                   textureLod(uRiverFlow, vec3(fuv - vec2(px.x, 0.0), 1.0), 0.0).x;
        float hc = textureLod(uRiverFlow, vec3(fuv + vec2(0.0, px.y), 1.0), 0.0).x -
                   textureLod(uRiverFlow, vec3(fuv - vec2(0.0, px.y), 1.0), 0.0).x;
        pileSlope = vec2(ha / max(2.0 * px.x * pc.dynMeta.w, 1e-3), hc / max(2.0 * px.y * width, 1e-3));
    }
    if (waterfall > 0.0) {
        depth = mix(depth, max(inHydrology.x, 0.02), waterfall); // the sheet, not the drop under it
    }
    float speed = length(velocity);
    float timeSec = pc.cameraPosTime.w;

    vec3 toCam = pc.cameraPosTime.xyz - inWorldPos;
    vec3 viewDir = toCam / max(length(toCam), 1e-4);
    float sunLen2 = dot(pc.sunDirIntensity.xyz, pc.sunDirIntensity.xyz);
    vec3 sunDir = (sunLen2 > 1e-6)
        ? (pc.sunDirIntensity.xyz * inversesqrt(sunLen2))
        : vec3(0.35, 0.72, 0.59);
    gWaterSunVisibility = waterSunVisibility(inWorldPos, sunDir);
    vec3 sunRad = waterSunRadiance(sunDir);
    vec3 upLight = waterUpwardLight(sunDir);

    // River space in metres: downstream x across, at the river's real width.
    vec2 riverUV = vec2(inAlong, (inCrossUV - 0.5) * width);
    float viewDist = length(toCam);
    RiverPhases ph = riverPhases(velocity, timeSec);
    float detail = 1.0 - smoothstep(8.0, 30.0, viewDist);
    vec2 slope = mix(riverRippleSlope(riverUV - ph.offset0, detail),
                     riverRippleSlope(riverUV - ph.offset1, detail), ph.blend);
    slope *= hasFlow ? mix(0.3, 1.7, clamp(turbulence, 0.0, 1.0)) : 1.0;
    // Far ripples average out inside a pixel; the rougher reflection takes over.
    slope *= 1.0 / (1.0 + viewDist * 0.03);
    slope += pileSlope;

    // River space -> world XZ. These slopes used to be read as world X and Z,
    // so the ripples of a river flowing along Z ran across it.
    vec2 T = inFlowDir.xz;
    float tLen = length(T);
    T = tLen > 1e-3 ? T / tLen : vec2(1.0, 0.0);
    vec2 worldSlope = T * slope.x + vec2(-T.y, T.x) * slope.y;

    float dynFoam = 0.0;
    if (pc.dynMeta.x > 0.5) {
        WaterDynamicSample dyn = waterDynamicSample(uDynamicWaves, inWorldPos.xz, pc.cameraPosTime.xz);
        worldSlope += dyn.grad * (1.0 - waterfall);
        dynFoam = dyn.foam * (1.0 - waterfall);
    }
    float rainFade = (1.0 - smoothstep(12.0, 40.0, viewDist)) * (1.0 - waterfall);
    if (pc.dynMeta.y > 0.0 && rainFade > 0.0) {
        worldSlope += waterRainRippleGrad(inWorldPos.xz, timeSec, pc.dynMeta.y) * rainFade;
    }
    vec3 normal = normalize(vec3(-worldSlope.x, 1.0, -worldSlope.y));

    // On a fall the surface stands up: shade it in the sheet's own frame, with
    // strands that ride down on the time of flight.
    WaterFallSheet sheet = WaterFallSheet(1.0, vec2(0.0), 0.0, 0.0);
    if (waterfall > 0.01) {
        float unitDischarge = max(inHydrology.x * inHydrology.y, 1e-3);
        sheet = waterFallSheet(riverUV.y, inSection.z, inSection.w, unitDischarge, timeSec, viewDist);
        vec3 down = normalize(inFlowDir);
        vec3 side = vec3(-T.y, 0.0, T.x);
        vec3 fallNormal = normalize(cross(side, down));
        if (dot(fallNormal, vec3(T.x, 0.3, T.y)) < 0.0) fallNormal = -fallNormal;
        fallNormal = normalize(fallNormal - side * sheet.slope.x - down * sheet.slope.y);
        // Seen from the cave behind it the sheet has its back to the camera.
        if (dot(fallNormal, viewDir) < 0.0) fallNormal = -fallNormal;
        normal = normalize(mix(normal, fallNormal, waterfall));
    }

    vec2 screenUV = gl_FragCoord.xy * pc.screenInvSizeDepth.xy;
    vec2 refractUV = clamp(screenUV + normal.xz * 0.014, vec2(0.001), vec2(0.999));
    vec3 bedColor = waterSanitizeRgb(texture(uSceneColor, refractUV).rgb);

    // Physical Beer-Lambert absorption based on river hydrology depth.
    vec3 trans = waterBeerLambert(pc.absorptionDensity.rgb, pc.absorptionDensity.w, depth);
    vec3 scatter = pc.scatteringAniso.rgb * upLight;
    // Single attenuation: bed * T + inscatter * (1 - T) (was bed * T^2, B8).
    vec3 refracted = bedColor * trans + scatter * (vec3(1.0) - trans);

    // Fresnel + sky gradient + crisp sun highlight.
    float fresnel = waterFresnelDielectric(dot(normal, viewDir), 1.333);
    vec3 reflDir = reflect(-viewDir, normal);
    float riverRough = mix(0.03, 0.16, waterfall);
    vec3 skyColor = waterSkyRadiance(vec3(reflDir.x, max(reflDir.y, 0.0), reflDir.z),
                                    clamp(riverRough + 0.12 * (1.0 - exp(-viewDist * 0.01)), 0.0, 1.0));
    // A reflection that points down meets the next ripple, not the sky. Folded
    // to the horizon it drew flat beige patches (same fix as water_raster_slw).
    skyColor = mix(skyColor, scatter * 0.8 + skyColor * 0.2, smoothstep(0.0, 0.12, -reflDir.y));
    float spec = waterGgxSpecular(normal, viewDir, sunDir, riverRough);
    float sunFresnel = waterFresnelDielectric(max(dot(normalize(viewDir + sunDir), viewDir), 0.0), 1.333);
    vec3 color = mix(refracted, skyColor, fresnel) + spec * sunFresnel * sunRad;

    // Foam. With a baked field it says where: rims of rocks and banks, wakes,
    // rapids. Without one: the ribbon's edges and the authored rapids.
    float bankDist = min(inCrossUV, 1.0 - inCrossUV) * 2.0; // 0 = bank, 1 = center
    float energy = foamPotential;
    if (!hasFlow) {
        float bankFoam = (1.0 - smoothstep(0.0, 0.22, bankDist)) * 0.65;
        energy = max(max(energy, smoothstep(1.8, 4.5, speed) * 0.75), bankFoam);
    }
    energy = clamp(energy * clamp(0.5 + pc.foamShoreParams.x * 2.0, 0.0, 1.5), 0.0, 1.0);

    // Drawn out along the flow; the field moves it, so the noise's own drift is off.
    vec2 foamScale = vec2(0.8, 1.25);
    float foamMask = mix(waterCellularFoamMask((riverUV - ph.offset0) * foamScale, 0.0, energy),
                         waterCellularFoamMask((riverUV - ph.offset1) * foamScale, 0.0, energy), ph.blend);
    // Wake foam (W4b) lies where the bodies left it; the step already carried it.
    foamMask = max(foamMask, waterCellularFoamMask(inWorldPos.xz, timeSec, dynFoam));
    // Falling water whitens as it tears: glass at the lip, white at the base.
    foamMask = mix(foamMask, sheet.white, waterfall);

    vec3 foamColor = vec3(0.92, 0.96, 0.99) * upLight; // white diffuse layer (W2a)
    color = mix(color, foamColor, foamMask);

    // Soft bank alpha feathering.
    float bankAlpha = smoothstep(0.0, 0.12, bankDist);
    // The curtain frays at its sides and opens where the strands part.
    float fallAlpha = smoothstep(0.0, 0.10 + 0.25 * sheet.torn, bankDist + (sheet.density - 0.5) * 0.5 * sheet.torn) *
                      mix(1.0, smoothstep(0.22, 0.42, sheet.density), 0.85 * sheet.torn);
    float edgeAlpha = mix(bankAlpha, fallAlpha, waterfall) * riverThicknessFade;
    if (edgeAlpha < 0.01) {
        discard; // no depth from water that is not there
    }
    outColor = vec4(waterSanitizeRgb(color), edgeAlpha);
    // Foam and torn water travel with the flow; clear water shows a bed that
    // does not. The motion follows whichever of the two the pixel shows.
    vec3 flow3 = normalize(inFlowDir) * mix(velocity.x, max(inHydrology.y, 0.1), waterfall) +
                 vec3(-T.y, 0.0, T.x) * (velocity.y * (1.0 - waterfall));
    float carried = max(foamMask, waterfall * 0.8);
    waterWriteTemporal(inWorldPos, inWorldPos - flow3 * (pc.temporal.y * carried), edgeAlpha,
                       WATER_REACTIVE_BASE + 0.18 * foamMask + 0.25 * waterfall);
}
