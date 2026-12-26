#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_rt_shade.glsl"
#include "water_dynamic.glsl"
#include "water_river_common.glsl"
#define WATER_FALL_SHADING
#include "water_fall.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in float inAlong;
layout(location = 2) in vec3 inFlowDir;

float waterSampleTurbidity(vec3 p, float bedDepth, float speed) {
    if (pc.lakeBoundsMin.w <= 0.0) return 0.0;
    vec2 flow = inFlowDir.xz * (speed / max(length(inFlowDir.xz), 0.001));
    float bed = exp(-0.85 * max(bedDepth, 0.0));
    return pc.lakeBoundsMin.w * waterSedimentField(
        p, bed, bed * smoothstep(0.3, 2.0, speed), flow, pc.cameraPosTime.w);
}
layout(location = 3) in float inCrossUV;
layout(location = 4) in vec4 inHydrology; // x = depth, y = speed, z = foamPotential, w = waterfallFactor
layout(location = 5) in vec4 inSection;   // x = width (m), y = along / river length, z = seconds since the lip, w = metres fallen
layout(location = 6) in vec2 inWaveDispVel; // x = clamped height offset (m), y = vertical wave velocity (m/s)

// W6a flow field baked from the bed and the rocks (WaterRiverFlow.h), x =
// downstream, y = across. Layer 0: velocity along, across (m/s), depth (m),
// foam. Layer 1: height offset (m), turbulence.
layout(set = 0, binding = 4) uniform sampler2DArray uRiverFlow;
// W4b dynamic waves around the camera (wakes, impacts).
layout(set = 0, binding = 5) uniform sampler2D uDynamicWaves;

layout(location = 0) out vec4 outColor;
#include "water_temporal.glsl"

// Ripples and foam carried by the flow, in river space (m downstream, m across).
// Dual phase (Vlachos 2010): each phase drifts with the local velocity for
// one cycle and restarts while the other carries the picture, so a velocity
// that varies across the river never stretches the pattern.
// Short: beside a rock the speed changes within a metre, and a long cycle drew
// the foam out into feathers there.
const float RIVER_FLOW_CYCLE = 1.2;

// Slope (rms 1) of the ripples riding on the water.
vec2 riverRippleSlope(vec2 p, vec2 gx, vec2 gy) {
    vec2 s = waterDetail(p, gx, gy, 5.3).ba - 0.5;
#ifndef WATER_MOBILE_TIER
    vec2 f = waterDetail(WATER_DETAIL_TURN * p, WATER_DETAIL_TURN * gx, WATER_DETAIL_TURN * gy, 1.7).ba - 0.5;
    s = s * 0.8 + (f * WATER_DETAIL_TURN) * 0.6; // turned back into river space
#endif
    return s * 2.0 * WATER_DETAIL_SLOPE;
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
    // Derivatives first: they are undefined once a neighbour was discarded.
    vec2 riverUV = vec2(inAlong, (inCrossUV - 0.5) * max(inSection.x, 0.25)); // m downstream, m across
    vec2 uvDx = dFdx(riverUV), uvDy = dFdy(riverUV);
    // The pattern is stretched by the flow: filter it as wide as it really is.
    // It rides on the flow averaged over about a metre: behind a rock the speed
    // changes within a hand's breadth, and that combed the foam into hairs.
    vec2 carry = vec2(max(inHydrology.y, 0.1), 0.0);
    if (pc.dynMeta.z > 0.5) {
        vec2 at = vec2(inSection.y, inCrossUV);
        vec2 r = vec2(0.8 / max(pc.dynMeta.w, 1.0), 0.6 / max(inSection.x, 1.0));
        carry = textureLod(uRiverFlow, vec3(at, 0.0), 0.0).xy * 0.2 +
                (textureLod(uRiverFlow, vec3(at + vec2(r.x, 0.0), 0.0), 0.0).xy +
                 textureLod(uRiverFlow, vec3(at - vec2(r.x, 0.0), 0.0), 0.0).xy +
                 textureLod(uRiverFlow, vec3(at + vec2(0.0, r.y), 0.0), 0.0).xy +
                 textureLod(uRiverFlow, vec3(at - vec2(0.0, r.y), 0.0), 0.0).xy) * 0.2;
    }
    RiverPhases ph = riverPhases(carry, pc.cameraPosTime.w);
    vec2 uv0 = riverUV - ph.offset0, uv1 = riverUV - ph.offset1;
    vec2 dx0 = dFdx(uv0), dy0 = dFdy(uv0), dx1 = dFdx(uv1), dy1 = dFdy(uv1);
    // How many times longer than drawn each phase has been pulled (squared).
    float still = max(max(dot(uvDx, uvDx), dot(uvDy, uvDy)), 1e-12);
    vec2 pulled = vec2(max(dot(dx0, dx0), dot(dy0, dy0)), max(dot(dx1, dx1), dot(dy1, dy1))) / still;
    vec2 gAcross = vec2(uvDx.y, uvDy.y);
    vec2 gFlight = vec2(dFdx(inSection.z), dFdy(inSection.z));
    vec2 worldDx = dFdx(inWorldPos.xz), worldDy = dFdy(inWorldPos.xz);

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
        vec2 px = 1.0 / vec2(textureSize(uRiverFlow, 0).xy);
        // A bank crosses the grid in steps; along the flow they average out.
        foamPotential = clamp(f0.w * 0.4 + 0.3 * (textureLod(uRiverFlow, vec3(fuv + vec2(1.5 * px.x, 0.0), 0.0), 0.0).w +
                                                  textureLod(uRiverFlow, vec3(fuv - vec2(1.5 * px.x, 0.0), 0.0), 0.0).w), 0.0, 1.0);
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

    float viewDist = length(toCam);
    vec2 slope = mix(riverRippleSlope(uv0, dx0, dy0),
                     riverRippleSlope(uv1, dx1, dy1), ph.blend);
    // Two uncorrelated phases average flat half-way: keep the ripples as tall.
    slope *= inversesqrt(max(1.0 - 2.0 * ph.blend * (1.0 - ph.blend), 0.25));
    // Still pools are nearly glass, fast and broken water stands up.
    float agitation = clamp((hasFlow ? turbulence : 0.35) * 0.8 + smoothstep(0.4, 3.0, speed) * 0.35, 0.0, 1.0);
    // Froude number separates broken shallows from quiet, deep reaches.
    float bedDepth = max(depth, 0.0);
    float froude = speed * inversesqrt(9.81 * max(bedDepth, 0.025));
    float moving = smoothstep(0.12, 0.70, speed);
    float shoal = moving * smoothstep(0.28, 1.05, froude) *
                  (1.0 - smoothstep(0.20, 1.10, bedDepth)) * (1.0 - waterfall);
    // Filter the two advected phases independently before the phase wrap.
    vec2 k = vec2(19.0, 4.5);
    vec2 span = vec2(abs(dot(dx0,k)) + abs(dot(dy0,k)),
                     abs(dot(dx1,k)) + abs(dot(dy1,k)));
    vec2 resolved = 1.0 - smoothstep(vec2(1.2), vec2(3.14), span);
    // Bent by the ripple texture: a bare sine draws straight rungs across the bed.
    vec2 rippleDir = slope / max(length(slope), 1e-4);
    float bent = 9.0 * dot(slope, vec2(1.0, 0.7));
    vec2 crest = sin(vec2(dot(uv0,k), dot(uv1,k)) + bent);
    float riffle = mix(crest.x * resolved.x, crest.y * resolved.y, ph.blend);
    float line = mix(smoothstep(0.78, 0.99, crest.x) * resolved.x,
                     smoothstep(0.78, 0.99, crest.y) * resolved.y, ph.blend);
    line *= smoothstep(0.15, 0.75, rippleDir.y); // short broken crests, not full-width lines
    float bank = min(inCrossUV, 1.0 - inCrossUV) * width;
    float wetEdge = (1.0 - smoothstep(0.0, max(pc.foamShoreParams.y, 0.001), bank)) *
                    (1.0 - smoothstep(0.04, 0.34, bedDepth)) * (1.0 - waterfall) *
                    clamp(pc.foamShoreParams.z, 0.0, 1.0) * step(0.001, pc.foamShoreParams.y);
    slope *= mix(0.025, 0.17, agitation) * mix(0.22, 1.0, moving);
    slope += vec2(0.065, 0.016) * (riffle * shoal);
    slope += pileSlope;

    // River space -> world XZ. These slopes used to be read as world X and Z,
    // so the ripples of a river flowing along Z ran across it.
    vec2 T = inFlowDir.xz;
    float tLen = length(T);
    T = tLen > 1e-3 ? T / tLen : vec2(1.0, 0.0);
    vec2 worldSlope = T * slope.x + vec2(-T.y, T.x) * slope.y;

    // Where the river runs downhill its surface is tilted: a rapid mirrored the
    // sky as if it were level.
    worldSlope += T * (clamp(inFlowDir.y / max(tLen, 0.1), -2.0, 2.0) * (1.0 - waterfall));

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
    WaterFallSheet sheet = WaterFallSheet(1.0, vec2(0.0), 0.0, 0.0, 1.0);
    if (waterfall > 0.01) {
        float unitDischarge = max(inHydrology.x * inHydrology.y, 1e-3);
        sheet = waterFallSheet(riverUV.y, inSection.z, inSection.w, unitDischarge, timeSec, viewDist, gAcross, gFlight);
        vec3 down = normalize(inFlowDir);
        vec3 side = vec3(-T.y, 0.0, T.x);
        vec3 fallNormal = normalize(cross(side, down));
        if (dot(fallNormal, vec3(T.x, 0.3, T.y)) < 0.0) fallNormal = -fallNormal;
        fallNormal = normalize(fallNormal - side * sheet.slope.x - down * sheet.slope.y);
        // Seen from the cave behind it the sheet has its back to the camera.
        if (dot(fallNormal, viewDir) < 0.0) fallNormal = -fallNormal;
        normal = normalize(mix(normal, fallNormal, waterfall));
    }

    // Refraction: the bed seen through a tilted surface is shifted by about a
    // quarter of the tilt times the water above it, as large as that is on screen.
    vec2 screenUV = gl_FragCoord.xy * pc.screenInvSizeDepth.xy;
    vec3 camRight = cross(viewDir, vec3(0.0, 1.0, 0.0));
    float rightLen = length(camRight);
    camRight = rightLen > 1e-3 ? -camRight / rightLen : vec3(1.0, 0.0, 0.0);
    vec2 ahead = -viewDir.xz / max(length(viewDir.xz), 1e-3);
    float aspect = pc.screenInvSizeDepth.x / max(pc.screenInvSizeDepth.y, 1e-8);
    vec2 bend = vec2(dot(worldSlope, camRight.xz) * aspect, -dot(worldSlope, ahead) * max(viewDir.y, 0.15)); // v grows downwards
    float opticalDepth = min(bedDepth, 2.5);
    bend *= (0.32 * opticalDepth + 0.24 * shoal * sqrt(opticalDepth)) / max(viewDist, 0.5);
    // Behind a falling sheet everything breaks up.
    bend = mix(bend, sheet.slope * 0.030, waterfall);
    vec2 refractUV = clamp(screenUV + clamp(bend, vec2(-0.05), vec2(0.05)), vec2(0.001), vec2(0.999));
    float zNear = max(pc.screenInvSizeDepth.z, 0.01);
    float zFar = max(pc.screenInvSizeDepth.w, zNear + 1.0);
    float waterLin = riverLinearDepth(gl_FragCoord.z, zNear, zFar);
    float behind = riverLinearDepth(textureLod(uSceneDepth, refractUV, 0.0).r, zNear, zFar) - waterLin;
    if (behind < 0.0) { // something in front of the water: it is not under it
        refractUV = screenUV;
        behind = max(sceneGap, 0.0);
    }
    vec3 bedColor = waterSanitizeRgb(textureLod(uSceneColor, refractUV, 0.0).rgb);

    // Metres of water the light from the bed crosses: slanted by the view, and
    // no more than there is in front of whatever stands in the water.
    float cosView = clamp(dot(normal, viewDir), 0.0, 1.0);
    float path = depth / sqrt(1.0 - (1.0 - cosView * cosView) * 0.5627); // 1 / 1.333^2
    path = min(path, mix(behind * viewDist / max(waterLin, 1e-3), path, waterfall));
    float turbidity = riverSampleTurbidity(inWorldPos, bedDepth, speed);
    float crestHeight = max(inWaveDispVel.x, 0.0) + max(riffle, 0.0) * shoal * 0.08;
    vec3 absorption = pc.absorptionDensity.rgb;
    vec3 scatterRgb = pc.scatteringAniso.rgb;
    waterSedimentOptics(turbidity, absorption, scatterRgb);
    vec3 trans = waterBeerLambert(absorption, pc.absorptionDensity.w, path);
    vec3 scatter = riverVolumeInscatter(upLight, sunRad, viewDir, sunDir, normal,
                                        path, crestHeight, scatterRgb);
    // Single attenuation: bed * T + inscatter * (1 - T) (was bed * T^2, B8).
    // Wet stones on the submerged side of the bank only.
    bedColor *= 1.0 - 0.30 * wetEdge;
    vec3 refracted = bedColor * trans + scatter * (vec3(1.0) - trans);

    // Fresnel + sky gradient + crisp sun highlight.
    float fresnel = waterFresnelDielectric(dot(normal, viewDir), 1.333);
    vec3 reflDir = reflect(-viewDir, normal);
    float riverRough = mix(mix(0.03, 0.09, agitation), 0.20, waterfall);
    // A reflection that points down meets the next ripple and leaves upwards
    // from there. Mixed to the water colour it drew dark islands with a pale rim.
    vec3 skyDir = normalize(vec3(reflDir.x, max(abs(reflDir.y), 0.05), reflDir.z));
    vec3 skyColor = waterSkyRadiance(skyDir,
                                     clamp(riverRough + 0.12 * (1.0 - exp(-viewDist * 0.01)), 0.0, 1.0));
    skyColor *= mix(1.0, 0.8, smoothstep(0.0, 0.3, -reflDir.y));
    float spec = waterGgxSpecular(normal, viewDir, sunDir, riverRough);
    float sunFresnel = waterFresnelDielectric(max(dot(normalize(viewDir + sunDir), viewDir), 0.0), 1.333);
    // Foam. With a baked field it says where: rims of rocks and banks, wakes,
    // rapids. Without one: the ribbon's edges and the authored rapids.
    float bankDist = min(inCrossUV, 1.0 - inCrossUV) * 2.0; // 0 = bank, 1 = center
    float energy = foamPotential;
    if (!hasFlow) {
        float bankFoam = (1.0 - smoothstep(0.0, 0.22, bankDist)) * 0.65;
        energy = max(max(energy, smoothstep(1.8, 4.5, speed) * 0.75), bankFoam);
    }
    energy = clamp(energy * clamp(0.5 + pc.foamShoreParams.x * 2.0, 0.0, 1.5), 0.0, 1.0);

    // Drawn out along the flow, more the faster it runs.
    vec2 foamScale = vec2(mix(0.95, 0.55, smoothstep(0.3, 3.0, speed)), 1.15);
    vec2 foam0 = waterDetailFoam(uv0 * foamScale, dx0 * foamScale, dy0 * foamScale, energy);
    vec2 foam1 = waterDetailFoam(uv1 * foamScale, dx1 * foamScale, dy1 * foamScale, energy);
    // Pulled too far a lace is only stripes: churned water, its mean cover.
    vec2 churned = vec2(energy * 0.7, 0.85);
    vec2 tooFar = smoothstep(vec2(3.0), vec2(12.0), pulled);
    vec2 foam = mix(mix(foam0, churned, tooFar.x), mix(foam1, churned, tooFar.y), ph.blend);
    // Wake foam (W4b) lies where the bodies left it; the step already carried it.
    vec2 wake = waterDetailFoam(inWorldPos.xz, worldDx, worldDy, clamp(dynFoam, 0.0, 1.0));
    foam = wake.x > foam.x ? wake : foam;
    // Falling water whitens as it tears: milky at the lip, white at the base.
    float streak = shoal * line * clamp(pc.foamShoreParams.x * 2.0, 0.0, 1.0);
    float foamMask = mix(max(foam.x, streak), sheet.white, waterfall);

    // Under the foam the water is full of bubbles: milky, no bed to be seen.
    // Without this step white patches floated on clear glass.
    float air = 1.0 - exp(-3.0 * energy * energy * clamp(depth, 0.1, 1.0));
    // Glass only over the lip itself: within a metre the sheet has taken so much
    // air that the edge of the bed behind it is gone (it drew a hard line).
    air = mix(air, clamp(mix(0.45, 0.97, smoothstep(0.0, 0.8, inSection.w)) + 0.3 * sheet.white, 0.0, 1.0), waterfall);
    air = max(air, shoal * (0.08 + 0.16 * line));
    refracted = mix(refracted, waterAerated(upLight, air), air);
    vec3 color = mix(refracted, skyColor, fresnel) + spec * sunFresnel * sunRad;

    // White diffuse layer (W2a). In a fall the gaps between strands are in shade.
    float foamShade = mix(foam.y, 0.55 + 0.30 * smoothstep(0.30, 0.65, sheet.density) + 0.20 * sheet.froth, waterfall);
    vec3 foamColor = vec3(0.92, 0.96, 0.99) * upLight * min(foamShade, 1.05);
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
    vec3 prevWorldPos = inWorldPos - flow3 * (pc.temporal.y * carried)
                      - vec3(0.0, inWaveDispVel.y * pc.temporal.y * (1.0 - waterfall), 0.0);
    waterWriteTemporal(inWorldPos, prevWorldPos, edgeAlpha,
                       WATER_REACTIVE_BASE + 0.18 * foamMask + 0.25 * waterfall);
}
