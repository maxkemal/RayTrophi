#version 450
#extension GL_GOOGLE_include_directive : enable

#include "water_rt_shade.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec2 inWaveUV;
layout(location = 2) in float inWaveHeight;
layout(location = 3) in float inCrestFoam;
layout(location = 4) flat in float inCameraBelowSurface;
layout(location = 5) in vec3 inPrevWorldPos;

// 3-layer REPEAT Texture2DArray: 0 = 16m detail, 1 = 64m mid, 2 = 256m swell.
layout(set = 0, binding = 0) uniform sampler2DArray uAnimatedWaves;
layout(set = 0, binding = 1) uniform sampler2DArray uFoamMap;
layout(set = 0, binding = 2) uniform sampler2D uSceneColor;
layout(set = 0, binding = 3) uniform sampler2D uSceneDepth;

layout(std140, set = 0, binding = 4) uniform SlwParams {
    vec4 cameraPosTime;      // xyz = camera world pos, w = time seconds (wrapped)
    vec4 sunDirIntensity;    // xyz = normalized dir to sun, w = sun intensity
    vec4 absorptionDensity;  // rgb = absorptionRgb, w = absorptionDensity
    vec4 scatteringAniso;    // rgb = scatteringRgb, w = scatteringAnisotropy
    vec4 screenInvSizeDepth; // xy = 1/screenSize, z = nearPlane, w = farPlane
    vec4 foamShoreParams;    // x = foamAmount, y = shoreDistance, z = shoreIntensity, w = roughness
    vec4 clipMeta;           // x = clipCount (0..4), y = isFiniteLake (0/1), z = wave height sigma (m), w = first wave layer of the body's set
    vec4 lakeBoundsMin;      // xyz = boundsMin (used when isFiniteLake > 0.5)
    vec4 lakeBoundsMax;      // xyz = boundsMax
    vec4 clipBounds[8];      // pairs: [2*i] = min, [2*i+1] = max
    vec4 sunRadiance;        // rgb = directional colour x intensity (W2a)
    vec4 skyEnv;             // x = intensity, y = rotation, z = max lod, w = env bound
    vec4 skyFallback;        // rgb = constant sky radiance when no env is bound
    vec4 shoreRegion;        // W4a: originX, originZ, 1/sizeX, 1/sizeZ of the shore field
    vec4 shoreMeta;          // x = field bound for this body, y = its water elevation, z = SDF range (m)
    vec4 shoreWave;          // W4a surf: x = Hb (m), y = T (s), z = run-up R (m), w = water time / T
    vec4 dynMeta;            // W4b: x = dynamic waves live (0/1), y = rain ring intensity 0..1
#include "water_frame_block.glsl"
} pc;

// Prefiltered sky environment RayFusion's surfaces read (W2a).
layout(set = 0, binding = 5) uniform sampler2D uSkyEnv;
#include "water_sky_env.glsl"

// Baked shore field (W4a): shore and obstacle foam, world-locked.
layout(set = 0, binding = 6) uniform sampler2D uShoreField;
#include "water_shore_field.glsl"

// W4b dynamic waves (wakes, footsteps, impacts) and rain rings.
layout(set = 0, binding = 7) uniform sampler2D uDynamicWaves;
#include "water_dynamic.glsl"

// W2b: the scene's sun cascade atlas and the cloud shadow map.
layout(set = 0, binding = 8) uniform sampler2DShadow uSunShadowAtlas;
layout(set = 0, binding = 9) uniform sampler2D uCloudShadow;
#include "water_shadow.glsl"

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
#include "water_temporal.glsl"

// Vulkan [0, 1] depth linearization (standard-Z, LESS_OR_EQUAL), cancellation-free.
float linearizeDepth(float depthSample, float zNear, float zFar) {
    float d = clamp(depthSample, 0.0, 1.0);
    if (isnan(d) || isinf(d)) {
        return zFar;
    }
    float denom = (1.0 - d) * zFar + d * zNear;
    return (zNear * zFar) / max(denom, 1e-4);
}

// Physical world-space slope from one periodic FFT cascade layer.
vec2 sampleCascadeSlope(float layer, vec2 worldXZ, float patchSize, float texelStep) {
    vec2 uv = worldXZ / patchSize;
    float hL = texture(uAnimatedWaves, vec3(uv - vec2(texelStep, 0.0), layer)).y;
    float hR = texture(uAnimatedWaves, vec3(uv + vec2(texelStep, 0.0), layer)).y;
    float hD = texture(uAnimatedWaves, vec3(uv - vec2(0.0, texelStep), layer)).y;
    float hU = texture(uAnimatedWaves, vec3(uv + vec2(0.0, texelStep), layer)).y;
    float worldDelta = 2.0 * texelStep * patchSize;
    return vec2(hL - hR, hD - hU) / max(worldDelta, 1e-3);
}

// 4-cascade real FFT normal with distance-based horizon attenuation.
// The body's wave set starts at layer pc.clipMeta.w (W1).
vec3 computeWaterNormal(vec2 worldXZ, float timeSec, float viewDist) {
    float res = max(float(textureSize(uAnimatedWaves, 0).x), 1.0);
    float texelStep = 1.0 / res;
    float lb = pc.clipMeta.w;

    float detailMask = exp(-viewDist * 0.015);
    float midMask    = exp(-viewDist * 0.004);
    float swellMask  = exp(-viewDist * 0.0008);
    float longMask   = exp(-viewDist * 0.0002);

    vec2 slope0 = sampleCascadeSlope(lb + 0.0, worldXZ, 16.0,   texelStep) * detailMask;
    vec2 slope1 = sampleCascadeSlope(lb + 1.0, worldXZ, 64.0,   texelStep) * midMask;
    vec2 slope2 = sampleCascadeSlope(lb + 2.0, worldXZ, 256.0,  texelStep) * swellMask;
    vec2 slope3 = sampleCascadeSlope(lb + 3.0, worldXZ, 1024.0, texelStep) * longMask;

    // Fine wind-driven capillary micro-detail (smoothly attenuated to avoid shimmer lines).
    float rippleMask = exp(-viewDist * 0.028);
    vec3 rippleN = waterEvaluateCapillaryNormal(worldXZ, 0.25, timeSec * 1.1, 18.0, 0.028 * rippleMask);
    // No fudge factor: heights are metres since W0, so the FFT slope IS the
    // physical slope (the old x1.65 compensated an unnormalised spectrum).
    vec2 totalSlope = (slope0 + slope1 + slope2 + slope3) + (rippleN.xz / max(rippleN.y, 0.1));
    return normalize(vec3(totalSlope.x, 1.0, totalSlope.y));
}

#ifndef WATER_MOBILE_TIER
// Lightweight screen-space reflection (zero extra passes, zero extra VRAM)
// for reflecting nearby mountains, trees, bridges, and buildings on the water.
bool traceWaterSsr(vec2 screenUV, float waterLinDepth, vec3 normal, float zNear, float zFar,
                   out vec3 hitColor, out float hitFade) {
    hitColor = vec3(0.0);
    hitFade = 0.0;
    vec2 dir = vec2(normal.x * 0.28, -abs(normal.z * 0.28) - 0.14);
    float stepLen = 0.015;
    vec2 uv = screenUV;
    for (int i = 1; i <= 8; ++i) {
        uv += dir * stepLen * float(i);
        if (uv.x <= 0.02 || uv.x >= 0.98 || uv.y <= 0.02 || uv.y >= 0.98) {
            return false;
        }
        float d = linearizeDepth(texture(uSceneDepth, uv).r, zNear, zFar);
        // Hit opaque geometry sitting closer than sky with smooth thickness fade (no popping lines).
        float delta = d - waterLinDepth;
        if (d < zFar * 0.90 && d > waterLinDepth * 0.50 && delta > -0.5 && delta < 22.0) {
            vec2 edgeDist = min(uv, 1.0 - uv);
            float edgeFade = smoothstep(0.02, 0.14, min(edgeDist.x, edgeDist.y));
            float depthFade = 1.0 - smoothstep(10.0, 22.0, max(delta, 0.0));
            float distFade = 1.0 - float(i) / 9.0;
            hitColor = min(waterSanitizeRgb(texture(uSceneColor, uv).rgb), vec3(6.0));
            hitFade = edgeFade * depthFade * distFade * 0.65;
            return true;
        }
    }
    return false;
}
#endif

void main() {
    // Take derivatives before any discard. At grazing angles the long axis
    // of a pixel covers many metres even when the horizontal pitch is small.
    vec2 seaDx = dFdx(inWorldPos.xz);
    vec2 seaDy = dFdy(inWorldPos.xz);
    float seaFootprint = sqrt(max(dot(seaDx, seaDx), dot(seaDy, seaDy)));
    // Scene occlusion, tested HERE: the pass's depth attachment is the water's
    // own (cleared each frame), so water occludes water. With only the scene
    // depth (read-only, no writes) every wave behind a crest was drawn too and
    // the last ring drawn won: flat sky-coloured sheets in the troughs of big
    // seas at grazing view. Same pixel centre as the hardware test it replaces.
    //
    // ★ Not a binary depth test at the shore: where a thin sheet of water lies
    //   almost on the terrain the two depths differ by less than the TAA
    //   jitter / depth precision, so a hard test flipped pixels every frame
    //   (shore flicker, 2026-12-21). Only water clearly BEHIND the scene is
    //   discarded; the rest fades with the water thickness (edgeAlpha below),
    //   which is continuous, so the shoreline is stable.
    float occlTolerance;
    {
        ivec2 occlSize = textureSize(uSceneDepth, 0);
        ivec2 occlPx = clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(occlSize - 1, ivec2(0)));
        float occlNear = max(pc.screenInvSizeDepth.z, 0.01);
        float occlFar = max(pc.screenInvSizeDepth.w, occlNear + 1.0);
        float sceneLin = linearizeDepth(texelFetch(uSceneDepth, occlPx, 0).r, occlNear, occlFar);
        float waterLin = linearizeDepth(gl_FragCoord.z, occlNear, occlFar);
        occlTolerance = 0.03 + waterLin * 0.002;
        if (waterLin > sceneLin + occlTolerance) {
            discard;
        }
    }
    if (pc.clipMeta.y > 0.5) {
        if (inWorldPos.x < pc.lakeBoundsMin.x || inWorldPos.x > pc.lakeBoundsMax.x ||
            inWorldPos.z < pc.lakeBoundsMin.z || inWorldPos.z > pc.lakeBoundsMax.z) {
            discard;
        }
    }
    if (isInsideClipVolume(inWorldPos)) {
        discard;
    }

    vec2 screenUV = gl_FragCoord.xy * pc.screenInvSizeDepth.xy;
    float zNear = max(pc.screenInvSizeDepth.z, 0.01);
    float zFar = max(pc.screenInvSizeDepth.w, zNear + 1.0);

    ivec2 depthSize = textureSize(uSceneDepth, 0);
    ivec2 pxCoord = clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(depthSize - 1, ivec2(0)));
    float sceneLinearDepth = linearizeDepth(texelFetch(uSceneDepth, pxCoord, 0).r, zNear, zFar);
    float waterLinearDepth = linearizeDepth(gl_FragCoord.z, zNear, zFar);
    // Signed slack inside the tolerance band counts as zero thickness, so the
    // fade below starts exactly where the discard stops.
    float waterThickness = max(sceneLinearDepth - waterLinearDepth, 0.0);

    vec3 toCam = pc.cameraPosTime.xyz - inWorldPos;
    float viewDist = length(toCam);
    vec3 absorption = pc.absorptionDensity.rgb;
    vec3 scattering = pc.scatteringAniso.rgb;
    if (pc.lakeBoundsMin.w > 0.0) {
        float path = inCameraBelowSurface > 0.5 ? -viewDist : waterThickness;
        vec3 mid = inWorldPos - toCam / max(viewDist, 1e-4) * clamp(path, -32.0, 32.0) * 0.5;
        waterSediment(mid, uShoreField, pc.shoreMeta.x > 0.5 ? pc.shoreRegion : vec4(0),
                      pc.shoreWave, pc.lakeBoundsMin.w, pc.lakeBoundsMax.w, pc.shoreMeta.w,
                      pc.temporal.zw, pc.cameraPosTime.w, absorption, scattering);
    }
    vec3 viewDir = toCam / max(viewDist, 1e-4);
    float sunLen2 = dot(pc.sunDirIntensity.xyz, pc.sunDirIntensity.xyz);
    vec3 sunDir = (sunLen2 > 1e-6)
        ? (pc.sunDirIntensity.xyz * inversesqrt(sunLen2))
        : vec3(0.35, 0.72, 0.59);
    float timeSec = pc.cameraPosTime.w;
    // W2a: sun and sky from the scene, as RayFusion surfaces see them. After
    // sunset both go dark; at dusk both turn red. Nothing here is floored.
    gWaterSunVisibility = waterSunVisibility(inWorldPos, sunDir);
    vec3 sunRad = waterSunRadiance(sunDir);
    vec3 upLight = waterUpwardLight(sunDir);
    // Share of the upward light that is direct sun: scales sun-only effects
    // (caustics) without units, so they fade with the sun, not with exposure.
    float sunShare = clamp(waterLuminance(sunRad) * max(sunDir.y, 0.0) * (1.0 / WATER_V4_PI) /
                           max(waterLuminance(upLight), 1e-5), 0.0, 1.0);

    // ★ Sample the normal at the UNDISPLACED grid position: the FFT textures
    //   are indexed by rest XZ, and the displaced position samples a different
    //   wave (the error grows with choppiness, K1). inWaveUV = restXZ / 64.
    vec3 normal = computeWaterNormal(inWaveUV * 64.0, timeSec, viewDist);
    // W4b: wakes and rain rings tilt the FFT normal (height field slopes add).
    float dynFoam = 0.0;
    {
        vec2 dynXZ = inWaveUV * 64.0;
        vec2 dynGrad = vec2(0.0);
        if (pc.dynMeta.x > 0.5) {
            WaterDynamicSample dyn = waterDynamicSample(uDynamicWaves, dynXZ, pc.cameraPosTime.xz);
            dynGrad = dyn.grad;
            dynFoam = dyn.foam;
        }
        float rainFade = 1.0 - smoothstep(12.0, 40.0, viewDist);
        if (pc.dynMeta.y > 0.0 && rainFade > 0.0) {
            dynGrad += waterRainRippleGrad(dynXZ, timeSec, pc.dynMeta.y) * rainFade;
        }
        normal = normalize(normal + vec3(-dynGrad.x, 0.0, -dynGrad.y));
    }
    // Underside = the CAMERA is under the surface (and, for a finite lake,
    // inside its footprint), not "this normal faces away from the view" (K2).
    bool cameraInsideLake = pc.clipMeta.y < 0.5 ||
        (pc.cameraPosTime.x >= pc.lakeBoundsMin.x && pc.cameraPosTime.x <= pc.lakeBoundsMax.x &&
         pc.cameraPosTime.z >= pc.lakeBoundsMin.z && pc.cameraPosTime.z <= pc.lakeBoundsMax.z);
    bool isUnderside = inCameraBelowSurface > 0.5 && cameraInsideLake;

    // ─── Underwater underside view: Snell's Window + Total Internal Reflection ───
    if (isUnderside) {
        vec3 nUnder = -normal;
        float cosTheta = clamp(dot(nUnder, viewDir), 0.0, 1.0);
        float tirReflect = waterFresnelInternal(cosTheta, 1.333);

        // Inside the critical cone (~48.6 deg): bright refracted sky/sun window.
        // n^2 radiance concentration through the window (1.333^2 ~ 1.78, less Fresnel).
        vec3 skyWindow = waterSkyRadiance(vec3(viewDir.x, max(-viewDir.y, 0.06), viewDir.z), 0.08) * 1.45;
        // Outside the cone: Total Internal Reflection of deep underwater scatter + lively caustics.
        float rippleShimmer = waterProjectCaustics(inWorldPos.xz, timeSec, 1.6, 1.25) * 0.65 * sunShare;
        vec3 tirColor = scattering * upLight * (0.72 + rippleShimmer);

        float windowRim = smoothstep(0.60, 0.92, 1.0 - tirReflect);
        vec3 underSurf = mix(tirColor, skyWindow, windowRim * 0.92);
        vec3 attn = waterBeerLambert(absorption, pc.absorptionDensity.w, viewDist * 0.55);
        underSurf = mix(scattering * upLight * 0.46, underSurf, attn);
        float nearFade = smoothstep(0.0, 0.20, waterThickness);
        outColor = vec4(waterSanitizeRgb(underSurf), 0.96 * nearFade);
        waterWriteTemporal(inWorldPos, inPrevWorldPos, nearFade, WATER_REACTIVE_BASE);
        return;
    }

    // ─── Above-water physical Single-Layer Water shading ───
    // A back-facing crest seen from above: bend the normal just enough to face
    // the viewer instead of switching to the underwater branch.
    float nDotV = dot(normal, viewDir);
    if (nDotV < 0.02) {
        normal = normalize(normal + viewDir * (0.02 - nDotV));
    }
    // Normal-perturbed refraction with above-water safety clamp.
    vec2 refractOffset = normal.xz * clamp(waterThickness * 0.02, 0.0, 0.018);
    vec2 refractUV = clamp(screenUV + refractOffset, vec2(0.001), vec2(0.999));
    float refractDepth = linearizeDepth(texture(uSceneDepth, refractUV).r, zNear, zFar);
    if (refractDepth < waterLinearDepth) {
        refractUV = screenUV;
    }
    vec3 bedColor = waterSanitizeRgb(texture(uSceneColor, refractUV).rgb);

#ifndef WATER_MOBILE_TIER
    float caustics = waterProjectCaustics(inWorldPos.xz, timeSec, 1.8, 1.25);
    float causticFade = exp(-waterThickness * 0.22);
    bedColor += bedColor * (caustics * causticFade * 0.45 * sunShare);
#endif

    // Physical Beer-Lambert absorption + deep scattering.
    vec3 transmittance = waterBeerLambert(
        absorption, pc.absorptionDensity.w, waterThickness);
    // Inscatter of the water column = its albedo-like colour x the light that
    // reaches it (was a constant 0.32 floor: a lit sea at night).
    vec3 deepScatter = scattering * upLight;
    // Attenuate the bed ONCE: bed * T + inscatter * (1 - T). The old
    // mix(deep, bed * T, T) applied T twice (bed * T^2), so clear shallow water
    // looked like murky deep water (B8).
    vec3 refracted = bedColor * transmittance + deepScatter * (vec3(1.0) - transmittance);

    // Crest subsurface scattering.
    float waveSigma = max(pc.clipMeta.z, 1e-3);
    vec3 sss = waterSubsurfaceScattering(
        viewDir, sunDir, normal, scattering, pc.scatteringAniso.w,
        inWaveHeight / waveSigma) * sunRad * (1.0 / WATER_V4_PI);

    // Schlick Fresnel + live SSR blended into physical sky gradient + dual-lobe GGX glitter.
    float fresnel = waterFresnelDielectric(dot(normal, viewDir), 1.333);
    vec3 reflDir = reflect(-viewDir, normal);
    float rough = max(pc.foamShoreParams.w, 0.015);
    // Far water averages many wave facets per pixel: read a rougher lobe there
    // instead of aliasing the mirror mip (sky sparkle at the horizon).
    float reflRough = clamp(rough + 0.12 * (1.0 - exp(-viewDist * 0.002)), 0.0, 1.0);
    // The environment holds no sun disc (RayFusion delivers the sun as a light):
    // the GGX lobes below add it, so it is not counted twice.
    vec3 envReflect = waterSkyRadiance(vec3(reflDir.x, max(reflDir.y, 0.0), reflDir.z), reflRough);
    // A reflection ray that points DOWN (grazing view on the far slope of a
    // wave) hits the next wave, not the sky. The sky function folds it back
    // with abs(y) to the brightest horizon: flat white facets. Let it see the
    // water body instead (what the neighbouring wave mostly shows at that angle).
    float downReflect = smoothstep(0.0, 0.12, -reflDir.y);
    // Only attenuate unresolved sea facets. Preserve lake reflections,
    // resolved swells, the near field and the independent specular lobe.
    if (pc.clipMeta.y < 0.5 && viewDist > 200.0) {
        downReflect *= 1.0 - smoothstep(200.0, 500.0, viewDist) *
                             smoothstep(2.0, 20.0, seaFootprint);
    }
    envReflect = mix(envReflect, deepScatter * 0.8 + envReflect * 0.2, downReflect);
#ifndef WATER_MOBILE_TIER
    vec3 ssrColor;
    float ssrFade;
    if (traceWaterSsr(screenUV, waterLinearDepth, normal, zNear, zFar, ssrColor, ssrFade)) {
        envReflect = mix(envReflect, ssrColor, ssrFade);
    }
#endif
    float specSharp = waterGgxSpecular(normal, viewDir, sunDir, rough);
    float specBroad = waterGgxSpecular(normal, viewDir, sunDir, min(rough * 4.5, 0.35)) * 0.22;
    // Fresnel at the half vector: the sun glint is a reflection like the sky.
    vec3 halfSun = normalize(viewDir + sunDir);
    float sunFresnel = waterFresnelDielectric(max(dot(halfSun, viewDir), 0.0), 1.333);
    vec3 color = mix(refracted + sss, envReflect, fresnel) +
                 (specSharp + specBroad) * sunFresnel * sunRad;

    // Weight detail/mid foam over giant 256m swell foam so whitecaps track wave ridges,
    // not broad drifting clouds, and attenuate gently into the far horizon.
    // Rest position, like the normal: the foam map is indexed by undisplaced XZ.
    vec2 restXZ = inWaveUV * 64.0;
    float f0 = texture(uFoamMap, vec3(restXZ / 16.0,  pc.clipMeta.w + 0.0)).r;
    float f1 = texture(uFoamMap, vec3(restXZ / 64.0,  pc.clipMeta.w + 1.0)).r;
    float mapFoam = max(f0, f1 * 0.55);
    if (isnan(mapFoam) || isinf(mapFoam)) {
        mapFoam = 0.0;
    }

    float foamDistFade = exp(-viewDist * 0.0085);
    // Relative to the sea's own sigma (K3): absolute 0.08..0.28 m meant a pond
    // never showed crest foam and a storm showed it on every bump.
    float crestLock = smoothstep(0.5 * waveSigma, 1.5 * waveSigma, inWaveHeight);
    // ★ W4a: shore foam from the BAKED field (bed depth + distance to the
    //   waterline), not from the screen-space water thickness. The thickness
    //   is the view ray's length under water: it changes with the camera, so
    //   the old foam slid along the beach as you moved and sat on every
    //   shallow-looking pixel (a far flat sea at grazing view). Without a
    //   field (open sea, or a body the field is not for) there is no shore.
    vec4 shoreRegion = pc.shoreMeta.x > 0.5 ? pc.shoreRegion : vec4(0.0);
    WaterShoreSample shoreField = waterSampleShore(uShoreField, shoreRegion, restXZ);
    WaterSurf surf = waterSurfAt(shoreField, restXZ, pc.shoreWave);
    // Water column above the ground in WORLD space (the vertex already
    // carries the swash level), and the pixel footprint for anti-aliasing.
    float shoreColumn = (inWorldPos.y - pc.shoreMeta.y) - shoreField.ground;
    float shoreAa = max(fwidth(shoreField.sdf), fwidth(shoreColumn));
    // Where the field ends its values jump by 1e4 inside one pixel quad. That jump
    // is no shoreline: it opened a see-through line along the terrain border.
    if (fwidth(shoreField.valid) > 0.0) {
        shoreField = waterSampleShore(uShoreField, vec4(0.0), restXZ);
        shoreAa = 0.0;
        shoreColumn = 1e4;
    }
    float shoreWaveDamping;
    float rawShoreEnergy = waterShoreFoamEnergy(shoreField, surf, pc.shoreWave, restXZ, timeSec,
                                                shoreColumn, shoreAa,
                                                pc.foamShoreParams.y, pc.foamShoreParams.z,
                                                shoreWaveDamping);
    // Per-pixel only: the vertex foam (inCrestFoam) interpolated over a coarse
    // clipmap triangle painted it as one flat white facet.
    float rawCrestEnergy = clamp(mapFoam, 0.0, 1.0) *
                           pc.foamShoreParams.x * crestLock * max(shoreWaveDamping, 0.25) * foamDistFade;
    // W4b wake foam: world-locked, it stays where the body passed and fades.
    float rawWakeEnergy = dynFoam;
    float foamMask = waterCellularFoamMask(inWorldPos.xz, timeSec,
                                           max(max(rawCrestEnergy, rawShoreEnergy), rawWakeEnergy));

    // Foam is a white diffuse layer: albedo x the light on it (like terrain).
    vec3 foamColor = vec3(0.90, 0.94, 0.97) * upLight;
    color = mix(color, foamColor, foamMask);

    // Soft shoreline alpha feathering (eliminates hard Z-buffer intersection edge).
    // Fade width grows with distance like the depth tolerance above: at range
    // a fixed 16 cm band is under one depth step and the edge stair-steps.
    float edgeAlpha = shoreField.valid > 0.5
        ? waterShoreEdgeAlpha(shoreColumn, shoreAa)
        : smoothstep(0.0, 0.16 + occlTolerance * 2.0, waterThickness);
    outColor = vec4(waterSanitizeRgb(color), edgeAlpha);
    waterWriteTemporal(inWorldPos, inPrevWorldPos, edgeAlpha, WATER_REACTIVE_BASE + 0.18 * foamMask);
}
