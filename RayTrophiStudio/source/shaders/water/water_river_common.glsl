#ifndef RAYTROPHI_WATER_RIVER_COMMON_GLSL
#define RAYTROPHI_WATER_RIVER_COMMON_GLSL

// Fragment side of the river set, shared by the ribbon (water_river.frag) and
// what a waterfall adds to it (water_fall.frag). Include water_rt_shade.glsl first.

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
    vec4 sunRadiance;        // rgb = directional colour x intensity (W2a)
    vec4 skyEnv;             // x = intensity, y = rotation, z = max lod, w = env bound
    vec4 skyFallback;        // rgb = constant sky radiance when no env is bound
    vec4 shoreRegion;        // ocean/lake only, unused here
    vec4 shoreMeta;
    vec4 shoreWave;
    vec4 dynMeta;            // x = dynamic waves live, y = rain ring intensity, z = flow field bound, w = river length (m)
#include "water_frame_block.glsl"
} pc;

// S3 hook, defined by the ribbon shader. Falls have no river tangent.
float waterSampleTurbidity(vec3 p, float bedDepth, float speed);

// Prefiltered sky environment RayFusion's surfaces read (W2a).
layout(set = 0, binding = 3) uniform sampler2D uSkyEnv;
#include "water_sky_env.glsl"
// W2b: the scene's sun cascade atlas and the cloud shadow map.
layout(set = 0, binding = 6) uniform sampler2DShadow uSunShadowAtlas;
layout(set = 0, binding = 7) uniform sampler2D uCloudShadow;
#include "water_shadow.glsl"

// W6d: tileable detail (WaterDetailTexture.h). r = foam height (the share of it
// above 1 - c is c), g = fine bubbles, ba = ripple slope. Mipmapped, repeats.
layout(set = 0, binding = 8) uniform sampler2D uWaterDetail;
const float WATER_DETAIL_SLOPE = 4.0; // kWaterDetailSlopeScale

// `gx`, `gy` = screen derivatives of p, taken before anything is discarded.
vec4 waterDetail(vec2 p, vec2 gx, vec2 gy, float metres) {
    float k = 1.0 / metres;
    return textureGrad(uWaterDetail, p * k, gx * k, gy * k);
}

// The second octave is turned so the two tiles never line up.
const mat2 WATER_DETAIL_TURN = mat2(0.80, 0.60, -0.60, 0.80);

// Foam lying on moving water: a lace at low energy, patches with round holes
// in the middle, closed foam near 1. x = cover, y = brightness of the foam.
vec2 waterDetailFoam(vec2 p, vec2 gx, vec2 gy, float energy) {
    if (energy < 0.03) {
        return vec2(0.0, 1.0);
    }
    vec4 a = waterDetail(p, gx, gy, 2.8);
#ifdef WATER_MOBILE_TIER
    float h = a.r;
    float patches = 0.5;
    float bubbles = a.g;
#else
    vec4 b = waterDetail(WATER_DETAIL_TURN * p, WATER_DETAIL_TURN * gx, WATER_DETAIL_TURN * gy, 0.95);
    float h = a.r * 0.65 + b.r * 0.35;
    // Foam gathers in patches a few metres wide.
    float patches = waterDetail(p.yx + 4.3, gx.yx, gy.yx, 11.0).r;
    float bubbles = a.g * 0.4 + b.g * 0.6;
#endif
    float cover = energy * 1.1 + (patches - 0.5) * 0.5 * energy;
    float mask = smoothstep(0.90 - cover, 1.25 - cover, h) * smoothstep(0.03, 0.18, energy);
    // Thin foam lets the water through and is darker; bubbles shade each other.
    // Closed foam still has relief: the hollows between the bubbles are in shade.
    return vec2(mask, mix(0.58, 1.02, smoothstep(0.10, 0.85, h)) * (0.80 + 0.25 * bubbles));
}

// Water full of bubbles: they scatter every colour, the water between them
// still takes the red out. `amount` 0..1.
vec3 waterAerated(vec3 upLight, float amount) {
    vec3 tint = exp(-pc.absorptionDensity.rgb * pc.absorptionDensity.w * mix(2.2, 0.35, amount));
    return upLight * mix(vec3(0.30), vec3(0.86), amount) * tint;
}

// S2 hook: when shared water_turbidity.glsl lands, rivers read the exact same
// sediment/turbidity field as lakes, oceans, and RT. No local copy lives here.
float riverSampleTurbidity(vec3 worldPos, float bedDepth, float speed) {
#ifdef RAYTROPHI_WATER_TURBIDITY_GLSL
    return waterSampleTurbidity(worldPos, bedDepth, speed);
#else
    return 0.0;
#endif
}

// Path-length dependent volumetric water in-scattering and sun translucency.
// Shallow edges stay clear; deeper pools pick up ambient + shadow-tested sun
// forward-scatter; thin wave crests transmit backlit sunlight.
vec3 riverVolumeInscatter(vec3 upLight,
                          vec3 sunRad,
                          vec3 viewDir,
                          vec3 sunDir,
                          vec3 normal,
                          float pathMeters,
                          float crestHeight,
                          vec3 scatterRgb) {
    float aniso = clamp(pc.scatteringAniso.w, -0.85, 0.85);
    // Directions inside the water: refraction keeps both at least 41 degrees
    // above the horizon, so the forward peak of the phase never reaches the eye.
    const vec3 up = vec3(0.0, 1.0, 0.0);
    vec3 toEye = -refract(-viewDir, up, 1.0 / 1.333);
    vec3 toSun = -refract(-sunDir, up, 1.0 / 1.333);
    float phase = waterHenyeyGreenstein(-dot(toEye, toSun), aniso);
    float depthGlow = 1.0 - exp(-max(pathMeters, 0.0) * 0.9);
    vec3 sunScatter = sunRad * (phase * (0.45 + 0.55 * depthGlow));
    vec3 baseScatter = scatterRgb * (upLight + sunScatter);
    // Thin crest subsurface transmission (backlit ridges / rock bow waves).
    float thinMask = smoothstep(0.01, 0.14, max(crestHeight, 0.0));
    vec3 sss = waterSubsurfaceScattering(viewDir, sunDir, normal,
                                         scatterRgb, aniso,
                                         max(crestHeight, 0.0) * 6.0)
             * sunRad * (thinMask / WATER_V4_PI); // sunRad is already shadowed
    return baseScatter + sss;
}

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

// Vulkan [0, 1] depth linearization (standard-Z), as water_raster_slw.frag.
float riverLinearDepth(float d, float zNear, float zFar) {
    d = clamp(d, 0.0, 1.0);
    if (isnan(d) || isinf(d)) return zFar;
    return (zNear * zFar) / max((1.0 - d) * zFar + d * zNear, 1e-4);
}

// Metres of clear space between this water fragment and the scene behind it;
// negative = hidden by the scene. tolerance = how much of that to forgive.
float riverSceneGap(out float tolerance) {
    // Scene occlusion, tested HERE: the pass's depth attachment is the water's
    // own (cleared each frame), so water occludes water. With only the scene
    // depth (read-only, no writes) every wave behind a crest was drawn too and
    // the last ring drawn won: flat sky-coloured sheets in the troughs of big
    // seas at grazing view. Same pixel centre as the hardware test it replaces.
    ivec2 size = textureSize(uSceneDepth, 0);
    ivec2 px = clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(size - 1, ivec2(0)));
    float zNear = max(pc.screenInvSizeDepth.z, 0.01);
    float zFar = max(pc.screenInvSizeDepth.w, zNear + 1.0);
    float sceneLin = riverLinearDepth(texelFetch(uSceneDepth, px, 0).r, zNear, zFar);
    float waterLin = riverLinearDepth(gl_FragCoord.z, zNear, zFar);
    // Tolerant test + thickness fade, like water_raster_slw.frag: a hard
    // test flickers where a thin river lies on its bed (TAA jitter).
    tolerance = 0.03 + waterLin * 0.002;
    return sceneLin - waterLin;
}

#endif // RAYTROPHI_WATER_RIVER_COMMON_GLSL
