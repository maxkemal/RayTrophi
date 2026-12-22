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

// Prefiltered sky environment RayFusion's surfaces read (W2a).
layout(set = 0, binding = 3) uniform sampler2D uSkyEnv;
#include "water_sky_env.glsl"
// W2b: the scene's sun cascade atlas and the cloud shadow map.
layout(set = 0, binding = 6) uniform sampler2DShadow uSunShadowAtlas;
layout(set = 0, binding = 7) uniform sampler2D uCloudShadow;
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
