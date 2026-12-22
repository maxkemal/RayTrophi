#ifndef RAYTROPHI_WATER_SKY_ENV_GLSL
#define RAYTROPHI_WATER_SKY_ENV_GLSL

// Raster water sky (W2a): the SAME prefiltered environment RayFusion's
// surfaces read (MaterialPreviewIbl: HDRI or the baked Physical Sky; equirect,
// mip 0 = mirror, mip skyEnv.z = roughness 1), so a sunset reddens the sea
// exactly as it reddens the terrain. Replaces a hard-coded blue/orange
// gradient that never followed the atmosphere.
//
// Requires from the including stage: sampler2D uSkyEnv and in `pc`:
//   skyEnv      x = intensity (HDRI env_intensity, 1 for the sky bake),
//               y = rotation (rad, worldDirToUV convention), z = max lod,
//               w = 1 when uSkyEnv holds the environment
//   skyFallback rgb = constant sky radiance when it does not
//   sunRadiance rgb = directional colour x intensity

float waterLuminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec2 waterSkyDirToUV(vec3 d) {
    d = normalize(d);
    float phi = atan(d.z, d.x) - pc.skyEnv.y;
    return vec2(fract(phi / (2.0 * WATER_V4_PI) + 0.5),
                acos(clamp(d.y, -1.0, 1.0)) / WATER_V4_PI);
}

// Sky radiance seen along dir through a lobe of the given roughness.
vec3 waterSkyRadiance(vec3 dir, float roughness) {
    if (pc.skyEnv.w < 0.5) {
        return max(pc.skyFallback.rgb, vec3(0.0));
    }
    float lod = clamp(roughness, 0.0, 1.0) * pc.skyEnv.z;
    // Explicit lod: no derivative seam at the equirect's atan wrap.
    return waterSanitizeRgb(textureLod(uSkyEnv, waterSkyDirToUV(dir), lod).rgb) *
           max(pc.skyEnv.x, 0.0);
}

// Sky light on an upward surface, as radiance (irradiance / pi): the roughest
// prefiltered mip straight up. RayFusion's ambient uses the same convention
// (irradiance map * albedo), so foam and inscatter match a white terrain.
vec3 waterSkyAmbient() {
    return waterSkyRadiance(vec3(0.0, 1.0, 0.0), 1.0);
}

// Share of the direct sun that reaches this fragment (scene and cloud shadow,
// W2b). Set once at the top of main() from waterSunVisibility(); sky light
// is never shadowed by it.
float gWaterSunVisibility = 1.0;

// Direct sun on the water: zero once the sun is below the horizon (the planet
// shadows it; RayFusion surfaces get the same from N.L on upward faces).
vec3 waterSunRadiance(vec3 sunDir) {
    return max(pc.sunRadiance.rgb, vec3(0.0)) * smoothstep(-0.02, 0.02, sunDir.y) * gWaterSunVisibility;
}

// Light reaching an upward diffuse layer (foam, the water column), as
// radiance: sky ambient + sun * cos / pi.
vec3 waterUpwardLight(vec3 sunDir) {
    return waterSkyAmbient() + waterSunRadiance(sunDir) * max(sunDir.y, 0.0) * (1.0 / WATER_V4_PI);
}

#endif // RAYTROPHI_WATER_SKY_ENV_GLSL
