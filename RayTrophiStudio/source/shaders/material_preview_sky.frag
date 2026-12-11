#version 450

layout(location = 0) in vec2 vNdc;
layout(location = 0) out vec4 outColor;

// ★★★ Gokyuzu ile nesneler AYNI goruntuleme donusumunden gecmek zorunda.
//   Eskiden gokyuzu ACES + pow(1/2.2), nesneler ACES + pow(1/2.2) idi ama
//   ikisi ayri kopyalardi ve biri degistiginde oteki sessizce geride kalirdi.
#include "post_chain.glsl"
#include "sky_sun_corona.glsl"

layout(set = 0, binding = 6, std430) readonly buffer PreviewSceneGlobalsBuffer {
    uint sceneLightCount;
    uint sceneFlags;
    uint shadowedLightCount;
    uint worldMode;
    vec4 worldColor;
    vec4 worldParams;
    vec4 worldSun;
    vec4 atmosphereA;      // multi enabled, factor, mie anisotropy, mie density
    vec4 atmosphereB;      // planet radius, atmosphere height, reserved
    // ★★ material_preview_frag.frag ile AYNI buffer. Duzen orada da yazili;
    //   birini degistirip otekini birakmak gokyuzunu nesnelerden farkli
    //   pozlar ve bu ekranda "sanatsal" gorunur.
    vec4 postA;            // x=exposure y=gamma z=saturation w=colorTemperature
    vec4 postB;            // x=vignetteStrength y=toneMappingType z=vignetteEnabled
    vec4 postC;            // x=viewportWidth y=viewportHeight
};

RtPostParams previewPostParams() {
    RtPostParams p;
    p.exposure         = postA.x;
    p.gamma            = postA.y;
    p.saturation       = postA.z;
    p.colorTemperature = postA.w;
    p.vignetteStrength = postB.x;
    p.toneMapping      = uint(postB.y + 0.5);
    p.vignetteEnabled  = uint(postB.z + 0.5);
    // ★ postB.w eskiden bostu; kamera pozlamasi oraya girdi, yani globals
    //   ABI'si (112 bayt) DEGISMEDI.
    p.cameraExposure   = postB.w;
    return p;
}
layout(set = 0, binding = 9) uniform sampler2D worldEnvironment;
layout(set = 0, binding = 10) uniform sampler2D atmosphereTransmittance;
layout(set = 0, binding = 11) uniform sampler2D atmosphereSkyView;
layout(set = 0, binding = 12) uniform sampler2D atmosphereMultiScatter;
// RayFusion cloud layer (cloud_raster.comp): rgb in-scatter, a transmittance.
// Read only when pc.materialMeta.x == 1 (the adapter wrote it this frame).
layout(set = 0, binding = 25) uniform sampler2D cloudLayer;

layout(std140, set = 0, binding = 28) uniform RayFusionFrameUniform {
    mat4 view;
    vec4 lightDir2;
} rayFusionFrame;

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;       // w = viewport aspect for the sky pass
    vec4 lightDir0;       // w = tan(vertical fov / 2) for the sky pass
    vec4 lightDir1;

    uvec4 materialMeta;
} pc;

const float PI = 3.14159265359;

vec2 environmentUV(vec3 d, float rotation) {
    float phi = atan(d.z, d.x) - rotation;
    return vec2(fract(phi / (2.0 * PI) + 0.5),
                acos(clamp(d.y, -1.0, 1.0)) / PI);
}

vec3 blendOverlay(vec3 base, vec3 sampled) {
    float strength = max(worldParams.y, 0.0);
    float amount = min(strength, 1.0);
    vec3 overlay = sampled * strength;
    int mode = int(worldParams.w + 0.5);
    if (mode == 1) return base * mix(vec3(1.0), sampled, amount);
    if (mode == 2) return base + overlay;
    if (mode == 3) return overlay;
    return mix(base, overlay, amount);
}

vec3 nishitaSky(vec3 d) {
    vec3 sky;
    if ((sceneFlags & 8u) != 0u) {
        float azimuth = atan(d.z, d.x) / (2.0 * PI);
        if (azimuth < 0.0) azimuth += 1.0;
        sky = texture(atmosphereSkyView,
                      vec2(azimuth, (1.0 - clamp(d.y, -1.0, 1.0)) * 0.5)).rgb;
        if (atmosphereA.x > 0.5) {
            vec3 scatteringAlbedo = vec3(0.8, 0.85, 0.9);
            vec3 secondOrder = sky * scatteringAlbedo * 0.5 * exp(-0.5 * 0.3);
            vec3 thirdOrder = secondOrder * scatteringAlbedo * 0.25 * exp(-0.5 * 0.1);
            sky += secondOrder * atmosphereA.y + thirdOrder * (atmosphereA.y * 0.5);
        }
    } else {
        float up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
        vec3 horizon = vec3(0.42, 0.53, 0.68);
        vec3 zenith = vec3(0.09, 0.24, 0.52);
        vec3 ground = max(worldColor.rgb, vec3(0.025));
        sky = mix(ground, mix(horizon, zenith, pow(up, 0.65)),
                  smoothstep(0.0, 0.12, d.y));
        sky *= max(worldParams.z / 10.0, 0.0);
    }

    vec3 sunDir = dot(worldSun.xyz, worldSun.xyz) > 1e-8
        ? normalize(worldSun.xyz) : vec3(0.0, 1.0, 0.0);
    float sunSize = max(worldColor.w, 0.05);
    float elevation = degrees(asin(clamp(sunDir.y, -1.0, 1.0)));
    if (elevation < 15.0)
        sunSize *= 1.0 + (15.0 - max(elevation, -10.0)) * 0.04;
    float radius = radians(sunSize * 0.5);
    float mu = dot(d, sunDir);
    bool lutReady = (sceneFlags & 8u) != 0u;
    vec3 transSun = vec3(1.0);
    if (lutReady) {
        float u = clamp((max(0.01, sunDir.y) + 0.2) / 1.2, 0.0, 1.0);
        float planetRadius = max(atmosphereB.x, 1.0);
        float altitude = max(0.0, length(pc.cameraPos.xyz + vec3(0.0, planetRadius, 0.0)) - planetRadius);
        float v = clamp(altitude / max(atmosphereB.y, 1.0), 0.0, 1.0);
        transSun = texture(atmosphereTransmittance, vec2(u, v)).rgb;
    }
    if (mu > cos(radius) && worldSun.w > 0.0) {
        float radial = acos(clamp(mu, -1.0, 1.0)) / max(radius, 1e-6);
        float limb = 1.0 - 0.6 * (1.0 - sqrt(max(0.0, 1.0 - radial * radial)));
        float edge = 1.0 - smoothstep(0.85, 1.0, radial);
        sky += transSun * worldSun.w * 80000.0 * limb * edge;
    }
    // Sharp Mie core the LUT's phase clamp cuts off -- same term and gates as
    // miss.rmiss (sun on, LUT present). Without it only the broad halo showed.
    if (lutReady && worldSun.w > 0.0)
        sky += skyMieCorona(mu, atmosphereA.z, atmosphereA.w, worldParams.z, transSun);
    if ((sceneFlags & 4u) != 0u)
        sky = blendOverlay(sky, texture(worldEnvironment, environmentUV(d, worldParams.x)).rgb);
    return sky;
}

// Integer-domain hash: completely seamless across negative/positive axes.
float cloudHash21(ivec2 cell) {
    uvec2 q = uvec2(cell) * uvec2(1597334673u, 3812015801u);
    uint n = (q.x ^ q.y) * 1597334673u;
    n ^= n >> 15u;
    n *= 2246822519u;
    n ^= n >> 13u;
    return float(n & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float cloudNoise(vec2 p) {
    vec2 fl = floor(p);
    ivec2 i = ivec2(fl);
    vec2 f = p - fl;
    // Quintic C2 interpolation avoids grid creases at all view angles.
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = cloudHash21(i);
    float b = cloudHash21(i + ivec2(1, 0));
    float c = cloudHash21(i + ivec2(0, 1));
    float d = cloudHash21(i + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float cloudFbm(vec2 p) {
    const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 4; ++i) {
        v += a * cloudNoise(p);
        p = rot * p * 2.03 + vec2(19.3, 37.1);
        a *= 0.49;
    }
    return v;
}

// Lightweight stylized 2D dome clouds for physical sky when volumetric clouds
// are off. Runs only on Early-Z visible sky pixels (zero extra passes/VRAM).
vec3 compositeStylizedDomeClouds(vec3 sky, vec3 d) {
    if (d.y <= 0.01) return sky;

    // Smooth spherical-shell projection (no singularity or harsh cutoff near horizon).
    float invH = 1.0 / (d.y + sqrt(d.y * d.y + 0.14));
    vec2 domeUv = d.xz * invH;

    float t = pc.lightDir1.x;
    vec2 wind = vec2(0.014, 0.006) * t;
    vec2 p = domeUv * 1.15 + wind + vec2(2.4, -1.7);

    // Gentle domain warp for organic, rounded cumulus silhouettes.
    vec2 warp = vec2(
        cloudNoise(p * 0.65 + vec2(3.1, 1.4) + wind * 0.35),
        cloudNoise(p * 0.65 + vec2(-2.7, 5.2) + wind * 0.35)
    ) - 0.5;
    vec2 pw = p + warp * 0.48;

    float macro = cloudFbm(pw);
    float puffs = cloudNoise(pw * 2.6 + wind * 0.45 + vec2(7.3, -4.1));
    float field = macro * 0.78 + puffs * 0.22;

    float coverage = 0.50;
    float density = smoothstep(coverage, coverage + 0.22, field);
    if (density <= 0.001) return sky;

    // Broad, smooth horizon fade so clouds dissolve cleanly into sky haze.
    float horizonFade = smoothstep(0.01, 0.28, d.y);
    float alpha = clamp(density * 0.92 * horizonFade, 0.0, 0.92);

    vec3 sunDir = dot(worldSun.xyz, worldSun.xyz) > 1e-8
        ? normalize(worldSun.xyz) : vec3(0.0, 1.0, 0.0);
    // Single directional offset sample gives sunlit fluffy tops & soft shaded bases.
    vec2 sunStep = normalize(sunDir.xz + vec2(1e-4, 0.0)) * 0.18;
    float sunSample = cloudFbm(pw + sunStep);
    float litSlope = clamp((macro - sunSample) * 2.6 + 0.60, 0.0, 1.0);

    float mu = dot(d, sunDir);
    float silver = pow(max(mu, 0.0), 6.0) * (1.0 - density * 0.55) * 0.32;

    float skyScale = max(worldParams.z * 0.095, 0.25);
    float sunLift = clamp(sunDir.y * 1.4 + 0.25, 0.15, 1.0);
    vec3 warmSun = vec3(1.05, 1.01, 0.96) * skyScale * sunLift;
    vec3 coolShade = mix(sky * 0.84, vec3(0.64, 0.74, 0.88) * skyScale * sunLift, 0.55);

    vec3 cloudColor = mix(coolShade, warmSun, litSlope) + warmSun * silver;
    return mix(sky, cloudColor, alpha);
}

void main() {
    float tanHalfFov = max(pc.lightDir0.w, 0.001);
    vec3 viewDir = normalize(vec3(vNdc.x * max(pc.cameraPos.w, 0.001) * tanHalfFov,
                                  -vNdc.y * tanHalfFov, -1.0));
    vec3 d = normalize(transpose(mat3(rayFusionFrame.view)) * viewDir);

    vec3 sky;
    if (worldMode == 1u && (sceneFlags & 2u) != 0u)
        sky = texture(worldEnvironment, environmentUV(d, worldParams.x)).rgb * max(worldParams.y, 0.0);
    else if (worldMode == 2u) {
        sky = nishitaSky(d);
        if (pc.materialMeta.x == 1u) {
            vec4 c = texture(cloudLayer, vNdc * 0.5 + 0.5);
            sky = sky * c.a + c.rgb;
        } else if ((sceneFlags & 256u) == 0u) {
            sky = compositeStylizedDomeClouds(sky, d);
        }
    }
    else
        sky = max(worldColor.rgb * worldColor.w, vec3(0.0));

    // *** GORUNTULEME DONUSUMU BURADAN SOKULDU (2026-09-06).
    //   Bu shader artik SCENE-LINEAR yaziyor; zincir (exposure -> operator ->
    //   grade -> vignette -> sRGB) tek yerde, `raster_post.comp` icinde kosuyor.
    //   Zorunluydu: alan derinligi bu shader'larin ciktisini BULANISTIRIR ve
    //   bokeh, parlak noktanin daire olarak acilmasidir. Tonemap'ten gecmis bir
    //   deger o noktayi zaten kirpmistir; onu bulanistirmak gri leke uretir.
    outColor = vec4(sky, 1.0);
}
