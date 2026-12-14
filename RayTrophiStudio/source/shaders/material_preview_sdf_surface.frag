#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Realtime SurfaceSDF compositor. The producer and Vulkan RT keep ownership of
// the field; this pass reads the exact same VkVolumeInstance bytes through a raw
// uint view. Raw access is intentional: there is no fifth private copy of the
// 688-byte volume struct whose stride could silently drift from the RT ABI.

layout(location = 0) in vec2 vNdc;
layout(location = 0) out vec4 outColor;

#define GpuMaterial Material
#include "material_struct.glsl"
#include "pbr_texture_policy.glsl"
#include "material_preview_transmission.glsl"
#include "post_chain.glsl"
#include "material_preview_ray.glsl"
#include "surface_sdf_march_policy.glsl"

layout(set = 0, binding = 0, std430) readonly buffer MaterialBuffer {
    GpuMaterial materials[];
};
layout(set = 0, binding = 4, std430) readonly buffer MaterialExtBuffer {
    MaterialExt materialsExt[];
};
#define MATERIAL_TEXTURE_FRAGMENT
#define MATERIAL_TEXTURE_BINDING 1
#define MATERIAL_TEXTURE_REF_BINDING 29
#include "material_texture_arrays.glsl"
#undef MATERIAL_TEXTURE_BINDING
#undef MATERIAL_TEXTURE_REF_BINDING
layout(set = 0, binding = 2) uniform sampler2D envMaps[2];
layout(set = 0, binding = 9) uniform sampler2D worldEnvironment;
layout(set = 0, binding = 13) uniform sampler2D worldIrradiance;
layout(set = 0, binding = 14) uniform sampler2D worldPrefiltered;
layout(set = 0, binding = 15) uniform sampler2D worldBrdfLut;
layout(set = 0, binding = 17) uniform sampler2D previewOpaqueColor;
layout(set = 0, binding = 18) uniform sampler2D previewOpaqueDepth;

struct LightData {
    vec4 position;
    vec4 color;
    vec4 params;
    vec4 direction;
    vec4 area_u;
    vec4 area_v;
};
layout(set = 0, binding = 5, std430) readonly buffer PreviewLightBuffer {
    LightData sceneLights[];
};

layout(set = 0, binding = 6, std430) readonly buffer PreviewSceneGlobalsBuffer {
    uint sceneLightCount;
    uint sceneFlags;
    uint shadowedLightCount;
    uint worldMode;
    vec4 worldColor;
    vec4 worldParams;
    vec4 worldSun;
    vec4 atmosphereA;
    vec4 atmosphereB;
    vec4 postA;
    vec4 postB;
    vec4 postC;
    // Tail (BodyCapsuleShadows.h): capsule block, then the light influence
    // block. Read the influence ONLY when sceneFlags bit9 (512) is set: an older
    // exe sizes the buffer without it.
    uvec4 bodyCapsuleMetaTail;
    vec4 bodyCapsulesTail[128];
    uvec4 lightRelevanceWords;
    vec4 lightInfluence[96];   // 3 per light: sphere, boxMin, boxMax
};

const uint PREVIEW_MAX_LIGHTS = 32u;
#include "material_preview_shadow_data.glsl"

// binding 20 aliases VulkanDevice::m_volumeBuffer. One record is 672 bytes =
// 168 uints. Offsets below are byte offsets from vulkan_volume_types.h and are
// statically audited by scripts/audit_realtime_sdf_surface.py.
layout(set = 0, binding = 20, std430) readonly buffer PreviewVolumeRawBuffer {
    uint volumeWords[];
};

layout(std140, set = 0, binding = 28) uniform RayFusionFrameUniform {
    mat4 view;
    vec4 lightDir2;
} rayFusionFrame;

layout(push_constant) uniform MaterialPreviewPushConstants {
    mat4 viewProj;

    vec4 cameraPos;
    vec4 lightDir0;
    vec4 lightDir1;

    // x=material count, y=quality, z=lighting preset, w=volume count
    uvec4 materialMeta;
} pc;

const float PI = 3.14159265358979323846;
const uint VOLUME_STRIDE_WORDS = 172u;

uint volWord(uint volumeIndex, uint byteOffset) {
    return volumeWords[volumeIndex * VOLUME_STRIDE_WORDS + (byteOffset >> 2u)];
}
float volFloat(uint volumeIndex, uint byteOffset) {
    return uintBitsToFloat(volWord(volumeIndex, byteOffset));
}
uint64_t volAddress(uint volumeIndex, uint byteOffset) {
    uvec2 pair = uvec2(volWord(volumeIndex, byteOffset),
                       volWord(volumeIndex, byteOffset + 4u));
    return uint64_t(pair.x) | (uint64_t(pair.y) << 32);
}
vec3 volVec3(uint volumeIndex, uint byteOffset) {
    return vec3(volFloat(volumeIndex, byteOffset),
                volFloat(volumeIndex, byteOffset + 4u),
                volFloat(volumeIndex, byteOffset + 8u));
}

vec3 transformPoint(uint vi, uint base, vec3 p) {
    return vec3(
        volFloat(vi, base +  0u) * p.x + volFloat(vi, base +  4u) * p.y +
        volFloat(vi, base +  8u) * p.z + volFloat(vi, base + 12u),
        volFloat(vi, base + 16u) * p.x + volFloat(vi, base + 20u) * p.y +
        volFloat(vi, base + 24u) * p.z + volFloat(vi, base + 28u),
        volFloat(vi, base + 32u) * p.x + volFloat(vi, base + 36u) * p.y +
        volFloat(vi, base + 40u) * p.z + volFloat(vi, base + 44u));
}
vec3 transformVector(uint vi, uint base, vec3 p) {
    return vec3(
        volFloat(vi, base +  0u) * p.x + volFloat(vi, base +  4u) * p.y + volFloat(vi, base +  8u) * p.z,
        volFloat(vi, base + 16u) * p.x + volFloat(vi, base + 20u) * p.y + volFloat(vi, base + 24u) * p.z,
        volFloat(vi, base + 32u) * p.x + volFloat(vi, base + 36u) * p.y + volFloat(vi, base + 40u) * p.z);
}

bool rayVolumeInterval(uint vi, vec3 ro, vec3 rd, out float tNear, out float tFar) {
    vec3 localOrigin = transformPoint(vi, 184u, ro);
    vec3 localDir = transformVector(vi, 184u, rd);
    // Keep the sign of near-parallel rays. Replacing a tiny negative component
    // with +epsilon flips the slab ordering at axis-aligned camera angles and
    // can make the whole volume disappear until the camera moves again.
    vec3 safeDir = vec3(
        abs(localDir.x) > 1e-8 ? localDir.x : (localDir.x < 0.0 ? -1e-8 : 1e-8),
        abs(localDir.y) > 1e-8 ? localDir.y : (localDir.y < 0.0 ? -1e-8 : 1e-8),
        abs(localDir.z) > 1e-8 ? localDir.z : (localDir.z < 0.0 ? -1e-8 : 1e-8));
    vec3 t0 = (volVec3(vi, 48u) - localOrigin) / safeDir;
    vec3 t1 = (volVec3(vi, 60u) - localOrigin) / safeDir;
    vec3 lo = min(t0, t1);
    vec3 hi = max(t0, t1);
    tNear = max(max(lo.x, lo.y), lo.z);
    tFar = min(min(hi.x, hi.y), hi.z);
    return tFar > max(tNear, 0.0);
}

// Per-substance surface material (composition grid). RT resolves the material
// per point from this field; reading only iso_material_index here left every
// raster mode (RayFusion included) on the domain's fallback material after a
// substance was bound to a scene material. Same placement as the RT reader
// (sampleComposition): uvw_dim @592, uvw_origin @604, uvw_voxel @616,
// composition_address @584, cells of (slot A, slot B, weight of B).
// The preview shades ONE material, so it takes the dominant one instead of
// blending parameters.
layout(buffer_reference, std430, buffer_reference_align = 4)
readonly buffer PreviewCompositionGrid { float values[]; };

float previewSurfaceMaterialSlot(uint vi, vec3 worldPos) {
    float fallback = volFloat(vi, 556u);
    uint64_t address = volAddress(vi, 584u);
    float voxel = volFloat(vi, 616u);
    ivec3 res = ivec3(int(volFloat(vi, 592u) + 0.5),
                      int(volFloat(vi, 596u) + 0.5),
                      int(volFloat(vi, 600u) + 0.5));
    if (address == uint64_t(0) || !(voxel > 0.0) ||
        any(lessThanEqual(res, ivec3(0)))) {
        return fallback;
    }
    vec3 gridPos = (worldPos - volVec3(vi, 604u)) / voxel;
    ivec3 cell = clamp(ivec3(floor(gridPos)), ivec3(0), res - ivec3(1));
    int index = (cell.x + cell.y * res.x + cell.z * res.x * res.y) * 3;
    PreviewCompositionGrid g = PreviewCompositionGrid(address);
    float slotA = g.values[index];
    float slotB = g.values[index + 1];
    float weightB = g.values[index + 2];
    // Slot 0 is the built-in dielectric for that substance, a real choice.
    return weightB > 0.5 ? slotB : slotA;
}

// NanoVDB reader: identical buffer-reference contract to volume_closesthit.
#define PNANOVDB_GLSL
#define PNANOVDB_BUF_CUSTOM
struct pnanovdb_buf_t { uint64_t address; };
layout(buffer_reference, std430, buffer_reference_align=4) buffer NanoVDBBlock {
    uint data[];
};
uint pnanovdb_buf_read_uint32(pnanovdb_buf_t buf, uint byteOffset) {
    NanoVDBBlock block = NanoVDBBlock(buf.address);
    return block.data[byteOffset >> 2u];
}
uvec2 pnanovdb_buf_read_uint64(pnanovdb_buf_t buf, uint byteOffset) {
    NanoVDBBlock block = NanoVDBBlock(buf.address);
    uint i = byteOffset >> 2u;
    return uvec2(block.data[i], block.data[i + 1u]);
}
void pnanovdb_buf_write_uint32(pnanovdb_buf_t buf, uint byteOffset, uint value) {}
void pnanovdb_buf_write_uint64(pnanovdb_buf_t buf, uint byteOffset, uvec2 value) {}
#include "PNanoVDB.h"
#define RF_SDF_VOLUME_WORDS volumeWords
#define RF_SDF_EXTERNAL_NANOVDB
#include "surface_sdf_shadow_query.glsl"

float sampleGrid(pnanovdb_buf_t buf, pnanovdb_map_handle_t mapHandle,
                 inout pnanovdb_readaccessor_t accessor, vec3 p) {
    pnanovdb_vec3_t wp = pnanovdb_vec3_uniform(0.0);
    wp.x = p.x; wp.y = p.y; wp.z = p.z;
    pnanovdb_vec3_t ip = pnanovdb_map_apply_inverse(buf, mapHandle, wp);
    vec3 q = vec3(ip.x, ip.y, ip.z);
    vec3 base = floor(q);
    vec3 f = fract(q);
    float d[8];
    for (int corner = 0; corner < 8; ++corner) {
        pnanovdb_coord_t c;
        c.x = int(base.x) + ((corner & 1) != 0 ? 1 : 0);
        c.y = int(base.y) + ((corner & 2) != 0 ? 1 : 0);
        c.z = int(base.z) + ((corner & 4) != 0 ? 1 : 0);
        pnanovdb_address_t a = pnanovdb_readaccessor_get_value_address(
            PNANOVDB_GRID_TYPE_FLOAT, buf, accessor, c);
        d[corner] = pnanovdb_read_float(buf, a);
    }
    return mix(mix(mix(d[0], d[1], f.x), mix(d[2], d[3], f.x), f.y),
               mix(mix(d[4], d[5], f.x), mix(d[6], d[7], f.x), f.y), f.z);
}

float sampleIso(uint vi, pnanovdb_buf_t buf, pnanovdb_map_handle_t mapHandle,
                inout pnanovdb_readaccessor_t accessor, vec3 worldPos) {
    vec3 local = transformPoint(vi, 184u, worldPos);
    if (any(lessThan(local, volVec3(vi, 48u))) ||
        any(greaterThan(local, volVec3(vi, 60u)))) return 0.0;
    return sampleGrid(buf, mapHandle, accessor,
                      local - volVec3(vi, 416u));
}

bool marchSurface(uint vi, vec3 ro, vec3 rd, float maxVisibleT,
                  out float hitT, out vec3 hitNormal) {
    float boxNear, boxFar;
    if (!rayVolumeInterval(vi, ro, rd, boxNear, boxFar)) return false;
    float beginT = max(boxNear, 0.001);
    float endT = min(boxFar, maxVisibleT);
    if (endT <= beginT) return false;

    pnanovdb_buf_t buf;
    buf.address = volAddress(vi, 232u);
    pnanovdb_grid_handle_t gridHandle;
    gridHandle.address.byte_offset = 0u;
    pnanovdb_tree_handle_t treeHandle = pnanovdb_grid_get_tree(buf, gridHandle);
    pnanovdb_root_handle_t rootHandle = pnanovdb_tree_get_root(buf, treeHandle);
    pnanovdb_map_handle_t mapHandle = pnanovdb_grid_get_map(buf, gridHandle);
    pnanovdb_readaccessor_t accessor;
    pnanovdb_readaccessor_init(accessor, rootHandle);

    uint quality = pc.materialMeta.y & 0xffu;
    // A SurfaceSDF is a thin iso band, not a participating medium. The volume
    // shader's authored max_steps may legitimately be very low for smoke but
    // must not make this boundary camera-phase dependent. These caps cover the
    // diagonal of common 64/128/256 grids at sub-voxel spacing while retaining
    // an explicit Performance escape hatch.
    int cap = quality <= 1u ? 192 : (quality == 2u ? 512 : 1024);
    float voxel = max(volFloat(vi, 176u), 1e-4);
    float authoredStep = max(volFloat(vi, 152u), voxel * 0.1);
    int steps;
    float stepSize = surfaceSdfMarchStep(endT - beginT, voxel, authoredStep, cap, steps);

    const float iso = 0.5;
    float t0 = beginT;
    float d0 = sampleIso(vi, buf, mapHandle, accessor, ro + rd * t0);
    // Match Vulkan RT's boundary-side contract. A ray begins on the volume
    // AABB and can land within rounding distance of the 0.5 surface; treating
    // that sample as randomly inside/outside makes entry hits angle-dependent.
    const float isoHysteresis = 0.05;
    bool startsInside = d0 > iso + isoHysteresis;
    if (!startsInside) d0 = min(d0, iso - 1e-4);
    for (int s = 0; s < steps; ++s) {
        float t1 = min(t0 + stepSize, endT);
        float d1 = sampleIso(vi, buf, mapHandle, accessor, ro + rd * t1);
        bool crossed = startsInside ? (d0 >= iso && d1 < iso) : (d0 < iso && d1 >= iso);
        if (crossed) {
            float a = t0, b = t1;
            for (int refine = 0; refine < 4; ++refine) {
                float mid = 0.5 * (a + b);
                float dm = sampleIso(vi, buf, mapHandle, accessor, ro + rd * mid);
                if ((dm > iso) == startsInside) a = mid; else b = mid;
            }
            float da = sampleIso(vi, buf, mapHandle, accessor, ro + rd * a);
            float db = sampleIso(vi, buf, mapHandle, accessor, ro + rd * b);
            float denom = db - da;
            float fraction = abs(denom) > 1e-7
                ? clamp((iso - da) / denom, 0.0, 1.0) : 0.5;
            hitT = mix(a, b, fraction);
            vec3 hp = ro + rd * hitT;
            float h = voxel;
            vec3 grad = vec3(
                sampleIso(vi, buf, mapHandle, accessor, hp + vec3(h,0,0)) - sampleIso(vi, buf, mapHandle, accessor, hp - vec3(h,0,0)),
                sampleIso(vi, buf, mapHandle, accessor, hp + vec3(0,h,0)) - sampleIso(vi, buf, mapHandle, accessor, hp - vec3(0,h,0)),
                sampleIso(vi, buf, mapHandle, accessor, hp + vec3(0,0,h)) - sampleIso(vi, buf, mapHandle, accessor, hp - vec3(0,0,h)));
            hitNormal = dot(grad, grad) > 1e-8 ? normalize(-grad) : (startsInside ? rd : -rd);
            if (dot(hitNormal, rd) > 0.0) hitNormal = -hitNormal;
            return true;
        }
        t0 = t1;
        d0 = d1;
        if (t0 >= endT) break;
    }
    return false;
}

vec2 directionUv(vec3 d) {
    d = normalize(d);
    return vec2(atan(d.z, d.x) / (2.0 * PI) + 0.5,
                acos(clamp(d.y, -1.0, 1.0)) / PI);
}
vec3 previewEnvironment(vec3 d, float roughness) {
    uint preset = pc.materialMeta.z;
    if (preset == 3u) {
        if ((sceneFlags & (1u << 5u)) != 0u)
            return textureLod(worldPrefiltered, directionUv(d), roughness * 7.0).rgb * worldParams.y;
        return textureLod(worldEnvironment, directionUv(d), roughness * 5.0).rgb * worldParams.y;
    }
    return textureLod(envMaps[preset == 2u ? 1 : 0], directionUv(d), roughness * 5.0).rgb;
}

vec3 sampleOpaqueSceneRough(vec2 uv, float roughness) {
    vec2 texel = 1.0 / max(postC.xy, vec2(1.0));
    float radius = roughness * roughness * 8.0;
    vec3 sum = texture(previewOpaqueColor, uv).rgb * 2.0;
    float weight = 2.0;
    int taps = (pc.materialMeta.y & 0xffu) >= 3u ? 8 : 4;
    const float goldenAngle = 2.39996323;
    for (int i = 0; i < 8; ++i) {
        if (i >= taps) break;
        float angle = float(i) * goldenAngle;
        float ring = sqrt((float(i) + 0.5) / float(taps)) * radius;
        vec2 q = clamp(uv + vec2(cos(angle), sin(angle)) * texel * ring,
                       vec2(0.002), vec2(0.998));
        sum += texture(previewOpaqueColor, q).rgb;
        weight += 1.0;
    }
    return sum / weight;
}

bool projectOpaqueRefraction(vec3 origin, vec3 direction, float distance,
                             float surfaceDepth, out vec2 uv) {
    vec4 projected = pc.viewProj * vec4(origin + direction * distance, 1.0);
    if (projected.w <= 1e-5) return false;
    vec3 ndc = projected.xyz / projected.w;
    uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.002))) ||
        any(greaterThan(uv, vec2(0.998)))) return false;
    // Reject foreground objects, but accept opaque geometry or sky behind the
    // liquid boundary. The snapshot was captured before this SDF draw.
    return texture(previewOpaqueDepth, uv).r + 1e-5 >= surfaceDepth;
}

vec4 sampleTriplanar(uint textureIndex, vec3 p, vec3 n, vec2 scale, vec2 offset) {
    vec3 w = pow(abs(n), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-5);
    vec4 x = sampleMaterialTextureLod(uint(textureIndex), p.zy * scale + offset, 0.0);
    vec4 y = sampleMaterialTextureLod(uint(textureIndex), p.xz * scale + offset, 0.0);
    vec4 z = sampleMaterialTextureLod(uint(textureIndex), p.xy * scale + offset, 0.0);
    return x * w.x + y * w.y + z * w.z;
}

float distributionGGX(float ndh, float roughness) {
    float a = max(roughness * roughness, 0.0025);
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}
float geometrySmith(float ndv, float ndl, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    float gv = ndv / mix(ndv, 1.0, k);
    float gl = ndl / mix(ndl, 1.0, k);
    return gv * gl;
}
vec3 fresnelSchlick(float cosTheta, vec3 f0) {
    return f0 + (vec3(1.0) - f0) * pow(1.0 - clamp(cosTheta, 0.0, 1.0), 5.0);
}

#include "preview_light_influence.glsl"
float previewSceneLightInfluence(uint idx, vec3 P) {
    if ((sceneFlags & 512u) == 0u || idx >= 32u) return 1.0;
    return previewLightInfluenceWindow(lightInfluence[3u * idx],
                                       lightInfluence[3u * idx + 1u],
                                       lightInfluence[3u * idx + 2u], P);
}

bool evaluateLight(uint index, vec3 p, out vec3 l, out vec3 radiance) {
    LightData light = sceneLights[index];
    int type = int(light.position.w + 0.5);
    radiance = light.color.rgb * light.color.w;
    if (type == 1) { l = normalize(light.direction.xyz); return true; }
    float influence = previewSceneLightInfluence(index, p);
    if (influence <= 0.0) return false;
    radiance *= influence;
    vec3 toLight = light.position.xyz - p;
    float d2 = dot(toLight, toLight);
    if (d2 < 1e-6) return false;
    l = toLight * inversesqrt(d2);
    float falloffSoft = light.area_v.w;
    float attenuation;
    if (falloffSoft <= 1e-4) {
        attenuation = 1.0 / d2;
    } else {
        float falloffExp = max(2.0 - falloffSoft, 0.0);
        attenuation = (falloffExp <= 1e-4) ? 1.0 : pow(d2, -0.5 * falloffExp);
    }
    if (type == 2) {
        vec3 ln = normalize(cross(light.area_u.xyz, light.area_v.xyz));
        attenuation *= max(dot(-l, ln), 0.0) * max(light.params.y * light.params.z, 0.0);
    } else if (type == 3) {
        float c = dot(-l, normalize(light.direction.xyz));
        attenuation *= smoothstep(light.direction.w, light.params.z, c);
    }
    radiance *= attenuation;
    return attenuation > 0.0;
}

uint pointShadowFace(vec3 d) {
    vec3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) return d.x >= 0.0 ? 0u : 1u;
    if (a.y >= a.x && a.y >= a.z) return d.y >= 0.0 ? 2u : 3u;
    return d.z >= 0.0 ? 4u : 5u;
}

float evaluateShadow(uint recordIndex, int lightType, vec3 lightPosition,
                     bool castShadow, vec3 p, vec3 n, vec3 l) {
    if (!castShadow) return 1.0;
    float visibility = rtPreviewShadow(recordIndex, p, n, l, lightPosition,
                                       pc.materialMeta.y & 0xffu);
    if ((sceneFlags & 1u) != 0u && visibility > 0.0 && pc.materialMeta.w > 0u) {
        vec3 origin = p + n * 0.02;
        vec3 delta = lightPosition - origin;
        float distance = length(delta);
        vec3 direction = lightType == 1 ? l : delta / max(distance, 1e-6);
        float rayMax = lightType == 1 ? 1e5 : distance - 0.02;
        if (rayMax > 0.02 && rfSurfaceSdfOccludes(origin, direction, 0.02, rayMax,
                pc.materialMeta.w, pc.materialMeta.x)) {
            return 0.0;
        }
    }
    return visibility;
}

RtPostParams sdfPostParams() {
    RtPostParams p;
    p.exposure = postA.x;
    p.gamma = postA.y;
    p.saturation = postA.z;
    p.colorTemperature = postA.w;
    p.vignetteStrength = postB.x;
    p.toneMapping = uint(postB.y + 0.5);
    p.vignetteEnabled = uint(postB.z + 0.5);
    p.cameraExposure = postB.w;
    return p;
}

vec3 sdfMatcapColor(vec3 worldNormal, int preset) {
    vec3 viewNormal = normalize(mat3(rayFusionFrame.view) * worldNormal);
    vec2 uv = viewNormal.xy * 0.5 + 0.5;
    float diagonal = uv.y * 0.6 + uv.x * 0.4;
    vec3 highlight = vec3(0.95, 0.90, 0.82);
    vec3 midtone = vec3(0.65, 0.67, 0.72);
    vec3 shadow = vec3(0.25, 0.30, 0.45);
    float specularStrength = 0.55;

    if (preset == 3) {
        highlight = vec3(0.92, 0.78, 0.65);
        midtone = vec3(0.72, 0.50, 0.38);
        shadow = vec3(0.35, 0.20, 0.15);
        specularStrength = 0.30;
    } else if (preset == 4) {
        highlight = vec3(0.95, 0.95, 0.97);
        midtone = vec3(0.55, 0.58, 0.62);
        shadow = vec3(0.12, 0.13, 0.16);
        specularStrength = 0.85;
    } else if (preset == 5) {
        highlight = vec3(0.98, 0.96, 0.94);
        midtone = vec3(0.82, 0.80, 0.85);
        shadow = vec3(0.55, 0.52, 0.58);
        specularStrength = 0.45;
    } else if (preset == 6) {
        highlight = vec3(0.72, 0.88, 0.70);
        midtone = vec3(0.28, 0.52, 0.32);
        shadow = vec3(0.08, 0.18, 0.10);
        specularStrength = 0.50;
    } else if (preset == 7) {
        highlight = vec3(0.95, 0.82, 0.65);
        midtone = vec3(0.72, 0.45, 0.22);
        shadow = vec3(0.25, 0.12, 0.06);
        specularStrength = 0.70;
    } else if (preset == 8) {
        highlight = vec3(0.50, 0.50, 0.55);
        midtone = vec3(0.15, 0.15, 0.18);
        shadow = vec3(0.03, 0.03, 0.05);
        specularStrength = 0.90;
    } else if (preset == 9) {
        highlight = vec3(0.95, 0.85, 0.78);
        midtone = vec3(0.82, 0.62, 0.52);
        shadow = vec3(0.45, 0.25, 0.20);
        specularStrength = 0.25;
    }

    vec3 base = mix(shadow, midtone, smoothstep(0.0, 0.5, diagonal));
    base = mix(base, highlight, smoothstep(0.5, 1.0, diagonal));
    float highlightLobe = pow(
        max(1.0 - length(uv - vec2(0.60, 0.72)) * 3.0, 0.0), 6.0);
    float rim = smoothstep(0.0, 0.5, 1.0 - length(uv - vec2(0.5)));
    return clamp(base * rim + vec3(highlightLobe * specularStrength), 0.0, 1.0);
}

void main() {
    mat4 invViewProj = inverse(pc.viewProj);
    vec3 ro, rd;
    rtPreviewWorldRay(invViewProj, vNdc, ro, rd);

    float nearestT = 1e30;
    vec3 nearestN = vec3(0.0, 1.0, 0.0);
    uint nearestVolume = ~0u;
    uint count = min(pc.materialMeta.w, 16u);
    for (uint vi = 0u; vi < count; ++vi) {
        // is_active @172, volume_type @168, source_type @428, grid @232.
        if (volWord(vi, 172u) == 0u || volWord(vi, 168u) != 2u ||
            int(volWord(vi, 428u)) != 4 || volAddress(vi, 232u) == uint64_t(0)) continue;
        float t;
        vec3 n;
        if (marchSurface(vi, ro, rd, nearestT, t, n) && t < nearestT) {
            nearestT = t;
            nearestN = n;
            nearestVolume = vi;
        }
    }
    if (nearestVolume == ~0u) discard;

    vec3 p = ro + rd * nearestT;
    vec4 clip = pc.viewProj * vec4(p, 1.0);
    float depth = clip.z / clip.w;
    if (clip.w <= 1e-6 || depth < -1e-5 || depth > 1.00001) discard;
    gl_FragDepth = clamp(depth, 0.0, 1.0);

    int viewportShading = int(pc.cameraPos.w + 0.5);
    if (viewportShading == 1) {
        vec3 n = normalize(nearestN);
        vec3 lightDir = normalize(vec3(0.45, 0.8, 0.35));
        float fill = 0.35 + max(dot(n, lightDir), 0.0) * 0.65;
        outColor = vec4(vec3(0.74, 0.76, 0.80) * fill, 1.0);
        return;
    }
    if (viewportShading == 2) {
        int preset = int(pc.lightDir1.w + 0.5);
        outColor = vec4(sdfMatcapColor(normalize(nearestN), preset), 1.0);
        return;
    }

    float materialSlot = previewSurfaceMaterialSlot(nearestVolume, p);
    bool hasMaterial = materialSlot >= 1.0 && uint(materialSlot - 1.0) < pc.materialMeta.x;
    uint mi = hasMaterial ? uint(materialSlot - 1.0) : 0u;
    GpuMaterial mat;
    MaterialExt matx;
    if (hasMaterial) mat = materials[mi];
    if (hasMaterial) matx = materialsExt[mi];
    vec3 albedo = hasMaterial ? vec3(mat.albedo_r, mat.albedo_g, mat.albedo_b)
                              : volVec3(nearestVolume, 88u);
    if (hasMaterial && materialTextureValid(uint(mat.albedo_tex))) {
        albedo = sampleTriplanar(mat.albedo_tex, p, nearestN,
            vec2(mat.uv_scale_x, mat.uv_scale_y),
            vec2(mat.uv_offset_x, mat.uv_offset_y)).rgb;
    }
    float roughness = hasMaterial ? clamp(mat.roughness, 0.0, 1.0)
                                  : clamp(volFloat(nearestVolume, 468u), 0.0, 1.0);
    float metallic = hasMaterial ? clamp(mat.metallic, 0.0, 1.0) : 0.0;
    float transmission = hasMaterial ? clamp(mat.transmission, 0.0, 1.0) : 1.0;
    float ior = hasMaterial ? max(mat.ior, 1.0001) : max(volFloat(nearestVolume, 464u), 1.0001);
    float specular = hasMaterial ? clamp(mat.specular, 0.0, 1.0) : 1.0;
    if (hasMaterial) {
        vec2 uvScale = vec2(mat.uv_scale_x, mat.uv_scale_y);
        vec2 uvOffset = vec2(mat.uv_offset_x, mat.uv_offset_y);
        if (materialTextureValid(uint(mat.roughness_tex))) {
            roughness = samplePackedRoughness(
                sampleTriplanar(mat.roughness_tex, p, nearestN, uvScale, uvOffset),
                roughness, mat.flags);
        }
        if (materialTextureValid(uint(mat.metallic_tex))) {
            metallic = samplePackedMetallic(
                sampleTriplanar(mat.metallic_tex, p, nearestN, uvScale, uvOffset),
                mat.flags);
        }
        if (materialTextureValid(uint(mat.transmission_tex))) {
            transmission *= sampleTriplanar(
                mat.transmission_tex, p, nearestN, uvScale, uvOffset).r;
        }
        if (materialTextureValid(uint(mat.specular_tex))) {
            specular *= sampleTriplanar(
                mat.specular_tex, p, nearestN, uvScale, uvOffset).r;
        }
    }

    // SSS colour parity with Vulkan RT (bsdf_scatter.glsl::scatterSSS): the
    // subsurface share of the diffuse layer settles to subsurface_color, not to
    // base colour. Without this a milk/honey body bound to an SSS material read
    // as its base colour here and as its SSS colour in Rendered. Light bleed is
    // NOT approximated on this path: screen-space curvature is unsafe inside
    // the march's divergent branches, and a guessed wrap would be a claim.
    float sssAmt = hasMaterial ? clamp(mat.subsurface_amount, 0.0, 1.0) : 0.0;
    vec3 diffuseAlbedo = hasMaterial
        ? mix(albedo, clamp(vec3(matx.subsurface_r, matx.subsurface_g, matx.subsurface_b),
                            vec3(0.0), vec3(1.0)), sssAmt)
        : albedo;

    vec3 n = normalize(nearestN);
    vec3 v = normalize(-rd);
    float ndv = max(dot(n, v), 1e-4);
    float dielectricF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    vec3 f0 = mix(vec3(dielectricF0 * specular), albedo, metallic);
    vec3 direct = vec3(0.0);
    uint lightCount = min(sceneLightCount, 32u);
    for (uint li = 0u; li < lightCount; ++li) {
        vec3 l, radiance;
        if (!evaluateLight(li, p, l, radiance)) continue;
        float ndl = max(dot(n, l), 0.0);
        if (ndl <= 0.0) continue;
        vec3 h = normalize(v + l);
        float ndh = max(dot(n, h), 0.0);
        float vdh = max(dot(v, h), 0.0);
        vec3 f = fresnelSchlick(vdh, f0);
        vec3 spec = distributionGGX(ndh, max(roughness, 0.035)) *
                    geometrySmith(ndv, ndl, max(roughness, 0.035)) * f /
                    max(4.0 * ndv * ndl, 1e-5);
        vec3 kd = (vec3(1.0) - f) * (1.0 - metallic) * (1.0 - transmission);
        LightData sourceLight = sceneLights[li];
        int lightType = int(sourceLight.position.w + 0.5);
        bool castShadow = (sourceLight.area_u.w < 0.5);
        float shadow = evaluateShadow(li, lightType, sourceLight.position.xyz,
                                      castShadow, p, n, l);
        direct += (kd * diffuseAlbedo / PI + spec) * radiance * ndl * shadow;
    }

    // No Physical Sky sun term: direct sun is a directional scene light only
    // (same rule as Vulkan RT and material_preview_frag).

    vec3 reflected = reflect(rd, n);
    vec3 refracted = refract(rd, n, 1.0 / ior);
    bool tir = dot(refracted, refracted) < 1e-8;
    vec3 fresnel = fresnelSchlick(ndv, f0);
    vec3 envReflection = previewEnvironment(reflected, roughness);
    vec3 envTransmission = tir ? vec3(0.0) : previewEnvironment(normalize(refracted), roughness);
    float voxelDepth = max(volFloat(nearestVolume, 176u) * 2.0, 0.02);
    vec3 beer;
    if (hasMaterial && matx.transmission_density > 1e-4) {
        // Authored Interior Depth follows the same resin extinction model as
        // mesh transmission and Vulkan RT. Interior colour is the canonical
        // tint once depth is explicitly authored.
        vec3 interiorTint = vec3(
            matx.resin_color_r, matx.resin_color_g, matx.resin_color_b);
        beer = exp(-previewBeerExtinction(interiorTint) *
                   matx.transmission_density * voxelDepth);
    } else if (hasMaterial) {
        // RT depthless dielectric applies Base Color at both interfaces. This
        // bounded chord proxy makes the default dielectric useful for water
        // without inventing an opaque diffuse body.
        vec3 interiorDirection = tir ? rd : normalize(refracted);
        float interfaceDistance = max(voxelDepth, 1.30) /
            max(abs(dot(interiorDirection, -n)), 0.05);
        beer = pow(clamp(albedo, vec3(0.001), vec3(1.0)),
                   vec3(interfaceDistance));
    } else {
        vec3 absorption = max(volVec3(nearestVolume, 120u), vec3(0.0)) *
                          volFloat(nearestVolume, 132u);
        beer = exp(-absorption * voxelDepth);
    }
    bool sceneRefractionValid = false;
    vec3 sceneThrough = vec3(0.0);
    if (pc.lightDir0.w > 0.5 && !tir && transmission > 0.001 && metallic < 0.999) {
        float authoredDepth = hasMaterial ? max(matx.transmission_density, 0.0) : 0.0;
        float screenTravel = authoredDepth > 1e-4
            ? authoredDepth : max(voxelDepth * 6.0, 0.65);
        vec2 sceneUv;
        sceneRefractionValid = projectOpaqueRefraction(
            p, normalize(refracted), screenTravel, gl_FragDepth, sceneUv);
        if (sceneRefractionValid)
            sceneThrough = sampleOpaqueSceneRough(sceneUv, roughness);
    }
    vec3 transmissionWeight = beer * transmission *
                              (vec3(1.0) - fresnel) * (1.0 - metallic);
    vec3 env = envReflection * fresnel;
    if (!sceneRefractionValid) env += envTransmission * transmissionWeight;
    vec3 diffuseAmbient = previewEnvironment(n, 1.0) * diffuseAlbedo *
                          (1.0 - metallic) * (1.0 - transmission) * 0.35;
    vec3 emission = hasMaterial
        ? vec3(mat.emission_r, mat.emission_g, mat.emission_b) * mat.emission_strength
        : volVec3(nearestVolume, 136u) * volFloat(nearestVolume, 148u);
    if (hasMaterial && materialTextureValid(uint(mat.emission_tex))) {
        emission = sampleTriplanar(mat.emission_tex, p, nearestN,
            vec2(mat.uv_scale_x, mat.uv_scale_y),
            vec2(mat.uv_offset_x, mat.uv_offset_y)).rgb * mat.emission_strength;
    }
    vec3 color = direct + env + diffuseAmbient + emission;
    // *** GORUNTULEME DONUSUMU BURADAN SOKULDU (2026-09-06).
    //   Bu shader artik SCENE-LINEAR yaziyor; zincir (exposure -> operator ->
    //   grade -> vignette -> sRGB) tek yerde, `raster_post.comp` icinde kosuyor.
    //   Zorunluydu: alan derinligi bu shader'larin ciktisini BULANISTIRIR ve
    //   bokeh, parlak noktanin daire olarak acilmasidir. Tonemap'ten gecmis bir
    //   deger o noktayi zaten kirpmistir; onu bulanistirmak gri leke uretir.
    // Anlik goruntu de scene-linear; ayni uzayda toplanir.
    if (sceneRefractionValid) color += sceneThrough * transmissionWeight;
    outColor = vec4(color, 1.0);
}
