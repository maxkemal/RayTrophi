// RayFusion 1b-beta — tek diffuse sicrama, GERCEK malzeme okumasiyla.
//
// Hit tablolari BLAS'in kullandigi AYNI flat raster buffer'larindan turetilir.
// customIndex tam olarak TLAS instance sirasi, primitiveIndex indekssizdir.
#include "surface_coverage.h"
struct RfHitInstance {
    uvec2 positions;
    uvec2 materialIds;
    uvec2 uvs;          // 0 = mesh'in UV'si YOK; skalar renge dusulur
    uvec2 indices;      // 0 = mesh INDEKSSIZ (flat SoA, kose basina bir vertex)
    uint vertexCount;
    uint triangleCount; // primitiveIndex siniri -- indeksli mesh'te != vertexCount/3
    uint contentHash;
    uint pad;
};
// RayFusion::BounceMaterial ile birebir: 8 x 16 = 128 bayt.
struct RfBounceMaterial {
    vec4  diffuse;       // rgb albedo TINTI (doku carpar), w = destekleniyor
    vec4  emission;      // rgb emission * strength, w = opaklik skalari
    uvec4 textures;      // albedo, emission, opacity, metallic
    uvec4 textures2;     // specular, VkGpuMaterial::flags, uv wrap, thin foliage
    vec4  uvScaleOffset; // scale.xy, offset.xy
    vec4  uvTiling;      // tiling.xy, donme (derece), metallic skalari
    vec4  scalars;       // specular, alpha cutoff, thin transmission, coat
    // ★★★★★ TEK SAYIM SOZLESMESI: .x >= 0.5 ise bu malzemenin emission'i
    //   emissive UCGEN listesinde temsil ediliyor ve NEE onu ekleyecek -- bu
    //   yuzden asagida yarim kure isini emission'i EKLEMEZ. Bu alan olmadan
    //   emissive NEE, ayni isigi iki kez saymak olurdu.
    vec4  emissive;      // x: emission NEE listesinde (0/1)
};
// position.w: 0 point, 1 directional, 3 spot (same codes as the raster lights).
// Spot: direction.xyz = travel direction, direction.w = cos(outer), radiance.w = cos(inner).
struct RfBounceLight { vec4 position; vec4 radiance; vec4 direction; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RfPositions { float p[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RfMaterialIds { uint id[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RfUVs { float t[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RfIndices { uint i[]; };
layout(set=0, binding=4, std430) readonly buffer RfHitTable { RfHitInstance rfHits[]; };
layout(set=0, binding=5, std430) readonly buffer RfMaterialTable { RfBounceMaterial rfMaterials[]; };
layout(set=0, binding=6, std430) readonly buffer RfLightTable { RfBounceLight rfLights[]; };
#include "include/rayfusion_sphere_query.glsl"
layout(set = 0, binding = 15, std430) readonly buffer RfSpheres { RfSphereRecord rfSpheres[]; };
// ★★★★★ Emissive UCGEN tablosu. Bunun ekledigi sey bir lob degil, bir
//   KESTIRICI: emissive geometri bugune kadar orneklenebilir bir isik degildi,
//   yani bir lamba ancak yarim kure isininin SANSINA bulunuyordu. Belirtisi de
//   "isik yok" degildi -- seed kasitli olarak kare numarasindan bagimsiz oldugu
//   icin TITREME degil sabit bir NOKTALI DESEN goruluyordu, ustune 5x5 blur
//   yayiyordu ve o filtrede luminance clamp yok.
// v0.w = artan normalize kumulatif alan (CDF), v1.w = bu ucgenin alani.
// ★★★★ Bagli descriptor'i yalnizca ONU TANIMLAYAN tuketici alir. `rfEmissives`
//   statik olarak kullanilan bir kaynak: tabloyu her yerde BEYAN etmek, onu
//   baglamayan gecislerde (probe trace) gecersiz bir descriptor demek olurdu.
//   Bu yuzden kapi DERLEME ZAMANINDA: RF_EMISSIVE_COUNT tanimlanmadiysa ne
//   binding vardir ne de emission bastirmasi.
#ifdef RF_EMISSIVE_COUNT
struct RfEmissiveTriangle { vec4 v0; vec4 v1; vec4 v2; vec4 radiance; };
layout(set=0, binding=12, std430) readonly buffer RfEmissiveTable { RfEmissiveTriangle rfEmissives[]; };
#endif
// The probe shares material page and layer references with raster and Vulkan RT.
#define MATERIAL_TEXTURE_BINDING 7
// Slot->ref table: binding 14 in all three includers (probe trace, reflection,
// screen GI) - the first number free in every one of their layouts.
#define MATERIAL_TEXTURE_REF_BINDING 14
#include "material_texture_arrays.glsl"
#undef MATERIAL_TEXTURE_BINDING
#undef MATERIAL_TEXTURE_REF_BINDING
// *** Bu sayac bu dilimin KABUL ALETI. CPU malzeme sayisi "kac materyal
//   uygun" der; olcum sorusu ise "kac isin gercekten golgelendi". hits > 0
//   iken shaded == 0, bounce'un goruntuyu hic degistirmedigi anlamina gelir
//   ve goruntu 1b-alpha ile birebir ayni cikar -- dogru gorunen bir hiclik.
// ★★★★★ Sayaclar NEDEN elendigini de soyler. `hits > 0 && shaded == 0` dogru
//   ama ise yaramaz bir olcumdu: bes ayri cikis yolu ayni sifiri uretiyordu.
//   Toplamlari + rfShadedCount == rfHitCount olmali; olmuyorsa adlandirilmamis
//   bir cikis yolu daha var. ABI: RayFusion::BounceCounters (48 bayt).
layout(set=0, binding=8, std430) buffer RfBounceCounters {
    uint rfHitCount;
    uint rfShadedCount;
    uint rfAlphaTested;
    uint rfAlphaOccluded;
    uint rfBackFaceShaded;  // arka yuz isabeti (artik golgeleniyor)
    uint rfSkipBounceOff;
    uint rfRejectUnresolved;
    uint rfRejectUnsupported;
    uint rfRejectDegenerate;
};
#ifndef RF_BOUNCE_COUNT
#define RF_BOUNCE_COUNT(counter) atomicAdd(counter, 1u)
#endif
// Probes store environment radiance at intensity 1.
#ifndef RF_PREV_PROBE_SCALE
#define RF_PREV_PROBE_SCALE 1.0
#endif
#ifndef RF_TERRAIN_LAYER_COUNT
#define RF_TERRAIN_LAYER_COUNT uint(max(rfPrevSpacing.w, 0.0))
#endif
// Optional per-includer limits; the defaults leave the probe producer unchanged.
#ifndef RF_SKY_RAY_DISTANCE
#define RF_SKY_RAY_DISTANCE pc.params.z
#endif
#ifndef RF_DIRECT_SCALE
#define RF_DIRECT_SCALE 1.0
#endif
#ifndef RF_ENV_SCALE
#define RF_ENV_SCALE 1.0
#endif

#include "pbr_texture_policy.glsl"

const uint RF_MAT_OPACITY_IN_ALPHA = (1u << 8);
const uint RF_MAT_FLAG_TERRAIN = (1u << 16);
bool rfValidTexture(uint ref) { return materialTextureValid(ref); }

#ifdef RF_HAS_TERRAIN_LAYERS
// Mirrors VkTerrainLayerData (112 bytes, 16-byte aligned).
struct RfTerrainLayerData {
    uint  layer_mat_id[8];
    float layer_uv_scale[8];
    float overlay_strength[4];
    uint  splat_map_tex;
    uint  layer_count;
    uint  macro_color_tex;
    float macro_color_strength;
    uint  semantic_map_tex;
    float semantic_wet_darkening;
    float semantic_wet_roughness;
    uint  overlay_mask;
};
layout(set = 0, binding = 9, std430) readonly buffer RfTerrainLayerBuffer {
    RfTerrainLayerData rfTerrainLayers[];
};
#endif

#ifdef RF_HAS_MULTI_BOUNCE
struct RfPrevProbeTexel {
    vec4 irradiance;
    vec4 distance;
};
layout(set = 0, binding = 10, std430) readonly buffer RfPrevProbeField {
    RfPrevProbeTexel rfPrevTexels[];
};
layout(set = 0, binding = 11, std430) readonly buffer RfPrevProbeGrid {
    ivec4 rfPrevCounts;  // xyz counts, w total slots
    ivec4 rfPrevMinimum; // xyz min cell, w active
    vec4  rfPrevSpacing; // x spacing, y horizon, z edgeFadeCells, w terrainLayerCount
    ivec4 rfPrevCascades; // x cascade count
    // Coarser windows (probe_field.glsl): counts, minimum, then spacing.x with
    // the slot base in spacing.w.
    ivec4 rfPrevCoarseCounts0;
    ivec4 rfPrevCoarseMinimum0;
    vec4  rfPrevCoarseSpacing0;
    ivec4 rfPrevCoarseCounts1;
    ivec4 rfPrevCoarseMinimum1;
    vec4  rfPrevCoarseSpacing1;
};

vec2 rfBounceOctEncode(vec3 n) {
    vec3 v = n / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return clamp(v.xy, vec2(-1.0), vec2(1.0));
}

uint rfBounceSlotFor(ivec3 n, ivec3 cell) {
    ivec3 c = ((cell % n) + n) % n;
    return uint((c.z * n.y + c.y) * n.x + c.x);
}

float rfBounceMomentVis(vec2 m, float d, float bias) {
    float biasedMean = m.x + bias;
    if (d <= biasedMean) return 1.0;
    float v = max(m.y - m.x * m.x, 0.0);
    float delta = d - biasedMean;
    float w = v / max(v + delta * delta, 1e-6);
    return w * w;
}

vec4 rfBounceProbeRead(uint slot, vec3 dir, out vec2 moments) {
    const uint side = 8u;
    vec2 p = (rfBounceOctEncode(dir) * 0.5 + 0.5) * float(side) - vec2(0.5);
    ivec2 i0 = clamp(ivec2(floor(p)), ivec2(0), ivec2(int(side) - 1));
    ivec2 i1 = min(i0 + ivec2(1), ivec2(int(side) - 1));
    vec2 f = clamp(p - vec2(i0), vec2(0.0), vec2(1.0));
    uint base = slot * 64u;
    RfPrevProbeTexel t00 = rfPrevTexels[base + uint(i0.y) * side + uint(i0.x)];
    RfPrevProbeTexel t10 = rfPrevTexels[base + uint(i0.y) * side + uint(i1.x)];
    RfPrevProbeTexel t01 = rfPrevTexels[base + uint(i1.y) * side + uint(i0.x)];
    RfPrevProbeTexel t11 = rfPrevTexels[base + uint(i1.y) * side + uint(i1.x)];
    vec4 irr = mix(mix(t00.irradiance, t10.irradiance, f.x),
                   mix(t01.irradiance, t11.irradiance, f.x), f.y);
    moments = mix(mix(t00.distance.xy, t10.distance.xy, f.x),
                  mix(t01.distance.xy, t11.distance.xy, f.x), f.y);
    return irr;
}

bool rfSamplePrevCascade(ivec4 counts, ivec4 minimum, float spacing, uint slotBase,
                         vec3 worldPos, vec3 normal, out vec3 outIrr) {
    outIrr = vec3(0.0);
    if (minimum.w == 0 || counts.w <= 0) return false;
    if (!(spacing > 0.0) || any(lessThanEqual(counts.xyz, ivec3(0)))) return false;
    const vec3 biasedPos = worldPos + normal * (0.14 * spacing);
    const ivec3 lo = minimum.xyz;
    const ivec3 hi = lo + counts.xyz;
    const ivec3 cell = ivec3(floor(biasedPos / spacing));
    if (any(lessThan(cell, lo)) || any(greaterThanEqual(cell, hi))) return false;

    const vec3 gridPos = biasedPos / spacing - vec3(0.5);
    const ivec3 base = ivec3(floor(gridPos));
    const vec3 blend = fract(gridPos);
    bvec3 cmp = greaterThanEqual(blend.xyz, blend.yzx);
    ivec3 s1 = ivec3(cmp.x && !cmp.z, cmp.y && !cmp.x, cmp.z && !cmp.y);
    if (s1 == ivec3(0)) s1 = ivec3(1, 0, 0);
    ivec3 s3 = ivec3(!cmp.x && cmp.z, !cmp.y && cmp.x, !cmp.z && cmp.y);
    if (s3 == ivec3(0)) s3 = ivec3(0, 0, 1);
    ivec3 s2 = ivec3(1) - s1 - s3;
    float b1 = dot(blend, vec3(s1));
    float b2 = dot(blend, vec3(s2));
    float b3 = dot(blend, vec3(s3));

    float baseWeightSum = 0.0;
    float visWeightSum = 0.0;
    float maxFrontVis = 0.0;
    vec3 frontFallbackIrr = vec3(0.0);
    float frontFallbackWeight = 0.0;
    bool hasTraced = rfPrevSpacing.y > 0.0;
    const float momentBias = 0.05 * spacing;
    ivec3 neighbour = base;
    for (int k = 0; k < 4; ++k) {
        float w = (k == 0) ? (1.0 - b1) : (k == 1) ? (b1 - b2) : (k == 2) ? (b2 - b3) : b3;
        if (k == 1) neighbour += s1;
        else if (k == 2) neighbour += s2;
        else if (k == 3) neighbour += s3;
        if (w <= 1e-5) continue;
        if (any(lessThan(neighbour, lo)) || any(greaterThanEqual(neighbour, hi))) continue;
        uint localSlot = rfBounceSlotFor(counts.xyz, neighbour);
        if (localSlot >= min(uint(counts.w), 4096u)) continue;
        uint slot = slotBase + localSlot;
        if (rfPrevTexels[slot * 64u].irradiance.a < 0.5) continue;

        vec3 probePos = (vec3(neighbour) + vec3(0.5)) * spacing;
        vec3 toSurf = biasedPos - probePos;
        float dist = length(toSurf);
        vec3 dir = dist > 1e-6 ? toSurf / dist : normal;
        vec3 rawToSurf = worldPos - probePos;
        float rawLen = length(rawToSurf);
        vec3 rawDir = rawLen > 1e-6 ? rawToSurf / rawLen : normal;
        float frontDot = rawLen > 1e-6 ? dot(normal, -rawDir) : 1.0;
        float facing = clamp(0.5 * frontDot + 0.5, 0.0, 1.0);
        w *= (frontDot < 0.0) ? max(facing * facing * facing, 0.001)
                              : max(facing * facing, 0.01);

        float vis = 1.0;
        if (hasTraced) {
            vec2 conn;
            rfBounceProbeRead(slot, dir, conn);
            vis = rfBounceMomentVis(conn, dist, momentBias);
        }
        baseWeightSum += w;
        if (frontDot > 0.05) {
            maxFrontVis = max(maxFrontVis, vis);
            vec2 unusedMom;
            vec4 irr = rfBounceProbeRead(slot, normal, unusedMom);
            if (irr.a >= 0.5) {
                frontFallbackIrr += irr.rgb * w;
                frontFallbackWeight += w;
                if (vis > 1e-4) {
                    float wv = w * vis;
                    outIrr += irr.rgb * wv;
                    visWeightSum += wv;
                }
            }
            continue;
        }
        if (vis <= 1e-4) continue;
        vec2 unusedMom;
        vec4 irr = rfBounceProbeRead(slot, normal, unusedMom);
        if (irr.a >= 0.5) {
            float wv = w * vis;
            outIrr += irr.rgb * wv;
            visWeightSum += wv;
        }
    }
    if (baseWeightSum <= 0.0) return false;
    if (visWeightSum > 1e-5) {
        float trust = clamp(maxFrontVis / 0.05, 0.0, 1.0);
        outIrr /= mix(max(visWeightSum, 0.04 * baseWeightSum), visWeightSum, trust);
        return true;
    }
    if (frontFallbackWeight > 1e-5) {
        outIrr = (frontFallbackIrr / frontFallbackWeight) * 0.78;
        return true;
    }
    return false;
}

// The finest window that has a measurement at the hit answers.
bool rfSamplePrevProbeBounce(vec3 worldPos, vec3 normal, out vec3 outIrr) {
    outIrr = vec3(0.0);
    // Also the guard for the placeholder buffer: nothing past record 0 is read.
    if (rfPrevMinimum.w == 0) return false;
    if (rfSamplePrevCascade(rfPrevCounts, rfPrevMinimum, rfPrevSpacing.x, 0u,
                            worldPos, normal, outIrr)) return true;
    int count = clamp(rfPrevCascades.x, 1, 3);
    if (count > 1 &&
        rfSamplePrevCascade(rfPrevCoarseCounts0, rfPrevCoarseMinimum0, rfPrevCoarseSpacing0.x,
                            uint(rfPrevCoarseSpacing0.w), worldPos, normal, outIrr)) return true;
    return count > 2 &&
        rfSamplePrevCascade(rfPrevCoarseCounts1, rfPrevCoarseMinimum1, rfPrevCoarseSpacing1.x,
                            uint(rfPrevCoarseSpacing1.w), worldPos, normal, outIrr);
}
#endif

uint rfHash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

// ★★★★★ YARIM KURE INTEGRALI ICIN DOGRU PREFILTERED SEVIYE.
//
//   Bu fonksiyon 2026-09-13'te bir GURULTU KOKU olarak eklendi. Env iskalama
//   yolu prefiltered zinciri MIP 0'dan okuyordu -- yani en keskin seviyeden.
//   Yarim kure integralini N ornekle kestirirken mip 0, AYNI MALIYETE
//   secilebilecek EN YUKSEK VARYANSLI seviyedir.
//
// ★★★ Ve bu bir yaklastirma KAYBI degil, KAZANCI: koni ortalamasi, yarim kure
//   integraline nokta orneginden DAHA YAKINDIR. Nokta ornegi dogru ortalamaya
//   yalnizca N buyurken yakinsar; koni ortalamasi N=1'de bile yakindir.
//
// ★★ Belirtisi neden atmosferli sahnelerde ve DOLAYLI aydinlatilan alanlarda
//   goruluyordu: Nishita gokyuzunde radyans gradyani cok buyuk (parlak
//   ufuk/gunes bolgesi vs sonuk zenit) ve dolayli alanlarda env BASKIN terim --
//   onu maskeleyecek guclu bir dogrudan isik yok.
//
// N ornegin her biri yarim kurenin ~1/N'ini kapsar; o koni roughness ~1/sqrt(N)
// demektir ve prefiltered zincir roughness'i `roughness * RF_ENV_MIP_SCALE` ile
// mip'e ceviriyor -- fragment shader'in `reflectionRoughness * 8.0` literal'iyle
// AYNI olcek.
#ifndef RF_ENV_MIP_SCALE
#define RF_ENV_MIP_SCALE 8.0
#endif
float rfEnvHemisphereLod(uint sampleCount) {
    float n = max(float(sampleCount), 1.0);
    return clamp(RF_ENV_MIP_SCALE * inversesqrt(n), 0.0, RF_ENV_MIP_SCALE);
}
float rfRandom(inout uint seed) { seed = rfHash(seed); return float(seed >> 8) / 16777216.0; }

vec3 rfReadPosition(RfPositions vertices, uint index) {
    return vec3(vertices.p[3u*index], vertices.p[3u*index+1u], vertices.p[3u*index+2u]);
}
vec2 rfReadUV(RfUVs coords, uint index) {
    return vec2(coords.t[2u*index], coords.t[2u*index+1u]);
}

// closesthit.rchit'teki applyMaterialUVTransform ile AYNI olmak ZORUNDA.
// Ayrisirsa sicrama, gorunen yuzeyin gosterdiginden BASKA bir texel okur ve
// belirti "GI rengi biraz tuhaf" olur -- kimsenin bug diye raporlamayacagi bir
// sey. Bu, bu deponun "uretici != tuketici" hata sinifinin tam ornegi.
float rfWrapRepeat(float x) { float r = fract(x); return r < 0.0 ? r + 1.0 : r; }
float rfWrapMirror(float x) {
    float r = mod(x, 2.0);
    if (r < 0.0) r += 2.0;
    return (r > 1.0) ? (2.0 - r) : r;
}
vec2 rfApplyUVTransform(RfBounceMaterial m, vec2 originalUV) {
    vec2 uv = originalUV - vec2(0.5);
    uv *= m.uvScaleOffset.xy;
    float angleRad = radians(m.uvTiling.z);
    float c = cos(angleRad), s = sin(angleRad);
    uv = vec2(uv.x * c - uv.y * s, uv.x * s + uv.y * c);
    uv += vec2(0.5);
    uv += m.uvScaleOffset.zw;
    uv *= m.uvTiling.xy;
    uint wrap = m.textures2.z;
    if (wrap == 1u) return vec2(rfWrapMirror(uv.x), rfWrapMirror(uv.y));
    if (wrap == 2u) return clamp(uv, vec2(0.0), vec2(1.0));
    if (wrap == 3u) return originalUV;
    // 0 ve taninmayan modlar repeat. Sampler zaten repeat: burada sarmak,
    // clamp/mirror modlarinin sampler'a degil MALZEMEYE ait olmasi icindir.
    return vec2(rfWrapRepeat(uv.x), rfWrapRepeat(uv.y));
}

// Bir isabetin malzeme kaydini ve donusturulmus UV'sini cozer.
// uvValid false ise mesh'in UV'si yoktur ve doku OKUNMAZ -- uydurma bir (0,0)
// koordinati, dokunun sol alt kosesini butun yuzeye boyamak olurdu.
// positionsAddr bir uvec2 olarak doner, buffer_reference olarak DEGIL: bir
// referans tipini out parametresi yapmak sürücüden sürücüye degisen bir
// alandir ve burada kazanci yoktur -- adresten referans kurmak tek satir.
bool rfResolveHit(uint instance, uint triangle, vec2 bary,
                  out RfBounceMaterial mat, out vec2 uv, out vec2 rawUv, out bool uvValid,
                  out uvec2 positionsAddr, out uvec3 corner) {
    uv = vec2(0.0);
    rawUv = vec2(0.0);
    uvValid = false;
    positionsAddr = uvec2(0);
    corner = uvec3(0u);
    if (rfMaterials.length() == 0) return false;
    mat = rfMaterials[0];
    if (instance >= rfHits.length()) return false;
    RfHitInstance hit = rfHits[instance];
    if (triangle >= hit.triangleCount ||
        all(equal(hit.positions, uvec2(0))) || all(equal(hit.materialIds, uvec2(0)))) return false;
    // ★★★★★ primitiveIndex BLAS'in ucgenlenmesine gore cozulur. Welded (indeksli)
    //   mesh'te `triangle*3`u dogrudan vertex dizisine sokmak, depolama
    //   sirasindan UYDURULMUS bir ucgen okur -- hatasiz, ama var olmayan yuzey.
    corner = uvec3(triangle * 3u, triangle * 3u + 1u, triangle * 3u + 2u);
    if (!all(equal(hit.indices, uvec2(0)))) {
        RfIndices table = RfIndices(hit.indices);
        corner = uvec3(table.i[corner.x], table.i[corner.y], table.i[corner.z]);
        if (any(greaterThanEqual(corner, uvec3(hit.vertexCount)))) return false;
    }
    uint material = RfMaterialIds(hit.materialIds).id[corner.x] & 0x7fffffffu;
    if (material >= rfMaterials.length()) return false;
    mat = rfMaterials[material];
    positionsAddr = hit.positions;
    if (!all(equal(hit.uvs, uvec2(0)))) {
        RfUVs coords = RfUVs(hit.uvs);
        vec2 a = rfReadUV(coords, corner.x);
        vec2 b = rfReadUV(coords, corner.y);
        vec2 c = rfReadUV(coords, corner.z);
        vec2 interpolated = a * (1.0 - bary.x - bary.y) + b * bary.x + c * bary.y;
        interpolated.y = 1.0 - interpolated.y; // same flat UV convention as RT shadow/prepass
        rawUv = interpolated;
        uv = rfApplyUVTransform(mat, interpolated);
        uvValid = true;
    }
    return true;
}

bool rfResolveHit(uint instance, uint triangle, vec2 bary,
                  out RfBounceMaterial mat, out vec2 uv, out bool uvValid,
                  out uvec2 positionsAddr, out uvec3 corner) {
    vec2 unusedRawUv;
    return rfResolveHit(instance, triangle, bary, mat, uv, unusedRawUv, uvValid,
                        positionsAddr, corner);
}

// Coverage and bounce eligibility are separate: unsupported BSDFs still
// respect authored/preview cutout holes; covered unsupported hits stay dark.
bool rfCandidateOccludes(uint instance, uint triangle, vec2 bary) {
    RfBounceMaterial mat;
    vec2 uv; vec2 rawUv; bool uvValid; uvec2 positionsAddr; uvec3 corner;
    if (!rfResolveHit(instance, triangle, bary, mat, uv, rawUv, uvValid, positionsAddr, corner)) return true;
    uint opacityTex = mat.textures.z;
    // Coverage is independent of whether we can shade the hit's BSDF.
    if (mat.diffuse.w < 0.5 && (mat.textures2.y & MATERIAL_FLAGS_PREVIEW_CUTOUT) == 0u) return true;
    if (!materialTextureValid(uint(opacityTex)) || !uvValid) return materialCoverageOpacity(mat.emission.w, (mat.textures2.y & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u) >= mat.scalars.y;
    RF_BOUNCE_COUNT(rfAlphaTested);
    // textureLod: compute'ta ortulu turev yoktur, ortulu ornekleme tanimsizdir.
    vec4 texel = sampleMaterialTextureLod(uint(opacityTex), uv, 0.0);
    float alpha = ((mat.textures2.y & RF_MAT_OPACITY_IN_ALPHA) != 0u || opacityTex == mat.textures.x) ? texel.a : texel.r;
    bool occludes = materialCoverageOpacity(alpha * mat.emission.w, (mat.textures2.y & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u) >= mat.scalars.y;
    if (occludes) { RF_BOUNCE_COUNT(rfAlphaOccluded); }
    return occludes;
}

bool rfThinHit(uint instance, uint triangle, vec2 bary) {
    RfBounceMaterial mat;
    vec2 uv; vec2 rawUv; bool uvValid; uvec2 positionsAddr; uvec3 corner;
    return rfResolveHit(instance, triangle, bary, mat, uv, rawUv, uvValid, positionsAddr, corner)
        && mat.diffuse.w >= 0.5
        && (mat.textures2.y & RF_MAT_FLAG_TERRAIN) == 0u
        && mat.textures2.w != 0u;
}

bool rfIsTerrainHit(uint instance, uint triangle, vec2 bary) {
    RfBounceMaterial mat;
    vec2 uv; vec2 rawUv; bool uvValid; uvec2 positionsAddr; uvec3 corner;
    return rfResolveHit(instance, triangle, bary, mat, uv, rawUv, uvValid, positionsAddr, corner)
        && (mat.textures2.y & RF_MAT_FLAG_TERRAIN) != 0u;
}

// Serbest yol testi. gl_RayFlagsOpaqueEXT KALDIRILDI: alpha maskeli yaprak ve
// perde, opak bayragiyla kati bir duvar gibi golge yapardi. Bedeli aday
// dongusudur ve olculur (rfAlphaTested / rfAlphaOccluded).
bool rfClear(vec3 p, vec3 d, float distance) {
    if (distance <= 0.001) return false;
    rayQueryEXT shadow;
    rayQueryInitializeEXT(shadow, rfScene, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsNoOpaqueEXT, 0x05u /* shadow mask */,
        p, 0.001, d, distance);
    uint candIter = 0u;
    while (rayQueryProceedEXT(shadow)) {
        if (++candIter > 24u) {
            rayQueryConfirmIntersectionEXT(shadow);
            break;
        }
        if (rayQueryGetIntersectionTypeEXT(shadow, false) ==
            gl_RayQueryCandidateIntersectionTriangleEXT) {
            if (rfCandidateOccludes(
                    uint(rayQueryGetIntersectionInstanceCustomIndexEXT(shadow, false)),
                    uint(rayQueryGetIntersectionPrimitiveIndexEXT(shadow, false)),
                    rayQueryGetIntersectionBarycentricsEXT(shadow, false)))
                rayQueryConfirmIntersectionEXT(shadow);
        } else if (rayQueryGetIntersectionTypeEXT(shadow, false) ==
            gl_RayQueryCandidateIntersectionAABBEXT) {
            if (uint(rayQueryGetIntersectionInstanceCustomIndexEXT(shadow, false)) ==
                RF_SPHERE_CUSTOM_INDEX) {
                uint primId = uint(rayQueryGetIntersectionPrimitiveIndexEXT(shadow, false));
                float tHit = 0.0;
                if (primId < rfSpheres.length() &&
                    rfIntersectSphereRay(p, d, 0.001, distance,
                                         rfSpheres[primId].centerRadius, tHit)) {
                    uint mid = rfSpheres[primId].materialId;
                    bool solid = (mid >= rfMaterials.length()) ||
                        (clamp(rfMaterials[mid].emission.w, 0.0, 1.0) > 0.05);
                    if (solid) {
                        rayQueryGenerateIntersectionEXT(shadow, tHit);
                    }
                }
            } else {
                rayQueryGenerateIntersectionEXT(shadow, rayQueryGetIntersectionTEXT(shadow, false));
            }
        }
    }
    return rayQueryGetIntersectionTypeEXT(shadow, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

// ★★★★★ EMISSIVE UCGEN NEE.
//
//   Eklenen sey bir lob degil, bir KESTIRICI. Emissive yuzeylerin yakin alani
//   aydinlatmasi zaten vardi (asagida `emission` donuyor); eksik olan, emissive
//   geometrinin ORNEKLENEBILIR bir isik olmamasiydi -- bir lamba ancak yarim
//   kure isininin SANSINA bulunuyordu, 1-4 ornek/piksel ile. Belirtisi de "isik
//   yok" degildi: seed kasitli olarak kare numarasindan bagimsiz oldugu icin
//   TITREME degil sabit bir NOKTALI DESEN goruluyordu, ustune 5x5 blur
//   yayiyordu ve o filtrede luminance clamp yok.
//
// ★★★ `RF_EMISSIVE_COUNT` tuketici basina tanimlanir ve 0 ise bu yol TAMAMEN
//   kapalidir -- emission bastirmasi da kapali (asagiya bak). Ikisi AYNI kapiya
//   bagli olmak zorunda: biri acik biri kapali kalsa, o malzemenin emission'i
//   hem NEE'den (liste yok) hem yarim kure isinindan (bastirildi) duserdi.
#ifndef RF_EMISSIVE_COUNT
#define RF_EMISSIVE_COUNT 0u
#define RF_EMISSIVE_DISABLED 1
#endif

// Donus, analitik isik dongusuyle AYNI birimde: diffuse BRDF ile carpilmaya
// hazir (1/PI zaten uygulanmis).
vec3 rfEmissiveNee(vec3 p, vec3 n, inout uint seed) {
#ifdef RF_EMISSIVE_DISABLED
    return vec3(0.0);
#else
    uint count = RF_EMISSIVE_COUNT;
    if (count == 0u) return vec3(0.0);

    // Alan-agirlikli secim: CDF ikili aramasi. Uniform secim, buyuk bir
    // emissive duvari ile kucuk bir filamani AYNI olasilikla secerdi ve varyans
    // duvarin katkisinda patlardi.
    float u = rfRandom(seed);
    uint lo = 0u, hi = count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (rfEmissives[mid].v0.w < u) lo = mid + 1u; else hi = mid;
    }
    RfEmissiveTriangle tri = rfEmissives[lo];
    float totalArea = tri.v2.w;
    if (!(tri.v1.w > 0.0) || !(totalArea > 0.0)) return vec3(0.0);

    vec3 a = tri.v0.xyz, b = tri.v1.xyz, c = tri.v2.xyz;
    // Ucgen uzerinde uniform nokta (karekok warp).
    float root = sqrt(rfRandom(seed));
    float b0 = 1.0 - root, b1 = rfRandom(seed) * root;
    vec3 point = a * b0 + b * b1 + c * (1.0 - b0 - b1);

    vec3 toLight = point - p;
    float d2 = dot(toLight, toLight);
    if (d2 < 1e-8) return vec3(0.0);
    float distance = sqrt(d2);
    vec3 l = toLight / distance;
    float cosSurface = dot(n, l);
    if (cosSurface <= 0.0) return vec3(0.0);

    vec3 lightNormal = cross(b - a, c - a);
    if (dot(lightNormal, lightNormal) < 1e-16) return vec3(0.0);
    lightNormal = normalize(lightNormal);
    // ★ Iki tarafli: bu depoda emissive yuzeylerin yonu yazari tarafindan
    //   garanti edilmiyor ve tek tarafli yapmak, lambanin yarisini sessizce
    //   sondururdu. `abs` bu karari GORUNUR kilar.
    float cosLight = abs(dot(lightNormal, -l));
    if (cosLight <= 0.0) return vec3(0.0);

    // ★ Golge isini ucgenin BIRAZ ONUNDE biter: tam mesafede bitirmek, isigin
    //   kendi yuzeyini occluder saymasidir ve belirtisi "lamba kendini
    //   golgeliyor", yani hic aydinlatmamasidir.
    if (!rfClear(p, l, max(distance - 0.01, 0.0))) return vec3(0.0);

    // ★★★★ FIREFLY KOKUNU KAYNAKTA KES. Gurultunun bu yoldaki kaynagi 1/d^2:
    //   yuzey emissive ucgene cok yaklastiginda katki sinirsiz buyur ve tek
    //   piksel patlar. Kesme SIHIRLI BIR SABIT DEGIL, boyutsal bir arguman:
    //   sonlu alanli bir isiga kendi LINEER OLCEGINDEN daha yakin bir noktada
    //   tek alan ornegi zaten gecerli degildir (ucgen artik nokta isik gibi
    //   davranmiyor). Bu yuzden d^2 asagidan ucgenin kendi alaniyla sinirlanir.
    // ★ Kesme yalnizca DEJENERE yakinlikta devreye girer; normal mesafelerde
    //   ifade birebir aynidir, yani "gurultuyu azalttim ama isik da azaldi"
    //   takasi yok.
    float safeD2 = max(d2, tri.v1.w);
    return tri.radiance.rgb * (cosSurface * cosLight / safeD2) * totalArea / RF_PI;
#endif
}

// Decodes light count from pc.params2.z across all three includers:
// MaterialPreviewReflection passes float(lightCount) (>= 1.0 -> bits >= 0x3f800000u),
// while ProbeTrace and ScreenGi bit-pack (lights & 0xFFFF) | (hairMaterials << 16).
uint rfDecodeLightCount(float encoded) {
    uint bits = floatBitsToUint(encoded);
    if (bits >= 0x3f800000u) return uint(encoded);
    return bits & 0xFFFFu;
}

// Evaluates directional lights (sun) deterministically on every hit so sun
// bounce never aliases against local lights, and importance-samples (RIS) one
// local light proportional to unshadowed irradiance * cos / d^2 so multi-room
// scenes pick nearby lamps instead of wasting 97% of rays on distant rooms.
// Cone of a local light; toLight points from the surface to the light.
// Same curve as evalSceneLight() in material_preview_frag.frag.
float rfLightCone(RfBounceLight light, vec3 toLight) {
    if (light.position.w < 2.5) return 1.0;
    float c = dot(-toLight, light.direction.xyz);
    if (c < light.direction.w) return 0.0;
    float t = clamp((c - light.direction.w) /
                    (light.radiance.w - light.direction.w + 1e-6), 0.0, 1.0);
    return t * t;
}

vec3 rfSampleDirectLights(vec3 p, vec3 n, float maxDist, float selfBias,
                          uint lightCount, inout uint seed) {
    if (lightCount == 0u) return vec3(0.0);
    uint count = min(lightCount, uint(rfLights.length()));
    vec3 direct = vec3(0.0);
    float totalWeight = 0.0;
    float chosenWeight = 0.0;
    uint chosenLocal = 0u;
    for (uint i = 0u; i < count; ++i) {
        RfBounceLight light = rfLights[i];
        if (light.position.w > 0.5 && light.position.w < 1.5) {
            vec3 delta = light.direction.xyz;
            float d2 = dot(delta, delta);
            if (d2 > 1e-8) {
                vec3 l = delta * inversesqrt(d2);
                float cosine = max(dot(n, l), 0.0);
                if (cosine > 0.0 && rfClear(p, l, maxDist)) {
                    direct += light.radiance.rgb * (cosine / RF_PI);
                }
            }
        } else {
            vec3 delta = light.position.xyz - p;
            float d2 = dot(delta, delta);
            if (d2 > 1e-8) {
                vec3 l = delta * inversesqrt(d2);
                float cosine = max(dot(n, l), 0.0) * rfLightCone(light, l);
                if (cosine > 0.0) {
                    float luma = dot(light.radiance.rgb, vec3(0.2126, 0.7152, 0.0722));
                    float w = luma * cosine / max(d2, 0.25);
                    if (w > 1e-7) {
                        totalWeight += w;
                        if (rfRandom(seed) * totalWeight < w) {
                            chosenLocal = i;
                            chosenWeight = w;
                        }
                    }
                }
            }
        }
    }
    if (totalWeight > 0.0 && chosenWeight > 0.0) {
        RfBounceLight light = rfLights[chosenLocal];
        vec3 delta = light.position.xyz - p;
        float d2 = dot(delta, delta);
        if (d2 > 1e-8) {
            vec3 l = delta * inversesqrt(d2);
            float dist = max(sqrt(d2) - selfBias, 0.0);
            float cosine = max(dot(n, l), 0.0) * rfLightCone(light, l);
            if (cosine > 0.0 && rfClear(p, l, dist)) {
                float invPdf = totalWeight / chosenWeight;
                direct += light.radiance.rgb * (cosine * (1.0 / d2) * invPdf / RF_PI);
            }
        }
    }
    return direct;
}

#ifdef RF_HAS_TERRAIN_LAYERS
bool rfSampleTerrainAlbedo(uint layerIdx, vec2 terrainUv, out vec3 outAlbedo) {
    outAlbedo = vec3(0.0);
    uint layerCountBuf = RF_TERRAIN_LAYER_COUNT;
    if (layerIdx >= layerCountBuf || layerIdx >= uint(rfTerrainLayers.length())) return false;
    RfTerrainLayerData tl = rfTerrainLayers[layerIdx];
    if (!rfValidTexture(tl.splat_map_tex) || tl.layer_count == 0u) return false;

    vec4 splatW = sampleMaterialTextureLod(tl.splat_map_tex, terrainUv, 1.0);
    uint activeCount = min(tl.layer_count, 4u);
    float weights[4];
    weights[0] = activeCount > 0u ? splatW.r : 0.0;
    weights[1] = activeCount > 1u ? splatW.g : 0.0;
    weights[2] = activeCount > 2u ? splatW.b : 0.0;
    weights[3] = activeCount > 3u ? splatW.a : 0.0;
    float totalW = weights[0] + weights[1] + weights[2] + weights[3];
    if (totalW < 0.001) return false;
    float invW = 1.0 / totalW;

    bool tinted = rfValidTexture(tl.macro_color_tex) && tl.macro_color_strength > 0.0;
    vec3 blendAlbedo = vec3(0.0);
    vec3 meanAlbedo = vec3(0.0);
    uint matCount = uint(rfMaterials.length());
    if (matCount == 0u) return false;
    for (uint k = 0u; k < activeCount; ++k) {
        float w = weights[k] * invW;
        if (w < 0.01) continue;
        uint mid = min(tl.layer_mat_id[k], matCount - 1u);
        RfBounceMaterial lm = rfMaterials[mid];
        vec3 lAlbedo = max(lm.diffuse.rgb, vec3(0.0));
        vec3 lMean = lAlbedo;
        if (rfValidTexture(lm.textures.x)) {
            vec2 layerUv = rfApplyUVTransform(lm, terrainUv * max(tl.layer_uv_scale[k], 1e-4));
            lAlbedo = max(sampleMaterialTextureLod(lm.textures.x, layerUv, 3.5).rgb, vec3(0.0));
            if (tinted) {
                lMean = max(sampleMaterialTextureLod(lm.textures.x, vec2(0.5), 10.0).rgb, vec3(0.0));
            }
        }
        blendAlbedo += w * lAlbedo;
        meanAlbedo += w * lMean;
    }

    if (tinted) {
        vec4 mColor = sampleMaterialTextureLod(tl.macro_color_tex, terrainUv, 1.0);
        const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
        float detail = clamp(dot(blendAlbedo, luma) / max(dot(meanAlbedo, luma), 0.004), 0.35, 2.2);
        blendAlbedo = mix(blendAlbedo, max(mColor.rgb, vec3(0.0)) * detail,
                          clamp(tl.macro_color_strength * mColor.a, 0.0, 1.0));
    }
    outAlbedo = clamp(blendAlbedo, vec3(0.0), vec3(1.0));
    return true;
}
#endif

// Committed hit DEGERLERI gecilir; opak ray query bir cikis parametresi olarak
// asla gecilmez.
vec3 rfBounceRadiance(uint instance, uint triangle, mat4x3 objectToWorld, vec2 bary,
                      vec3 hitPosition, vec3 rayDirection, uint seed) {
    RfBounceMaterial m;
    vec2 uv; vec2 rawUv; bool uvValid; uvec2 positionsAddr; uvec3 corner;
    if (!rfResolveHit(instance, triangle, bary, m, uv, rawUv, uvValid, positionsAddr, corner)) {
        RF_BOUNCE_COUNT(rfRejectUnresolved); return vec3(0);
    }
    if (m.diffuse.w < 0.5) { RF_BOUNCE_COUNT(rfRejectUnsupported); return vec3(0); }

    const bool isTerrain = (m.textures2.y & RF_MAT_FLAG_TERRAIN) != 0u;
    vec3 albedo = m.diffuse.rgb;
    vec3 emission = m.emission.rgb;
    float metallic = m.uvTiling.w;
    float specular = m.scalars.x;
    if (isTerrain) {
#ifdef RF_HAS_TERRAIN_LAYERS
        if (!uvValid || !rfSampleTerrainAlbedo(m.textures2.w, rawUv, albedo)) {
            RF_BOUNCE_COUNT(rfRejectUnsupported); return vec3(0);
        }
        emission = vec3(0.0);
        metallic = 0.0;
        specular = 0.5;
#else
        RF_BOUNCE_COUNT(rfRejectUnsupported); return vec3(0);
#endif
    } else {
        // Only committed, coverage-tested hits reach shading.
        // Vulkan RT & material_preview_frag contract: a bound Base Color
        // texture is authoritative (replaces scalar base color, not multiplies).
        if (rfValidTexture(m.textures.x) && uvValid)
            albedo = max(sampleMaterialTextureLod(uint(m.textures.x), uv, 0.0).rgb, vec3(0));
        if (rfValidTexture(m.textures.y) && uvValid)
            emission *= max(sampleMaterialTextureLod(uint(m.textures.y), uv, 0.0).rgb, vec3(0));

        // * Enerji payi artik BURADA hesaplaniyor, CPU'da degil: metallic bir
        //   dokudan gelebiliyor ve texel basina degisiyor. CPU'da katlanan sabit,
        //   metallic haritasi olan bir malzemede sessizce yanlis olurdu.
        if (rfValidTexture(m.textures.w) && uvValid)
            metallic = samplePackedMetallic(
                sampleMaterialTextureLod(uint(m.textures.w), uv, 0.0), m.textures2.y);
        if (rfValidTexture(m.textures2.x) && uvValid)
            specular *= clamp(sampleMaterialTextureLod(uint(m.textures2.x), uv, 0.0).r, 0.0, 1.0);
    }
    float f0 = clamp(0.08 * specular, 0.0, 1.0);
    vec3 diffuse = albedo * ((1.0 - clamp(metallic, 0.0, 1.0)) * (1.0 - (f0 + (1.0 - f0) / 21.0)));
    if (!isTerrain) diffuse *= 1.0 - 0.04 * m.scalars.w;
    // Metal has no diffuse lobe, so a steel facade used to bounce exactly zero.
    // Stand in for its rough reflection with a diffuse lobe of 45% of F0.
    diffuse += 0.45 * mix(vec3(f0), albedo, clamp(metallic, 0.0, 1.0));

    RfPositions vertices = RfPositions(positionsAddr);
    vec3 a = objectToWorld * vec4(rfReadPosition(vertices, corner.x), 1);
    vec3 b = objectToWorld * vec4(rfReadPosition(vertices, corner.y), 1);
    vec3 c = objectToWorld * vec4(rfReadPosition(vertices, corner.z), 1);
    vec3 n = cross(b-a, c-a);
    if (dot(n, n) < 1e-16) { RF_BOUNCE_COUNT(rfRejectDegenerate); return vec3(0); }
    n = normalize(n);
    if (dot(n, rayDirection) > 0.0) n = -n;
    // Sample one of the two diffuse hemispheres. Probability equals lobe
    // weight, so throughput stays bounded without adding a second sky ray.
    float thinTransmission = isTerrain ? 0.0 : clamp(m.scalars.z, 0.0, 1.0);
    if (thinTransmission > 0.0 && rfRandom(seed) < thinTransmission) n = -n;
    vec3 p = hitPosition + n * 0.005;
    RF_BOUNCE_COUNT(rfShadedCount);

    // Instant 1st-bounce sky + multi-bounce 2+ on blocked secondary rays:
    // Use directional mip 3.5 (not mip 8 1x1 sphere average) and 0.92 multi-bounce
    // damping. Keep 1 bounded secondary ray per primary hit (128 primary rays/probe
    // already provides 2x angular coverage while keeping async dispatch < 0.8 ms).
    vec3 tangent = normalize(cross(abs(n.y) < 0.99 ? vec3(0,1,0) : vec3(1,0,0), n));
    vec3 bitangent = cross(n, tangent);
    vec3 incoming = vec3(0.0);
    float u = rfRandom(seed), phi = 2.0 * RF_PI * rfRandom(seed);
    float rDisk = sqrt(clamp(u, 0.0, 1.0));
    vec3 d = normalize(tangent * (rDisk * cos(phi)) +
                       bitangent * (rDisk * sin(phi)) +
                       n * sqrt(max(1.0 - u, 0.0)));
#ifdef RF_SKY_FROM_PROBE
    // The cached field answers sky and further bounces at the hit without a ray.
    vec3 cachedIrr = vec3(0.0);
    if (RF_PREV_PROBE_SCALE > 0.0 && rfSamplePrevProbeBounce(p + n * 0.05, n, cachedIrr)) {
        incoming = cachedIrr * RF_PREV_PROBE_SCALE;
    } else
#endif
    if (rfClear(p, d, RF_SKY_RAY_DISTANCE)) {
        incoming = max(textureLod(rfEnvRadiance, rfDirectionToUv(d), 3.5).rgb,
                       vec3(0.0)) * RF_ENV_SCALE;
    } else {
#ifdef RF_HAS_MULTI_BOUNCE
        vec3 prevIrr = vec3(0.0);
        if (rfSamplePrevProbeBounce(p + n * 0.05, n, prevIrr)) {
            incoming = prevIrr * (0.92 * RF_PREV_PROBE_SCALE);
        }
#endif
    }
    incoming += rfEmissiveNee(p, n, seed);
    uint lightCount = rfDecodeLightCount(pc.params2.z);
    incoming += rfSampleDirectLights(p, n, pc.params.z, 0.005, lightCount, seed) * RF_DIRECT_SCALE;
    bool representedInNee = RF_EMISSIVE_COUNT > 0u && m.emissive.x >= 0.5;
    return (representedInNee ? vec3(0.0) : emission) + diffuse * incoming;
}

vec3 rfHairBounceRadiance(uint instance, vec3 hitPosition, vec3 rayDirection, uint seed) {
    uint packedBits = floatBitsToUint(pc.params2.z);
    uint hairCount = packedBits >= 0x3f800000u ? 0u : (packedBits >> 16u);
    if (hairCount == 0u) return vec3(0.0);
    uint meshInstanceCount = uint(rfHits.length());
    uint hairIdx = 0;
    if (instance >= meshInstanceCount) hairIdx = instance - meshInstanceCount;
    uint matIdx = uint(rfMaterials.length()) - hairCount + (hairIdx % hairCount);
    RfBounceMaterial m = rfMaterials[matIdx];
    
    vec3 hairColor = m.diffuse.rgb;
    vec3 n = -rayDirection; 
    vec3 p = hitPosition + n * 0.001;

    float u = rfRandom(seed), phi = 2.0 * RF_PI * rfRandom(seed);
    vec3 tangent = normalize(cross(abs(n.y) < 0.99 ? vec3(0,1,0) : vec3(1,0,0), n));
    vec3 d = normalize(tangent * (sqrt(u)*cos(phi)) + cross(n,tangent) * (sqrt(u)*sin(phi)) + n*sqrt(1.0-u));
    
    vec3 incoming = rfClear(p, d, pc.params.z)
        ? max(textureLod(rfEnvRadiance, rfDirectionToUv(d),
                         rfEnvHemisphereLod(1u)).rgb, vec3(0)) * RF_ENV_SCALE : vec3(0);
    incoming += rfEmissiveNee(p, n, seed);
    
    uint lightCount = rfDecodeLightCount(pc.params2.z);
    incoming += rfSampleDirectLights(p, n, pc.params.z, 0.001, lightCount, seed);
    return hairColor * incoming * 0.318309886;
}

vec3 rfSphereBounceRadiance(uint primId, vec3 hitPos, vec3 rayDir,
                            float tminBase, float maxDist,
                            uint lightCount, uint bindlessCap, uint rngSeed) {
    if (primId >= rfSpheres.length()) {
        RF_BOUNCE_COUNT(rfRejectUnresolved);
        return vec3(0.0);
    }
    RfSphereRecord s = rfSpheres[primId];
    if (s.centerRadius.w <= 0.0) {
        RF_BOUNCE_COUNT(rfRejectDegenerate);
        return vec3(0.0);
    }
    if (s.materialId >= rfMaterials.length()) {
        RF_BOUNCE_COUNT(rfRejectUnresolved);
        return vec3(0.0);
    }
    RfBounceMaterial mat = rfMaterials[s.materialId];

    vec3 albedo = mat.diffuse.rgb;
    vec3 emission = mat.emission.rgb;
    float metallic = mat.uvTiling.w;
    float specular = mat.scalars.x;
    float f0 = clamp(0.08 * specular, 0.0, 1.0);
    vec3 diffuse = albedo * ((1.0 - clamp(metallic, 0.0, 1.0)) *
                             (1.0 - (f0 + (1.0 - f0) / 21.0)));
    diffuse *= 1.0 - 0.04 * mat.scalars.w;
    diffuse += 0.45 * mix(vec3(f0), albedo, clamp(metallic, 0.0, 1.0)); // see rfBounceRadiance

    vec3 N = normalize(hitPos - s.centerRadius.xyz);
    if (dot(N, rayDir) > 0.0) N = -N;
    vec3 p = hitPos + N * max(tminBase, 0.005);
    RF_BOUNCE_COUNT(rfShadedCount);

    uint seed = rngSeed;
    float u = rfRandom(seed);
    float phi = 2.0 * RF_PI * rfRandom(seed);
    vec3 tangent = normalize(cross(abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0)
                                                 : vec3(1.0, 0.0, 0.0), N));
    vec3 d = normalize(tangent * (sqrt(u) * cos(phi)) +
                       cross(N, tangent) * (sqrt(u) * sin(phi)) +
                       N * sqrt(max(1.0 - u, 0.0)));
    vec3 incoming = rfClear(p, d, maxDist)
        ? max(textureLod(rfEnvRadiance, rfDirectionToUv(d),
                         rfEnvHemisphereLod(1u)).rgb, vec3(0.0)) * RF_ENV_SCALE
        : vec3(0.0);
    incoming += rfEmissiveNee(p, N, seed);

    uint resolvedLights = lightCount > 0u ? lightCount : rfDecodeLightCount(pc.params2.z);
    incoming += rfSampleDirectLights(p, N, maxDist, 0.005, resolvedLights, seed);

    bool representedInNee = RF_EMISSIVE_COUNT > 0u && mat.emissive.x >= 0.5;
    return (representedInNee ? vec3(0.0) : emission) + diffuse * incoming;
}
