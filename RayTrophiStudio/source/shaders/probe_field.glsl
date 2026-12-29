// RayFusion probe field — GPU consumer side.
//
// Post-1b consumer: eight centre-aligned neighbours, normal weighting and
// directional distance visibility. Producer/SSBO ABI remains unchanged.
//
// ABI, RayFusion::ProbeTexel ile birebir: 2 x vec4 = 32 bayt, irradiance sonra
// distance. Sıralama "y * kProbeSide + x". C++ tarafı RayFusion/ProbeField.h.

const uint RF_PROBE_SIDE = 8u;
const uint RF_PROBE_TEXELS = RF_PROBE_SIDE * RF_PROBE_SIDE;

struct RfProbeTexel {
    vec4 irradiance; // rgb = scene-linear gelen difüz ışıma, a = slot geçerli mi
    vec4 distance;   // x = ortalama mesafe, y = ortalama kare, zw ayrılmış
};

#ifndef RF_PROBE_FIELD_BINDING
#define RF_PROBE_FIELD_BINDING 21
#endif
#ifndef RF_PROBE_GRID_BINDING
#define RF_PROBE_GRID_BINDING 22
#endif

#ifdef RF_RT_PRODUCER
#define RF_FIELD_ACCESS
// Two exactly representable 24-bit integers reject torus aliases after a scroll.
vec2 hbCellTag(ivec3 p) {
    uvec3 v = uvec3(p) & 65535u;
    return vec2(v.x | ((v.y & 255u) << 16), v.z | ((v.y >> 8u) << 16));
}
#else
#define RF_FIELD_ACCESS readonly
#endif
layout(std430, set = 0, binding = RF_PROBE_FIELD_BINDING) RF_FIELD_ACCESS buffer RayFusionProbeField {
    RfProbeTexel rfProbeTexels[];
};

// One probe window. Record 0 sits at the start of the buffer in the layout the
// single-window field always had; records 1 and 2 are the coarser cascades.
struct RfCascade {
    ivec4 counts;   // xyz = cells, w = slots of this window
    ivec4 minimum;  // xyz = lowest cell, w = 0 without data
    vec4  spacing;  // x = cell size, y = horizon / moment clamp,
                    // z = edge fade cells, w = slot base
};

layout(std430, set = 0, binding = RF_PROBE_GRID_BINDING) RF_FIELD_ACCESS buffer RayFusionProbeGrid {
    ivec4 rfGridCounts;   // xyz = hücre sayısı, w = yayınlanmış probe sayısı
    ivec4 rfGridMinimum;  // xyz = pencerenin en küçük hücresi, w: 0 = kapali, 1 + 1000 * golge dolgusu
    vec4  rfGridSpacing;  // x = spacing, y = traced horizon (0 = sky bake), z = edge fade cells, w = terrain layers
    ivec4 rfGridCascades; // x = cascade count
    RfCascade rfGridCoarse[2];
};

int rfCascadeCount() {
    return clamp(rfGridCascades.x, 1, 3);
}

RfCascade rfCascadeAt(int i) {
    // Record 0 keeps the terrain layer count in spacing.w; its slot base is 0.
    if (i <= 0) return RfCascade(rfGridCounts, rfGridMinimum, vec4(rfGridSpacing.xyz, 0.0));
    return rfGridCoarse[i - 1];
}

// Oktahedral çözme. C++ üreticisindeki rfOctDecode ile AYNI formül olmak
// zorunda: aynı texel'e yazan yön ile okuyan yön ayrışırsa belirti "ambient
// biraz yanlış" olur, ve o belirti kimse tarafından bug diye raporlanmaz.
vec3 rfOctDecode(vec2 e) {
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

vec2 rfOctEncode(vec3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0) {
        vec2 s = vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return n.xy;
}

// ProbeField::slotFor ile birebir: MUTLAK hücre koordinatının torusal hash'i.
// Pencere kaydığında (scroll) aynı dünya hücresi aynı slota düşsün diye böyle.
uint rfSlotFor(ivec3 cell) {
    ivec3 n = rfGridCounts.xyz;
    ivec3 c = ((cell % n) + n) % n;
    return uint((c.z * n.y + c.y) * n.x + c.x);
}

// Slot inside one cascade window, before its base offset.
uint rfLocalSlot(ivec3 n, ivec3 cell) {
    ivec3 c = ((cell % n) + n) % n;
    return uint((c.z * n.y + c.y) * n.x + c.x);
}

// Octahedral border: a neighbour one texel past an edge is the edge texel
// mirrored across the map's centre line (the same rule DDGI's border copy uses).
ivec2 rfOctWrap(ivec2 t) {
    const int S = int(RF_PROBE_SIDE);
    if (t.x < 0) { t.x = 0; t.y = S - 1 - t.y; }
    else if (t.x >= S) { t.x = S - 1; t.y = S - 1 - t.y; }
    if (t.y < 0) { t.y = 0; t.x = S - 1 - t.x; }
    else if (t.y >= S) { t.y = S - 1; t.x = S - 1 - t.x; }
    return t;
}

struct RfProbeSample {
    vec3 irradiance; // scene-linear diffuse irradiance, valid texels only
    vec2 moments;    // mean distance, mean squared distance
    float valid;     // 1 when any of the four texels was valid
};

// ★★★★ BILINEAR over the 8x8 octahedral map (2026-11-19). It was a NEAREST
//   texel lookup: 64 directions per probe, so a smooth surface's normal snapped
//   between them and the ambient changed in steps with hard edges -- smooth
//   objects looked flat shaded. Invisible under a uniform environment (every
//   texel the same), obvious once an HDRI or the physical sky made the
//   directions differ. The producer writes texel CENTRES ((x + 0.5) / side),
//   hence the half-texel shift. Moments blend linearly (as in DDGI).
RfProbeSample rfProbeDirectional(uint slot, vec3 direction) {
    RfProbeSample s;
    s.irradiance = vec3(0.0);
    s.moments = vec2(0.0);
    s.valid = 0.0;
    vec2 p = (rfOctEncode(direction) * 0.5 + 0.5) * float(RF_PROBE_SIDE) - 0.5;
    ivec2 base = ivec2(floor(p));
    vec2 f = p - vec2(base);
    float weightSum = 0.0;
    float momentWeight = 0.0;
    for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
        ivec2 t = rfOctWrap(base + ivec2(i, j));
        float w = (i == 0 ? 1.0 - f.x : f.x) * (j == 0 ? 1.0 - f.y : f.y);
        if (w <= 0.0) continue;
        RfProbeTexel texel = rfProbeTexels[slot * RF_PROBE_TEXELS +
                                           uint(t.y) * RF_PROBE_SIDE + uint(t.x)];
        // Distance moments are traced for every texel; the irradiance of an
        // invalid texel is not a measurement and must not dilute the valid ones.
        s.moments += texel.distance.xy * w;
        momentWeight += w;
        if (texel.irradiance.a < 0.5) continue;
        s.irradiance += max(texel.irradiance.rgb, vec3(0.0)) * w;
        weightSum += w;
    }
    if (momentWeight > 0.0) s.moments /= momentWeight;
    if (weightSum > 1e-6) {
        s.irradiance /= weightSum;
        s.valid = 1.0;
    }
    return s;
}

// Same bounded estimate as RayFusion::momentVisibility (world units).
float rfMomentVisibility(vec2 moments, float distanceToSurface) {
    if (any(isnan(moments)) || any(isinf(moments)) ||
        any(lessThan(moments, vec2(0.0)))) return 0.0;
    float meanSquared = moments.x * moments.x;
    if (moments.y + 1e-5 * max(meanSquared, 1.0) < meanSquared) return 0.0;
    if (distanceToSurface <= moments.x) return 1.0;
    float variance = max(moments.y - meanSquared, 0.0);
    float delta = distanceToSurface - moments.x;
    float visibility = variance / (variance + delta * delta);
    return visibility * visibility * visibility;
}

// false means no usable measurement, not occlusion. Valid blocked neighbours
// return true with black so the caller cannot reintroduce unoccluded sky.
bool rfSampleProbeField(vec3 worldPos, vec3 normal, out vec3 irradiance) {
    irradiance = vec3(0.0);
    if (rfGridMinimum.w == 0 || rfGridCounts.w == 0) return false;

    const float spacing = rfGridSpacing.x;
    if (!(spacing > 0.0) || isinf(spacing) ||
        any(lessThanEqual(rfGridCounts.xyz, ivec3(0))) ||
        any(isnan(worldPos)) || any(isinf(worldPos)) ||
        any(isnan(normal)) || any(isinf(normal)) ||
        dot(normal, normal) < 1e-12) return false;

    const ivec3 lo = rfGridMinimum.xyz;
    const ivec3 hi = lo + rfGridCounts.xyz;
    // ★★★★★ SINIRDA BIR HUCRELIK PAY. Eski hali burada sert bir `return false`
    //   idi ve belirti sudur: "duvarin yarisi mavi yarisi dogal renginde",
    //   arada gecis YOK.
    //
    // ★★★★ Nedeni, iki emniyetin AYNI YERDE susmasi: bu fonksiyon false
    //   donunce tuketici `worldIrradiance`a -- engelsiz gokyuzu kuresine --
    //   duser, ve `rfSpecularSkyVisibility` de tam ayni sinir testiyle 1.0
    //   doner. Yani izgaranin bir hucre disinda hem isima hem gorunurluk
    //   olcumu birden kayboluyor ve piksel MUMKUN OLAN EN PARLAK cevabi
    //   aliyor. Ikisi bagimsiz olsa bu bir gurultu olurdu; korelasyonlu
    //   olduklari icin KESKIN BIR CIZGI.
    //
    // ★★★ Bir hucre disaridaki yuzeyin isimasi, bir hucre iceridekinden
    //   farkli DEGIL: ayni oda, ayni duvar. Pay bu yuzden guvenli. Daha
    //   genisletmek guvenli DEGIL -- acik arazide gokyuzune geri dusmek
    //   DOGRU cevaptir, ve payi buyutmek odanin isimasini disari tasirdi.
    // Hucre KENETLENMEZ, SINIR genisler: kenetlemek testi totolojik yapar ve
    // acik arazideki bir pikseli de "izgara icinde" sayardi.
    const ivec3 cell = ivec3(floor(worldPos / spacing));
    if (any(lessThan(cell, lo - ivec3(1))) || any(greaterThan(cell, hi))) return false;
    // Asagidaki 8-komsu dongusu izgara DISINDAKI hucreleri zaten atliyor, yani
    // pay icindeki bir piksel yalnizca KENAR problarindan beslenir ve agirlik
    // toplami normalize edildigi icin deger sinirda SUREKLIDIR. Hicbir gecerli
    // komsu yoksa yine false doner -- pay bir olcum UYDURMAZ, var olani bir
    // hucre uzatir.

    const vec3 n = normalize(normal);
    // Producers place probes at (cell + 0.5) * spacing, not cell corners.
    const vec3 gridPosition = worldPos / spacing - vec3(0.5);
    const ivec3 base = ivec3(floor(gridPosition));
    const vec3 blend = fract(gridPosition);
    float baseWeightSum = 0.0;
    for (int z = 0; z < 2; ++z)
    for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 2; ++x) {
        ivec3 offset = ivec3(x, y, z);
        ivec3 neighbour = base + offset;
        // Check before the toroidal hash: an outside cell aliases a live slot.
        if (any(lessThan(neighbour, lo)) || any(greaterThanEqual(neighbour, hi))) continue;
        vec3 weights = mix(vec3(1.0) - blend, blend, vec3(offset));
        float weight = weights.x * weights.y * weights.z;
        if (weight <= 0.0) continue;
        uint slot = rfSlotFor(neighbour);
        if (slot >= uint(rfGridCounts.w)) continue;
        RfProbeSample packet = rfProbeDirectional(slot, n);
        if (packet.valid < 0.5) continue;

        vec3 probeToSurface = worldPos - (vec3(neighbour) + vec3(0.5)) * spacing;
        float distanceToSurface = length(probeToSurface);
        vec3 direction = distanceToSurface > 1e-6 ? probeToSurface / distanceToSurface : n;
        // Wrapped normal avoids a zero denominator behind a surface. Visibility
        // still blocks those probes; no positive floor is applied to visibility.
        float facing = distanceToSurface > 1e-6 ? 0.5 * dot(n, -direction) + 0.5 : 1.0;
        weight *= max(facing * facing, 0.01);
        vec2 moments = rfProbeDirectional(slot, direction).moments;
        float visibility = rfMomentVisibility(moments, distanceToSurface);
        baseWeightSum += weight;
        irradiance += packet.irradiance * weight * visibility;
    }
    if (baseWeightSum <= 0.0) return false;
    // Normalize spatial/normal weights only. Normalizing visibility away would
    // restore a lone occluded probe to full brightness at the grid boundary.
    irradiance /= baseWeightSum;
    return true;
}


// Smooth bilinear octahedral lookup for distance moments: reads 4x8 B from
// the same L1-cached 2 KiB probe packet and eliminates hard 45-degree texel
// edges on recessed architectural walls and pillars.
vec2 rfProbeMomentsBilinear(uint slot, vec3 direction) {
    vec2 p = (rfOctEncode(direction) * 0.5 + 0.5) * float(RF_PROBE_SIDE) - 0.5;
    ivec2 base = ivec2(floor(p));
    vec2 f = p - vec2(base);
    vec2 mSum = vec2(0.0);
    for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
        ivec2 t = rfOctWrap(base + ivec2(i, j));
        float w = (i == 0 ? 1.0 - f.x : f.x) * (j == 0 ? 1.0 - f.y : f.y);
        mSum += rfProbeTexels[slot * RF_PROBE_TEXELS +
                              uint(t.y) * RF_PROBE_SIDE + uint(t.x)].distance.xy * w;
    }
    return mSum;
}

vec2 rfProbeMomentsNearest(uint slot, vec3 direction) {
    vec2 p = (rfOctEncode(direction) * 0.5 + 0.5) * float(RF_PROBE_SIDE);
    ivec2 t = clamp(ivec2(floor(p)), ivec2(0), ivec2(int(RF_PROBE_SIDE) - 1));
    return rfProbeTexels[slot * RF_PROBE_TEXELS + uint(t.y) * RF_PROBE_SIDE + uint(t.x)].distance.xy;
}

bool rfProbeSlotValid(uint slot) {
    return rfProbeTexels[slot * RF_PROBE_TEXELS].irradiance.a >= 0.5;
}

// Single-loop fused 4-neighbour Freudenthal simplex probe evaluation.
// Shares grid lookup, slot validity, facing weight, and probe-to-surface
// Chebyshev visibility across diffuse irradiance, diffuse sky visibility,
// and specular sky visibility. Zero local arrays to keep register count flat.
// Shadow fill: the share of the unoccluded sky a fully dark probe gets back.
// Fades to nothing as the probe reaches the sky level, so lit areas keep the
// traced result and a value of 0 is the pure measurement.
vec3 rfApplyShadowFill(vec3 probe, vec3 sky) {
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float fill = clamp(float(rfGridMinimum.w - 1) * 0.001, 0.0, 1.0);
    float ratio = dot(probe, luma) / max(dot(sky, luma), 1e-6);
    return probe + sky * (fill * clamp(1.0 - ratio, 0.0, 1.0));
}

struct RfProbeCombined {
    vec3  irradiance;
    float diffuseSkyVis;
    float specularSkyVis;
    float coverage;
    bool  probeLit;
};

// Standard DDGI Chebyshev visibility (v^2) with mild grazing tolerance so thin
// foliage and uneven terrain slopes do not self-occlude probes in open air,
// while real walls still crush light leakage cleanly.
float rfMomentVisibilityDdgi(vec2 moments, float distanceToSurface, float bias) {
    if (any(isnan(moments)) || any(isinf(moments)) ||
        any(lessThan(moments, vec2(0.0)))) return 0.0;
    float meanSquared = moments.x * moments.x;
    if (moments.y + 1e-5 * max(meanSquared, 1.0) < meanSquared) return 0.0;
    float biasedMean = moments.x + bias;
    if (distanceToSurface <= biasedMean) return 1.0;
    float variance = max(moments.y - meanSquared, 0.0);
    float delta = distanceToSurface - biasedMean;
    float visibility = variance / (variance + delta * delta);
    return visibility * visibility;
}

// One cascade. coverage is its edge weight and validShare the part of the
// interpolation weight that sits on measured probes; the sky visibilities are
// NOT yet faded by coverage (the caller blends first).
RfProbeCombined rfSampleCascade(RfCascade grid, float momentClamp,
                                vec3 worldPos, vec3 normal, vec3 viewDir,
                                vec3 reflection,
                                bool needDiffuse, bool needDiffSkyVis,
                                bool needSpecSkyVis, float roughness,
                                out float validShare) {
    validShare = 0.0;
    RfProbeCombined outVal;
    outVal.irradiance = vec3(0.0);
    outVal.diffuseSkyVis = 1.0;
    outVal.specularSkyVis = 1.0;
    outVal.coverage = 0.0;
    outVal.probeLit = false;

    if (grid.minimum.w == 0 || grid.counts.w <= 0) return outVal;
    const float spacing = grid.spacing.x;
    const float horizon = rfGridSpacing.y;
    const bool hasTraced = horizon > 0.0;
    const bool wantDiffVis = needDiffSkyVis && hasTraced;
    const bool wantSpecVis = needSpecSkyVis && hasTraced;
    if (!needDiffuse && !wantDiffVis && !wantSpecVis) return outVal;

    if (!(spacing > 0.0) || isinf(spacing) ||
        any(lessThanEqual(grid.counts.xyz, ivec3(0))) ||
        any(isnan(worldPos)) || any(isinf(worldPos)) ||
        any(isnan(normal)) || any(isinf(normal)) ||
        dot(normal, normal) < 1e-12) return outVal;

    const vec3 n = normalize(normal);
    const vec3 v = (any(isnan(viewDir)) || any(isinf(viewDir)) || dot(viewDir, viewDir) < 1e-12)
        ? n : normalize(viewDir);
    // Standard DDGI surface bias: lifts the query off the ground/wall/foliage
    // without pushing recessed wall pixels across narrow pillars or thin walls.
    const vec3 biasedPos = hasTraced
        ? (worldPos + (n * 0.14 + v * 0.05) * spacing)
        : worldPos;

    const ivec3 lo = grid.minimum.xyz;
    const ivec3 hi = lo + grid.counts.xyz;
    const uint slotBase = uint(grid.spacing.w);
    const ivec3 cell = ivec3(floor(biasedPos / spacing));
    if (any(lessThan(cell, lo - ivec3(1))) || any(greaterThan(cell, hi))) return outVal;

    const bool specDirOk = wantSpecVis && !any(isnan(reflection)) && !any(isinf(reflection)) &&
                           dot(reflection, reflection) >= 1e-12;
    const vec3 r = specDirOk ? normalize(reflection) : n;
    const bool glossySpec = specDirOk && roughness < 0.35;

    const vec3 gridPosition = biasedPos / spacing - vec3(0.5);
    const ivec3 base = ivec3(floor(gridPosition));
    const vec3 blend = fract(gridPosition);

    // Branchless Freudenthal tetrahedral simplex step axes (s1, s2, s3).
    // Corners: base -> +s1 -> +s2 -> +s3 = base+(1,1,1), C0 continuous across
    // all cell faces and diagonals with barycentric weights summing to 1.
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
    vec3  frontFallbackIrr = vec3(0.0);
    float frontFallbackWeight = 0.0;
    float frontSpecSkySum = 0.0;
    float diffSkySum = 0.0;
    float specSkySum = 0.0;
    // Matches the moment clamp of this cascade in rayfusion_probe_trace_beta.comp.
    const float skyHorizonTest = min(horizon, momentClamp) * 0.96;
    const float momentBias = 0.05 * spacing;

    ivec3 neighbour = base;
    for (int k = 0; k < 4; ++k) {
        float weight = (k == 0) ? (1.0 - b1)
                     : (k == 1) ? (b1 - b2)
                     : (k == 2) ? (b2 - b3)
                                : b3;
        if (k == 1) neighbour += s1;
        else if (k == 2) neighbour += s2;
        else if (k == 3) neighbour += s3;
        if (weight <= 1e-5) continue;
        if (any(lessThan(neighbour, lo)) || any(greaterThanEqual(neighbour, hi))) continue;
        uint localSlot = rfLocalSlot(grid.counts.xyz, neighbour);
        if (localSlot >= uint(grid.counts.w)) continue;
        uint slot = slotBase + localSlot;
        if (!rfProbeSlotValid(slot)) continue;
#ifdef RF_RT_PRODUCER
        if ((cam.debugFlags & (1u << 28)) != 0u &&
            any(notEqual(rfProbeTexels[slot * RF_PROBE_TEXELS].distance.zw,
                         hbCellTag(neighbour)))) continue;
#endif
        validShare += weight;

        vec3 probePos = (vec3(neighbour) + vec3(0.5)) * spacing;
        vec3 probeToSurface = biasedPos - probePos;
        float distanceToSurface = length(probeToSurface);
        vec3 direction = distanceToSurface > 1e-6 ? probeToSurface / distanceToSurface : n;
        // Backface weight uses un-biased direction; cubic falloff behind the
        // surface strongly rejects dark indoor probes behind exterior walls.
        vec3 rawToSurface = worldPos - probePos;
        float rawLen = length(rawToSurface);
        vec3 rawDir = rawLen > 1e-6 ? rawToSurface / rawLen : n;
        float frontDot = rawLen > 1e-6 ? dot(n, -rawDir) : 1.0;
        float facing = clamp(0.5 * frontDot + 0.5, 0.0, 1.0);
        float dirWeight = (frontDot < 0.0)
            ? max(facing * facing * facing, 0.001)
            : max(facing * facing, 0.01);
        weight *= dirWeight;

        float surfaceVisibility = 1.0;
        if (hasTraced) {
            vec2 conn = rfProbeMomentsBilinear(slot, direction);
            surfaceVisibility = rfMomentVisibilityDdgi(conn, distanceToSurface, momentBias);
        }
        baseWeightSum += weight;

        float sSkySample = 1.0;
        if (specDirOk) {
            vec2 rMom = glossySpec ? rfProbeMomentsBilinear(slot, r)
                                   : rfProbeMomentsNearest(slot, r);
            sSkySample = rfMomentVisibility(rMom, skyHorizonTest);
        }

        if (frontDot > 0.05) {
            maxFrontVis = max(maxFrontVis, surfaceVisibility);
            if (needDiffuse) {
                RfProbeSample packet = rfProbeDirectional(slot, n);
                if (packet.valid >= 0.5) {
                    frontFallbackIrr += packet.irradiance * weight;
                    frontFallbackWeight += weight;
                    if (specDirOk) frontSpecSkySum += weight * sSkySample;
                    if (surfaceVisibility > 1e-4) {
                        float wv = weight * surfaceVisibility;
                        outVal.irradiance += packet.irradiance * wv;
                        visWeightSum += wv;
                        if (wantDiffVis) {
                            float dSky = rfMomentVisibility(packet.moments, skyHorizonTest);
                            diffSkySum += wv * dSky;
                        }
                        if (specDirOk) specSkySum += wv * sSkySample;
                    }
                }
            } else if (surfaceVisibility > 1e-4) {
                float wv = weight * surfaceVisibility;
                visWeightSum += wv;
                if (wantDiffVis) {
                    vec2 nMom = rfProbeMomentsNearest(slot, n);
                    diffSkySum += wv * rfMomentVisibility(nMom, skyHorizonTest);
                }
                if (specDirOk) specSkySum += wv * sSkySample;
            }
            continue;
        }

        if (surfaceVisibility <= 1e-4) continue;
        float wv = weight * surfaceVisibility;

        if (needDiffuse) {
            RfProbeSample packet = rfProbeDirectional(slot, n);
            if (packet.valid >= 0.5) {
                outVal.irradiance += packet.irradiance * wv;
                visWeightSum += wv;
                if (wantDiffVis) {
                    float dSky = rfMomentVisibility(packet.moments, skyHorizonTest);
                    diffSkySum += wv * dSky;
                }
                if (specDirOk) specSkySum += wv * sSkySample;
            }
        } else {
            visWeightSum += wv;
            if (wantDiffVis) {
                vec2 nMom = rfProbeMomentsNearest(slot, n);
                float dSky = rfMomentVisibility(nMom, skyHorizonTest);
                diffSkySum += wv * dSky;
            }
            if (specDirOk) specSkySum += wv * sSkySample;
        }
    }

    if (baseWeightSum > 0.0 && (visWeightSum > 1e-5 || frontFallbackWeight > 1e-5)) {
        float edgeCoverage = 1.0;
        const float fadeCells = grid.spacing.z;
        if (fadeCells > 0.0) {
            vec3 gridMinW = (vec3(lo) + vec3(0.5)) * spacing;
            vec3 gridMaxW = (vec3(hi) - vec3(0.5)) * spacing;
            vec3 distFromEdge = min(worldPos - gridMinW, gridMaxW - worldPos);
            // Coarse windows are six cells high: their vertical band is one cell.
            vec3 band = vec3(fadeCells);
            if (slotBase > 0u) band.y = min(fadeCells, 1.0);
            vec3 inside = distFromEdge / (band * spacing);
            edgeCoverage = smoothstep(0.0, 1.0, min(inside.x, min(inside.y, inside.z)));
        }
        outVal.coverage = edgeCoverage;
        if (visWeightSum > 1e-5) {
            // Standard DDGI normalization when a front-side probe has clean
            // visibility so blocked/indoor neighbours never darken daylight
            // walls; ramp in a mild anti-leak guard only when visibility is
            // near-zero across every front neighbour.
            float trust = clamp(maxFrontVis / 0.05, 0.0, 1.0);
            float normDenom = mix(max(visWeightSum, 0.04 * baseWeightSum), visWeightSum, trust);
            if (needDiffuse) {
                outVal.irradiance /= normDenom;
                outVal.probeLit = edgeCoverage > 0.0;
            }
            if (wantDiffVis) {
                outVal.diffuseSkyVis = clamp(diffSkySum / normDenom, 0.0, 1.0);
            }
            if (specDirOk) {
                outVal.specularSkyVis = clamp(specSkySum / normDenom, 0.0, 1.0);
            }
        } else {
            // All simplex Chebyshev tests clipped nearby protruding geometry
            // (e.g. a narrow concrete pillar recess), but at least one valid
            // front-side probe sits right outside: use its irradiance with
            // gentle crevice attenuation instead of outputting #000000 black.
            if (needDiffuse) {
                outVal.irradiance = (frontFallbackIrr / frontFallbackWeight) * 0.78;
                outVal.probeLit = edgeCoverage > 0.0;
            }
            if (specDirOk) {
                outVal.specularSkyVis =
                    clamp(frontSpecSkySum / frontFallbackWeight, 0.0, 1.0);
            }
        }
    }
    return outVal;
}

// The finest cascade with data answers; its outer band and its unmeasured
// points hand over to the next one, and only past the last does the result
// fade out (coverage < 1: the caller's unoccluded-sky estimate takes over).
// A pixel inside a measured window stops after that one cascade.
RfProbeCombined rfSampleProbeCombined(vec3 worldPos, vec3 normal, vec3 viewDir,
                                      vec3 reflection,
                                      bool needDiffuse, bool needDiffSkyVis,
                                      bool needSpecSkyVis, float roughness) {
    RfProbeCombined result;
    result.irradiance = vec3(0.0);
    result.diffuseSkyVis = 1.0;
    result.specularSkyVis = 1.0;
    result.coverage = 0.0;
    result.probeLit = false;
    if (rfGridMinimum.w == 0 || rfGridCounts.w <= 0) return result;

    const int count = rfCascadeCount();
    vec3 irradiance = vec3(0.0);
    float diffuseSky = 0.0;
    float specularSky = 0.0;
    float total = 0.0;
    float litWeight = 0.0;
    float remaining = 1.0;
    for (int i = 0; i < count; ++i) {
        RfCascade grid = rfCascadeAt(i);
        float momentClamp = i == 0 ? 6.0 : grid.spacing.y;
        float validShare;
        RfProbeCombined s = rfSampleCascade(grid, momentClamp, worldPos, normal, viewDir,
                                            reflection, needDiffuse, needDiffSkyVis,
                                            needSpecSkyVis, roughness, validShare);
        // A single window keeps its plain edge fade.
        float confidence = count == 1
            ? s.coverage
            : s.coverage * smoothstep(0.0, 0.25, validShare);
        float weight = remaining * confidence;
        if (weight <= 0.0) continue;
        remaining -= weight;
        total += weight;
        diffuseSky += s.diffuseSkyVis * weight;
        specularSky += s.specularSkyVis * weight;
        if (s.probeLit) {
            irradiance += s.irradiance * weight;
            litWeight += weight;
        }
        if (remaining <= 0.001) break;
    }
    if (total <= 0.0) return result;
    result.coverage = total;
    result.diffuseSkyVis = mix(1.0, diffuseSky / total, total);
    result.specularSkyVis = mix(1.0, specularSky / total, total);
    if (litWeight > 0.0) {
        result.irradiance = irradiance / litWeight;
        result.probeLit = true;
    }
    return result;
}
