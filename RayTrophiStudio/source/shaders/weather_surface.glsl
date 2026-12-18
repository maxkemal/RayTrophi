#ifndef WEATHER_SURFACE_GLSL
#define WEATHER_SURFACE_GLSL
#include "weather_render_data.glsl"
#include "atmosphere_temperature.glsl"
float weatherSurfaceFrozenShare(vec3 position) {
    return atmosphereFrozenSurfaceShare(atmosphereAirTemperatureC(
        WEATHER_DATA.visual.y, WEATHER_DATA.visual.z, position.y + WEATHER_DATA.visual.w));
}
#ifndef WEATHER_SURFACE_AVAILABLE
#define WEATHER_SURFACE_AVAILABLE true
#endif
vec3 weatherSafeNormalize(vec3 v, vec3 fallback) {
    return dot(v, v) > 1e-8 ? normalize(v) : fallback;
}
bool weatherSurfaceActive() {
    if (!WEATHER_SURFACE_AVAILABLE) return false;
    if (WEATHER_DATA.state.x == 0 || WEATHER_DATA.state.y == 0 ||
        WEATHER_DATA.flags.x == 0) {
        return false;
    }

    float surfaceSignal = 0.0;
    if (WEATHER_DATA.state.y == 1) {
        surfaceSignal = WEATHER_DATA.surface.x;
    } else if (WEATHER_DATA.state.y == 2 || WEATHER_DATA.state.y == 3) {
        surfaceSignal = WEATHER_DATA.surface.y;
    }

    return surfaceSignal > 0.001 || (WEATHER_DATA.state.z > 0.0 && WEATHER_DATA.state.w > 0.0);
}

float weatherSurfaceGeometricSupport(vec3 supportNormal) {
    vec3 macroNormal = weatherSafeNormalize(supportNormal, vec3(0.0, 1.0, 0.0));
    float support = 0.0;
    if (WEATHER_DATA.state.y == 2) {
        support = clamp((macroNormal.y - 0.02) / 0.72, 0.0, 1.0);
        support *= support;
    } else {
        support = clamp((macroNormal.y - 0.02) / 0.78, 0.0, 1.0);
    }
    return support * support * (3.0 - 2.0 * support);
}

float weatherSurfaceExposure(vec3 hitPos, vec3 normal) {
    float upMask = smoothstep(0.12, 0.90, normal.y);
    float windAmount = clamp(WEATHER_DATA.wind.w / 35.0, 0.0, 1.0);
    vec3 windRaw = WEATHER_DATA.wind.xyz;
    vec3 windDir = (dot(windRaw, windRaw) > 1e-8) ? normalize(windRaw) : vec3(1.0, 0.0, 0.0);
    vec3 incoming = normalize(vec3(0.0, 1.0, 0.0) - windDir * windAmount);
    float windFacing = clamp(dot(weatherSafeNormalize(normal, vec3(0.0, 1.0, 0.0)), incoming), 0.0, 1.0);
    float exposure = clamp(upMask * (1.0 - windAmount * 0.78) + windFacing * (0.12 + windAmount * 1.22), 0.0, 1.0);
    float scale = max(WEATHER_DATA.visual.x, 0.1);
    float n = pd_vnoise3(vec3(hitPos.xz * scale * 0.18, 13.1));
    float breakup = clamp(n * 1.35 - 0.18, 0.0, 1.0);
    return exposure * mix(0.45, 1.0, breakup);
}

float weatherSurfaceSettling(vec3 hitPos, vec3 normal, vec3 supportNormal);

// Deposited snow survives when the airborne emitter stops. The amount controls
// both the extent of the patches and how much substrate detail they bury.
float weatherSnowCover(vec3 pos, vec3 normal, vec3 supportNormal) {
    float amount = clamp(WEATHER_DATA.surface.y, 0.0, 1.0);
    float support = weatherSurfaceGeometricSupport(supportNormal);
    float frozen = weatherSurfaceFrozenShare(pos);
    if (support <= 0.0 || frozen <= 0.0) return 0.0;

    float exposure = weatherSurfaceExposure(pos, normal);
    float depth = amount * mix(0.78, 1.0, exposure);
    float patches = smoothstep(0.0, 0.76, depth + 0.20 * amount * exposure);
    float blanket = smoothstep(0.65, 0.96, amount);
    float coat = support * mix(mix(depth, patches, 0.80), amount, blanket) * frozen;
    float settling = weatherSurfaceSettling(pos, normal, supportNormal);
    return clamp(coat + (1.0 - coat) * settling, 0.0, 1.0);
}

float weatherSurfaceAccumulation(vec3 hitPos, vec3 normal, vec3 supportNormal) {
    if (WEATHER_DATA.state.y == 2) {
        return weatherSnowCover(hitPos, normal, supportNormal);
    }
    if (WEATHER_DATA.state.y != 3) {
        return 0.0;
    }

    float baseAccum = clamp(WEATHER_DATA.surface.y, 0.0, 1.0);
    float intensity = clamp(WEATHER_DATA.state.z, 0.0, 1.0);
    float density = clamp(WEATHER_DATA.state.w, 0.0, 1.0);
    float geomSupport = weatherSurfaceGeometricSupport(supportNormal);
    float intensityResponse = 0.80 + intensity * 0.70;
    float densityResponse = 0.35 + density * 1.15;
    float directAccum = baseAccum * intensityResponse * weatherSurfaceExposure(hitPos, normal)
        * densityResponse * 0.90 * geomSupport;
    float settling = weatherSurfaceSettling(hitPos, normal, supportNormal);
    return clamp(directAccum +
        (1.0 - clamp(directAccum, 0.0, 1.0)) * settling, 0.0, 1.0);
}

float weatherSurfaceSettling(vec3 hitPos, vec3 normal, vec3 supportNormal) {
    if (WEATHER_DATA.state.y != 2 && WEATHER_DATA.state.y != 3) {
        return 0.0;
    }

    float settlingAmount = clamp(WEATHER_DATA.surface.z, 0.0, 1.0);
    if (settlingAmount <= 1e-4) {
        return 0.0;
    }

    vec3 shadingNormal = weatherSafeNormalize(normal, vec3(0.0, 1.0, 0.0));
    vec3 macroNormal = weatherSafeNormalize(supportNormal, shadingNormal);
    float support = weatherSurfaceGeometricSupport(supportNormal);
    float supportGate = clamp((support - 0.02) / 0.58, 0.0, 1.0);
    if (supportGate <= 1e-4) {
        return 0.0;
    }
    float exposure = weatherSurfaceExposure(hitPos, shadingNormal);
    float cavity = clamp((1.0 - dot(shadingNormal, macroNormal)) * 3.8 + (1.0 - support) * 0.10, 0.0, 1.0);
    vec3 windFlat = vec3(WEATHER_DATA.wind.xyz.x, 0.0, WEATHER_DATA.wind.xyz.z);
    vec3 leeDir = dot(windFlat, windFlat) > 1e-8 ? weatherSafeNormalize(vec3(-windFlat.x, 0.28, -windFlat.z), vec3(0.0, 1.0, 0.0)) : vec3(0.0, 1.0, 0.0);
    float lee = clamp(dot(macroNormal, leeDir) * 0.85 + cavity * 0.35, 0.0, 1.0);
    float shelter = clamp((1.0 - exposure) * 0.52 + cavity * 0.26 + (1.0 - support) * 0.22 + lee * 0.42, 0.0, 1.0);
    float pocketNoise = pd_vnoise3(hitPos * 0.085 + vec3(31.4, 9.7, 54.2));
    float pocketMask = clamp(cavity * 0.92 + pocketNoise * 0.26, 0.0, 1.0);
    float slopeBase = clamp((support - 0.16) / 0.54, 0.0, 1.0);
    float density = WEATHER_DATA.state.y == 2 ? 0.65 : clamp(WEATHER_DATA.state.w, 0.0, 1.0);
    float typeBoost = (WEATHER_DATA.state.y == 2) ? 1.34 : 1.04;
    float anchor = max(pocketMask, slopeBase * 0.30 + cavity * 0.40 + lee * 0.30);
    return clamp(settlingAmount * supportGate * shelter * anchor *
        (0.76 + density * 1.10) * typeBoost, 0.0, 1.0) *
        (WEATHER_DATA.state.y == 2 ? weatherSurfaceFrozenShare(hitPos) : 1.0);
}

// Gradient (Perlin) noise for the snow relief, in [0,1] like pd_vnoise3.
// Value noise was used before: its derivative vanishes on every lattice plane,
// so the finite-difference snow normal drew the lattice itself -- straight,
// wind-rotated parallelogram blocks on lit snow (flashlight, RoadValley
// 2026-12-16). Gradient noise has non-zero slope at the lattice.
float weatherGradCorner(ivec3 c, vec3 d) {
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
    h ^= h >> 13u;
    h *= 0x5bd1e995u;
    h ^= h >> 15u;
    uint k = h & 15u;
    float u = k < 8u ? d.x : d.y;
    float v = k < 4u ? d.y : ((k == 12u || k == 14u) ? d.x : d.z);
    return ((k & 1u) == 0u ? u : -u) + ((k & 2u) == 0u ? v : -v);
}

float weatherGradNoise3(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    vec3 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n000 = weatherGradCorner(i, f);
    float n100 = weatherGradCorner(i + ivec3(1, 0, 0), f - vec3(1, 0, 0));
    float n010 = weatherGradCorner(i + ivec3(0, 1, 0), f - vec3(0, 1, 0));
    float n110 = weatherGradCorner(i + ivec3(1, 1, 0), f - vec3(1, 1, 0));
    float n001 = weatherGradCorner(i + ivec3(0, 0, 1), f - vec3(0, 0, 1));
    float n101 = weatherGradCorner(i + ivec3(1, 0, 1), f - vec3(1, 0, 1));
    float n011 = weatherGradCorner(i + ivec3(0, 1, 1), f - vec3(0, 1, 1));
    float n111 = weatherGradCorner(i + ivec3(1, 1, 1), f - vec3(1, 1, 1));
    float n = mix(mix(mix(n000, n100, w.x), mix(n010, n110, w.x), w.y),
                  mix(mix(n001, n101, w.x), mix(n011, n111, w.x), w.y), w.z);
    return clamp(n * 0.75 + 0.5, 0.0, 1.0);
}

// Each octave gets its own lattice orientation so no two share straight edges.
vec3 weatherRotXZ(vec3 p, float c, float s) {
    return vec3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
}

float weatherSurfaceHeight(vec3 hitPos) {
    float scale = max(WEATHER_DATA.visual.x, 0.1);
    float heightBoost = 0.25 + clamp(WEATHER_DATA.surface.w, 0.0, 1.0) * 3.75;
    if (WEATHER_DATA.state.y == 2) {
        vec2 windXZ = WEATHER_DATA.wind.xyz.xz;
        float windLen = length(windXZ);
        vec2 along = windLen > 1e-4 ? windXZ / windLen : vec2(1.0, 0.0);
        vec2 across = vec2(-along.y, along.x);
        vec2 uv = vec2(dot(hitPos.xz, along), dot(hitPos.xz, across));
        vec3 p = vec3(uv.x * scale * 0.12, hitPos.y * scale * 0.03, uv.y * scale * 0.12);
        float broad = weatherGradNoise3(weatherRotXZ(p * 0.55, 0.8776, 0.4794) + vec3(17.3, 9.1, 41.7));
        // Drift stays stretched along the wind (x), so it is not rotated.
        float drift = 1.0 - abs(weatherGradNoise3(vec3(p.x * 1.45, p.y * 0.8, p.z * 0.58) + vec3(3.7, 29.4, 11.8)) * 2.0 - 1.0);
        drift *= drift;
        float clumps = 1.0 - abs(weatherGradNoise3(weatherRotXZ(p * 2.90, 0.5403, 0.8415) + vec3(61.2, 7.5, 18.9)) * 2.0 - 1.0);
        float micro = weatherGradNoise3(weatherRotXZ(p * 7.40, -0.4161, 0.9093) + vec3(8.3, 51.7, 27.4));
        return (broad * 0.22 + drift * 0.36 + clumps * 0.27 + micro * 0.15) * heightBoost;
    }

    vec3 p = hitPos * (scale * 0.18);
    float wisps = pd_vnoise3(p + vec3(19.7, 5.3, 27.1));
    float grain = pd_vnoise3(p * 2.85 + vec3(4.1, 37.8, 12.4));
    float streak = pd_vnoise3(p * 1.65 + vec3(44.5, 14.2, 7.6));
    return (wisps * 0.30 + grain * 0.45 + streak * 0.25) * heightBoost;
}

// Per invocation. The material pass samples the field before the normal pass.
vec2 weatherTrackSlope = vec2(0.0);
float weatherSnowDistance = 0.0;
float weatherCachedCover = -1.0;

vec3 weatherSurfaceNormal(vec3 hitPos, vec3 normal, vec3 supportNormal) {
    vec3 baseNormal = weatherSafeNormalize(normal, vec3(0.0, 1.0, 0.0));
    if (!weatherSurfaceActive()) return baseNormal;
    if (WEATHER_DATA.state.y != 2 && WEATHER_DATA.state.y != 3) return baseNormal;

    float accumulation = weatherCachedCover >= 0.0 ? weatherCachedCover :
        weatherSurfaceAccumulation(hitPos, baseNormal, supportNormal);
    if (accumulation <= 1e-4) return baseNormal;

    float geomSupport = weatherSurfaceGeometricSupport(supportNormal);
    if (geomSupport <= 1e-4) return baseNormal;

    bool snow = WEATHER_DATA.state.y == 2;
    float settling = snow ? 0.0 : weatherSurfaceSettling(hitPos, baseNormal, supportNormal);
    if (snow) {
        float bury = smoothstep(0.05, 0.85, accumulation);
        baseNormal = weatherSafeNormalize(mix(baseNormal, supportNormal, bury * 0.96),
                                          baseNormal);
        vec3 slope = vec3(weatherTrackSlope.x, 0.0, weatherTrackSlope.y);
        baseNormal = weatherSafeNormalize(baseNormal - slope * geomSupport, baseNormal);
        if (weatherSnowDistance >= 22.0) return baseNormal;
    }
    float detailCapture = 0.45 + 0.55 * clamp((baseNormal.y - 0.04) / 0.82, 0.0, 1.0);
    float heightResponse = (snow ? 0.40 : 0.12) + clamp(WEATHER_DATA.surface.w, 0.0, 1.0) * 0.95;
    float buildup = clamp(accumulation + settling * 0.85, 0.0, 1.0);
    float normalStrength = buildup * detailCapture * heightResponse * (WEATHER_DATA.state.y == 2 ? 0.42 : 0.15);
    if (snow) normalStrength *= 1.0 - smoothstep(10.0, 22.0, weatherSnowDistance);
    if (normalStrength <= 1e-4) return baseNormal;

    vec3 wind = WEATHER_DATA.wind.xyz;
    vec3 tangent = wind - baseNormal * dot(wind, baseNormal);
    if (dot(tangent, tangent) <= 1e-8) {
        vec3 helper = abs(baseNormal.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        tangent = cross(helper, baseNormal);
    }
    tangent = weatherSafeNormalize(tangent, vec3(1.0, 0.0, 0.0));
    vec3 bitangent = weatherSafeNormalize(cross(baseNormal, tangent), vec3(0.0, 0.0, 1.0));
    tangent = weatherSafeNormalize(cross(bitangent, baseNormal), tangent);

    float sampleStep = (WEATHER_DATA.state.y == 2 ? 0.62 : 0.90) / max(WEATHER_DATA.visual.x, 0.35);
    float heightCenter = weatherSurfaceHeight(hitPos);
    float heightT = weatherSurfaceHeight(hitPos + tangent * sampleStep);
    float heightB = weatherSurfaceHeight(hitPos + bitangent * sampleStep);
    float gradT = clamp((heightT - heightCenter) / sampleStep, -0.28, 0.28);
    float gradB = clamp((heightB - heightCenter) / sampleStep, -0.28, 0.28);

    vec3 perturbed = weatherSafeNormalize(baseNormal - tangent * (gradT * normalStrength) - bitangent * (gradB * normalStrength), baseNormal);
    if (dot(perturbed, baseNormal) < 0.05) {
        perturbed = weatherSafeNormalize(mix(baseNormal, perturbed, 0.35), baseNormal);
    }
    if (dot(perturbed, supportNormal) < 0.55) {
        perturbed = weatherSafeNormalize(mix(supportNormal, perturbed, 0.05), supportNormal);
    }
    return perturbed;
}

#include "WeatherSurfaceField.glsl"

void applyWeatherSurface(vec3 hitPos, inout vec3 normal, vec3 supportNormal,
                         inout vec3 albedo, inout float roughness, inout float metallic) {
    if (!weatherSurfaceActive()) return;

    float exposed = weatherSurfaceExposure(hitPos, normal);
    vec4 local = vec4(WEATHER_DATA.surface.x, 0.0, WEATHER_DATA.surface.y, WEATHER_DATA.surface.y);
    float distanceM = 1e6;
    float rain = 0.0;
    if (FIELD_READY) {
        vec2 center = uintBitsToFloat(uvec2(FIELD_WORD(0), FIELD_WORD(1)));
        distanceM = length(hitPos.xz - center);
        rain = uintBitsToFloat(FIELD_WORD(3));
        local = localSurface(hitPos, center, distanceM, local);
    }

    if (WEATHER_DATA.state.y == 1) {
        float wet = clamp(local.x, 0.0, 1.0) *
                    mix(0.35, 1.0, exposed);
        albedo = mix(albedo, albedo * 0.50, wet * 0.62);
        roughness = max(0.012, roughness * (1.0 - wet * 0.78));
        metallic = max(0.0, metallic - wet * 0.05);
        float frozenWet = wet * weatherSurfaceFrozenShare(hitPos);
        albedo = mix(albedo, vec3(0.72, 0.79, 0.86), frozenWet * 0.18);
        roughness = mix(roughness, 0.08, frozenWet);
        if (distanceM < 28.0) {
            rainFilm(hitPos, supportNormal, distanceM, rain, wet, local.y, normal, roughness);
        }
    } else if (WEATHER_DATA.state.y == 2) {
        float thawWet = (1.0 - weatherSurfaceFrozenShare(hitPos)) *
            clamp(WEATHER_DATA.surface.y, 0.0, 1.0) * mix(0.35, 1.0, exposed);
        albedo *= 1.0 - thawWet * 0.31;
        roughness = max(0.012, roughness * (1.0 - thawWet * 0.78));
        float cover = weatherSnowCover(hitPos, normal, supportNormal);
        weatherCachedCover = cover;
        weatherSnowDistance = FIELD_READY ? distanceM : 0.0;
        float packedSnow = clamp(local.z / max(WEATHER_DATA.surface.y, 0.001), 0.0, 1.0);
        cover *= mix(0.54, 1.0, packedSnow);
        albedo = mix(albedo, vec3(0.84, 0.89, 0.94), cover);
        roughness = mix(roughness, mix(0.54, 0.86, packedSnow), cover);
        metallic *= 1.0 - cover;
    } else if (WEATHER_DATA.state.y == 3) {
        float acc = weatherSurfaceAccumulation(hitPos, normal, supportNormal);
        float settling = weatherSurfaceSettling(hitPos, normal, supportNormal);
        float heightLift = clamp(WEATHER_DATA.surface.w, 0.0, 1.0);
        float cover = clamp(acc + settling * 0.90 + heightLift * settling * 0.22, 0.0, 1.0);
        cover *= clamp(local.w / max(WEATHER_DATA.surface.y, 0.001), 0.0, 1.0);
        albedo = mix(albedo, vec3(0.58, 0.46, 0.30), cover * 0.55);
        roughness = min(1.0, roughness + cover * (0.35 + heightLift * 0.08));
        metallic *= (1.0 - cover * 0.55);
    }
}




#endif
