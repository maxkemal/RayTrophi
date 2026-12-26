#pragma once

#include "Vec3.h"
#include <cstdint>
#include <string>
#include <vector>

namespace Water {

// Canonical body kinds unified under Water V4.
enum class WaterBodyKind : uint8_t {
    Ocean = 0,
    Lake = 1,
    River = 2,
    Volume = 3
};

// Localized rendering and clipping modes for WaterBodyKind::Volume.
enum class WaterVolumeMode : uint8_t {
    None = 0,
    Volume = 1,
    FlyThrough = 2,
    Tunnel = 3,
    Portal = 4,
    Clip = 5
};

enum class WaterPreset : uint8_t {
    Custom = 0,
    CalmOcean = 1,
    StormyOcean = 2,
    TropicalOcean = 3,
    Lake = 4,
    Pond = 5,
    River = 6,
    Pool = 7
};

enum class WaterTimeMode : uint8_t {
    Realtime = 0,
    Timeline = 1,
    Static = 2
};

enum class WaterQualityTier : uint8_t {
    CinematicRT = 0,
    GameRaster = 1,
    Mobile = 2
};

// Cascaded LOD data channels (shared across GPU compute, shaders, and CPU query).
enum class WaterChannel : uint8_t {
    Level = 0,
    AnimatedWaves = 1,
    DynamicWaves = 2,
    Depth = 3,
    Flow = 4,
    Foam = 5,
    Absorption = 6,
    Scattering = 7,
    Albedo = 8,
    Clip = 9,
    Shadow = 10,
    Count = 11
};

struct WaterError {
    bool ok = true;
    std::string code;
    std::string field;
    std::string message;

    static WaterError success() {
        return WaterError{};
    }

    static WaterError fail(std::string errorCode, std::string fieldName, std::string msg) {
        WaterError e;
        e.ok = false;
        e.code = std::move(errorCode);
        e.field = std::move(fieldName);
        e.message = std::move(msg);
        return e;
    }
};

struct WaterCascadeConfig {
    int sliceCount = 9;          // PC default: 9 slices; Android fallback: 3-4 slices.
    float baseScaleMeters = 2.0f;
    int resolution = 256;
    WaterQualityTier qualityTier = WaterQualityTier::GameRaster;
};

// Renderer limits (K12). Bodies past them are not drawn / not carved; the
// renderer logs it and water.status reports the ids instead of dropping them
// silently.
inline constexpr uint32_t kWaterMaxDrawnBodies = 16;
inline constexpr uint32_t kWaterMaxClipVolumes = 4;

struct WaterWaveSpectrumDesc {
    float windSpeedMps = 8.0f;
    float windDirectionRad = 0.0f;
    bool inheritAtmosphere = false;
    float fetchKm = 120.0f;
    // 1.0 = the physical JONSWAP/TMA sea for this wind, fetch and depth
    // (Hm0 reported by water.get). Replaced `amplitude` in file version 5:
    // amplitude was an unnormalised multiplier, so the same number meant a
    // different sea for every wind speed. Old files are converted on load.
    float heightScale = 1.0f;
    float choppiness = 1.0f;
    // Artistic slow motion / fast forward of the whole sea (1 = real time).
    // Applied identically by the GPU FFT and the CPU wave query.
    float timeScale = 1.0f;
    // Phase seed of the sea (W1). Phases come from (seed, cascade, kx, ky)
    // integers, so the same seed gives the same sea at every FFT resolution.
    uint32_t seed = 1;
    // Separate swell (W1, K6): a narrow-spread JONSWAP wave train from a
    // distant storm, independent of the local wind. 0 m = no swell.
    float swellHm0Meters = 0.0f;
    float swellPeriodSeconds = 12.0f;
    float swellDirectionRad = 0.0f;
    float shoalingStrength = 0.65f;
    float swashStrength = 0.45f;
    float microRippleStrength = 0.04f;
    float microRippleScale = 16.0f;
};

struct WaterMaterialDesc {
    Vec3 absorptionRgb = Vec3(0.45f, 0.12f, 0.05f);
    float absorptionDensity = 0.35f;
    Vec3 scatteringRgb = Vec3(0.04f, 0.18f, 0.24f);
    float scatteringAnisotropy = 0.55f;
    float depthMax = 20.0f;
    float ior = 1.333f;
    float roughness = 0.02f;
    float clarity = 0.8f;
    float causticIntensity = 0.45f;
    float causticScale = 2.0f;
    float causticSpeed = 1.0f;
    float turbidity = 0.0f;
};

struct WaterFoamDesc {
    float amount = 0.12f;
    float shoreDistance = 2.0f;
    float shoreIntensity = 0.65f;
    float decayRate = 0.45f;
    // Whitecaps start where the choppy Jacobian drops below this (1 = no fold).
    float jacobianThreshold = 0.85f;
};

struct WaterUnderwaterDesc {
    bool enabled = true;
    float fogDensity = 0.08f;
    Vec3 fogAbsorptionRgb = Vec3(0.32f, 0.09f, 0.04f);
    Vec3 fogScatteringRgb = Vec3(0.03f, 0.14f, 0.20f);
    float godRayIntensity = 0.4f;
    float causticProjection = 0.5f;
    float meniscusThickness = 0.025f;
    float audioLowPassHz = 420.0f;
};

struct WaterRiverPoint {
    Vec3 position = Vec3(0.0f);
    Vec3 tangentIn = Vec3(0.0f);
    Vec3 tangentOut = Vec3(0.0f);
    float width = 4.0f;
    float depth = 1.0f;
    float discharge = 0.0f;
    float flowSpeed = 1.5f;
    float froude = 0.2f;
    float foamPotential = 0.0f;
    bool autoTangent = true;
};

struct WaterBody {
    uint64_t id = 0;
    std::string name = "WaterBody";
    WaterBodyKind kind = WaterBodyKind::Ocean;
    WaterVolumeMode volumeMode = WaterVolumeMode::None;
    WaterPreset preset = WaterPreset::CalmOcean;
    bool enabled = true;
    bool isInfinite = false;

    // Axis-aligned bounds in world space (used for chunk/compute culling and lookup).
    Vec3 boundsMin = Vec3(-50.0f, -10.0f, -50.0f);
    Vec3 boundsMax = Vec3(50.0f, 1.0f, 50.0f);

    float elevation = 0.0f;
    float defaultDepth = 15.0f;
    int inputPriority = 0;

    // River spline data (populated when kind == WaterBodyKind::River).
    std::vector<WaterRiverPoint> riverPoints;
    bool riverClosed = false;
    float waterfallThresholdSlope = 0.65f;
    float waterfallSpray = 1.0f;   // 0..2, density of the mist and splash cards
    float riverSoundGain = 1.0f;   // 0..4, falls and rapids; 0 = silent

    WaterWaveSpectrumDesc waves;
    WaterMaterialDesc material;
    WaterFoamDesc foam;
    WaterUnderwaterDesc underwater;

    // Optional bridge back to legacy WaterManager/RiverManager records.
    int legacySourceId = -1;
    uint64_t revision = 1;
};

struct WaterQuerySample {
    bool valid = false;
    bool layoutMismatch = false;
    bool submerged = false;
    bool clipped = false;
    uint64_t bodyId = 0;
    int waveSet = -1; // wave set whose waves were summed (-1 = none)
    WaterBodyKind bodyKind = WaterBodyKind::Ocean;
    float surfaceElevation = 0.0f;
    float waveHeight = 0.0f;
    float height = 0.0f;
    float depth = 0.0f;
    float foam = 0.0f;
    Vec3 normal = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 flowVelocity = Vec3(0.0f);
};

// Enum string helpers for serialization, IPC, and logging.
const char* waterBodyKindToString(WaterBodyKind kind);
bool parseWaterBodyKind(const std::string& text, WaterBodyKind& out);

const char* waterVolumeModeToString(WaterVolumeMode mode);
bool parseWaterVolumeMode(const std::string& text, WaterVolumeMode& out);

const char* waterPresetToString(WaterPreset preset);
bool parseWaterPreset(const std::string& text, WaterPreset& out);

const char* waterTimeModeToString(WaterTimeMode mode);
bool parseWaterTimeMode(const std::string& text, WaterTimeMode& out);

const char* waterQualityTierToString(WaterQualityTier tier);
bool parseWaterQualityTier(const std::string& text, WaterQualityTier& out);

const char* waterChannelToString(WaterChannel channel);

void applyWaterPreset(WaterPreset preset, WaterBody& body);

} // namespace Water
