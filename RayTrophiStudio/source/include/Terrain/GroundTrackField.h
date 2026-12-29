#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Terrain {

// Bekker pressure-sinkage & Janosi-Hanamoto shear parameters (SI units).
// Reference values adapted from J. Y. Wong, "Theory of Ground Vehicles" (4th ed., Table 2.1 / 2.2).
struct SoilParams {
    const char* name = "dry_soil";
    float kc = 14000.0f;          // Cohesive modulus of deformation (N / m^(n+1))
    float kphi = 820000.0f;       // Frictional modulus of deformation (N / m^(n+2))
    float n = 0.8f;               // Sinkage exponent
    float cohesion = 2500.0f;     // c (Pa)
    float frictionDeg = 30.0f;    // phi (deg)
    float shearModulusK = 0.025f; // K, shear deformation modulus (m)
    float baseMoisture = 0.15f;   // 0..1
};

inline constexpr const char* kAllowedSoilNames = "auto, dry_soil, damp_soil, wet_mud, rock, snow";
inline constexpr float kMaxPhysicalSinkageM = 0.25f;

SoilParams soilDry();
SoilParams soilDamp();
SoilParams soilWetMud();
SoilParams soilRock();
SoilParams soilSnow();

// Exact lookup for explicit soil preset names ("dry_soil", "damp_soil", "wet_mud", "rock", "snow").
// Returns false if unrecognized.
bool soilFromName(const char* soilName, SoilParams& outSoil);

// Checks whether soilName is one of the allowed explicit/auto values.
bool isValidSoilName(const char* soilName);

// Linearly blends two soil presets by weightB in [0, 1].
// Preserves the dominant preset name for reporting.
SoilParams blendSoil(const SoilParams& a, const SoilParams& b, float weightB);

// Resolves a terrain layer name (forest, dirt, mud, rock, snow, ...) to a soil preset.
// Returns false and leaves outSoil unchanged when the name is unrecognized ("unknown").
bool soilFromLayerName(const char* layerName, SoilParams& outSoil);

struct TrackCell {
    float sinkage = 0.0f;    // metres (>= 0)
    float berm = 0.0f;       // metres displaced to rut edges (>= 0)
    float moisture = 0.0f;   // 0..1
    float compaction = 0.0f; // 0..1
};

struct WheelContact {
    float worldX = 0.0f;
    float worldZ = 0.0f;
    float forwardX = 0.0f;
    float forwardZ = 1.0f;
    float loadN = 0.0f;      // Normal tire load (N)
    float widthM = 0.25f;    // Tire section width b (m)
    float radiusM = 0.40f;   // Tire radius (m)
    float slipRatio = 0.0f;  // Longitudinal slip ratio (0..1)
    float dt = 0.016f;       // Timestep (s)
};

struct WheelTrackFeedback {
    float sinkageM = 0.0f;
    float tractionN = 0.0f;
    float peakTractionN = 0.0f;
    float rollingDragN = 0.0f;
};

// Pure CPU sparse 256x256 tile field at 5 cm cell resolution (no scene/GPU dependencies).
class GroundTrackField {
  public:
    static constexpr float kCellSizeM = 0.05f;
    static constexpr int kTileCells = 256;
    static constexpr float kTileSpanM = kCellSizeM * static_cast<float>(kTileCells);

    explicit GroundTrackField(SoilParams soil = soilDamp());

    void setSoil(const SoilParams& soil);
    const SoilParams& soil() const { return soil_; }

    // Pure physics helpers (also unit-testable directly).
    static float bekkerSinkageForSoil(const SoilParams& soil, float pressurePa, float widthM,
                                      float maxSinkageM = kMaxPhysicalSinkageM);
    static float janosiShearPaForSoil(const SoilParams& soil, float normalStressPa,
                                      float shearDispM);
    float bekkerSinkage(float pressurePa, float widthM) const;
    float janosiShearPa(float normalStressPa, float shearDispM) const;

    // Thread/multi-vehicle safe overload: does not mutate field's default soil.
    WheelTrackFeedback stampWheel(const WheelContact& contact, const SoilParams& soil);
    WheelTrackFeedback stampWheel(const WheelContact& contact);
    TrackCell sample(float worldX, float worldZ) const;

    void clear();
    size_t tileCount() const { return tiles_.size(); }
    size_t memoryBytes() const;

  private:
    struct TileKey {
        int32_t tx = 0;
        int32_t tz = 0;
        bool operator==(const TileKey& other) const {
            return tx == other.tx && tz == other.tz;
        }
    };
    struct TileKeyHash {
        size_t operator()(const TileKey& k) const {
            const uint64_t a = static_cast<uint32_t>(k.tx);
            const uint64_t b = static_cast<uint32_t>(k.tz);
            return std::hash<uint64_t>{}((a << 32) ^ b);
        }
    };

    struct Tile {
        std::vector<TrackCell> cells;
        Tile() : cells(static_cast<size_t>(kTileCells * kTileCells)) {}
    };

    static void worldToTileCell(float worldX, float worldZ,
                                int32_t& tx, int32_t& tz,
                                int& cx, int& cz);
    Tile& ensureTile(int32_t tx, int32_t tz);

    SoilParams soil_;
    std::unordered_map<TileKey, Tile, TileKeyHash> tiles_;
};

} // namespace Terrain
