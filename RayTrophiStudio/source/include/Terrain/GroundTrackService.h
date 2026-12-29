#pragma once

#include "Terrain/GroundTrackField.h"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace Terrain {

struct GroundTrackConfig {
    bool enabled = false;           // Default off: byte-identical to prior vehicle behavior.
    std::string soilMode = "auto";  // "auto", "dry_soil", "damp_soil", "wet_mud", "rock", "snow"
    float moistureOverride = -1.0f; // < 0 means use soil preset moisture
};

struct LayerSampleResult {
    std::string dominantLayer = "unknown";
    std::string source = "unknown"; // "explicit", "name", "unknown"
    SoilParams soil;
    float wetness = -1.0f;
    bool valid = false;
};

struct WheelTrackStat {
    int wheel = 0;
    std::string layer = "unknown";
    std::string soil = "unknown";
    std::string source = "unknown"; // "explicit", "name", "unknown"
    float sinkageM = 0.0f;
    float rollingDragN = 0.0f;
    float tractionN = 0.0f;
};

struct GroundTrackStats {
    bool enabled = false;
    std::string soilMode = "auto";
    std::string lastLayer = "unknown";
    std::string lastSoil = "unknown";
    std::string lastSource = "unknown";
    size_t tileCount = 0;
    size_t memoryBytes = 0;
    uint64_t stampCount = 0;
    uint64_t unknownCount = 0;
    float lastSinkageM = 0.0f;
    float lastRollingDragN = 0.0f;
    float lastTractionN = 0.0f;
    double lastStepMs = 0.0;
    std::vector<WheelTrackStat> wheels;
};

class GroundTrackService {
  public:
    // Optional CPU terrain layer sampler returning blended top-2 soil params and source.
    using LayerSampler = std::function<bool(float worldX, float worldZ, LayerSampleResult& outSample)>;

    static GroundTrackService& instance();

    bool isEnabled() const { return config_.enabled; }
    const GroundTrackConfig& config() const { return config_; }
    void setConfig(const GroundTrackConfig& cfg);
    void setLayerSampler(LayerSampler sampler);

    // Per-wheel stamp without mutating shared field soil state.
    WheelTrackFeedback stampWheel(const WheelContact& contact,
                                  const char* terrainLayerName = nullptr,
                                  bool isNonTerrainContact = false,
                                  int wheelIndex = -1);
    TrackCell sample(float worldX, float worldZ) const;

    void clear();
    GroundTrackStats stats() const;

  private:
    GroundTrackService() = default;

    GroundTrackConfig config_;
    GroundTrackField field_;
    LayerSampler layerSampler_;
    std::string lastLayer_ = "unknown";
    std::string lastSoil_ = "unknown";
    std::string lastSource_ = "unknown";
    uint64_t stampCount_ = 0;
    uint64_t unknownCount_ = 0;
    float lastSinkageM_ = 0.0f;
    float lastRollingDragN_ = 0.0f;
    float lastTractionN_ = 0.0f;
    double lastStepMs_ = 0.0;
    std::vector<WheelTrackStat> wheels_;
};

// Installs the dynamic TerrainManager CPU splat/wetness sampler (Studio & Player safe).
void installTerrainTrackLayerSampler();

} // namespace Terrain
