#include "Terrain/GroundTrackService.h"

#include <algorithm>
#include <chrono>

namespace Terrain {

GroundTrackService& GroundTrackService::instance() {
    static GroundTrackService s;
    return s;
}

void GroundTrackService::setConfig(const GroundTrackConfig& cfg) {
    config_ = cfg;
}

void GroundTrackService::setLayerSampler(LayerSampler sampler) {
    layerSampler_ = std::move(sampler);
}

WheelTrackFeedback GroundTrackService::stampWheel(const WheelContact& contact,
                                                  const char* terrainLayerName,
                                                  bool isNonTerrainContact,
                                                  int wheelIndex) {
    if (!config_.enabled) {
        return WheelTrackFeedback{};
    }
    const auto t0 = std::chrono::steady_clock::now();

    SoilParams soil = soilDamp();
    std::string resolvedLayer = "unknown";
    std::string resolvedSoil = "unknown";
    std::string resolvedSource = "unknown";

    SoilParams modeSoil;
    if (isNonTerrainContact && config_.soilMode == "auto") {
        soil = soilRock();
        resolvedLayer = "rock";
        resolvedSoil = "rock";
        resolvedSource = "explicit";
    } else if (config_.soilMode != "auto" && soilFromName(config_.soilMode.c_str(), modeSoil)) {
        soil = modeSoil;
        resolvedLayer = config_.soilMode;
        resolvedSoil = modeSoil.name ? modeSoil.name : config_.soilMode;
        resolvedSource = "explicit";
    } else {
        bool resolved = false;
        if (terrainLayerName && terrainLayerName[0] != '\0') {
            SoilParams parsed;
            if (soilFromLayerName(terrainLayerName, parsed)) {
                soil = parsed;
                resolvedLayer = terrainLayerName;
                resolvedSoil = parsed.name ? parsed.name : "unknown";
                resolvedSource = "name";
                resolved = true;
            }
        } else if (layerSampler_) {
            LayerSampleResult sampleResult;
            if (layerSampler_(contact.worldX, contact.worldZ, sampleResult) && sampleResult.valid) {
                soil = sampleResult.soil;
                resolvedLayer = sampleResult.dominantLayer.empty()
                                    ? "unknown"
                                    : sampleResult.dominantLayer;
                resolvedSoil = soil.name ? soil.name : "unknown";
                resolvedSource = sampleResult.source.empty() ? "name" : sampleResult.source;
                if (sampleResult.wetness >= 0.0f && sampleResult.wetness <= 1.0f) {
                    soil.baseMoisture = std::max(soil.baseMoisture, sampleResult.wetness);
                }
                resolved = true;
            }
        }
        if (!resolved) {
            resolvedLayer = "unknown";
            resolvedSoil = "unknown";
            resolvedSource = "unknown";
            soil = soilDry();
            ++unknownCount_;
        }
    }

    if (config_.moistureOverride >= 0.0f && config_.moistureOverride <= 1.0f) {
        soil.baseMoisture = config_.moistureOverride;
    }

    const WheelTrackFeedback fb = field_.stampWheel(contact, soil);
    const auto t1 = std::chrono::steady_clock::now();
    lastStepMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++stampCount_;
    lastLayer_ = resolvedLayer;
    lastSoil_ = resolvedSoil;
    lastSource_ = resolvedSource;
    lastSinkageM_ = fb.sinkageM;
    lastRollingDragN_ = fb.rollingDragN;
    lastTractionN_ = fb.tractionN;

    if (wheelIndex >= 0 && wheelIndex < 16) {
        if (wheels_.size() <= static_cast<size_t>(wheelIndex)) {
            wheels_.resize(static_cast<size_t>(wheelIndex) + 1);
        }
        WheelTrackStat& ws = wheels_[static_cast<size_t>(wheelIndex)];
        ws.wheel = wheelIndex;
        ws.layer = resolvedLayer;
        ws.soil = resolvedSoil;
        ws.source = resolvedSource;
        ws.sinkageM = fb.sinkageM;
        ws.rollingDragN = fb.rollingDragN;
        ws.tractionN = fb.tractionN;
    }
    return fb;
}

TrackCell GroundTrackService::sample(float worldX, float worldZ) const {
    if (!config_.enabled) {
        return TrackCell{};
    }
    return field_.sample(worldX, worldZ);
}

void GroundTrackService::clear() {
    field_.clear();
    stampCount_ = 0;
    unknownCount_ = 0;
    lastLayer_ = "unknown";
    lastSoil_ = "unknown";
    lastSource_ = "unknown";
    lastSinkageM_ = 0.0f;
    lastRollingDragN_ = 0.0f;
    lastTractionN_ = 0.0f;
    lastStepMs_ = 0.0;
    wheels_.clear();
}

GroundTrackStats GroundTrackService::stats() const {
    GroundTrackStats s;
    s.enabled = config_.enabled;
    s.soilMode = config_.soilMode;
    s.lastLayer = lastLayer_;
    s.lastSoil = lastSoil_;
    s.lastSource = lastSource_;
    s.tileCount = field_.tileCount();
    s.memoryBytes = field_.memoryBytes();
    s.stampCount = stampCount_;
    s.unknownCount = unknownCount_;
    s.lastSinkageM = lastSinkageM_;
    s.lastRollingDragN = lastRollingDragN_;
    s.lastTractionN = lastTractionN_;
    s.lastStepMs = lastStepMs_;
    s.wheels = wheels_;
    return s;
}

} // namespace Terrain
