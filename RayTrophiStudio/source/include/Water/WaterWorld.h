#pragma once

#include "Water/WaterTypes.h"
#include "json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace Water {

// 5: waves.amplitude -> waves.height_scale (physical normalisation),
//    foam.threshold / foam.noise_scale removed. Older files are converted.
// 6: waves.frequency_scale removed; waves.seed and waves.swell_* added (W1).
inline constexpr int kWaterFileVersion = 6;

// Platform-independent Water V4 registry and state container.
// Shared identically by Studio, Windows Player, and Android Player.
class WaterWorld {
public:
    static WaterWorld& global();

    WaterWorld() = default;

    // Lifecycle
    void clear();

    // Double-precision water clock. ★ Time comes from OUTSIDE: the app's main
    // loop advances Realtime, the timeline frame drives Timeline, Static only
    // moves when a script sets it. Renderers read timeSeconds() and never
    // advance it; the GPU result is a pure function of (time, layout).
    void setTimeMode(WaterTimeMode mode);
    WaterTimeMode timeMode() const { return timeMode_; }
    void setTimeSeconds(double seconds);
    // No-op unless timeMode() == Realtime.
    void advanceRealtime(double deltaSeconds);
    // No-op unless timeMode() == Timeline. Seconds = frame / fps.
    void syncTimeline(double timelineSeconds);
    double timeSeconds() const { return timeSeconds_; }

    // Bodies with waves.inherit_atmosphere take the atmosphere's surface wind
    // (World climate: wind_direction = where it blows TO, speed m/s). Called
    // every frame by the app loop; writes only when the wind moved by more
    // than 0.25 m/s or 1 degree (each write rebuilds the wave spectrum).
    // Returns true when a body changed.
    bool inheritAtmosphereWind(float dirX, float dirZ, float speedMps);

    // Cascade LOD & quality configuration.
    WaterError setCascadeConfig(const WaterCascadeConfig& config);
    const WaterCascadeConfig& cascadeConfig() const { return cascadeConfig_; }

    // Layout version increments whenever body topology/membership/config changes,
    // allowing collision queries to detect stale layouts explicitly.
    uint64_t layoutVersion() const { return layoutVersion_; }

    // CRUD
    WaterError createBody(const WaterBody& spec, uint64_t& outId);
    WaterError updateBody(uint64_t id, const nlohmann::json& patch);
    WaterError removeBody(uint64_t id);
    WaterError setBodyPreset(uint64_t id, WaterPreset preset);

    WaterBody* findBody(uint64_t id);
    const WaterBody* findBody(uint64_t id) const;
    WaterBody* findBodyByName(const std::string& name);
    const WaterBody* findBodyByName(const std::string& name) const;
    const std::vector<WaterBody>& bodies() const { return bodies_; }

    // Serialization (RTP v4)
    nlohmann::json serializeJson() const;
    WaterError deserializeJson(const nlohmann::json& root);

    // Non-destructive import from legacy RTP v3 root["water"] / root["rivers"].
    size_t importLegacyWaterJson(const nlohmann::json& legacyWaterArray);
    size_t importLegacyRiversJson(const nlohmann::json& legacyRiversObject);

    // JSON helpers for API/IPC
    static nlohmann::json bodyToJson(const WaterBody& body);
    static WaterError bodyFromJson(const nlohmann::json& j, WaterBody& out);
    static WaterError applyBodyPatch(WaterBody& body, const nlohmann::json& patch);
    static WaterError validateBody(const WaterBody& body);

private:
    void bumpLayoutVersion();
    void recomputeRiverBounds(WaterBody& body);

    std::vector<WaterBody> bodies_;
    uint64_t nextId_ = 1;
    uint64_t layoutVersion_ = 1;
    WaterTimeMode timeMode_ = WaterTimeMode::Realtime;
    double timeSeconds_ = 0.0;
    WaterCascadeConfig cascadeConfig_;
};

} // namespace Water
