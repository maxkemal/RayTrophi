#include "Api/RtApiTerrain.h"
#include "Terrain/GroundTrackService.h"
#include "json.hpp"

#include <cmath>
#include <string>

using json = nlohmann::json;

namespace rtapi {
namespace {

json configToJson(const Terrain::GroundTrackConfig& c) {
    return {
        {"enabled", c.enabled},
        {"soil_mode", c.soilMode},
        {"moisture_override", c.moistureOverride},
    };
}

json statsToJson(const Terrain::GroundTrackStats& s) {
    json wheels = json::array();
    for (const auto& w : s.wheels) {
        wheels.push_back({
            {"wheel", w.wheel},
            {"layer", w.layer},
            {"soil", w.soil},
            {"source", w.source},
            {"sinkage_m", w.sinkageM},
            {"rolling_drag_n", w.rollingDragN},
            {"traction_n", w.tractionN},
        });
    }
    return {
        {"enabled", s.enabled},
        {"soil_mode", s.soilMode},
        {"last_layer", s.lastLayer},
        {"last_soil", s.lastSoil},
        {"last_source", s.lastSource},
        {"tile_count", s.tileCount},
        {"memory_bytes", s.memoryBytes},
        {"stamp_count", s.stampCount},
        {"unknown_count", s.unknownCount},
        {"last_sinkage_m", s.lastSinkageM},
        {"last_rolling_drag_n", s.lastRollingDragN},
        {"last_traction_n", s.lastTractionN},
        {"last_step_ms", s.lastStepMs},
        {"wheels", wheels},
    };
}

} // namespace

Result getTerrainTracks(std::string& jsonOut) {
    jsonOut = configToJson(Terrain::GroundTrackService::instance().config()).dump();
    return Result::success();
}

Result setTerrainTracks(const std::string& jsonIn, std::string& jsonOut) {
    json payload;
    try {
        payload = json::parse(jsonIn);
    } catch (const std::exception&) {
        return Result::fail("invalid_json");
    }
    if (!payload.is_object()) {
        return Result::fail("expected_object");
    }
    auto cfg = Terrain::GroundTrackService::instance().config();
    if (payload.contains("enabled")) {
        if (!payload["enabled"].is_boolean()) {
            return Result::fail("invalid_parameter:enabled");
        }
        cfg.enabled = payload["enabled"].get<bool>();
    }
    if (payload.contains("soil_mode")) {
        if (!payload["soil_mode"].is_string()) {
            return Result::fail("invalid_parameter:soil_mode");
        }
        const std::string mode = payload["soil_mode"].get<std::string>();
        if (!Terrain::isValidSoilName(mode.c_str())) {
            return Result::fail(std::string("invalid_soil_mode:") + mode +
                                "; allowed values: " + Terrain::kAllowedSoilNames);
        }
        cfg.soilMode = mode;
    }
    if (payload.contains("moisture_override")) {
        if (!payload["moisture_override"].is_number()) {
            return Result::fail("invalid_parameter:moisture_override");
        }
        const float m = payload["moisture_override"].get<float>();
        if (!std::isfinite(m) || (m >= 0.0f && m > 1.0f)) {
            return Result::fail("invalid_moisture_override");
        }
        cfg.moistureOverride = m;
    }
    Terrain::GroundTrackService::instance().setConfig(cfg);
    jsonOut = configToJson(Terrain::GroundTrackService::instance().config()).dump();
    return Result::success();
}

Result clearTerrainTracks(std::string& jsonOut) {
    Terrain::GroundTrackService::instance().clear();
    jsonOut = json{{"ok", true}}.dump();
    return Result::success();
}

Result statsTerrainTracks(std::string& jsonOut) {
    jsonOut = statsToJson(Terrain::GroundTrackService::instance().stats()).dump();
    return Result::success();
}

} // namespace rtapi
