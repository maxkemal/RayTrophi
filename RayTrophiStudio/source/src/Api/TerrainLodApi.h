#pragma once
#include "Backend/TerrainRasterDraw.h"
#include "json.hpp"

namespace rtapi {
inline nlohmann::json terrainRasterLod(const nlohmann::json& patch = nullptr) {
    using namespace TerrainRaster;
    std::lock_guard lock(guard);
    auto& options = state.settings;
    if (!patch.is_null()) {
        if (!patch.is_object() || patch.empty()) {
            throw std::invalid_argument("Provide enabled or pixels.");
        }
        Settings next = options;
        for (const auto& [key, value] : patch.items()) {
            if (key == "enabled" && value.is_boolean()) {
                next.enabled = value.get<bool>();
            } else if (key == "pixels" && value.is_number() && value >= 0.1 && value <= 1.0) {
                next.pixels = value.get<float>();
            } else {
                throw std::invalid_argument("Use enabled (bool) and pixels (0.1 to 1.0).");
            }
        }
        ++next.revision;
        options = next;
        state.passes = {};
    }
    nlohmann::json out = {{"enabled", options.enabled}, {"pixels", options.pixels},
                          {"revision", options.revision}};
    int i = 0;
    for (auto key : {"main", "depth", "shadow"}) {
        const auto& c = state.passes[i++];
        out[key] = {{"culled", c.culled}, {"draws", c.draws},
                    {"triangles", c.triangles}, {"levels", c.levels}};
    }
    return out;
}
inline nlohmann::json setTerrainRasterLodIpc(const nlohmann::json& params) {
    try {
        if (!params.is_object()) {
            throw std::invalid_argument("Expected a settings object.");
        }
        return terrainRasterLod(params);
    } catch (const std::exception& e) {
        return {{"__error", e.what()}, {"code", "invalid_parameter"}, {"field", "settings"}};
    }
}
} // namespace rtapi
