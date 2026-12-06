#include "Api/SimProbeApi.h"

#include "Fluid/DomainProbe.h"
#include "Game/GameSimBridge.h"
#include "RtApiInternal.h"
#include "scene_ui.h"

#include <algorithm>
#include <cmath>

namespace rtapi {

bool simProbe(const nlohmann::json& params, nlohmann::json& out, std::string& error) {
    if (!g_ctx) {
        error = "rtapi is not bound to a UIContext";
        return false;
    }
    if (!params.is_object() || !params.contains("position") || !params["position"].is_array() ||
        params["position"].size() != 3) {
        error = "sim.probe requires 'position': [x, y, z]";
        return false;
    }
    float p[3];
    for (int i = 0; i < 3; ++i) {
        const auto& v = params["position"][static_cast<std::size_t>(i)];
        if (!v.is_number() || !std::isfinite(v.get<double>())) {
            error = "sim.probe 'position' must hold three finite numbers";
            return false;
        }
        p[i] = v.get<float>();
    }
    float radius = 0.5f;
    if (params.contains("radius")) {
        if (!params["radius"].is_number() || !std::isfinite(params["radius"].get<double>())) {
            error = "sim.probe 'radius' must be a finite number (meters)";
            return false;
        }
        radius = std::clamp(params["radius"].get<float>(), 0.05f, 10.0f);
    }
    std::string id = "ipc";
    if (params.contains("probe")) {
        if (!params["probe"].is_string() || params["probe"].get<std::string>().empty()) {
            error = "sim.probe 'probe' must be a non-empty string";
            return false;
        }
        id = params["probe"].get<std::string>();
    }
    const auto result = RayTrophiSim::Fluid::sampleDomainProbe(g_ctx->scene, id, Vec3(p[0], p[1], p[2]), radius);
    out = RayTrophiSim::Fluid::toJson(result);
    nlohmann::json melted = nlohmann::json::array();
    for (const auto& m : RayTrophiSim::Fluid::sampleMeltedStructures(g_ctx->scene, false)) {
        melted.push_back({{"object", m.object},
                          {"status", m.status},
                          {"melted_fraction", m.melted_fraction},
                          {"mean_melt", m.mean_melt}});
    }
    out["melted_structures"] = std::move(melted);
    const auto& cfg = Game::simBridge().config();
    out["bridge"] = Game::simBridge().lastProbeJson();
    out["bridge_config"] = {{"liquid_on", cfg.liquid_on}, {"liquid_off", cfg.liquid_off},
                            {"flame_on", cfg.flame_on},   {"flame_off", cfg.flame_off},
                            {"heat_on_k", cfg.heat_on_k}, {"heat_off_k", cfg.heat_off_k},
                            {"melt_on", cfg.melt_on},     {"melt_off", cfg.melt_off}};
    out["note"] = "gas heat answers 1-2 simulation steps after the first call with this probe id; "
                  "repeat the call. Only status 'measured' is a measurement.";
    return true;
}

} // namespace rtapi
