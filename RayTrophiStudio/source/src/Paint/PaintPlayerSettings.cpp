// The paint module's slice of the Player game settings (operator console,
// game.settings.*). Core/PlayerGameSettings owns the profile store and the
// operations; this file supplies the paint keys: balloon demo, wet paint
// surfaces and hidden objects. Internal helpers throw std::invalid_argument;
// every hook converts that to the bool + error contract at its boundary.
#include "Paint/PaintPlayerHooks.h"
#include "Api/RtApi.h"
#include "Api/RtApiPaintWet.h"
#include "Game/GameModule.h"
#include "Paint/BalloonPlayerDefaults.h"
#include "Paint/HiddenGameObjects.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace Paint {
namespace {
using json = nlohmann::json;

// The paint stamp reaches full height gain at 0.625 (gain = height * 1.6).
constexpr float kFullHeightContribution = 0.625f;
constexpr const char *demo_fields[] = {
    "autostart",    "balloons",           "respawn_seconds",      "birth_seconds", "interval_min",
    "interval_max", "idle_reset_seconds", "finale_reset_seconds", "room_goal",
    "interaction_mode", "body_controls", "wind_strength", "jolt_motion", "impact_soft_body",
    "body_reach_height"};

// Demo config captured when the settings session became ready.
json authored_demo;

void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}
void check(const rtapi::Result &result) {
    require(result.ok, result.error);
}
// Runs `body`, turning any exception into false + error.
template <class Body> bool guarded(std::string &error, Body &&body) {
    try {
        return body();
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}
json demo() {
    std::string text;
    check(rtapi::wetPaintDemoCommand("status", "{}", text));
    return json::parse(text);
}
int capacity(const json &config) {
    if (config.is_null()) {
        return 0;
    }
    const double particles = config.value("particles_per_balloon", 1800.0);
    const double size = config.value("size_max", 1.0);
    int maximum = std::min(24, static_cast<int>(131072.0 / std::max(1.0, particles * size * size)));
    if (config.contains("visual_nodes")) {
        maximum = std::min(maximum, static_cast<int>(config["visual_nodes"].size()));
    }
    return maximum;
}
int maxParticlesPerBalloon() {
    return (std::min)(2400, effectiveMaxParticlesPerBalloon());
}

json values() {
    json result = {{"hidden_objects", hiddenGameObjectsDesign()}};
    const auto state = demo();
    if (state.value("prepared", false)) {
        const auto &config = state["config"];
        for (const auto *key : demo_fields) {
            if (config.contains(key)) {
                result[key] = config[key];
            }
        }
        result["interaction_mode"] = config.value("interaction_mode", config.contains("visual_nodes") ? "carry" : "pop");
        result["body_controls"] = config.value("body_controls", false);
        result["body_reach_height"] = config.value("body_reach_height", 1.7);
        result["respawn_seconds"] = config.value("respawn_seconds", 3.5);
        result["birth_seconds"] = config.value("birth_seconds", 0.75);
        const int raw_particles =
            config.contains("particles_per_balloon") &&
                    config["particles_per_balloon"].is_number_integer()
                ? config["particles_per_balloon"].get<int>()
                : 1100;
        result["particles_per_balloon"] = std::clamp(raw_particles, 300, maxParticlesPerBalloon());
    }
    rtapi::WetPaintStatusInfo paint;
    check(rtapi::getWetPaintStatus(paint));
    bool first = true;
    for (const auto &surface : paint.surface_list) {
        const float thickness = surface.settings.height_normal_channel
            ? std::min(1.0f, surface.settings.height_contribution / kFullHeightContribution)
            : 0.0f;
        const json row = {{"lifetime_seconds", surface.settings.lifetime_seconds},
                          {"paint_thickness", thickness},
                          {"diffusion", surface.settings.diffusion},
                          {"runoff", surface.settings.runoff},
                          {"resolution", surface.resolution}};
        for (const auto &field : row.items()) {
            if (first) {
                result[field.key()] = field.value();
            } else if (result[field.key()] != field.value()) {
                result[field.key()] = nullptr;
            }
        }
        first = false;
    }
    return result;
}

void scalar(const json &patch, const char *key, double minimum, double maximum) {
    if (!patch.contains(key)) {
        return;
    }
    const auto &value = patch[key];
    require(value.is_number() && std::isfinite(value.get<double>()) &&
                value.get<double>() >= minimum && value.get<double>() <= maximum,
            std::string(key) + " must be finite in " + std::to_string(minimum) + ".." +
                std::to_string(maximum));
}

void validate(SceneData &scene, const json &patch, const json &current) {
    if (patch.contains("hidden_objects")) {
        std::string error;
        require(validateHiddenGameObjects(scene, patch["hidden_objects"], error), error);
    }
    if (patch.contains("body_controls")) {
        require(patch["body_controls"].is_boolean(), "body_controls must be boolean");
        require(patch["body_controls"] != true || authored_demo.contains("visual_nodes"),
                "body controls require mesh balloon visuals");
    }
    if (patch.contains("interaction_mode")) {
        require(patch["interaction_mode"].is_string() &&
                    (patch["interaction_mode"] == "pop" || patch["interaction_mode"] == "carry"),
                "interaction_mode must be pop|carry");
        require(patch["interaction_mode"] != "carry" || authored_demo.contains("visual_nodes"),
                "carry requires mesh balloon visuals");
    }
    if (patch.contains("autostart")) {
        require(patch["autostart"].is_boolean(), "autostart must be boolean");
    }
    for (const auto *key : {"jolt_motion", "impact_soft_body"}) {
        if (patch.contains(key)) {
            require(patch[key].is_boolean(), std::string(key) + " must be boolean");
        }
    }
    if (patch.contains("balloons")) {
        require(patch["balloons"].is_number_integer() && patch["balloons"].get<double>() >= 3 &&
                    patch["balloons"].get<double>() <= capacity(authored_demo),
                "balloons exceeds the prepared scene capacity or particle budget");
    }
    if (patch.contains("particles_per_balloon")) {
        const auto &particles = patch["particles_per_balloon"];
        require(particles.is_number_integer() && particles.get<long long>() >= 300 &&
                    particles.get<long long>() <= 2400,
                "particles_per_balloon must be an integer in 300..2400");
    }
    if (patch.contains("resolution")) {
        const auto &size = patch["resolution"];
        require(size.is_number_integer() && (size == 512 || size == 1024 || size == 2048),
                "Paint texture resolution must be 512, 1024 or 2048");
    }
    scalar(patch, "respawn_seconds", 0.25, 60);
    scalar(patch, "birth_seconds", 0, 3);
    scalar(patch, "wind_strength", 0, 1);
    scalar(patch, "body_reach_height", 0.8, 2.5);
    scalar(patch, "interval_min", 2, 30);
    scalar(patch, "interval_max", 2, 30);
    scalar(patch, "lifetime_seconds", 0.05, 600);
    scalar(patch, "paint_thickness", 0, 1);
    scalar(patch, "diffusion", 0, 2);
    scalar(patch, "runoff", 0, 2);
    scalar(patch, "idle_reset_seconds", 0, 3600);
    scalar(patch, "finale_reset_seconds", 0, 120);
    scalar(patch, "room_goal", 0, 1);
    auto merged = current;
    merged.update(patch);
    for (const auto &item : {std::pair<const char *, double>{"idle_reset_seconds", 10},
                             {"finale_reset_seconds", 3},
                             {"room_goal", 0.05}}) {
        if (merged.contains(item.first)) {
            const double value = merged[item.first];
            require(value == 0 || value >= item.second, std::string(item.first) +
                                                            ": use 0 to disable, or at least " +
                                                            std::to_string(item.second));
        }
    }
    if (merged.contains("interval_min")) {
        require(merged["interval_min"].get<double>() <= merged["interval_max"].get<double>(),
                "Minimum pop interval must not exceed maximum");
    }
}

json applySettingsPatch(SceneData &scene, const json &patch) {
    const auto current = values();
    auto state = demo();
    auto config = state.value("config", json::object());
    bool rebuild_demo = false;
    for (const auto *key : demo_fields) {
        if (patch.contains(key) && patch[key] != current[key]) {
            config[key] = patch[key];
            const std::string field(key);
            rebuild_demo = rebuild_demo || (field != "interaction_mode" &&
                                            field != "body_controls" && field != "wind_strength");
        }
    }
    if (patch.contains("particles_per_balloon")) {
        const int target = std::clamp(patch["particles_per_balloon"].get<int>(), 300,
                                      maxParticlesPerBalloon());
        if (target != current["particles_per_balloon"].get<int>()) {
            config["particles_per_balloon"] = target;
            rebuild_demo = true;
        }
    }
    rtapi::WetPaintStatusInfo paint;
    check(rtapi::getWetPaintStatus(paint));
    auto updated = paint.surface_list;
    for (auto &surface : updated) {
        if (patch.contains("lifetime_seconds")) {
            surface.settings.lifetime_seconds = patch["lifetime_seconds"];
        }
        if (patch.contains("paint_thickness")) {
            const float thickness = patch["paint_thickness"].get<float>();
            surface.settings.height_contribution = thickness * kFullHeightContribution;
            if (thickness > 0.0f) {
                surface.settings.height_normal_channel = true;
            }
        }
        if (patch.contains("diffusion")) {
            surface.settings.diffusion = patch["diffusion"];
        }
        if (patch.contains("runoff")) {
            surface.settings.runoff = patch["runoff"];
        }
        check(rtapi::validateWetPaintSurfaceSettings(surface.settings));
    }
    if (rebuild_demo) {
        // Registered surfaces are authoritative, including mixed texture sizes.
        config.erase("surfaces");
        config.erase("resolution");
        std::string output;
        check(rtapi::wetPaintDemoCommand("configure", config.dump(), output));
    }
    if (!rebuild_demo && patch.contains("interaction_mode") &&
        patch["interaction_mode"] != current["interaction_mode"]) {
        std::string output;
        check(rtapi::wetPaintDemoCommand("interaction",
            json{{"mode", patch["interaction_mode"]}}.dump(), output));
    }
    if (!rebuild_demo && patch.contains("body_controls") &&
        patch["body_controls"] != current["body_controls"]) {
        std::string output;
        check(rtapi::wetPaintDemoCommand("body",
            json{{"enabled", patch["body_controls"]}}.dump(), output));
    }
    if (!rebuild_demo && patch.contains("wind_strength") &&
        patch["wind_strength"] != current["wind_strength"]) {
        std::string output;
        check(rtapi::wetPaintDemoCommand("wind",
            json{{"wind_strength", patch["wind_strength"]}}.dump(), output));
    }
    bool resized = false;
    if (patch.contains("resolution")) {
        const int target = std::min(patch["resolution"].get<int>(),
                                    effectiveMaxPaintResolution());
        if (current["resolution"].is_null() || target != current["resolution"].get<int>()) {
            check(rtapi::resizeWetPaintSurfaces(target));
            resized = true;
        }
    }
    for (const auto &surface : updated) {
        check(rtapi::setWetPaintSurfaceSettings(surface.object, surface.material_id,
                                                surface.settings));
    }
    if (patch.contains("hidden_objects") && patch["hidden_objects"] != current["hidden_objects"]) {
        std::string error;
        require(configureHiddenGameObjects(scene, patch["hidden_objects"], error), error);
    }
    return {{"balloons_reprepared", rebuild_demo}, {"wet_paint_cleared", resized}};
}

json preset(const std::string &name) {
    int count = 0;
    int particles = 0;
    const int max_particles = maxParticlesPerBalloon();
    json result;
    if (name == "calm") {
        count = 6;
        particles = (std::min)(600, max_particles);
        result = {{"respawn_seconds", 6.0},   {"interval_min", 6.0}, {"interval_max", 9.0},
                  {"lifetime_seconds", 20.0}, {"diffusion", 0.12},   {"runoff", 0.15}};
    } else if (name == "balanced") {
        count = 12;
        particles = (std::min)(1100, max_particles);
        result = {{"respawn_seconds", 3.5},   {"interval_min", 2.5}, {"interval_max", 5.0},
                  {"lifetime_seconds", 12.0}, {"diffusion", 0.24},   {"runoff", 0.35}};
    } else if (name == "lively") {
        count = 18;
        particles = (std::min)(1800, max_particles);
        result = {{"respawn_seconds", 2.0},  {"interval_min", 2.0}, {"interval_max", 3.0},
                  {"lifetime_seconds", 8.0}, {"diffusion", 0.35},   {"runoff", 0.55}};
    } else {
        throw std::invalid_argument("Unknown preset: " + name);
    }
    const auto current = values();
    if (current.contains("balloons")) {
        result["balloons"] = std::min(count, capacity(authored_demo));
    }
    if (current.contains("particles_per_balloon")) {
        result["particles_per_balloon"] = particles;
    }
    for (auto it = result.begin(); it != result.end();) {
        if (!current.contains(it.key())) {
            it = result.erase(it);
        } else {
            ++it;
        }
    }
    return result;
}
} // namespace

void installPlayerSettingsHooks(Game::ModuleHooks &hooks) {
    hooks.settings_ready = [](SceneData &) {
        // Called only while the settings session is not ready, i.e. right
        // after it was (re)started: the authored demo is captured afresh.
        authored_demo = json();
        std::string error;
        return guarded(error, [] {
            rtapi::GameDesignInfo design;
            check(rtapi::getGameDesign(design));
            if (design.pending) {
                return false;
            }
            const auto state = demo();
            rtapi::WetPaintStatusInfo paint;
            check(rtapi::getWetPaintStatus(paint));
            if (!state.value("prepared", false) && paint.surface_list.empty()) {
                return false;
            }
            if (state.value("prepared", false)) {
                authored_demo = state["config"];
            }
            return true;
        });
    };
    // A failed read returns null; the core reports it as an error.
    hooks.settings_values = [](SceneData &) {
        std::string error;
        json result;
        const bool ok = guarded(error, [&] {
            result = values();
            return true;
        });
        return ok ? result : json();
    };
    hooks.settings_limits = [](SceneData &) {
        return json{{"max_balloons", capacity(authored_demo)},
                    {"max_particles_per_balloon", maxParticlesPerBalloon()},
                    {"max_resolution", effectiveMaxPaintResolution()},
                    {"supports_carry", authored_demo.contains("visual_nodes")}};
    };
    hooks.settings_validate = [](SceneData &scene, const json &patch, const json &current,
                                 std::string &error) {
        return guarded(error, [&] {
            validate(scene, patch, current);
            return true;
        });
    };
    hooks.settings_apply = [](SceneData &scene, const json &patch, json &report,
                              std::string &error) {
        return guarded(error, [&] {
            report = applySettingsPatch(scene, patch);
            return true;
        });
    };
    hooks.settings_preset = [](SceneData &, const std::string &name, json &patch,
                               std::string &error) {
        return guarded(error, [&] {
            patch = preset(name);
            return true;
        });
    };
    hooks.settings_actions["clear_paint"] = [](SceneData &, const json &config, json &output,
                                               std::string &error) {
        return guarded(error, [&] {
            require(config.empty(), "Clear paint takes no settings");
            check(rtapi::resetWetPaint());
            output = {{"ok", true}};
            return true;
        });
    };
    hooks.settings_actions["renew_balloons"] = [](SceneData &, const json &config, json &output,
                                                  std::string &error) {
        return guarded(error, [&] {
            require(config.empty(), "Renew balloons takes no settings");
            std::string text;
            check(rtapi::wetPaintDemoCommand("reset_balloons", "{}", text));
            output = json::parse(text);
            return true;
        });
    };
}

} // namespace Paint
