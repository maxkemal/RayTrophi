// Effect presets and pooled light pulses (module "game.effects"). See Game/GameEffects.h.

#include "Game/GameEffects.h"
#include "Game/TransientVfx.h"
#include "VfxActors.h"
#include "VfxActorPlayback.h"

#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameSimBridge.h"
#include "Light.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <string>
#include <vector>

namespace Game {
namespace {

constexpr const char *kModule = "game.effects";
constexpr std::size_t kMaxPresets = 64;
constexpr std::size_t kMaxActionsPerPreset = 32;
constexpr std::size_t kMaxPulses = 64;
constexpr int kMaxEffectDepth = 1; // a preset may not play another preset

struct Pulse {
    std::string light;
    float rest = 0.0f;     // intensity restored at the end
    float peak = 0.0f;
    float duration_s = 0.1f;
    float elapsed_s = 0.0f;
    float falloff = 2.0f;  // intensity = rest + (peak - rest) * (1 - t)^falloff
    std::uint64_t serial = 0;
};

struct State {
    nlohmann::json authored = nlohmann::json::object();
    std::vector<Pulse> pulses;
    std::uint64_t next_serial = 1;
    std::uint64_t played = 0;
    int depth = 0;
};

State &state() {
    static State value;
    return value;
}

bool validPresetName(const std::string &name) {
    if (name.empty() || name.size() > 64) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-' || c == '.';
    });
}

std::shared_ptr<Light> findLight(SceneData &scene, const std::string &name) {
    for (const auto &light : scene.lights) {
        if (light && light->nodeName == name) {
            return light;
        }
    }
    return nullptr;
}

bool setIntensity(SceneData &scene, const std::string &light, float intensity) {
    std::string error;
    return SimBridge::setLightParams(scene, {{"light", light}, {"intensity", intensity}}, error);
}

// "$position" (+ normal_offset along the event normal) or a literal vec3.
bool resolvePosition(const nlohmann::json &action, const Event &event, nlohmann::json &out,
                     std::string &error) {
    const auto it = action.find("position");
    if (it == action.end()) {
        return true;
    }
    if (it->is_array()) {
        out = *it;
        return true;
    }
    Vec3 position(event.position[0], event.position[1], event.position[2]);
    if (const auto offset = action.find("normal_offset"); offset != action.end()) {
        const Vec3 normal(event.normal[0], event.normal[1], event.normal[2]);
        const float length = normal.length();
        if (!(length > 1e-6f)) {
            error = "light_pulse_zero_event_normal";
            return false;
        }
        position += normal * (offset->get<float>() / length);
    }
    out = {position.x, position.y, position.z};
    return true;
}

std::vector<std::string> pulseLights(const nlohmann::json &action) {
    std::vector<std::string> names;
    const auto &lights = action["lights"];
    if (lights.is_string()) {
        names.push_back(lights.get<std::string>());
    } else {
        for (const auto &name : lights) {
            names.push_back(name.get<std::string>());
        }
    }
    return names;
}

bool validateLightPulse(nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action,
                      {"type", "lights", "position", "normal_offset", "color", "intensity",
                       "duration_s", "falloff"},
                      error)) {
        return false;
    }
    const auto lights = action.find("lights");
    bool lights_ok = lights != action.end() &&
                     ((lights->is_string() && !lights->get_ref<const std::string &>().empty()) ||
                      (lights->is_array() && !lights->empty() && lights->size() <= 16));
    if (lights_ok && lights->is_array()) {
        for (const auto &name : *lights) {
            lights_ok = lights_ok && name.is_string() &&
                        !name.get_ref<const std::string &>().empty();
        }
    }
    if (!lights_ok) {
        error = "light_pulse_requires_lights";
        return false;
    }
    if (!action.contains("intensity") || !jsonScalar(action["intensity"], 0.0, 1e6)) {
        error = "light_pulse_requires_intensity";
        return false;
    }
    if (!action.contains("duration_s") || !jsonScalar(action["duration_s"], 0.01, 30.0)) {
        error = "light_pulse_requires_duration_s";
        return false;
    }
    if (action.contains("falloff") && !jsonScalar(action["falloff"], 0.1, 8.0)) {
        error = "light_pulse_invalid_falloff";
        return false;
    }
    if (action.contains("color") && !jsonVector(action["color"], 3, 0.0, 100.0)) {
        error = "light_pulse_invalid_color";
        return false;
    }
    if (const auto position = action.find("position"); position != action.end()) {
        const bool reference = position->is_string() &&
                               position->get_ref<const std::string &>() == "$position";
        if (!reference && !jsonVector(*position, 3, -1e6, 1e6)) {
            error = "light_pulse_invalid_position";
            return false;
        }
    }
    if (action.contains("normal_offset") &&
        (!jsonScalar(action["normal_offset"], 0.0, 10.0) || !action.contains("position") ||
         !action["position"].is_string())) {
        error = "light_pulse_normal_offset_requires_position_reference";
        return false;
    }
    return true;
}

bool executeLightPulse(SceneData &scene, const nlohmann::json &action, const Event &event,
                       std::string &error) {
    State &s = state();
    const std::vector<std::string> pool = pulseLights(action);
    // A free light first; otherwise the oldest pulse on one of the pool's lights.
    const Pulse *reuse = nullptr;
    std::string chosen;
    for (const auto &name : pool) {
        const auto busy = std::find_if(s.pulses.begin(), s.pulses.end(),
                                       [&](const Pulse &p) { return p.light == name; });
        if (busy == s.pulses.end()) {
            if (findLight(scene, name)) {
                chosen = name;
                reuse = nullptr;
                break;
            }
            continue;
        }
        if (!reuse || busy->serial < reuse->serial) {
            reuse = &*busy;
            chosen = name;
        }
    }
    if (chosen.empty()) {
        error = "light_pulse_no_light_found";
        return false;
    }
    const auto light = findLight(scene, chosen);
    if (!light) {
        error = "light_pulse_light_not_found: " + chosen;
        return false;
    }
    nlohmann::json params{{"light", chosen}};
    nlohmann::json position;
    if (!resolvePosition(action, event, position, error)) {
        return false;
    }
    if (!position.is_null()) {
        params["position"] = std::move(position);
    }
    if (action.contains("color")) {
        params["color"] = action["color"];
    }
    Pulse pulse;
    pulse.light = chosen;
    pulse.peak = action["intensity"].get<float>();
    pulse.duration_s = action["duration_s"].get<float>();
    pulse.falloff = action.value("falloff", 2.0f);
    pulse.serial = s.next_serial++;
    const auto existing = std::find_if(s.pulses.begin(), s.pulses.end(),
                                       [&](const Pulse &p) { return p.light == chosen; });
    if (existing != s.pulses.end()) {
        pulse.rest = existing->rest; // a reused light keeps its true resting intensity
        s.pulses.erase(existing);
    } else {
        pulse.rest = light->intensity;
    }
    if (s.pulses.size() >= kMaxPulses) {
        (void)setIntensity(scene, s.pulses.front().light, s.pulses.front().rest);
        s.pulses.erase(s.pulses.begin());
    }
    params["intensity"] = pulse.peak;
    if (!SimBridge::setLightParams(scene, params, error)) {
        return false;
    }
    s.pulses.push_back(std::move(pulse));
    return true;
}

void tickPulses(SceneData &scene, float dt) {
    State &s = state();
    if (s.pulses.empty() || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    const float step = (std::min)(dt, 0.25f);
    for (auto it = s.pulses.begin(); it != s.pulses.end();) {
        it->elapsed_s += step;
        const float t = std::clamp(it->elapsed_s / it->duration_s, 0.0f, 1.0f);
        const float weight = std::pow(1.0f - t, it->falloff);
        const float intensity = it->rest + (it->peak - it->rest) * weight;
        const bool alive = setIntensity(scene, it->light, t >= 1.0f ? it->rest : intensity);
        if (t >= 1.0f || !alive) {
            it = s.pulses.erase(it);
        } else {
            ++it;
        }
    }
}

bool validateEffectPlay(nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action, {"type", "preset", "position", "normal"}, error)) {
        return false;
    }
    if (!action.contains("preset") || !action["preset"].is_string() ||
        !validPresetName(action["preset"].get<std::string>())) {
        error = "effect_play_requires_preset";
        return false;
    }
    // "$position" / "$normal" mean the triggering event's own value (the default).
    const auto eventRef = [&](const char *key, const char *ref) {
        const auto it = action.find(key);
        return it != action.end() && it->is_string() && it->get_ref<const std::string &>() == ref;
    };
    if (action.contains("position") && !eventRef("position", "$position") &&
        !jsonVector(action["position"], 3, -1e6, 1e6)) {
        error = "effect_play_invalid_position";
        return false;
    }
    if (action.contains("normal") && !eventRef("normal", "$normal") &&
        !jsonVector(action["normal"], 3, -1e6, 1e6)) {
        error = "effect_play_invalid_normal";
        return false;
    }
    return true; // the preset may be authored after the rule; checked when played
}

} // namespace

#include "VfxActors.inl"

const nlohmann::json &authoredEffects() { return state().authored; }

bool setAuthoredEffects(const nlohmann::json &effects, std::string &error) {
    if (effects.is_null()) {
        if (!VfxActors::refresh(nlohmann::json::object(), error)) {
            return false;
        }
        state().authored = nlohmann::json::object();
        return true;
    }
    if (!effects.is_object() || effects.size() > kMaxPresets) {
        error = "effects_must_be_object_of_presets";
        return false;
    }
    nlohmann::json staged = nlohmann::json::object();
    for (auto it = effects.begin(); it != effects.end(); ++it) {
        const std::string &name = it.key();
        if (!validPresetName(name)) {
            error = "invalid_effect_preset_name: " + name;
            return false;
        }
        const auto &preset = it.value();
        if (!preset.is_object() || !preset.contains("actions") ||
            !preset["actions"].is_array() || preset["actions"].empty() ||
            preset["actions"].size() > kMaxActionsPerPreset) {
            error = "effect_preset_requires_actions: " + name;
            return false;
        }
        for (auto field = preset.begin(); field != preset.end(); ++field) {
            if (field.key() != "actions" && field.key() != "description") {
                error = "unknown_effect_preset_field: " + name + "." + field.key();
                return false;
            }
        }
        nlohmann::json validated = preset;
        for (auto &action : validated["actions"]) {
            if (!action.is_object() || !action.contains("type") || !action["type"].is_string()) {
                error = "effect_action_requires_type: " + name;
                return false;
            }
            const std::string type = action["type"].get<std::string>();
            if (type == "effect.play") {
                error = "effect_preset_cannot_play_effect: " + name;
                return false;
            }
            const ActionSpec *spec = registry().findAction(type);
            if (!spec) {
                error = "unknown_effect_action: " + name + ": " + type;
                return false;
            }
            std::string action_error;
            if (!spec->validate(action, action_error)) {
                error = "invalid_effect_action: " + name + ": " + type + ": " + action_error;
                return false;
            }
        }
        staged[name] = std::move(validated);
    }
    if (!VfxActors::refresh(staged, error)) {
        return false;
    }
    state().authored = std::move(staged);
    return true;
}

bool playEffect(SceneData &scene, const std::string &preset, const Event &event,
                std::string &error) {
    State &s = state();
    const auto found = s.authored.find(preset);
    if (found == s.authored.end()) {
        error = "unknown_effect_preset: " + preset;
        return false;
    }
    if (s.depth >= kMaxEffectDepth) {
        error = "effect_nesting_refused: " + preset;
        return false;
    }
    ++s.depth;
    bool ok = true;
    for (const auto &action : (*found)["actions"]) {
        const std::string type = action["type"].get<std::string>();
        const ActionSpec *spec = registry().findAction(type);
        if (!spec || !registry().isModuleEnabled(spec->module)) {
            error = "effect_action_unavailable: " + preset + ": " + type;
            ok = false;
            break;
        }
        RuleAction command{action, event};
        ActionContext context{scene, command, [](std::string_view, double) {}};
        std::string action_error;
        if (!spec->execute(context, action_error)) {
            error = "effect_action_failed: " + preset + ": " + type + ": " + action_error;
            ok = false;
            break;
        }
    }
    --s.depth;
    if (ok) {
        ++s.played;
    }
    return ok;
}

nlohmann::json effectsStatus() {
    const State &s = state();
    nlohmann::json presets = nlohmann::json::array();
    for (auto it = s.authored.begin(); it != s.authored.end(); ++it) {
        presets.push_back(it.key());
    }
    nlohmann::json pulses = nlohmann::json::array();
    for (const auto &p : s.pulses) {
        pulses.push_back({{"light", p.light},
                          {"remaining_s", (std::max)(0.0f, p.duration_s - p.elapsed_s)},
                          {"peak", p.peak},
                          {"rest", p.rest}});
    }
    return {{"presets", std::move(presets)}, {"active_pulses", std::move(pulses)},
            {"played", s.played}, {"vfx", TransientVfx::status()}};
}

void stopAllEffectPulses(SceneData &scene) {
    TransientVfx::stop();
    State &s = state();
    for (const auto &pulse : s.pulses) {
        (void)setIntensity(scene, pulse.light, pulse.rest);
    }
    s.pulses.clear();
}

void registerEffectsGameModule(ModuleRegistry &registry) {
    TransientVfx::registerAction(registry);
    std::string error;
    ActionSpec play;
    play.type = "effect.play";
    play.module = kModule;
    play.validate = validateEffectPlay;
    play.execute = [](ActionContext &context, std::string &error) {
        const auto &a = context.command.action;
        Event event = context.command.event;
        if (a.contains("position") && a["position"].is_array()) {
            for (int i = 0; i < 3; ++i) {
                event.position[i] = a["position"][i].get<float>();
            }
        }
        if (a.contains("normal") && a["normal"].is_array()) {
            for (int i = 0; i < 3; ++i) {
                event.normal[i] = a["normal"][i].get<float>();
            }
        }
        return playEffect(context.scene, a["preset"].get<std::string>(), event, error);
    };
    ActionSpec pulse;
    pulse.type = "light.pulse";
    pulse.module = kModule;
    pulse.validate = validateLightPulse;
    pulse.execute = [](ActionContext &context, std::string &error) {
        return executeLightPulse(context.scene, context.command.action, context.command.event,
                                 error);
    };
    for (ActionSpec *spec : {&play, &pulse}) {
        if (!registry.registerAction(std::move(*spec), error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Effects";
    hooks.description = "Named effect presets (reusable action lists) and pooled light pulses.";
    hooks.optional = false; // generic engine capability, available to every project
    hooks.live_tick = [](SceneData &scene, float dt) {
        tickPulses(scene, dt);
        TransientVfx::tick(scene, dt);
    };
    hooks.playtest_start = [](SceneData &) {
        TransientVfx::stop(true);
        TransientVfx::actorClock(true);
    };
    hooks.design_save = [](const std::string &, const std::string &) -> nlohmann::json {
        const auto &effects = authoredEffects();
        nlohmann::json fragment;
        if (!effects.empty()) {
            fragment["effects"] = effects;
        }
        VfxActors::save(fragment);
        return fragment;
    };
    hooks.design_apply = [](SceneData &scene, const nlohmann::json &design,
                            const std::function<void(const std::string &)> &note) {
        stopAllEffectPulses(scene);
        VfxActors::reset();
        std::string apply_error;
        const auto it = design.find("effects");
        if (!setAuthoredEffects(it == design.end() ? nlohmann::json(nullptr) : *it,
                                apply_error)) {
            state().authored = nlohmann::json::object();
            note("effects: " + apply_error);
        }
        apply_error.clear();
        VfxActors::load(design, apply_error);
        if (!apply_error.empty()) {
            note("vfx_actors: " + apply_error);
        }
    };
    hooks.design_reset = [](bool) {
        VfxActors::reset();
        TransientVfx::stop();
        state().authored = nlohmann::json::object();
        state().pulses.clear(); // the scene is being replaced; nothing to restore
    };
    hooks.playtest_stop = [](SceneData &scene) {
        stopAllEffectPulses(scene);
        TransientVfx::actorClock(false);
    };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
