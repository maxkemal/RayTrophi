#include "Game/GameModule.h"
#include "Game/GameScript.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameDesign.h"
#include "Game/GameFlow.h"
#include "GameDoors.h"
#include "Game/GameRules.h"
#include "Game/GameRulesV2.h"
#include "Game/GameSession.h"
#include "Game/GameSimBridge.h"
#include "Game/HudCanvas.h"
#include "Game/ModuleInspector.h"
#include "Matrix4x4.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <vector>

namespace Game {

namespace {

using InspectorJson = nlohmann::json;

std::map<std::string, ModuleInspector> &inspectors() {
    static std::map<std::string, ModuleInspector> registered;
    return registered;
}

bool readInspector(const ModuleInspector &inspector, const SceneData &scene,
                   InspectorJson &values, std::string &error) {
    if (!inspector.read(scene, values, error)) {
        return false;
    }
    for (const auto &field : inspector.fields) {
        if (!values.is_object() || !values.contains(field.id) || !values[field.id].is_boolean()) {
            error = "module did not provide its Inspector field: " + field.id;
            return false;
        }
    }
    return true;
}

} // namespace

bool registerModuleInspector(ModuleInspector inspector, std::string &error) {
    if (inspector.id.empty() || inspector.label.empty() || inspector.fields.empty() ||
        !inspector.read || !inspector.apply) {
        error = "invalid module Inspector registration";
        return false;
    }
    std::set<std::string> ids;
    for (const auto &field : inspector.fields) {
        if (field.id.empty() || field.label.empty() || !ids.insert(field.id).second) {
            error = "invalid or duplicate module Inspector field: " + field.id;
            return false;
        }
    }
    const auto id = inspector.id;
    if (!inspectors().try_emplace(id, std::move(inspector)).second) {
        error = "duplicate module Inspector: " + id;
        return false;
    }
    return true;
}

InspectorJson moduleInspectorStatus(const SceneData &scene) {
    const auto &modules_registry = registry();
    auto modules = InspectorJson::array();
    for (const auto &[id, inspector] : inspectors()) {
        if (!modules_registry.isModuleEnabled(id)) {
            continue;
        }
        auto fields = InspectorJson::array();
        for (const auto &field : inspector.fields) {
            fields.push_back({{"id", field.id}, {"type", "boolean"}, {"label", field.label},
                              {"description", field.description}});
        }
        InspectorJson values = InspectorJson::object();
        std::string message;
        const bool available = readInspector(inspector, scene, values, message);
        modules.push_back({{"id", id}, {"label", inspector.label}, {"fields", std::move(fields)},
                           {"available", available}, {"message", message},
                           {"values", available ? std::move(values) : InspectorJson::object()}});
    }
    return {{"modules", std::move(modules)}};
}

bool editModuleInspector(SceneData &scene, const std::string &module, const InspectorJson &patch,
                         InspectorJson &before, InspectorJson &after, std::string &error) {
    const bool enabled = registry().isModuleEnabled(module);
    const auto found = inspectors().find(module);
    if (found == inspectors().end() || !enabled) {
        error = "Inspector unavailable for module: " + module;
        return false;
    }
    if (!patch.is_object() || patch.empty()) {
        error = "values must be a nonempty object";
        return false;
    }
    const auto &inspector = found->second;
    auto values = InspectorJson::object();
    if (!readInspector(inspector, scene, values, error)) {
        return false;
    }
    before = InspectorJson::object();
    after = InspectorJson::object();
    for (const auto &[id, proposed] : patch.items()) {
        const auto field = std::find_if(inspector.fields.begin(), inspector.fields.end(),
            [&id](const ModuleInspectorToggle &toggle) { return toggle.id == id; });
        if (field == inspector.fields.end()) {
            error = "unknown module Inspector field: " + id;
            return false;
        }
        if (!proposed.is_boolean()) {
            error = id + " must be a boolean";
            return false;
        }
        if (proposed != values[id]) {
            before[id] = values[id];
            after[id] = proposed;
        }
    }
    return after.empty() || inspector.apply(scene, after, error);
}

bool restoreModuleInspector(SceneData &scene, const std::string &module,
                            const InspectorJson &patch, std::string &error) {
    const auto found = inspectors().find(module);
    if (found == inspectors().end()) {
        error = "unregistered module Inspector: " + module;
        return false;
    }
    return found->second.apply(scene, patch, error);
}

bool ModuleRegistry::registerHooks(ModuleHooks hooks, std::string &error) {
    if (hooks.module.empty()) {
        error = "invalid_game_module_hooks";
        return false;
    }
    for (const auto &existing : hooks_) {
        if (existing.module == hooks.module) {
            error = "duplicate_game_module_hooks: " + hooks.module;
            return false;
        }
    }
    hooks_.push_back(std::move(hooks));
    return true;
}

bool ModuleRegistry::registerInteractionProvider(InteractionProvider provider,
                                                 std::string &error) {
    if (provider.kind.empty() || !provider.visit || !provider.activate) {
        error = "invalid_interaction_provider";
        return false;
    }
    for (const auto &existing : interaction_providers_) {
        if (existing.kind == provider.kind) {
            error = "duplicate_interaction_provider: " + provider.kind;
            return false;
        }
    }
    interaction_providers_.push_back(std::move(provider));
    return true;
}

const InteractionProvider *ModuleRegistry::findInteractionProvider(std::string_view kind) const {
    for (const auto &provider : interaction_providers_) {
        if (provider.kind == kind) {
            return &provider;
        }
    }
    return nullptr;
}

Vec3 constrainPlayerAnchor(const std::string &owner, const Vec3 &desired, float radius,
                           float height) {
    Vec3 floor = desired;
    for (const auto &hooks : registry().hooks()) {
        if (hooks.constrain_player_anchor && registry().isModuleEnabled(hooks.module)) {
            (void)hooks.constrain_player_anchor(owner, floor, radius, height);
        }
    }
    return floor;
}

void resetPlayerAnchors() {
    // Every module, enabled or not: history from a disabled module is stale too.
    for (const auto &hooks : registry().hooks()) {
        if (hooks.reset_player_anchors) {
            hooks.reset_player_anchors();
        }
    }
}

bool modulesSetupPending() {
    for (const auto &hooks : registry().hooks()) {
        if (!registry().isModuleEnabled(hooks.module)) {
            continue;
        }
        if (hooks.setup_pending && hooks.setup_pending()) {
            return true;
        }
    }
    return false;
}

std::string modulesSetupStatus() {
    std::string joined;
    for (const auto &hooks : registry().hooks()) {
        if (!registry().isModuleEnabled(hooks.module)) {
            continue;
        }
        if (!hooks.setup_status) {
            continue;
        }
        const std::string status = hooks.setup_status();
        if (status.empty()) {
            continue;
        }
        if (!joined.empty()) {
            joined += "; ";
        }
        joined += status;
    }
    return joined;
}

bool ModuleRegistry::registerAction(ActionSpec spec, std::string &error) {
    if (spec.type.empty() || !spec.validate || !spec.execute) {
        error = "invalid_game_action_spec: " + spec.type;
        return false;
    }
    if (actions_.count(spec.type)) {
        error = "duplicate_game_action: " + spec.type;
        return false;
    }
    const std::string key = spec.type;
    actions_.emplace(key, std::move(spec));
    return true;
}

bool ModuleRegistry::registerEventType(const std::string &type, const std::string &module,
                                       std::string &error) {
    if (type.empty()) {
        error = "invalid_game_event_type_registration";
        return false;
    }
    if (events_.count(type)) {
        error = "duplicate_game_event: " + type;
        return false;
    }
    events_.emplace(type, module);
    return true;
}

const ActionSpec *ModuleRegistry::findAction(std::string_view type) const {
    const auto it = actions_.find(type);
    return it == actions_.end() ? nullptr : &it->second;
}

bool ModuleRegistry::hasEventType(std::string_view type) const {
    return events_.find(type) != events_.end();
}

bool ModuleRegistry::isOptionalModule(std::string_view module) const {
    if (module == "game.core") {
        return false;
    }
    for (const auto &hooks : hooks_) {
        if (hooks.module == module) {
            return hooks.optional;
        }
    }
    return false;
}

bool ModuleRegistry::isModuleEnabled(std::string_view module) const {
    if (module == "game.core") {
        return true;
    }
    for (const auto &hooks : hooks_) {
        if (hooks.module == module) {
            if (!hooks.optional) {
                return true;
            }
            return enabled_modules_.find(module) != enabled_modules_.end();
        }
    }
    return enabled_modules_.find(module) != enabled_modules_.end();
}

bool ModuleRegistry::setModuleEnabled(std::string_view module, bool enabled, std::string &error) {
    const ModuleHooks *found = nullptr;
    for (const auto &hooks : hooks_) {
        if (hooks.module == module) {
            found = &hooks;
            break;
        }
    }
    if (!found) {
        error = "unknown_game_module: " + std::string(module);
        return false;
    }
    if (!found->optional) {
        if (!enabled) {
            error = "core_module_cannot_be_disabled: " + std::string(module);
            return false;
        }
        return true;
    }
    if (enabled) {
        enabled_modules_.insert(found->module);
    } else {
        enabled_modules_.erase(found->module);
    }
    return true;
}

void ModuleRegistry::resetEnabledModules() {
    enabled_modules_.clear();
}

std::vector<std::string> ModuleRegistry::enabledOptionalModules() const {
    return std::vector<std::string>(enabled_modules_.begin(), enabled_modules_.end());
}

bool ModuleRegistry::anyEnabledModulePrefersBoundedCamera() const {
    for (const auto &hooks : hooks_) {
        if (hooks.prefers_bounded_camera && isModuleEnabled(hooks.module)) {
            return true;
        }
    }
    return false;
}

void ModuleRegistry::autoEnableFromDesign(const nlohmann::json &design) {
    if (!design.is_object()) {
        return;
    }
    if (design.contains("enabled_modules") && design["enabled_modules"].is_array()) {
        for (const auto &item : design["enabled_modules"]) {
            if (item.is_string()) {
                const auto name = item.get<std::string>();
                if (isOptionalModule(name)) {
                    enabled_modules_.insert(name);
                }
            }
        }
    }
    for (const auto &hooks : hooks_) {
        if (!hooks.optional) {
            continue;
        }
        for (const auto &key : hooks.auto_enable_design_keys) {
            if (design.contains(key) && !design[key].is_null()) {
                enabled_modules_.insert(hooks.module);
                break;
            }
        }
    }
}

nlohmann::json ModuleRegistry::describe() const {
    std::set<std::string> modules;
    auto action_list = nlohmann::json::array();
    for (const auto &entry : actions_) {
        modules.insert(entry.second.module);
        // Explicit object: a two-element braced list also matches
        // push_back(object_t::value_type), whose C++23 pair-like check
        // instantiates std::tuple_size<json> on MSVC 14.44 (C2027).
        nlohmann::json item = nlohmann::json::object();
        item["type"] = entry.first;
        item["module"] = entry.second.module;
        action_list.push_back(std::move(item));
    }
    auto event_list = nlohmann::json::array();
    for (const auto &entry : events_) {
        modules.insert(entry.second);
        nlohmann::json item = nlohmann::json::object();
        item["type"] = entry.first;
        item["module"] = entry.second;
        event_list.push_back(std::move(item));
    }
    nlohmann::json result;
    result["modules"] = nlohmann::json::array();
    for (const auto &module : modules) {
        result["modules"].push_back(module);
    }
    result["actions"] = std::move(action_list);
    result["events"] = std::move(event_list);
    auto hook_list = nlohmann::json::array();
    for (const auto &hooks : hooks_) {
        auto phases = nlohmann::json::array();
        const auto add = [&phases](const char *name, bool present) {
            if (present) {
                phases.push_back(name);
            }
        };
        add("before_project_open", static_cast<bool>(hooks.before_project_open));
        add("after_project_open", static_cast<bool>(hooks.after_project_open));
        add("setup_pending", static_cast<bool>(hooks.setup_pending));
        add("setup_status", static_cast<bool>(hooks.setup_status));
        add("reconcile", static_cast<bool>(hooks.reconcile));
        add("apply_setup", static_cast<bool>(hooks.apply_setup));
        add("live_tick", static_cast<bool>(hooks.live_tick));
        add("surface_tick", static_cast<bool>(hooks.surface_tick));
        add("frame_end", static_cast<bool>(hooks.frame_end));
        add("publish", static_cast<bool>(hooks.publish));
        add("draw_runtime_overlay", static_cast<bool>(hooks.draw_runtime_overlay));
        add("sample_metrics", static_cast<bool>(hooks.sample_metrics));
        add("on_event", static_cast<bool>(hooks.on_event));
        add("route_input", static_cast<bool>(hooks.route_input));
        add("flush_input", static_cast<bool>(hooks.flush_input));
        add("cancel_input", static_cast<bool>(hooks.cancel_input));
        add("input_captured", static_cast<bool>(hooks.input_captured));
        add("attendant_reset", static_cast<bool>(hooks.attendant_reset));
        add("settings_ready", static_cast<bool>(hooks.settings_ready));
        add("settings_values", static_cast<bool>(hooks.settings_values));
        add("settings_limits", static_cast<bool>(hooks.settings_limits));
        add("settings_validate", static_cast<bool>(hooks.settings_validate));
        add("settings_apply", static_cast<bool>(hooks.settings_apply));
        add("settings_preset", static_cast<bool>(hooks.settings_preset));
        add("playtest_can_start", static_cast<bool>(hooks.playtest_can_start));
        add("playtest_start", static_cast<bool>(hooks.playtest_start));
        add("playtest_stop", static_cast<bool>(hooks.playtest_stop));
        add("playtest_status", static_cast<bool>(hooks.playtest_status));
        add("session_command", static_cast<bool>(hooks.session_command));
        add("operator_command", static_cast<bool>(hooks.operator_command));
        add("operator_status", static_cast<bool>(hooks.operator_status));
        add("constrain_player_anchor", static_cast<bool>(hooks.constrain_player_anchor));
        add("reset_player_anchors", static_cast<bool>(hooks.reset_player_anchors));
        auto settings_actions = nlohmann::json::array();
        for (const auto &action : hooks.settings_actions) {
            settings_actions.push_back(action.first);
        }
        hook_list.push_back({{"module", hooks.module},
                             {"phases", std::move(phases)},
                             {"settings_actions", std::move(settings_actions)},
                             {"operator_prefix", hooks.operator_prefix},
                             {"operator_status_key", hooks.operator_status_key}});
    }
    result["hooks"] = std::move(hook_list);
    auto provider_list = nlohmann::json::array();
    for (const auto &provider : interaction_providers_) {
        provider_list.push_back({{"kind", provider.kind},
                                 {"module", provider.module},
                                 {"reach_animation", provider.reach_animation}});
    }
    result["interaction_providers"] = std::move(provider_list);
    auto enabled_list = nlohmann::json::array();
    for (const auto &mod : enabled_modules_) {
        enabled_list.push_back(mod);
    }
    result["enabled_modules"] = std::move(enabled_list);
    auto catalog = nlohmann::json::array();
    for (const auto &hooks : hooks_) {
        auto auto_keys = nlohmann::json::array();
        for (const auto &key : hooks.auto_enable_design_keys) {
            auto_keys.push_back(key);
        }
        catalog.push_back({{"id", hooks.module},
                           {"display_name",
                            hooks.display_name.empty() ? hooks.module : hooks.display_name},
                           {"description", hooks.description},
                           {"optional", hooks.optional},
                           {"enabled", isModuleEnabled(hooks.module)},
                           {"auto_enable_design_keys", std::move(auto_keys)}});
    }
    result["catalog"] = std::move(catalog);
    return result;
}

ModuleRegistry &registry() {
    struct Holder {
        ModuleRegistry value;
        Holder() {
            // Registration failures are composition bugs (duplicate names); the
            // registrars log each one loudly through their own error channel.
            registerCoreGameModule(value);
            registerAppGameModules(value);
        }
    };
    static Holder holder;
    return holder.value;
}

namespace {
bool registerAll(ModuleRegistry &registry, const char *module,
                 std::initializer_list<const char *> events, std::vector<ActionSpec> actions) {
    bool ok = true;
    std::string error;
    for (const char *type : events) {
        if (!registry.registerEventType(type, module, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + module + ": " + error);
            ok = false;
        }
    }
    for (auto &spec : actions) {
        if (!registry.registerAction(std::move(spec), error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + module + ": " + error);
            ok = false;
        }
    }
    return ok;
}
} // namespace

// Defined in GameCoreActionsWorld.cpp (kept out of this file for size).
void registerCoreWorldActions(const char *module, std::vector<ActionSpec> &actions);

void registerCoreGameModule(ModuleRegistry &registry) {
    static constexpr const char *kModule = "game.core";

    const auto validate_audio = [](bool cue) {
        return [cue](nlohmann::json &action, std::string &error) {
            if (!jsonOnlyKeys(action,
                              cue ? std::initializer_list<std::string_view>{"type", "id", "gain",
                                                                            "pitch"}
                                  : std::initializer_list<std::string_view>{"type", "id"},
                              error)) {
                return false;
            }
            if (!action.contains("id") || !action["id"].is_string() ||
                action["id"].get<std::string>().empty()) {
                error = "audio_action_requires_id";
                return false;
            }
            if (cue && ((action.contains("gain") && !jsonScalar(action["gain"], 0, 4)) ||
                        (action.contains("pitch") && !jsonScalar(action["pitch"], .25, 4)))) {
                error = "invalid_audio_cue_gain_or_pitch";
                return false;
            }
            return true;
        };
    };

    const auto execute_audio = [](bool cue) {
        return [cue](ActionContext &context, std::string &error) {
            const auto &action = context.command.action;
            try {
                if (!context.scene.audio) {
                    error = "audio_service_unavailable";
                    return false;
                }
                const auto &point = context.command.event.position;
                const auto result = cue
                    ? context.scene.audio->invoke("cue_play", {
                          {"id", action["id"]}, {"position", {point[0], point[1], point[2]}},
                          {"gain", action.value("gain", 1.f)}, {"pitch", action.value("pitch", 1.f)}})
                    : context.scene.audio->invoke("play", {{"id", action["id"]}});
                if (result.contains("__error") || result.contains("error")) {
                    error = result.dump();
                    return false;
                }
                if (cue && !result.value("played", false)) {
                    error = result.value("reason", std::string("game_audio_cue_not_played"));
                    return false;
                }
                return true;
            } catch (const std::exception &exception) {
                error = exception.what();
                return false;
            }
        };
    };

    std::vector<ActionSpec> actions;
    actions.push_back({"audio.play", kModule, validate_audio(false), execute_audio(false)});
    actions.push_back({"audio.cue", kModule, validate_audio(true), execute_audio(true)});

    auto resolveEntity = [](const ActionContext &context, const std::string &raw) -> std::string {
        return raw == "$target" ? context.command.event.target
               : raw == "$other" ? context.command.event.other
                                 : raw;
    };

    // --- Blackboard variable actions ---
    actions.push_back(
        {"var.set", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "scope", "name", "value"}, error)) {
                 return false;
             }
             const std::string scope = action.value("scope", std::string("scene"));
             if (!Blackboard::isValidScope(scope)) {
                 error = "invalid_blackboard_scope: " + scope;
                 return false;
             }
             if (!action.contains("name") || !action["name"].is_string() ||
                 !Blackboard::isValidName(action["name"].get_ref<const std::string &>())) {
                 error = "var_set_requires_valid_name";
                 return false;
             }
             if (!action.contains("value")) {
                 error = "var_set_requires_value";
                 return false;
             }
             BlackboardValue parsed;
             return Blackboard::valueFromJson(action["value"], parsed, error);
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string scope = a.value("scope", std::string("scene"));
             const auto &name = a["name"].get_ref<const std::string &>();
             return blackboard().setJson(scope, name, a["value"], error);
         }});

    actions.push_back(
        {"var.add", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "scope", "name", "delta"}, error)) {
                 return false;
             }
             const std::string scope = action.value("scope", std::string("scene"));
             if (!Blackboard::isValidScope(scope)) {
                 error = "invalid_blackboard_scope: " + scope;
                 return false;
             }
             if (!action.contains("name") || !action["name"].is_string() ||
                 !Blackboard::isValidName(action["name"].get_ref<const std::string &>())) {
                 error = "var_add_requires_valid_name";
                 return false;
             }
             if (!action.contains("delta") || !jsonScalar(action["delta"], -1e12, 1e12)) {
                 error = "var_add_requires_finite_delta";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string scope = a.value("scope", std::string("scene"));
             const auto &name = a["name"].get_ref<const std::string &>();
             return blackboard().add(scope, name, a["delta"].get<double>(), error);
         }});

    actions.push_back(
        {"var.toggle", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "scope", "name"}, error)) {
                 return false;
             }
             const std::string scope = action.value("scope", std::string("scene"));
             if (!Blackboard::isValidScope(scope)) {
                 error = "invalid_blackboard_scope: " + scope;
                 return false;
             }
             if (!action.contains("name") || !action["name"].is_string() ||
                 !Blackboard::isValidName(action["name"].get_ref<const std::string &>())) {
                 error = "var_toggle_requires_valid_name";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string scope = a.value("scope", std::string("scene"));
             const auto &name = a["name"].get_ref<const std::string &>();
             return blackboard().toggle(scope, name, error);
         }});

    // --- Timer actions ---
    actions.push_back(
        {"timer.start", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "id", "duration_s", "repeat", "event_type",
                                        "target"},
                               error)) {
                 return false;
             }
             if (!action.contains("id") || !action["id"].is_string() ||
                 !Blackboard::isValidName(action["id"].get_ref<const std::string &>())) {
                 error = "timer_start_requires_valid_id";
                 return false;
             }
             if (!action.contains("duration_s") || !jsonScalar(action["duration_s"], 0.001, 86400)) {
                 error = "timer_start_requires_duration_s";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             return blackboard().startTimer(
                 a["id"].get<std::string>(), a["duration_s"].get<double>(),
                 a.value("repeat", false), a.value("event_type", std::string("timer.fired")),
                 a.value("target", std::string()), error);
         }});

    actions.push_back(
        {"timer.stop", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "id"}, error)) {
                 return false;
             }
             if (!action.contains("id") || !action["id"].is_string() ||
                 action["id"].get<std::string>().empty()) {
                 error = "timer_stop_requires_id";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &) {
             blackboard().stopTimer(context.command.action["id"].get_ref<const std::string &>());
             return true;
         }});

    // --- Entity / flat-mesh actions ---
    actions.push_back(
        {"entity.set_visible", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "visible"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 action["entity"].get<std::string>().empty() || !action.contains("visible") ||
                 !action["visible"].is_boolean()) {
                 error = "entity_set_visible_requires_entity_and_visible";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             auto *mesh = context.scene.getFlatNodeMesh(ent);
             if (!mesh) {
                 error = "entity_not_found: " + ent;
                 return false;
             }
             mesh->visible = a["visible"].get<bool>();
             g_gpu_refit_pending = true;
             return true;
         }});

    actions.push_back(
        {"entity.move", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "position", "delta"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 action["entity"].get<std::string>().empty()) {
                 error = "entity_move_requires_entity";
                 return false;
             }
             const bool has_pos = action.contains("position");
             const bool has_delta = action.contains("delta");
             if (has_pos == has_delta) {
                 error = "entity_move_requires_position_or_delta";
                 return false;
             }
             const auto &vec = has_pos ? action["position"] : action["delta"];
             if (!jsonVector(vec, 3, -1e6, 1e6)) {
                 error = "entity_move_requires_vec3";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             auto *mesh = context.scene.getFlatNodeMesh(ent);
             if (!mesh || !mesh->transform) {
                 error = "entity_transform_not_found: " + ent;
                 return false;
             }
             // Both modes work in WORLD space: final = current * base, so a
             // world move is a pre-multiplied translation on `current`.
             const Matrix4x4 &world = mesh->transform->getFinal();
             Vec3 target(world.m[0][3], world.m[1][3], world.m[2][3]);
             if (a.contains("position")) {
                 const auto &p = a["position"];
                 target = Vec3(p[0].get<float>(), p[1].get<float>(), p[2].get<float>());
             } else {
                 const auto &d = a["delta"];
                 target = target + Vec3(d[0].get<float>(), d[1].get<float>(), d[2].get<float>());
             }
             Matrix4x4 desired = mesh->transform->current * mesh->transform->base;
             desired.m[0][3] = target.x;
             desired.m[1][3] = target.y;
             desired.m[2][3] = target.z;
             mesh->transform->setCurrent(desired * mesh->transform->base.inverse());
             g_gpu_refit_pending = true;
             return true;
         }});

    actions.push_back(
        {"entity.damage", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "amount"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 !action.contains("amount") || !jsonScalar(action["amount"], 0, 1e9)) {
                 error = "entity_damage_requires_entity_and_amount";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             std::vector<Event> emitted;
             if (!components().applyDamage(ent, a["amount"].get<float>(),
                                           context.command.event.time_s, emitted, error)) {
                 return false;
             }
             for (auto &ev : emitted) {
                 postEvent(std::move(ev));
             }
             return true;
         }});

    actions.push_back(
        {"entity.heal", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "amount"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 !action.contains("amount") || !jsonScalar(action["amount"], 0, 1e9)) {
                 error = "entity_heal_requires_entity_and_amount";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             return components().heal(ent, a["amount"].get<float>(), error);
         }});

    actions.push_back(
        {"entity.tag_add", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "tag"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 !action.contains("tag") || !action["tag"].is_string() ||
                 action["tag"].get<std::string>().empty()) {
                 error = "entity_tag_add_requires_entity_and_tag";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             return components().addTag(ent, a["tag"].get<std::string>(), error);
         }});

    actions.push_back(
        {"entity.tag_remove", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "tag"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 !action.contains("tag") || !action["tag"].is_string() ||
                 action["tag"].get<std::string>().empty()) {
                 error = "entity_tag_remove_requires_entity_and_tag";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             components().removeTag(ent, a["tag"].get_ref<const std::string &>());
             return true;
         }});

    // --- HUD & generic game flow actions ---
    actions.push_back(
        {"hud.toast", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "text", "duration_s"}, error)) {
                 return false;
             }
             if (!action.contains("text") || !action["text"].is_string() ||
                 action["text"].get<std::string>().empty()) {
                 error = "hud_toast_requires_text";
                 return false;
             }
             if (action.contains("duration_s") && !jsonScalar(action["duration_s"], 0.1, 60.0)) {
                 error = "hud_toast_invalid_duration_s";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             std::string formatted;
             blackboard().formatTemplate(a["text"].get_ref<const std::string &>(), formatted);
             if (!blackboard().set("scene", "hud.last_toast", formatted, error)) {
                 return false;
             }
             const double duration = a.value("duration_s", 3.0);
             (void)blackboard().set("scene", "hud.last_toast_duration_s", duration, error);
             hudCanvas().pushToast(formatted, duration);
             Event ev;
             ev.type = "hud.toast";
             ev.target = formatted;
             ev.value = static_cast<float>(duration);
             ev.time_s = context.command.event.time_s;
             postEvent(std::move(ev));
             return true;
         }});

    actions.push_back(
        {"game.state", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "state"}, error)) {
                 return false;
             }
             if (!action.contains("state") || !action["state"].is_string() ||
                 action["state"].get<std::string>().empty()) {
                 error = "game_state_requires_state";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const std::string next_state = context.command.action["state"].get<std::string>();
             if (!blackboard().set("scene", "game.state", next_state, error)) {
                 return false;
             }
             Event ev;
             ev.type = "session.state";
             ev.target = next_state;
             ev.time_s = context.command.event.time_s;
             postEvent(std::move(ev));
             return true;
         }});

    actions.push_back(
        {"game.win", kModule,
         [](nlohmann::json &action, std::string &error) {
             return jsonOnlyKeys(action, {"type", "reason"}, error);
         },
         [](ActionContext &context, std::string &error) {
             (void)blackboard().set("scene", "game.outcome", std::string("win"), error);
             Event ev;
             ev.type = "game.win";
             ev.target = context.command.action.value("reason", std::string("win"));
             ev.time_s = context.command.event.time_s;
             postEvent(std::move(ev));
             return true;
         }});

    actions.push_back(
        {"game.lose", kModule,
         [](nlohmann::json &action, std::string &error) {
             return jsonOnlyKeys(action, {"type", "reason"}, error);
         },
         [](ActionContext &context, std::string &error) {
             (void)blackboard().set("scene", "game.outcome", std::string("lose"), error);
             Event ev;
             ev.type = "game.lose";
             ev.target = context.command.action.value("reason", std::string("lose"));
             ev.time_s = context.command.event.time_s;
             postEvent(std::move(ev));
             return true;
         }});

    actions.push_back(
        {"physics.impulse", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "impulse"}, error)) {
                 return false;
             }
             if (!action.contains("entity") || !action["entity"].is_string() ||
                 action["entity"].get<std::string>().empty()) {
                 error = "physics_impulse_requires_entity";
                 return false;
             }
             if (!action.contains("impulse") || !jsonVector(action["impulse"], 3, -1e5, 1e5)) {
                 error = "physics_impulse_requires_vec3";
                 return false;
             }
             return true;
         },
         [resolveEntity](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string ent = resolveEntity(context, a["entity"].get<std::string>());
             const auto &v = a["impulse"];
             const Vec3 imp(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
             return SimBridge::applyPhysicsImpulse(context.scene, ent, imp, error);
         }});

    actions.push_back(
        {"light.set", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "index", "light", "intensity", "color", "visible",
                                        "cast_shadows"},
                               error)) {
                 return false;
             }
             if (!action.contains("index") && !action.contains("light")) {
                 error = "light_set_requires_index_or_light";
                 return false;
             }
             if (action.contains("intensity") && !jsonScalar(action["intensity"], 0.0, 1e6)) {
                 error = "light_set_invalid_intensity";
                 return false;
             }
             if (action.contains("color")) {
                 if (!jsonVector(action["color"], 3, 0.0, 100.0)) {
                     error = "light_set_invalid_color";
                     return false;
                 }
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             return SimBridge::setLightParams(context.scene, context.command.action, error);
         }});

    actions.push_back(
        {"game.restart", kModule,
         [](nlohmann::json &action, std::string &error) {
             return jsonOnlyKeys(action, {"type"}, error);
         },
         [](ActionContext &context, std::string &error) {
             rulesV2().resetRuntime();
             (void)blackboard().set("scene", "game.outcome", std::string(), error);
             Event ev;
             ev.type = "game.restart";
             ev.time_s = context.command.event.time_s;
             postEvent(std::move(ev));
             return true;
         }});

    registerCoreWorldActions(kModule, actions);

    InteractionProvider doors;
    doors.kind = "door";
    doors.module = kModule;
    doors.reach_animation = false;
    doors.visit = [](SceneData &scene,
                     const std::function<void(const InteractionCandidate &)> &visit) {
        detail::visitDoors(scene, visit);
    };
    doors.activate = [](SceneData &scene, const InteractionTarget &target) {
        return detail::activateDoor(scene, target);
    };
    std::string provider_error;
    if (!registry.registerInteractionProvider(std::move(doors), provider_error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + provider_error);
    }

    InteractionProvider interactables;
    interactables.kind = "interactable";
    interactables.module = kModule;
    interactables.reach_animation = false;
    interactables.visit = [](SceneData &scene,
                             const std::function<void(const InteractionCandidate &)> &visit) {
        components().visitInteractables(scene, visit);
    };
    interactables.activate = [](SceneData &scene, const InteractionTarget &target) {
        const double now = std::chrono::duration<double>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        return components().activateInteractable(scene, target, now);
    };
    provider_error.clear();
    if (!registry.registerInteractionProvider(std::move(interactables), provider_error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + provider_error);
    }

    // The generic game_design document (controller, interaction targets, audio
    // cues, session, variables, components, rules_v2). game.core registers first,
    // so it applies before any module's own sections.
    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Core Engine";
    hooks.description = "Core gameplay runtime, rules, components, HUD, and navigation";
    hooks.optional = false;
    hooks.setup_pending = [] { return gameDesignPending(); };
    hooks.setup_status = [] { return gameDesignStatus(); };
    hooks.reconcile = [](SceneData &scene) { return reconcileGameDesign(scene); };
    hooks.apply_setup = [](SceneData &scene) { tickGameDesign(scene); };
    hooks.on_event = [](const Event &event, std::vector<RuleAction> &actions) {
        trace().recordEvent(event);
        std::vector<Event> script_emitted;
        script().onEvent(event, script_emitted);
        for (auto &se : script_emitted) {
            postEvent(std::move(se));
        }
        if (rulesV2().empty()) {
            return;
        }
        std::string current_state;
        if (const auto state_var = blackboard().get("scene", "game.state")) {
            current_state = Blackboard::asString(*state_var);
        } else if (session().configured()) {
            current_state = session().snapshot().value("state", std::string());
        }
        rulesV2().evaluate(event, current_state, event.time_s, actions);
    };
    std::string hooks_error;
    if (!registry.registerHooks(std::move(hooks), hooks_error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + hooks_error);
    }

    registerAll(registry, kModule,
                {"gesture.stomp", "gesture.arms_up", "gesture.reach", "contact", "zone.enter",
                 "zone.exit", "goal.reached", "timer", "session.state", "interaction.door",
                 "interaction.use", "entity.damaged", "entity.died", "timer.fired", "game.win",
                 "input.pressed", "input.released", "hud.started",
                 "game.lose", "game.restart", "hud.toast", "hazard.fire", "hazard.fire_exit", "fluid.submerged", "fluid.surfaced",
                 "structure.melted", "anim.footstep", "physics.impact", "scene.load_requested",
                 "npc.spotted", "npc.lost_target", "npc.reached"},
                std::move(actions));
}

} // namespace Game
