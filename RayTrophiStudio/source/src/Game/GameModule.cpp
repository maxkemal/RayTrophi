#include "Animation/PhysicalAnimation.h"
#include "Atmosphere/LensWeatherState.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "BreathingProfile.h"
#include "Camera.h"
#include "Game/GameModule.h"
#include "LightEmission.h"
#include "CameraSpot.h"
#include "Game/CameraShake.h"
#include "Game/GameBlackboard.h"
#include "Game/GameCombat.h"
#include "Game/GameComponents.h"
#include "Game/GameDesign.h"
#include "Game/GameEffects.h"
#include "Game/GameFlow.h"
#include "Game/GameHazards.h"
#include "Game/DynamicTextures.h"
#include "Game/GameHostRequests.h"
#include "Game/InputRecorder.h"
#include "Game/GameObjectives.h"
#include "Game/GamePools.h"
#include "Game/GameRules.h"
#include "Game/GameRulesV2.h"
#include "Game/GameScript.h"
#include "Game/GameSession.h"
#include "Game/GameSimBridge.h"
#include "Game/SurfaceQuery.h"
#include "FootstepMix.h"
#include "Game/GameStateMachine.h"
#include "Game/HudBriefing.h"
#include "Game/HudCanvas.h"
#include "Game/ModuleInspector.h"
#include "GameDoors.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    if (!values.is_object() || !values.contains(field.id) ||
        !values[field.id].is_boolean()) {
      error = "module did not provide its Inspector field: " + field.id;
      return false;
    }
  }
  return true;
}

bool vectorOrEventReference(const nlohmann::json &action, const char *key,
                            const char *reference) {
  if (!action.contains(key)) {
    return false;
  }
  const auto &value = action[key];
  return jsonVector(value, 3, -1e7, 1e7) ||
         (value.is_string() && value.get_ref<const std::string &>() == reference);
}

} // namespace

bool registerModuleInspector(ModuleInspector inspector, std::string &error) {
  if (inspector.id.empty() || inspector.label.empty() ||
      inspector.fields.empty() || !inspector.read || !inspector.apply) {
    error = "invalid module Inspector registration";
    return false;
  }
  std::set<std::string> ids;
  for (const auto &field : inspector.fields) {
    if (field.id.empty() || field.label.empty() ||
        !ids.insert(field.id).second) {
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
      fields.push_back({{"id", field.id},
                        {"type", "boolean"},
                        {"label", field.label},
                        {"description", field.description}});
    }
    InspectorJson values = InspectorJson::object();
    std::string message;
    const bool available = readInspector(inspector, scene, values, message);
    modules.push_back(
        {{"id", id},
         {"label", inspector.label},
         {"fields", std::move(fields)},
         {"available", available},
         {"message", message},
         {"values", available ? std::move(values) : InspectorJson::object()}});
  }
  return {{"modules", std::move(modules)}};
}

bool editModuleInspector(SceneData &scene, const std::string &module,
                         const InspectorJson &patch, InspectorJson &before,
                         InspectorJson &after, std::string &error) {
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
  for (const auto &item : patch.items()) {
    const std::string &id = item.key();
    const auto &proposed = item.value();
    const auto field = std::find_if(
        inspector.fields.begin(), inspector.fields.end(),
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

const InteractionProvider *
ModuleRegistry::findInteractionProvider(std::string_view kind) const {
  for (const auto &provider : interaction_providers_) {
    if (provider.kind == kind) {
      return &provider;
    }
  }
  return nullptr;
}

Vec3 constrainPlayerAnchor(const std::string &owner, const Vec3 &desired,
                           float radius, float height) {
  Vec3 floor = desired;
  for (const auto &hooks : registry().hooks()) {
    if (hooks.constrain_player_anchor &&
        registry().isModuleEnabled(hooks.module)) {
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

bool ModuleRegistry::registerEventType(const std::string &type,
                                       const std::string &module,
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

bool ModuleRegistry::setModuleEnabled(std::string_view module, bool enabled,
                                      std::string &error) {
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

void ModuleRegistry::resetEnabledModules() { enabled_modules_.clear(); }

std::vector<std::string> ModuleRegistry::enabledOptionalModules() const {
  return std::vector<std::string>(enabled_modules_.begin(),
                                  enabled_modules_.end());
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
  if (design.contains("enabled_modules") &&
      design["enabled_modules"].is_array()) {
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
    add("constrain_player_anchor",
        static_cast<bool>(hooks.constrain_player_anchor));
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
    catalog.push_back(
        {{"id", hooks.module},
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
      registerEffectsGameModule(value);
      registerCombatGameModule(value);
      registerHazardsGameModule(value);
      registerDynamicTextures(value);
      registerInputRecorderGameModule(value);
      registerGameStateModule(value);
      registerObjectivesGameModule(value);
      registerPoolsGameModule(value);
      registerAppGameModules(value);
    }
  };
  static Holder holder;
  return holder.value;
}

namespace {
bool registerAll(ModuleRegistry &registry, const char *module,
                 std::initializer_list<const char *> events,
                 std::vector<ActionSpec> actions) {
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

namespace {
constexpr size_t kMaxPendingHostRequests = 8;
std::vector<HostRequest> &pendingHostRequests() {
  static std::vector<HostRequest> pending;
  return pending;
}
unsigned long long g_host_requests_posted = 0;
} // namespace

void postHostRequest(HostRequest request) {
  auto &pending = pendingHostRequests();
  // Bounded: a host that never drains (Studio playtest) must not grow it.
  if (pending.size() >= kMaxPendingHostRequests) {
    pending.erase(pending.begin());
  }
  pending.push_back(std::move(request));
  ++g_host_requests_posted;
}

std::vector<HostRequest> drainHostRequests() {
  std::vector<HostRequest> out;
  out.swap(pendingHostRequests());
  return out;
}

unsigned long long hostRequestsPosted() { return g_host_requests_posted; }

// Defined in GameCoreActionsWorld.cpp (kept out of this file for size).
void registerCoreWorldActions(const char *module,
                              std::vector<ActionSpec> &actions);

void registerCoreGameModule(ModuleRegistry &registry) {
  static constexpr const char *kModule = "game.core";

  const auto validate_audio = [](bool cue) {
    return [cue](nlohmann::json &action, std::string &error) {
      if (!jsonOnlyKeys(
              action,
              cue ? std::initializer_list<std::string_view>{"type", "id",
                                                            "gain", "pitch", "surface_cues",
                                                            "npc_gain", "min_distance",
                                                            "max_distance", "rolloff"}
                  : std::initializer_list<std::string_view>{"type", "id"},
              error)) {
        return false;
      }
      if (!action.contains("id") || !action["id"].is_string() ||
          action["id"].get<std::string>().empty()) {
        error = "audio_action_requires_id";
        return false;
      }
      if (cue &&
          ((action.contains("gain") && !jsonScalar(action["gain"], 0, 4)) ||
           (action.contains("npc_gain") && !jsonScalar(action["npc_gain"], 0, 4)) ||
           (action.contains("pitch") &&
            !jsonScalar(action["pitch"], .25, 4)) ||
           (action.contains("min_distance") &&
            !jsonScalar(action["min_distance"], .1, 200)) ||
           (action.contains("max_distance") &&
            !jsonScalar(action["max_distance"], 1, 500)) ||
           (action.contains("rolloff") &&
            !jsonScalar(action["rolloff"], 0, 10)))) {
        error = "invalid_audio_cue_parameters";
        return false;
      }
      return !cue || validateSurfaceCues(action, error);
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
        const auto& event = context.command.event;
        const auto& point = event.position;
        auto id = action.at("id").get<std::string>();
        float gain = action.value("gain", 1.f);
        float pitch = action.value("pitch", 1.f);
        if (cue && event.type == "character.breath") {
            const float effort = std::clamp(event.value, 0.f, 1.f);
            const auto air = atmosphere::sampleAmbient(Vec3(point[0], point[1], point[2]));
            const float celsius = air.temperature_k - atmosphere::kKelvinOffset;
            const float chill = std::clamp((8.f - celsius) / 25.f, 0.f, 1.f);
            const auto mix = Breath::effective().sample(effort, chill);
            if (mix.gain <= 0.f) {
                return true;
            }
            gain = (std::min)(4.f, gain * mix.gain);
            pitch = std::clamp(pitch * mix.pitch, .25f, 4.f);
        }
        if (cue && action.contains("surface_cues")) {
            const bool npc = event.type == "npc.footstep";
            if (npc) {
                if (!context.scene.camera) {
                    return true;
                }
                const Vec3 at(point[0], point[1], point[2]);
                const Vec3 offset = at - context.scene.camera->lookfrom;
                gain *= FootstepMix::npcGain(offset.length_squared());
                if (gain <= 0.f) {
                    return true;
                }
            } else if (event.type == "character.footstep") {
                gain *= 0.56f;
            }
            if ((npc || event.type == "character.footstep") &&
                !FootstepMix::admit(event.target, runtimeClockSeconds(), event.value)) {
                return true;
            }
            const auto contact = queryContact(context.scene, point[0], point[1], point[2],
                                              event.target);
            selectSurfaceCue(contact, action, npc, event.value, id, gain, pitch);
        }
        nlohmann::json cue_args = {
            {"id", id},
            {"position", {point[0], point[1], point[2]}},
            {"gain", gain},
            {"pitch", pitch}};
        if (cue) {
          if (action.contains("min_distance")) {
            cue_args["min_distance"] = action["min_distance"];
          }
          if (action.contains("max_distance")) {
            cue_args["max_distance"] = action["max_distance"];
          }
          if (action.contains("rolloff")) {
            cue_args["rolloff"] = action["rolloff"];
          }
        }
        const auto result =
            cue ? context.scene.audio->invoke("cue_play", cue_args)
                : context.scene.audio->invoke("play", {{"id", action["id"]}});
        if (result.contains("__error") || result.contains("error")) {
          error = result.dump();
          return false;
        }
        if (cue && !result.value("played", false)) {
          error =
              result.value("reason", std::string("game_audio_cue_not_played"));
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
  actions.push_back(
      {"audio.play", kModule, validate_audio(false), execute_audio(false)});
  actions.push_back(
      {"audio.cue", kModule, validate_audio(true), execute_audio(true)});

  // camera.shake: engine camera effect, consumed by the camera owner (character
  // controller). value_scale > 0 multiplies the shake by event.value *
  // value_scale (clamped to 0..4), e.g. a landing shake that grows with the
  // fall speed.
  actions.push_back(
      {"camera.shake", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action,
                           {"type", "amplitude_m", "angle_deg", "duration_s",
                            "frequency_hz", "value_scale"},
                           error)) {
           return false;
         }
         const CameraShake::Params defaults;
         const struct {
           const char *key;
           double low, high, fallback;
         } fields[] = {{"amplitude_m", 0, 2, defaults.amplitude_m},
                       {"angle_deg", 0, 30, defaults.angle_deg},
                       {"duration_s", .01, 10, defaults.duration_s},
                       {"frequency_hz", .1, 60, defaults.frequency_hz},
                       {"value_scale", 0, 100, 0.0}};
         for (const auto &field : fields) {
           if (!action.contains(field.key)) {
             action[field.key] = field.fallback;
           } else if (!jsonScalar(action[field.key], field.low, field.high)) {
             error = std::string("invalid_camera_shake_") + field.key;
             return false;
           }
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         const auto &action = context.command.action;
         CameraShake::Params params;
         params.amplitude_m = action.value("amplitude_m", params.amplitude_m);
         params.angle_deg = action.value("angle_deg", params.angle_deg);
         params.duration_s = action.value("duration_s", params.duration_s);
         params.frequency_hz =
             action.value("frequency_hz", params.frequency_hz);
         const float value_scale = action.value("value_scale", 0.f);
         if (value_scale > 0.f) {
           const float k =
               std::clamp(context.command.event.value * value_scale, 0.f, 4.f);
           params.amplitude_m *= k;
           params.angle_deg *= k;
         }
         if (params.amplitude_m <= 0.f && params.angle_deg <= 0.f) {
           return true; // scaled to nothing: not an error
         }
         if (!CameraShake::trigger(params)) {
           error = "camera_shake_rejected";
           return false;
         }
         return true;
       }});

  // camera.hit_punch: directional camera flinch oriented from the event hit point
  // relative to the active camera basis (left/right roll+yaw, high/low pitch).
  actions.push_back(
      {"camera.hit_punch", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action,
                           {"type", "strength", "duration_s", "value_scale"},
                           error)) {
           return false;
         }
         const struct {
           const char *key;
           double low, high, fallback;
         } fields[] = {{"strength", 0.01, 4.0, 1.0},
                       {"duration_s", 0.04, 2.0, 0.28},
                       {"value_scale", 0.0, 1.0, 0.0}};
         for (const auto &field : fields) {
           if (!action.contains(field.key)) {
             action[field.key] = field.fallback;
           } else if (!jsonScalar(action[field.key], field.low, field.high)) {
             error = std::string("invalid_camera_hit_punch_") + field.key;
             return false;
           }
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         const auto &action = context.command.action;
         float strength = action.value("strength", 1.0f);
         const float duration_s = action.value("duration_s", 0.28f);
         const float value_scale = action.value("value_scale", 0.0f);
         if (value_scale > 0.0f) {
           strength = std::clamp(
               strength * std::clamp(static_cast<float>(context.command.event.value) * value_scale,
                                     0.25f, 3.0f),
               0.01f, 4.0f);
         }
         const auto &pt = context.command.event.position;
         if (context.scene.camera) {
           const auto &cam = *context.scene.camera;
           const Vec3 fwd = (cam.lookat - cam.lookfrom).normalize();
           const Vec3 right = Vec3::cross(fwd, cam.vup).normalize();
           const Vec3 up = Vec3::cross(right, fwd).normalize();
           if (!CameraShake::triggerHitPunchFromWorld(
                   pt[0], pt[1], pt[2], cam.lookfrom.x, cam.lookfrom.y,
                   cam.lookfrom.z, fwd.x, fwd.y, fwd.z, right.x, right.y,
                   right.z, up.x, up.y, up.z, strength, duration_s)) {
             error = "camera_hit_punch_rejected";
             return false;
           }
           return true;
         }
         CameraShake::HitPunchParams fallback;
         fallback.strength = strength;
         fallback.duration_s = duration_s;
         if (!CameraShake::triggerHitPunch(fallback)) {
           error = "camera_hit_punch_rejected";
           return false;
         }
         return true;
       }});

  auto resolveEntity = [](const ActionContext &context,
                          const std::string &raw) -> std::string {
    return raw == "$target"  ? context.command.event.target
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
             !Blackboard::isValidName(
                 action["name"].get_ref<const std::string &>())) {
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
             !Blackboard::isValidName(
                 action["name"].get_ref<const std::string &>())) {
           error = "var_add_requires_valid_name";
           return false;
         }
         if (!action.contains("delta") ||
             !jsonScalar(action["delta"], -1e12, 1e12)) {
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
             !Blackboard::isValidName(
                 action["name"].get_ref<const std::string &>())) {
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
         if (!jsonOnlyKeys(
                 action,
                 {"type", "id", "duration_s", "repeat", "event_type", "target"},
                 error)) {
           return false;
         }
         if (!action.contains("id") || !action["id"].is_string() ||
             !Blackboard::isValidName(
                 action["id"].get_ref<const std::string &>())) {
           error = "timer_start_requires_valid_id";
           return false;
         }
         if (!action.contains("duration_s") ||
             !jsonScalar(action["duration_s"], 0.001, 86400)) {
           error = "timer_start_requires_duration_s";
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         return blackboard().startTimer(
             a["id"].get<std::string>(), a["duration_s"].get<double>(),
             a.value("repeat", false),
             a.value("event_type", std::string("timer.fired")),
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
         blackboard().stopTimer(
             context.command.action["id"].get_ref<const std::string &>());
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
             action["entity"].get<std::string>().empty() ||
             !action.contains("visible") || !action["visible"].is_boolean()) {
           error = "entity_set_visible_requires_entity_and_visible";
           return false;
         }
         return true;
       },
       [resolveEntity](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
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
         if (!jsonOnlyKeys(action, {"type", "entity", "position", "delta"},
                           error)) {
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
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
         auto *mesh = context.scene.getFlatNodeMesh(ent);
         if (!mesh || !mesh->transform) {
           error = "entity_transform_not_found: " + ent;
           return false;
         }
         // Both modes work in WORLD space: final = current * base. If a rigid body
         // owns the mesh, drop its Jolt body and restore any baked vertices first so
         // the world mirror `P` and physics shape match the new pose.
         RayTrophiSim::RigidBodyObject *rb = nullptr;
         for (auto &body : context.scene.rigid_bodies) {
           if (body.source_name == ent) {
             rb = &body;
             break;
           }
         }
         Matrix4x4 world = mesh->transform->getFinal();
         if (rb) {
           const bool baked =
               rb->has_written &&
               rb->kind == RayTrophiSim::BodyKind::Rigid &&
               rb->render_writeback == RayTrophiSim::RigidRenderWriteback::Bake;
           if (baked) {
             world = rb->last_rigid_delta * world;
           }
           if (context.scene.rigid_body_system) {
             context.scene.rigid_body_system->destroyBodyForNode(ent);
           }
           if (baked) {
             context.scene.applyRigidBakedTransform(ent, Matrix4x4::identity());
           }
           context.scene.clearRigidTransformRestCache(ent);
           rb->has_written = false;
           rb->last_rigid_delta = Matrix4x4::identity();
         }
         Vec3 target(world.m[0][3], world.m[1][3], world.m[2][3]);
         if (a.contains("position")) {
           const auto &p = a["position"];
           target =
               Vec3(p[0].get<float>(), p[1].get<float>(), p[2].get<float>());
         } else {
           const auto &d = a["delta"];
           target = target + Vec3(d[0].get<float>(), d[1].get<float>(),
                                  d[2].get<float>());
         }
         Matrix4x4 desired = mesh->transform->current * mesh->transform->base;
         desired.m[0][3] = target.x;
         desired.m[1][3] = target.y;
         desired.m[2][3] = target.z;
         mesh->transform->setCurrent(desired * mesh->transform->base.inverse());
         context.scene.applyRigidBakedTransform(ent, Matrix4x4::identity());
         g_gpu_refit_pending = true;
         return true;
       }});

  actions.push_back(
      {"entity.damage", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action,
                           {"type", "entity", "amount", "region_multipliers"},
                           error)) {
           return false;
         }
         if (!action.contains("entity") || !action["entity"].is_string() ||
             !action.contains("amount") ||
             !jsonScalar(action["amount"], 0, 1e9)) {
           error = "entity_damage_requires_entity_and_amount";
           return false;
         }
         if (action.contains("region_multipliers")) {
           const auto &rm = action["region_multipliers"];
           if (!rm.is_object()) {
             error = "invalid_entity_damage_region_multipliers";
             return false;
           }
           for (const auto &[k, v] : rm.items()) {
             if ((k != "head" && k != "torso" && k != "arm" && k != "leg") ||
                 !jsonScalar(v, 0, 20)) {
               error = "invalid_entity_damage_region_multipliers";
               return false;
             }
           }
         }
         return true;
       },
       [resolveEntity](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
         const auto &source = context.command.event;
         float amount = a["amount"].get<float>();
         std::string region;
         if (source.target == ent) {
           const Vec3 hit_pt(source.position[0], source.position[1],
                             source.position[2]);
           region = PhysicalAnimation::classifyHitRegion(context.scene, ent,
                                                         hit_pt);
           if (!region.empty() && a.contains("region_multipliers") &&
               a["region_multipliers"].contains(region)) {
             amount *= a["region_multipliers"][region].get<float>();
           }
         }
         std::vector<Event> emitted;
         if (!components().applyDamage(ent, amount, source.time_s, emitted,
                                       error)) {
           return false;
         }
         for (auto &ev : emitted) {
           // Preserve the point on this entity, never a different rule target's location.
           if (source.target == ent) {
             std::copy_n(source.position, 3, ev.position);
             std::copy_n(source.normal, 3, ev.normal);
             if (!region.empty() && ev.other.empty()) {
               ev.other = region;
             }
           }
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
             !action.contains("amount") ||
             !jsonScalar(action["amount"], 0, 1e9)) {
           error = "entity_heal_requires_entity_and_amount";
           return false;
         }
         return true;
       },
       [resolveEntity](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
         return components().heal(ent, a["amount"].get<float>(), error);
       }});

  // Generic entity resources (ammo, fuel, keys...): the engine knows no resource names.
  const auto resourceName = [](const nlohmann::json &action, const char *key) {
    const auto it = action.find(key);
    return it != action.end() && it->is_string() && !it->get<std::string>().empty();
  };
  const auto postAll = [](std::vector<Event> &emitted) {
    for (auto &ev : emitted) {
      postEvent(std::move(ev));
    }
  };

  actions.push_back(
      {"resource.add", kModule,
       [resourceName](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action, {"type", "entity", "resource", "delta"}, error)) {
           return false;
         }
         if (!action.contains("entity") || !action["entity"].is_string() ||
             !resourceName(action, "resource") || !action.contains("delta") ||
             !jsonScalar(action["delta"], -1e9, 1e9)) {
           error = "resource_add_requires_entity_resource_and_delta";
           return false;
         }
         return true;
       },
       [resolveEntity, postAll](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         std::vector<Event> emitted;
         const bool ok = components().resourceAdd(
             resolveEntity(context, a["entity"].get<std::string>()),
             a["resource"].get<std::string>(), a["delta"].get<float>(), emitted, error);
         postAll(emitted);
         return ok;
       }});

  actions.push_back(
      {"resource.set", kModule,
       [resourceName](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action, {"type", "entity", "resource", "value", "max"}, error)) {
           return false;
         }
         const bool has_value = action.contains("value");
         const bool has_max = action.contains("max");
         if (!action.contains("entity") || !action["entity"].is_string() ||
             !resourceName(action, "resource") || (!has_value && !has_max) ||
             (has_value && !jsonScalar(action["value"], 0, 1e9)) ||
             (has_max && !jsonScalar(action["max"], 0, 1e9))) {
           error = "resource_set_requires_entity_resource_and_value_or_max";
           return false;
         }
         return true;
       },
       [resolveEntity, postAll](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         float value = 0.0f;
         float max = 0.0f;
         const bool has_value = a.contains("value");
         const bool has_max = a.contains("max");
         if (has_value) {
           value = a["value"].get<float>();
         }
         if (has_max) {
           max = a["max"].get<float>();
         }
         std::vector<Event> emitted;
         const bool ok = components().resourceSet(
             resolveEntity(context, a["entity"].get<std::string>()),
             a["resource"].get<std::string>(), has_value ? &value : nullptr,
             has_max ? &max : nullptr, emitted, error);
         postAll(emitted);
         return ok;
       }});

  // Moves from -> to over duration_s (a reload, a refuel). amount omitted = fill `to`.
  // A refused transfer (full, empty, already running) posts resource.transfer_refused.
  actions.push_back(
      {"resource.transfer", kModule,
       [resourceName](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action, {"type", "entity", "from", "to", "amount", "duration_s"},
                           error)) {
           return false;
         }
         if (!action.contains("entity") || !action["entity"].is_string() ||
             !resourceName(action, "from") || !resourceName(action, "to") ||
             action["from"] == action["to"] ||
             (action.contains("amount") && !jsonScalar(action["amount"], 0, 1e9)) ||
             (action.contains("duration_s") && !jsonScalar(action["duration_s"], 0, 600))) {
           error = "resource_transfer_requires_entity_from_to";
           return false;
         }
         return true;
       },
       [resolveEntity, postAll](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         std::vector<Event> emitted;
         const bool ok = components().resourceTransfer(
             resolveEntity(context, a["entity"].get<std::string>()),
             a["from"].get<std::string>(), a["to"].get<std::string>(),
             a.contains("amount") ? a["amount"].get<float>() : -1.0f,
             a.contains("duration_s") ? a["duration_s"].get<float>() : 0.0f, emitted, error);
         postAll(emitted);
         return ok;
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
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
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
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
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
         if (action.contains("duration_s") &&
             !jsonScalar(action["duration_s"], 0.1, 60.0)) {
           error = "hud_toast_invalid_duration_s";
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         std::string formatted;
         blackboard().formatTemplate(a["text"].get_ref<const std::string &>(),
                                     formatted);
         if (!blackboard().set("scene", "hud.last_toast", formatted, error)) {
           return false;
         }
         const double duration = a.value("duration_s", 3.0);
         (void)blackboard().set("scene", "hud.last_toast_duration_s", duration,
                                error);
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
      {"hud.briefing", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action,
                           {"type", "lines", "text", "title", "anchor", "pause_mode",
                            "chars_per_sec", "hold_s", "skippable", "auto_advance",
                            "audio_cue", "blip_gain", "sound_every_n_chars", "cursor"},
                           error)) {
           return false;
         }
         if (!action.contains("lines") && !action.contains("text")) {
           error = "hud_briefing_requires_lines_or_text";
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         nlohmann::json cfg = context.command.action;
         if (cfg.contains("text") && cfg["text"].is_string()) {
           std::string formatted;
           blackboard().formatTemplate(cfg["text"].get_ref<const std::string &>(), formatted);
           cfg["text"] = std::move(formatted);
         }
         if (cfg.contains("title") && cfg["title"].is_string()) {
           std::string formatted;
           blackboard().formatTemplate(cfg["title"].get_ref<const std::string &>(), formatted);
           cfg["title"] = std::move(formatted);
         }
         if (cfg.contains("lines") && cfg["lines"].is_array()) {
           for (auto &item : cfg["lines"]) {
             if (item.is_string()) {
               std::string formatted;
               blackboard().formatTemplate(item.get_ref<const std::string &>(), formatted);
               item = std::move(formatted);
             } else if (item.is_object()) {
               if (item.contains("text") && item["text"].is_string()) {
                 std::string formatted;
                 blackboard().formatTemplate(item["text"].get_ref<const std::string &>(),
                                             formatted);
                 item["text"] = std::move(formatted);
               }
               if (item.contains("title") && item["title"].is_string()) {
                 std::string formatted;
                 blackboard().formatTemplate(item["title"].get_ref<const std::string &>(),
                                             formatted);
                 item["title"] = std::move(formatted);
               }
             }
           }
         }
         return hudBriefing().start(cfg, error);
       }});

  // host.fullscreen / host.quit: requests of the HOST app (Player window and
  // process). Queued, not executed here -- the core has no window. A pause
  // menu button (HUD `button` widget, event_type "hud.button") is the
  // intended trigger, so a player who does not know F11 / Alt+F4 can leave
  // fullscreen or the game.
  actions.push_back(
      {"host.fullscreen", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action, {"type", "mode"}, error)) {
           return false;
         }
         if (!action.contains("mode")) {
           action["mode"] = "toggle";
         }
         if (!action["mode"].is_string()) {
           error = "host_fullscreen_invalid_mode";
           return false;
         }
         const auto &mode = action["mode"].get_ref<const std::string &>();
         if (mode != "on" && mode != "off" && mode != "toggle") {
           error = "host_fullscreen_invalid_mode";
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &) {
         postHostRequest(
             {"fullscreen",
              context.command.action["mode"].get<std::string>()});
         return true;
       }});
  actions.push_back(
      {"host.quit", kModule,
       [](nlohmann::json &action, std::string &error) {
         return jsonOnlyKeys(action, {"type"}, error);
       },
       [](ActionContext &, std::string &) {
         postHostRequest({"quit", ""});
         return true;
       }});

  // hud.animate: runs a manual animation on a HUD widget (pulse | flash | blink | enter |
  // exit). Runtime state only; the authored HUD is not touched.
  actions.push_back(
      {"hud.animate", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action, {"type", "widget", "anim", "duration_s"}, error)) {
           return false;
         }
         if (!action.contains("widget") || !action["widget"].is_string() ||
             action["widget"].get<std::string>().empty()) {
           error = "hud_animate_requires_widget";
           return false;
         }
         if (!action.contains("anim") || !action["anim"].is_string() ||
             !HudAnimState::validKind(action["anim"].get<std::string>())) {
           error = "hud_animate_requires_anim (pulse|flash|blink|enter|exit)";
           return false;
         }
         if (action.contains("duration_s") &&
             !jsonScalar(action["duration_s"], 0.05, 60.0)) {
           error = "hud_animate_invalid_duration_s";
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         return hudCanvas().animate(a["widget"].get_ref<const std::string &>(),
                                    a["anim"].get_ref<const std::string &>(),
                                    a.value("duration_s", 0.0), error);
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
         const std::string next_state =
             context.command.action["state"].get<std::string>();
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

  actions.push_back({"game.win", kModule,
                     [](nlohmann::json &action, std::string &error) {
                       return jsonOnlyKeys(action, {"type", "reason"}, error);
                     },
                     [](ActionContext &context, std::string &error) {
                       (void)blackboard().set("scene", "game.outcome",
                                              std::string("win"), error);
                       Event ev;
                       ev.type = "game.win";
                       ev.target = context.command.action.value(
                           "reason", std::string("win"));
                       ev.time_s = context.command.event.time_s;
                       postEvent(std::move(ev));
                       return true;
                     }});

  actions.push_back({"game.lose", kModule,
                     [](nlohmann::json &action, std::string &error) {
                       return jsonOnlyKeys(action, {"type", "reason"}, error);
                     },
                     [](ActionContext &context, std::string &error) {
                       (void)blackboard().set("scene", "game.outcome",
                                              std::string("lose"), error);
                       Event ev;
                       ev.type = "game.lose";
                       ev.target = context.command.action.value(
                           "reason", std::string("lose"));
                       ev.time_s = context.command.event.time_s;
                       postEvent(std::move(ev));
                       return true;
                     }});

  actions.push_back(
      {"physics.impulse", kModule,
       [](nlohmann::json &action, std::string &error) {
         // impulse [x,y,z] kg*m/s, OR magnitude (kg*m/s) along direction: [x,y,z],
         // "$normal" or "-$normal" (into the hit surface). at: "$position" or [x,y,z]
         // applies it at that world point (spin). require_body false skips entities
         // without a dynamic body instead of failing the rule.
         if (!jsonOnlyKeys(action,
                           {"type", "entity", "impulse", "magnitude", "direction", "at",
                            "require_body"},
                           error)) {
           return false;
         }
         if (!action.contains("entity") || !action["entity"].is_string() ||
             action["entity"].get<std::string>().empty()) {
           error = "physics_impulse_requires_entity";
           return false;
         }
         const bool has_vector = action.contains("impulse");
         const bool has_magnitude = action.contains("magnitude");
         if (has_vector == has_magnitude) {
           error = "physics_impulse_requires_impulse_or_magnitude";
           return false;
         }
         if (has_vector && !jsonVector(action["impulse"], 3, -1e5, 1e5)) {
           error = "physics_impulse_requires_vec3";
           return false;
         }
         if (has_magnitude) {
           if (!jsonScalar(action["magnitude"], -1e5, 1e5)) {
             error = "physics_impulse_invalid_magnitude";
             return false;
           }
           const auto dir = action.find("direction");
           const bool ref = dir != action.end() && dir->is_string() &&
                            (dir->get_ref<const std::string &>() == "$normal" ||
                             dir->get_ref<const std::string &>() == "-$normal");
           if (dir == action.end() || (!ref && !jsonVector(*dir, 3, -1e3, 1e3))) {
             error = "physics_impulse_magnitude_requires_direction";
             return false;
           }
         } else if (action.contains("direction")) {
           error = "physics_impulse_direction_requires_magnitude";
           return false;
         }
         if (const auto at = action.find("at"); at != action.end()) {
           const bool ref = at->is_string() &&
                            at->get_ref<const std::string &>() == "$position";
           if (!ref && !jsonVector(*at, 3, -1e6, 1e6)) {
             error = "physics_impulse_invalid_at";
             return false;
           }
         }
         if (action.contains("require_body") && !action["require_body"].is_boolean()) {
           error = "physics_impulse_invalid_require_body";
           return false;
         }
         return true;
       },
       [resolveEntity](ActionContext &context, std::string &error) {
         const auto &a = context.command.action;
         const std::string ent =
             resolveEntity(context, a["entity"].get<std::string>());
         const Event &event = context.command.event;
         const auto vec = [](const nlohmann::json &v) {
           return Vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
         };
         Vec3 imp(0.0f);
         if (a.contains("impulse")) {
           imp = vec(a["impulse"]);
         } else {
           const auto &dir = a["direction"];
           Vec3 d = dir.is_string()
                        ? Vec3(event.normal[0], event.normal[1], event.normal[2])
                        : vec(dir);
           if (dir.is_string() && dir.get_ref<const std::string &>() == "-$normal") {
             d = Vec3(0.0f) - d;
           }
           const float length = d.length();
           if (!(length > 1e-6f)) {
             error = "physics_impulse_zero_direction";
             return false;
           }
           imp = d * (a["magnitude"].get<float>() / length);
         }
         Vec3 point(0.0f);
         const Vec3 *at = nullptr;
         if (const auto it = a.find("at"); it != a.end()) {
           point = it->is_string()
                       ? Vec3(event.position[0], event.position[1], event.position[2])
                       : vec(*it);
           at = &point;
         }
         return SimBridge::applyPhysicsImpulse(context.scene, ent, imp, error, at,
                                               a.value("require_body", true));
       }});

  actions.push_back(
      {"light.set", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action,
                           {"type", "index", "light", "intensity", "color",
                            "visible", "cast_shadows", "position", "normal_offset", "emission"},
                           error) || !LightEmission::validate(action, error)) {
           return false;
         }
         if (!action.contains("index") && !action.contains("light")) {
           error = "light_set_requires_index_or_light";
           return false;
         }
         if (action.contains("intensity") &&
             !jsonScalar(action["intensity"], 0.0, 1e6)) {
           error = "light_set_invalid_intensity";
           return false;
         }
         if (action.contains("color")) {
           if (!jsonVector(action["color"], 3, 0.0, 100.0)) {
             error = "light_set_invalid_color";
             return false;
           }
         }
         if (action.contains("position") &&
             !vectorOrEventReference(action, "position", "$position")) {
           error = "light_set_invalid_position";
           return false;
         }
         if (action.contains("normal_offset") &&
             (!jsonScalar(action["normal_offset"], 0.0, 10.0) ||
              !action.contains("position") ||
              !action["position"].is_string() ||
              action["position"].get_ref<const std::string &>() != "$position")) {
           error = "light_set_invalid_normal_offset";
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         const auto &action = context.command.action;
         nlohmann::json resolved = action;
         if (action.contains("position") && action["position"].is_string()) {
           const auto &event = context.command.event;
           Vec3 position(event.position[0], event.position[1], event.position[2]);
           if (action.contains("normal_offset")) {
             Vec3 normal(event.normal[0], event.normal[1], event.normal[2]);
             const float length = normal.length();
             if (!(length > 1e-6f)) {
               error = "light_set_zero_event_normal";
               return false;
             }
             position += normal * (action["normal_offset"].get<float>() / length);
           }
           resolved["position"] = {position.x, position.y, position.z};
         }
         resolved.erase("normal_offset");
         return SimBridge::setLightParams(context.scene, resolved, error);
       }});

  actions.push_back({"game.restart", kModule,
                     [](nlohmann::json &action, std::string &error) {
                       return jsonOnlyKeys(action, {"type"}, error);
                     },
                     [](ActionContext &context, std::string &error) {
                       CameraSpot::reset();
                       rulesV2().resetRuntime();
                       (void)blackboard().set("scene", "game.outcome",
                                              std::string(), error);
                       Event ev;
                       ev.type = "game.restart";
                       ev.time_s = context.command.event.time_s;
                       postEvent(std::move(ev));
                       return true;
                     }});

  registerCoreWorldActions(kModule, actions);

  auto validateDoorAction = [](nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action, {"type", "entity"}, error)) {
      return false;
    }
    if (!action.contains("entity") || !action["entity"].is_string() ||
        action["entity"].get_ref<const std::string &>().empty()) {
      error = "door_action_requires_entity";
      return false;
    }
    return true;
  };
  actions.push_back(
      {"door.open", kModule, validateDoorAction,
       [resolveEntity](ActionContext &context, std::string &error) {
         const std::string ent = resolveEntity(
             context, context.command.action["entity"].get<std::string>());
         return detail::setDoorState(context.scene, ent, true, error);
       }});
  actions.push_back(
      {"door.close", kModule, validateDoorAction,
       [resolveEntity](ActionContext &context, std::string &error) {
         const std::string ent = resolveEntity(
             context, context.command.action["entity"].get<std::string>());
         return detail::setDoorState(context.scene, ent, false, error);
       }});
  actions.push_back(
      {"door.toggle", kModule, validateDoorAction,
       [resolveEntity](ActionContext &context, std::string &error) {
         const std::string ent = resolveEntity(
             context, context.command.action["entity"].get<std::string>());
         return detail::toggleDoorState(context.scene, ent, error);
       }});
  actions.push_back(
      {"door.lock", kModule, validateDoorAction,
       [resolveEntity](ActionContext &context, std::string &error) {
         const std::string ent = resolveEntity(
             context, context.command.action["entity"].get<std::string>());
         return detail::setDoorLocked(context.scene, ent, true, error);
       }});
  actions.push_back(
      {"door.unlock", kModule, validateDoorAction,
       [resolveEntity](ActionContext &context, std::string &error) {
         const std::string ent = resolveEntity(
             context, context.command.action["entity"].get<std::string>());
         return detail::setDoorLocked(context.scene, ent, false, error);
       }});

  actions.push_back(
      {"camera.lens_weather", kModule,
       [](nlohmann::json &action, std::string &error) {
         if (!jsonOnlyKeys(action,
                           {"type", "enabled", "coating", "hood_deg",
                            "diameter_mm", "seed", "reset"},
                           error)) {
           return false;
         }
         if (action.contains("reset") && !action["reset"].is_boolean()) {
           error = "camera_lens_weather_invalid_reset";
           return false;
         }
         nlohmann::json patch = action;
         patch.erase("type");
         patch.erase("reset");
         if (patch.empty() && !action.value("reset", false)) {
           error = "camera_lens_weather_requires_patch_or_reset";
           return false;
         }
         try {
           (void)atmosphere::patchLensWeather(atmosphere::LensWeatherSettings{},
                                              patch);
         } catch (const std::exception &e) {
           error = e.what();
           return false;
         }
         return true;
       },
       [](ActionContext &context, std::string &error) {
         if (!context.scene.camera) {
           error = "camera_not_found";
           return false;
         }
         nlohmann::json patch = context.command.action;
         patch.erase("type");
         const bool do_reset = patch.value("reset", false);
         patch.erase("reset");
         try {
           if (!patch.empty()) {
             context.scene.camera->lens_weather = atmosphere::patchLensWeather(
                 context.scene.camera->lens_weather, patch);
           }
           if (do_reset) {
             ++context.scene.camera->lens_weather.revision;
           }
           context.scene.camera->markDirty();
           g_camera_dirty = true;
         } catch (const std::exception &e) {
           error = e.what();
           return false;
         }
         return true;
       }});

  InteractionProvider doors;
  doors.kind = "door";
  doors.module = kModule;
  doors.reach_animation = false;
  doors.visit =
      [](SceneData &scene,
         const std::function<void(const InteractionCandidate &)> &visit) {
        detail::visitDoors(scene, visit);
      };
  doors.activate = [](SceneData &scene, const InteractionTarget &target) {
    return detail::activateDoor(scene, target);
  };
  std::string provider_error;
  if (!registry.registerInteractionProvider(std::move(doors), provider_error)) {
    SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " +
                    provider_error);
  }

  InteractionProvider interactables;
  interactables.kind = "interactable";
  interactables.module = kModule;
  interactables.reach_animation = false;
  interactables.visit =
      [](SceneData &scene,
         const std::function<void(const InteractionCandidate &)> &visit) {
        components().visitInteractables(scene, visit);
      };
  interactables.activate = [](SceneData &scene,
                              const InteractionTarget &target) {
    const double now = std::chrono::duration<double>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    return components().activateInteractable(scene, target, now);
  };
  provider_error.clear();
  if (!registry.registerInteractionProvider(std::move(interactables),
                                            provider_error)) {
    SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " +
                    provider_error);
  }

  // The generic game_design document (controller, interaction targets, audio
  // cues, session, variables, components, rules_v2). game.core registers first,
  // so it applies before any module's own sections.
  ModuleHooks hooks;
  hooks.module = kModule;
  hooks.display_name = "Core Engine";
  hooks.description =
      "Core gameplay runtime, rules, components, HUD, and navigation";
  hooks.optional = false;
  hooks.setup_pending = [] { return gameDesignPending(); };
  Breath::bind(hooks);
  hooks.before_project_open = [] { LightEmission::pending.clear(); };
  hooks.publish = LightEmission::publish;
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
    SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " +
                    hooks_error);
  }

  registerAll(registry, kModule,
              {"gesture.stomp",
               "gesture.arms_up",
               "gesture.reach",
               "contact",
               "zone.enter",
               "zone.exit",
               "goal.reached",
               "timer",
               "session.state",
               "interaction.door",
               "door.locked",
               "door.unlocked",
               "interaction.use",
               "entity.damaged",
               "entity.died",
               "entity.respawned",
               "timer.fired",
               "game.win",
               "input.pressed",
               "input.released",
               "hud.started",
               "hud.button",
               "game.lose",
               "game.restart",
               "hud.toast",
               "hud.briefing_finished",
               "hazard.fire",
               "hazard.fire_exit",
               "fluid.submerged",
               "fluid.surfaced",
               "structure.melted",
               "anim.footstep",
               "physics.impact",
               "fracture.broken",
               "scene.load_requested",
               "npc.spotted",
               "npc.footstep",
               "npc.lost_target",
               "npc.reached",
               "npc.heard",
               "npc.melee",
               "npc.fired",
               "npc.hit",
               "npc.ignited",
               "character.jumped",
               "character.landed",
               "character.crouched",
               "character.footstep",
               "character.scatter_enter",
               "character.scatter_exit",
               "character.breath",
               "character.fire",
               "character.shot_fx",
               "character.hit",
               "character.aim",
               "character.reload",
               "character.fire_blocked",
               "resource.depleted",
               "resource.filled",
               "resource.transfer_started",
               "resource.transfer_done",
               "resource.transfer_refused"},
              std::move(actions));
}

} // namespace Game
