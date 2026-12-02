#include "Game/GameDesign.h"
#include "AnimationController.h"
#include "Audio/AudioService.h"
#include "Core/PlayerThirdPersonController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameFlow.h"
#include "Game/GameModule.h"
#include "Game/GameRulesV2.h"
#include "Game/GameRuntime.h"
#include "Game/HudCanvas.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace Game {
namespace {

using json = nlohmann::json;

json pending_design;      // null: nothing queued
json authored_controller; // null: no authored profile (legacy fallback)
std::string authored_player_camera_mode = "auto";
json authored_interaction_targets = json::array();
json authored_audio_cues = json::array();
json authored_variables = json::object();
json authored_components = json::object();
json authored_rules_v2 = json::array();
json authored_hud = json::array();
std::uint64_t authored_interaction_revision = 0;
std::uint64_t checked_interaction_geometry = 0;
constexpr size_t kMaxInteractionTargets = 128;
std::string apply_status; // generic sections only; modules keep their own

} // namespace

json saveGameDesign(const std::string &project_filepath,
                    const std::string &source_project_filepath) {
  const auto enabled_modules = registry().enabledOptionalModules();
  std::vector<json> fragments;
  for (const auto &hooks : registry().hooks()) {
    if (!registry().isModuleEnabled(hooks.module)) {
      continue;
    }
    if (!hooks.design_save) {
      continue;
    }
    json fragment =
        hooks.design_save(project_filepath, source_project_filepath);
    if (fragment.is_object()) {
      fragments.push_back(std::move(fragment));
    } else if (!fragment.is_null()) {
      SCENE_LOG_ERROR("[GameDesign] module " + hooks.module +
                      " returned a non-object design fragment; ignored");
    }
  }
  if (fragments.empty() && enabled_modules.empty() &&
      authored_controller.is_null() && authored_player_camera_mode == "auto" &&
      authored_interaction_targets.empty() &&
      authored_audio_cues.empty() && authoredSession().is_null() &&
      authored_variables.empty() && authored_components.empty() &&
      authored_rules_v2.empty() && authored_hud.empty()) {
    return nullptr;
  }
  json design = {{"version", 1}};
  if (!enabled_modules.empty()) {
    design["enabled_modules"] = enabled_modules;
  }
  if (authored_player_camera_mode != "auto") {
    design["player_camera"] = {{"mode", authored_player_camera_mode}};
  }
  if (!authored_controller.is_null()) {
    design["third_person_controller"] = authored_controller;
  }
  if (!authored_interaction_targets.empty()) {
    design["interaction_targets"] = authored_interaction_targets;
  }
  if (!authored_audio_cues.empty()) {
    design["audio_cues"] = authored_audio_cues;
  }
  if (!authoredSession().is_null()) {
    design["game_session"] = authoredSession();
  }
  if (!authored_variables.empty()) {
    design["variables"] = authored_variables;
  }
  if (!authored_components.empty()) {
    design["components"] = authored_components;
  }
  if (!authored_rules_v2.empty()) {
    design["rules_v2"] = authored_rules_v2;
  }
  if (!authored_hud.empty()) {
    design["hud"] = authored_hud;
  }
  for (const auto &fragment : fragments) {
    for (auto it = fragment.begin(); it != fragment.end(); ++it) {
      if (design.contains(it.key())) {
        SCENE_LOG_ERROR(
            "[GameDesign] design section key collision, module section "
            "skipped: " +
            it.key());
        continue;
      }
      design[it.key()] = it.value();
    }
  }
  return design;
}

void gameDesignSaved(const json &saved_design) {
  if (saved_design.is_null()) {
    return;
  }
  for (const auto &hooks : registry().hooks()) {
    if (!registry().isModuleEnabled(hooks.module)) {
      continue;
    }
    if (hooks.design_saved) {
      hooks.design_saved(saved_design);
    }
  }
}

void queueGameDesign(const json &design) {
  pending_design = design.is_object() ? design : json();
  registry().resetEnabledModules();
  registry().autoEnableFromDesign(pending_design);
  authored_player_camera_mode = "auto";
  authored_controller = design.is_object()
                            ? design.value("third_person_controller", json())
                            : json();
  authored_interaction_targets.clear();
  authored_audio_cues.clear();
  authored_variables = json::object();
  authored_components = json::object();
  authored_rules_v2 = json::array();
  authored_hud = json::array();
  ++authored_interaction_revision;
  apply_status.clear();
  for (const auto &hooks : registry().hooks()) {
    if (hooks.design_reset) {
      hooks.design_reset(false);
    }
  }
}

void resetGameDesign() {
  registry().resetEnabledModules();
  authored_player_camera_mode = "auto";
  authored_controller = json();
  authored_interaction_targets.clear();
  authored_audio_cues.clear();
  authored_variables = json::object();
  authored_components = json::object();
  authored_rules_v2 = json::array();
  authored_hud = json::array();
  blackboard().clearSceneAndEntities();
  components().clear();
  rulesV2().clear();
  hudCanvas().clear();
  ++authored_interaction_revision;
  pending_design = json();
  apply_status.clear();
  for (const auto &hooks : registry().hooks()) {
    if (hooks.design_reset) {
      hooks.design_reset(true);
    }
  }
}

const json &authoredThirdPersonController() { return authored_controller; }

const std::string &authoredPlayerCameraMode() {
  return authored_player_camera_mode;
}

bool setAuthoredPlayerCameraMode(const std::string &mode, std::string &error) {
  if (mode != "auto" && mode != "free" && mode != "bounded" &&
      mode != "fixed") {
    error = "player_camera mode must be auto, free, bounded, or fixed";
    return false;
  }
  authored_player_camera_mode = mode;
  return true;
}

std::string resolvedPlayerCameraMode() {
  if (authored_player_camera_mode == "auto") {
    return registry().anyEnabledModulePrefersBoundedCamera() ? "bounded"
                                                             : "free";
  }
  return authored_player_camera_mode;
}

const json &authoredAudioCues() { return authored_audio_cues; }

const json &authoredVariables() { return authored_variables; }

bool setAuthoredVariables(const json &variables, std::string &error) {
  if (variables.is_null()) {
    authored_variables = json::object();
    noteAuthoredVariablesApplied(); // a scene without variables still ends the
                                    // load window
    return true;
  }
  if (!variables.is_object()) {
    error = "variables must be a JSON object";
    return false;
  }
  // After a queued scene.load the persistent scope must keep its live values;
  // authored persistent defaults only seed variables that do not exist yet.
  json effective = variables;
  filterAuthoredPersistentForLoad(effective);
  if (!blackboard().configureFromJson(effective, error)) {
    return false;
  }
  noteAuthoredVariablesApplied();
  authored_variables = variables;
  return true;
}

const json &authoredComponents() { return authored_components; }

bool setAuthoredComponents(const json &comp_spec, std::string &error) {
  if (comp_spec.is_null()) {
    authored_components = json::object();
    components().clear();
    return true;
  }
  if (!components().configureFromJson(comp_spec, error)) {
    return false;
  }
  authored_components = components().toAuthoredJson();
  return true;
}

bool patchAuthoredComponents(const json &delta, std::string &error,
                             bool replace_existing) {
  if (!delta.is_object()) {
    error = "component delta must be an object keyed by entity";
    return false;
  }
  if (delta.empty()) {
    return true;
  }
  if (gameDesignPending()) {
    error = "the loaded game design is still pending";
    return false;
  }
  auto authored = authored_components;
  auto live = components();
  for (const auto &entry : delta.items()) {
    const auto &entity = entry.key();
    if (entry.value().is_null()) {
      authored.erase(entity);
      live.removeEntity(entity);
      continue;
    }
    if (!replace_existing && (authored.contains(entity) || live.find(entity))) {
      error = "components already exist for entity: " + entity;
      return false;
    }
    if (!live.setEntity(entity, entry.value(), error)) {
      return false;
    }
    authored[entity] = entry.value();
  }

  // Validate the saved union too. Transient entities can make the authored
  // and live registries differ in both content and size.
  EntityComponentRegistry saved;
  if (!saved.configureFromJson(authored, error)) {
    return false;
  }
  auto normalized = saved.toAuthoredJson();
  authored_components = std::move(normalized);
  components() = std::move(live);
  return true;
}

const json &authoredRulesV2() { return authored_rules_v2; }

bool setAuthoredRulesV2(const json &rules, std::string &error) {
  if (rules.is_null()) {
    authored_rules_v2 = json::array();
    rulesV2().clear();
    return true;
  }
  if (!rulesV2().configure(rules, error)) {
    return false;
  }
  authored_rules_v2 = rulesV2().toAuthoredJson();
  return true;
}

const json &authoredHud() { return authored_hud; }

bool setAuthoredHud(const json &hud, std::string &error) {
  if (hud.is_null()) {
    authored_hud = json::array();
    hudCanvas().clear();
    return true;
  }
  if (!hudCanvas().configureFromJson(hud, error)) {
    return false;
  }
  authored_hud = hudCanvas().toAuthoredJson();
  return true;
}

bool setAuthoredAudioCues(SceneData &scene, const json &cues,
                          std::string &error) {
  if (!cues.is_array()) {
    error = "audio cues must be an array";
    return false;
  }
  if (!scene.audio) {
    error = "audio service unavailable";
    return false;
  }
  try {
    auto authored = cues;
    const auto status =
        scene.audio->invoke("cue_prepare", {{"cues", authored}});
    if (!authored.empty() && !status.value("ready", false)) {
      error =
          status.value("reason", std::string("audio cue preparation failed"));
      return false;
    }
    authored_audio_cues = std::move(authored);
    return true;
  } catch (const std::exception &exception) {
    error = exception.what();
    return false;
  }
}

const json &authoredInteractionTargets() {
  return authored_interaction_targets;
}

std::uint64_t authoredInteractionRevision() {
  return authored_interaction_revision;
}

bool setAuthoredInteractionTargets(SceneData &scene, const json &targets,
                                   std::string &error) {
  if (!targets.is_array() || targets.size() > kMaxInteractionTargets) {
    error = "interaction targets must be an array of at most 128 entries";
    return false;
  }
  json canonical = json::array();
  std::unordered_set<std::string> objects;
  const auto found = authored_controller.find("colliders");
  const auto *colliders =
      found != authored_controller.end() && found->is_array() ? &*found
                                                              : nullptr;
  for (const auto &target : targets) {
    if (!target.is_object() || !target.contains("object") ||
        !target.at("object").is_string() || !target.contains("type") ||
        !target.at("type").is_string()) {
      error = "each interaction target requires string object and type fields";
      return false;
    }
    const auto &object = target.at("object").get_ref<const std::string &>();
    const auto &type = target.at("type").get_ref<const std::string &>();
    if (type != "door") {
      error = "unsupported interaction target type: " + type;
      return false;
    }
    for (auto it = target.begin(); it != target.end(); ++it) {
      if (it.key() != "object" && it.key() != "type" &&
          it.key() != "open_yaw_degrees") {
        error = "unknown door setting: " + it.key();
        return false;
      }
    }
    const auto *mesh = object.empty() ? nullptr : scene.getFlatNodeMesh(object);
    if (!mesh || !mesh->transform ||
        scene.isEditorPendingDeleteObjectName(object)) {
      error = "door requires an existing flat mesh with a transform: " + object;
      return false;
    }
    if (!objects.insert(object).second) {
      error = "duplicate interaction target: " + object;
      return false;
    }
    if (colliders && std::find(colliders->begin(), colliders->end(), object) !=
                         colliders->end()) {
      error = "door cannot be a static player collider: " + object;
      return false;
    }
    double yaw = 90.0;
    if (target.contains("open_yaw_degrees")) {
      const auto &value = target.at("open_yaw_degrees");
      yaw = value.is_number() ? value.get<double>() : 0.0;
    }
    if (!std::isfinite(yaw) || std::abs(yaw) < 0.1 || std::abs(yaw) > 180.0) {
      error = "door opening angle must be between 0.1 and 180 degrees in "
              "either direction";
      return false;
    }
    canonical.push_back(
        {{"object", object}, {"type", type}, {"open_yaw_degrees", yaw}});
  }
  authored_interaction_targets = std::move(canonical);
  checked_interaction_geometry =
      g_scene_geometry_generation.load(std::memory_order_acquire);
  ++authored_interaction_revision;
  return true;
}

bool setAuthoredThirdPersonController(SceneData &scene, const json &config,
                                      std::string &error) {
  try {
    const auto profile = AppRuntime::parseThirdPersonConfig(config);
    if (profile.enabled) {
      const auto actor = std::find_if(
          scene.importedModelContexts.begin(),
          scene.importedModelContexts.end(), [&](const auto &model) {
            return model.importName == profile.character;
          });
      if (actor == scene.importedModelContexts.end() || !actor->animator) {
        throw std::invalid_argument("animated character not found: " +
                                    profile.character);
      }
      const auto &available = actor->animator->getAllClips();
      for (size_t i = 0; i < AppRuntime::thirdPersonClipSlots.size(); ++i) {
        const auto *slot = AppRuntime::thirdPersonClipSlots[i];
        const auto &name = profile.animation_clips[i];
        const bool required = i < 3 || !name.empty();
        if (required &&
            std::none_of(
                available.begin(), available.end(), [&](const auto &clip) {
                  return name.empty()
                             ? (clip.name == slot ||
                                clip.name == profile.character + "_" + slot)
                             : clip.name == name;
                })) {
          throw std::invalid_argument(
              std::string("missing animation clip for ") + slot + ": " +
              (name.empty() ? slot : name));
        }
      }
      for (const auto &collider : profile.colliders) {
        if (!scene.getFlatNodeMesh(collider)) {
          throw std::invalid_argument("flat collider not found: " + collider);
        }
        if (std::any_of(authored_interaction_targets.begin(),
                        authored_interaction_targets.end(),
                        [&](const auto &target) {
                          return target.at("object") == collider;
                        })) {
          throw std::invalid_argument(
              "door cannot be a static player collider: " + collider);
        }
      }
    }
    authored_controller = AppRuntime::thirdPersonConfigJson(profile);
    return true;
  } catch (const std::exception &exception) {
    error = exception.what();
    return false;
  }
}

bool gameDesignPending() { return pending_design.is_object(); }

std::string gameDesignStatus() { return apply_status; }

bool reconcileGameDesign(SceneData &scene) {
  // Do not prune during project replacement: its flat nodes are still loading.
  if (pending_design.is_object() || scene.isSimulationBaking()) {
    return false;
  }
  bool targets_changed = false;
  const auto geometry =
      g_scene_geometry_generation.load(std::memory_order_acquire);
  const bool check_meshes = geometry != checked_interaction_geometry;
  checked_interaction_geometry = geometry;
  auto target = authored_interaction_targets.begin();
  while (target != authored_interaction_targets.end()) {
    const auto &object = target->at("object").get_ref<const std::string &>();
    if (scene.isEditorPendingDeleteObjectName(object) ||
        (check_meshes && !scene.getFlatNodeMesh(object))) {
      target = authored_interaction_targets.erase(target);
      ++authored_interaction_revision;
      targets_changed = true;
    } else {
      ++target;
    }
  }
  return targets_changed;
}

void tickGameDesign(SceneData &scene) {
  if (!pending_design.is_object()) {
    return;
  }
  const json design = std::move(pending_design);
  pending_design = json();
  std::string problems;
  const std::function<void(const std::string &)> note =
      [&problems](const std::string &text) {
        if (!problems.empty())
          problems += "; ";
        problems += text;
      };
  if (design.contains("audio_cues")) {
    std::string error;
    if (!setAuthoredAudioCues(scene, design.at("audio_cues"), error)) {
      note("audio cues: " + error);
    }
  }
  if (design.contains("game_session")) {
    std::string error;
    if (!setAuthoredSession(scene, design.at("game_session"), error)) {
      note(error);
    }
  }
  if (design.contains("interaction_targets")) {
    std::string error;
    if (!setAuthoredInteractionTargets(scene, design.at("interaction_targets"),
                                       error)) {
      note(error);
    }
  }
  if (design.contains("variables")) {
    std::string error;
    if (!setAuthoredVariables(design.at("variables"), error)) {
      note("variables: " + error);
    }
  }
  if (design.contains("components")) {
    std::string error;
    if (!setAuthoredComponents(design.at("components"), error)) {
      note("components: " + error);
    }
  }
  if (design.contains("rules_v2")) {
    std::string error;
    if (!setAuthoredRulesV2(design.at("rules_v2"), error)) {
      note("rules_v2: " + error);
    }
  }
  if (design.contains("hud")) {
    std::string error;
    if (!setAuthoredHud(design.at("hud"), error)) {
      note("hud: " + error);
    }
  }
  if (design.contains("player_camera") &&
      design.at("player_camera").is_object()) {
    const auto &cam_obj = design.at("player_camera");
    if (cam_obj.contains("mode") && cam_obj.at("mode").is_string()) {
      std::string error;
      if (!setAuthoredPlayerCameraMode(cam_obj.at("mode").get<std::string>(),
                                       error)) {
        note("player_camera: " + error);
      }
    }
  }
  // Module sections: each enabled module applies only its own keys.
  for (const auto &hooks : registry().hooks()) {
    if (!registry().isModuleEnabled(hooks.module)) {
      continue;
    }
    if (hooks.design_apply) {
      hooks.design_apply(scene, design, note);
    }
  }
  apply_status = problems.empty() ? std::string() : "problems: " + problems;
  if (!problems.empty()) {
    SCENE_LOG_WARN("[GameDesign] " + apply_status);
  }
}

} // namespace Game
