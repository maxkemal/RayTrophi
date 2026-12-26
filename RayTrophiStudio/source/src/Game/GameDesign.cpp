#include "Game/GameDesign.h"
#include "AnimationController.h"
#include "Audio/AudioService.h"
#include "Core/PlayerCharacterController.h"
#include "Game/AndroidReleaseProfile.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameFlow.h"
#include "Game/GameIdentity.h"
#include "Game/GameModule.h"
#include "Game/GameRulesV2.h"
#include "Game/GameRuntime.h"
#include "Game/GameScript.h"
#include "Game/HudCanvas.h"
#include "Game/HudMenuDefaults.h"
#include "Game/InputMap.h"
#include "TerrainManager.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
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
json authored_gameplay_script;
json authored_windows_build_profile;
json authored_android_release_profile;
std::uint64_t authored_interaction_revision = 0;
std::uint64_t checked_interaction_geometry = 0;
constexpr size_t kMaxInteractionTargets = 128;
std::string apply_status; // generic sections only; modules keep their own

void copyAuthoredHudAssets(const json &hud,
                           const std::string &project_filepath,
                           const std::string &source_project_filepath) {
    if (!hud.is_array() || project_filepath.empty() || source_project_filepath.empty()) {
        return;
    }

    namespace fs = std::filesystem;
    const fs::path src_dir = fs::path(source_project_filepath).parent_path();
    const fs::path dst_dir = fs::path(project_filepath).parent_path();
    if (src_dir.empty() || dst_dir.empty()) {
        return;
    }

    std::error_code ec;
    if (fs::equivalent(src_dir, dst_dir, ec) && !ec) {
        return;
    }

    for (const auto &item : hud) {
        if (!item.is_object() || !item.contains("icon") || !item["icon"].is_string()) {
            continue;
        }
        const std::string icon_str = item["icon"].get<std::string>();
        if (icon_str.empty()) {
            continue;
        }

        const fs::path rel_path(icon_str);
        if (rel_path.is_absolute()) {
            continue;
        }
        bool escapes_root = false;
        for (const auto &part : rel_path) {
            if (part == "..") {
                escapes_root = true;
                break;
            }
        }
        if (escapes_root) {
            continue;
        }

        const fs::path src_file = src_dir / rel_path;
        const fs::path dst_file = dst_dir / rel_path;
        ec.clear();
        if (!fs::is_regular_file(src_file, ec) || ec) {
            continue;
        }
        ec.clear();
        if (fs::exists(dst_file, ec) && !ec) {
            continue;
        }

        ec.clear();
        fs::create_directories(dst_file.parent_path(), ec);
        if (ec) {
            SCENE_LOG_WARN("[GameDesign] Failed to create HUD asset directory: " +
                           dst_file.parent_path().string() + " (" + ec.message() + ")");
            continue;
        }

        ec.clear();
        fs::copy_file(src_file, dst_file, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            SCENE_LOG_WARN("[GameDesign] Failed to copy HUD icon '" + icon_str + "': " +
                           ec.message());
        }
    }
}

} // namespace

json saveGameDesign(const std::string &project_filepath,
                    const std::string &source_project_filepath) {
  const auto input_map = authoredInputMap();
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
      authored_interaction_targets.empty() && authored_audio_cues.empty() &&
      authoredSession().is_null() && authored_variables.empty() &&
      authored_components.empty() && authored_rules_v2.empty() &&
      authored_hud.empty() && authored_gameplay_script.is_null() &&
      authored_windows_build_profile.is_null() &&
      authored_android_release_profile.is_null() &&
      authoredGameIdentity().is_null() && input_map.empty()) {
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
    design["character_controller"] = authored_controller;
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
    copyAuthoredHudAssets(authored_hud, project_filepath, source_project_filepath);
    design["hud"] = authored_hud;
  }
  if (!authored_gameplay_script.is_null()) {
    design["gameplay_script"] = authored_gameplay_script;
  }
  if (!authored_windows_build_profile.is_null()) {
    design["windows_build_profile"] = authored_windows_build_profile;
  }
  if (!authored_android_release_profile.is_null()) {
    design["android_release_profile"] = authored_android_release_profile;
  }
  if (!input_map.empty()) {
    design["input_map"] = input_map;
  }
  if (!authoredGameIdentity().is_null()) {
    design["game_identity"] = authoredGameIdentity();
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
  std::string identity_error;
  setAuthoredGameIdentity(nullptr, identity_error);
  if (design.is_object() && design.contains("game_identity") &&
      !setAuthoredGameIdentity(design["game_identity"], identity_error)) {
    SCENE_LOG_WARN("[GameDesign] " + identity_error);
  }
  registry().resetEnabledModules();
  registry().autoEnableFromDesign(pending_design);
  authored_player_camera_mode = "auto";
  if (design.is_object() && design.contains("third_person_controller")) {
    // Renamed 2026-12-08 (FIRST_PERSON_CONTROLLER.md F0). No silent fallback:
    // the old key is ignored and reported so a stale project never runs a
    // half-read controller.
    SCENE_LOG_ERROR(
        "[GameDesign] game_design.third_person_controller was renamed to "
        "character_controller (2026-12-08); run "
        "scripts/dev/migrate_character_controller.py on this project");
  }
  authored_controller = design.is_object()
                            ? design.value("character_controller", json())
                            : json();
  authored_interaction_targets.clear();
  authored_audio_cues.clear();
  authored_variables = json::object();
  authored_components = json::object();
  authored_rules_v2 = json::array();
  authored_hud = json::array();
  authored_gameplay_script = json();
  authored_windows_build_profile = json();
  authored_android_release_profile = json();
  ++authored_interaction_revision;
  apply_status.clear();
  for (const auto &hooks : registry().hooks()) {
    if (hooks.design_reset) {
      hooks.design_reset(false);
    }
  }
}

void resetGameDesign() {
  std::string input_map_error;
  setAuthoredInputMap(nullptr, input_map_error);
  setAuthoredGameIdentity(nullptr, input_map_error);
  registry().resetEnabledModules();
  authored_player_camera_mode = "auto";
  authored_controller = json();
  authored_interaction_targets.clear();
  authored_audio_cues.clear();
  authored_variables = json::object();
  authored_components = json::object();
  authored_rules_v2 = json::array();
  authored_hud = json::array();
  authored_gameplay_script = json();
  authored_windows_build_profile = json();
  authored_android_release_profile = json();
  script().clear();
  script().setEnabled(true);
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

const json &authoredCharacterController() { return authored_controller; }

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
#ifdef RT_PLAYER
    ensureDefaultPlayerMenu(hudCanvas());
#endif
    return true;
  }
  if (!hudCanvas().configureFromJson(hud, error)) {
    return false;
  }
  authored_hud = hudCanvas().toAuthoredJson();
#ifdef RT_PLAYER
  ensureDefaultPlayerMenu(hudCanvas());
#endif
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
  // colliders is an include array, or {mode, include, exclude}. In all_static
  // mode a door is a collider unless it is excluded, so the exclude list is
  // what is checked.
  const auto found = authored_controller.find("colliders");
  const json *colliders = nullptr;
  bool colliders_all_static = false;
  if (found != authored_controller.end() && found->is_array()) {
    colliders = &*found;
  } else if (found != authored_controller.end() && found->is_object()) {
    const auto mode = found->find("mode");
    colliders_all_static = mode != found->end() && mode->is_string() &&
                           mode->get<std::string>() == "all_static";
    const auto list = found->find(colliders_all_static ? "exclude" : "include");
    colliders = list != found->end() && list->is_array() ? &*list : nullptr;
  }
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
          it.key() != "open_yaw_degrees" && it.key() != "open_duration_s" &&
          it.key() != "locked" && it.key() != "initially_open" &&
          it.key() != "key_resource" && it.key() != "key_amount" &&
          it.key() != "consume_key") {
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
    const bool listed =
        colliders && std::find(colliders->begin(), colliders->end(), object) !=
                         colliders->end();
    if (colliders_all_static ? !listed : listed) {
      error =
          (colliders_all_static ? "door must be in colliders.exclude when "
                                  "colliders.mode is all_static: "
                                : "door cannot be a static player collider: ") +
          object;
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
    bool has_open_duration = false;
    double open_duration_s = 0.45;
    if (target.contains("open_duration_s")) {
      const auto &value = target.at("open_duration_s");
      if (!value.is_number() || !std::isfinite(value.get<double>()) ||
          value.get<double>() < 0.0 || value.get<double>() > 30.0) {
        error = "door open_duration_s must be in [0, 30]";
        return false;
      }
      open_duration_s = value.get<double>();
      has_open_duration = true;
    }
    bool locked = false;
    if (target.contains("locked")) {
      if (!target.at("locked").is_boolean()) {
        error = "door locked must be a boolean";
        return false;
      }
      locked = target.at("locked").get<bool>();
    }
    bool initially_open = false;
    if (target.contains("initially_open")) {
      if (!target.at("initially_open").is_boolean()) {
        error = "door initially_open must be a boolean";
        return false;
      }
      initially_open = target.at("initially_open").get<bool>();
    }
    std::string key_resource;
    if (target.contains("key_resource")) {
      if (!target.at("key_resource").is_string()) {
        error = "door key_resource must be a string";
        return false;
      }
      key_resource = target.at("key_resource").get<std::string>();
    }
    double key_amount = 1.0;
    if (target.contains("key_amount")) {
      const auto &value = target.at("key_amount");
      if (!value.is_number() || !std::isfinite(value.get<double>()) ||
          value.get<double>() <= 0.0) {
        error = "door key_amount must be a positive number";
        return false;
      }
      key_amount = value.get<double>();
    }
    bool consume_key = false;
    if (target.contains("consume_key")) {
      if (!target.at("consume_key").is_boolean()) {
        error = "door consume_key must be a boolean";
        return false;
      }
      consume_key = target.at("consume_key").get<bool>();
    }
    json row = {{"object", object}, {"type", type}, {"open_yaw_degrees", yaw}};
    if (has_open_duration)
      row["open_duration_s"] = open_duration_s;
    if (locked)
      row["locked"] = true;
    if (initially_open)
      row["initially_open"] = true;
    if (!key_resource.empty()) {
      row["key_resource"] = key_resource;
      if (key_amount != 1.0)
        row["key_amount"] = key_amount;
      if (consume_key)
        row["consume_key"] = true;
    }
    canonical.push_back(std::move(row));
  }
  authored_interaction_targets = std::move(canonical);
  checked_interaction_geometry =
      g_scene_geometry_generation.load(std::memory_order_acquire);
  ++authored_interaction_revision;
  return true;
}

bool setAuthoredCharacterController(SceneData &scene, const json &config,
                                    std::string &error) {
  try {
    const auto profile = AppRuntime::parseCharacterControllerConfig(config);
    AppRuntime::validateScatterContacts(profile);
    if (profile.enabled && !profile.character.empty()) {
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
      for (size_t i = 0; i < AppRuntime::characterClipSlots.size(); ++i) {
        const auto *slot = AppRuntime::characterClipSlots[i];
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
    }
    if (profile.enabled) {
      const auto &flash = profile.first_person.view_model.flash_object;
      if (profile.view == AppRuntime::CharacterView::FirstPerson &&
          !flash.empty()) {
        const auto *mesh = scene.getFlatNodeMesh(flash);
        if (!mesh || !mesh->transform || !mesh->visible) {
          throw std::invalid_argument(
              "discharge object must be a visible flat mesh: " + flash);
        }
      }
      if (profile.collider_mode == AppRuntime::ColliderMode::AllStatic) {
        for (const auto &target : authored_interaction_targets) {
          const std::string door = target.at("object").get<std::string>();
          if (std::find(profile.collider_exclude.begin(),
                        profile.collider_exclude.end(),
                        door) == profile.collider_exclude.end()) {
            throw std::invalid_argument("door must be in colliders.exclude "
                                        "when colliders.mode is all_static: " +
                                        door);
          }
        }
      }
      for (const auto &collider : profile.colliders) {
        // The controller binds a terrain by its own name (height field).
        if (!scene.getFlatNodeMesh(collider) &&
            !TerrainManager::getInstance().getTerrainByName(collider)) {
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
    authored_controller = AppRuntime::characterControllerConfigJson(profile);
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

const json &authoredGameplayScript() { return authored_gameplay_script; }

bool setAuthoredGameplayScript(const json &document, std::string &error) {
  if (document.is_null()) {
    script().clear();
    script().setEnabled(true);
    authored_gameplay_script = nullptr;
    return true;
  }
  if (!document.is_object() || document.size() != 2 ||
      !document.contains("source") || !document["source"].is_string() ||
      !document.contains("enabled") || !document["enabled"].is_boolean()) {
    error = "expected {source: string, enabled: boolean}";
    return false;
  }
  const auto &source = document["source"].get_ref<const std::string &>();
  if (source.empty()) {
    script().clear();
  } else if ((authored_gameplay_script.is_null() ||
              authored_gameplay_script["source"] != source) &&
             !script().loadSource(source, error)) {
    return false;
  }
  script().setEnabled(document["enabled"].get<bool>());
  authored_gameplay_script = document;
  return true;
}

const json &authoredWindowsBuildProfile() {
  return authored_windows_build_profile;
}

namespace {

bool normalizeBuildScenes(const json &scenes, json &result,
                          std::string &error) {
  if (!scenes.is_array() || scenes.empty() || scenes.size() > 64) {
    error =
        "scenes must contain 1–64 RTP paths, starting with the startup scene";
    return false;
  }
  result = json::array();
  std::unordered_set<std::string> unique;
  for (const auto &entry : scenes) {
    if (!entry.is_string()) {
      error = "each scene must be a project-relative .rtp path";
      return false;
    }
    auto path = entry.get<std::string>();
    std::replace(path.begin(), path.end(), '\\', '/');
    if (path.empty() || path.size() > 512 || path.front() == '/' ||
        path.find_first_of(":*?\"<>|\r\n\t") != std::string::npos ||
        path.find('\0') != std::string::npos) {
      error = "invalid project-relative scene path: " + path;
      return false;
    }
    const auto file =
        std::filesystem::path(std::u8string(path.begin(), path.end()))
            .lexically_normal();
    const auto utf8 = file.generic_u8string();
    std::string canonical(utf8.begin(), utf8.end());
    std::string folded = canonical;
    for (char &c : folded) {
      if (c >= 'A' && c <= 'Z') {
        c += 'a' - 'A';
      }
    }
    if (folded.starts_with("../") || !folded.ends_with(".rtp") ||
        !unique.insert(folded).second) {
      error = "scene path must be unique and stay inside the project folder: " +
              path;
      return false;
    }
    result.push_back(std::move(canonical));
  }
  return true;
}

bool buildText(const json &profile, const char *key, std::size_t max_length,
               std::string &error) {
  const auto found = profile.find(key);
  if (found != profile.end() && found->is_string()) {
    const auto &value = found->get_ref<const std::string &>();
    if (!value.empty() && value.size() <= max_length &&
        std::none_of(value.begin(), value.end(),
                     [](unsigned char c) { return c < 32; })) {
      return true;
    }
  }
  error = std::string(key) + " must contain 1–" + std::to_string(max_length) +
          " bytes of printable text";
  return false;
}

bool validAndroidId(std::string_view id) {
  if (id.find('.') == std::string_view::npos) {
    return false;
  }
  bool first = true;
  for (const char c : id) {
    const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (first ? !letter
              : (!letter && c != '.' && c != '_' && (c < '0' || c > '9'))) {
      return false;
    }
    first = c == '.';
  }
  return !first;
}

} // namespace

bool setAuthoredWindowsBuildProfile(const json &profile, std::string &error) {
  if (profile.is_null()) {
    authored_windows_build_profile = nullptr;
    return true;
  }
  if (!profile.is_object() || profile.size() != 3 ||
      !profile.contains("scenes")) {
    error = "expected {title: string, version: string, scenes: array}";
    return false;
  }
  if (!buildText(profile, "title", 128, error) ||
      !buildText(profile, "version", 128, error)) {
    return false;
  }
  json normalized = profile;
  if (!normalizeBuildScenes(profile["scenes"], normalized["scenes"], error)) {
    return false;
  }
  authored_windows_build_profile = std::move(normalized);
  return true;
}

const json &authoredAndroidReleaseProfile() {
  return authored_android_release_profile;
}

bool validateAndroidReleaseProfile(const json &profile, json &normalized,
                                   std::string &error) {
  if (profile.is_null()) {
    normalized = nullptr;
    return true;
  }
  if (!profile.is_object() || profile.size() != 10 ||
      !profile.contains("scenes") || !profile.contains("version_code") ||
      !profile.contains("max_texture")) {
    error = "expected Android release profile fields only; signing passwords "
            "are not stored";
    return false;
  }
  if (!buildText(profile, "title", 128, error) ||
      !buildText(profile, "application_id", 150, error) ||
      !buildText(profile, "version_name", 128, error) ||
      !buildText(profile, "format", 8, error) ||
      !buildText(profile, "abi", 16, error) ||
      !buildText(profile, "keystore", 1024, error) ||
      !buildText(profile, "alias", 128, error)) {
    return false;
  }
  if (!validAndroidId(
          profile["application_id"].get_ref<const std::string &>())) {
    error = "application_id requires at least two dot-separated Android "
            "identifier segments";
    return false;
  }
  const auto &version = profile["version_code"];
  if (!version.is_number_integer() || version.get<double>() < 1 ||
      version.get<double>() > 2100000000) {
    error = "version_code must be an integer from 1 to 2100000000";
    return false;
  }
  const auto &texture = profile["max_texture"];
  if (!texture.is_number_integer() || texture.get<double>() < 32 ||
      texture.get<double>() > 4096) {
    error = "max_texture must be an integer from 32 to 4096";
    return false;
  }
  const auto &format = profile["format"].get_ref<const std::string &>();
  if (format != "apk" && format != "aab" && format != "both") {
    error = "format must be apk, aab or both";
    return false;
  }
  const auto &abi = profile["abi"].get_ref<const std::string &>();
  if (abi != "arm64" && abi != "x86_64" && abi != "both") {
    error = "abi must be arm64, x86_64 or both";
    return false;
  }
  json staged = profile;
  if (!normalizeBuildScenes(profile["scenes"], staged["scenes"], error)) {
    return false;
  }
  normalized = std::move(staged);
  return true;
}

bool setAuthoredAndroidReleaseProfile(const json &profile, std::string &error) {
  return validateAndroidReleaseProfile(profile,
                                       authored_android_release_profile, error);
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
  script().clear();
  script().setEnabled(true);
  if (design.contains("gameplay_script")) {
    std::string error;
    if (!setAuthoredGameplayScript(design.at("gameplay_script"), error)) {
      note("gameplay_script: " + error);
    }
  }
  if (design.contains("windows_build_profile")) {
    std::string error;
    if (!setAuthoredWindowsBuildProfile(design.at("windows_build_profile"),
                                        error)) {
      note("windows_build_profile: " + error);
    }
  }
  if (design.contains("android_release_profile")) {
    std::string error;
    if (!setAuthoredAndroidReleaseProfile(design.at("android_release_profile"),
                                          error)) {
      note("android_release_profile: " + error);
    }
  }
  if (design.contains("input_map")) {
    std::string error;
    if (!setAuthoredInputMap(design.at("input_map"), error)) {
      note("input_map: " + error);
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
  noteSceneDesignApplied();
  if (!problems.empty()) {
    SCENE_LOG_WARN("[GameDesign] " + apply_status);
  }
}

} // namespace Game
