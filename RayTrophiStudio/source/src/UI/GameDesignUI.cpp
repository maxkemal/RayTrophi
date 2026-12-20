#include "UI/GameDesignUI.h"
#include "VfxLibraryUI.h"
#include "../Game/VfxActors.h"
#include "Api/RtApiGameEffects.h"
#include "BreathingUI.h"
#include "UI/GameIdentityUI.h"
#include "UI/GameObjectivesUI.h"
#include "UI/GameHazardsUI.h"
#include "UI/GameStateUI.h"

#include "AnimationController.h"
#include "Api/RtApiMaterial.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiPaintWet.h"
#include "Audio/AudioService.h"
#include "Audio/AudioSynthesis.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameEffects.h"
#include "Game/GameDesign.h"
#include "Game/GameEvents.h"
#include "Game/GamePools.h"
#include "Game/GameRuntime.h"
#include "ProjectManager.h"
#include "UI/AudioSourceLabel.h"
#include "UI/AuthoringKit.h"
#include "UI/FirstPersonEffectsUI.h"
#include "UI/TransientVfxUI.h"
#include "UI/ViewModelAnimUI.h"
#include "UI/GameToolsUI.h"
#include "UI/ModuleInspectorUI.h"
#include "UIContext.h"
#include "imgui.h"
#include "json.hpp"
#include "scene_data.h"
#include "scene_ui.h"
#include "ui_modern.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <utility>
#include <vector>

namespace GameDesignUI {
namespace {

using json = nlohmann::json;

// The last failed call, shown until the next one succeeds. A message, not
// state.
std::string last_error;

void report(const rtapi::Result &result) {
  last_error = result.ok ? std::string() : result.error;
}

void drawGameAudioCues() {
  const auto *context = rtapi::boundContext();
  if (!context) {
    return;
  }

  json status;
  const auto result =
      rtapi::gameSessionCommand("audio_cues.status", json::object(), status);

  static std::string project;
  static json saved;
  static json draft;
  if (result.ok && status.contains("cues")) {
    if (project != context->active_model_path || saved != status.at("cues")) {
      project = context->active_model_path;
      saved = status.at("cues");
      draft = saved;
    }
  }

  char badge_buf[24] = {};
  const bool has_cues = result.ok && saved.is_array() && !saved.empty();
  if (has_cues) {
    std::snprintf(badge_buf, sizeof(badge_buf), "%zu", saved.size());
  }

  UI::Authoring::CardOptions opts;
  opts.badge = has_cues ? badge_buf : nullptr;
  opts.default_open = has_cues;
  opts.tooltip =
      "Synthetic gameplay sound cues with preset synthesis and seed variation";
  if (!UI::Authoring::beginCard("game_audio_cues", "Game Audio Cues", opts)) {
    return;
  }

  if (!result.ok) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    result.error.c_str());
    UI::Authoring::endCard();
    return;
  }

  static const auto presets = audio::synthesisPresets().at("presets");
  for (size_t i = 0; i < draft.size(); ++i) {
    auto &cue = draft[i];
    ImGui::PushID(static_cast<int>(i));

    std::string id = cue.value("id", std::string());
    if (UI::Authoring::textRow("cue_id", "Cue ID", id, "e.g. balloon_pop")) {
      cue["id"] = id;
    }

    const auto preset_id = cue.value("preset", std::string());
    const auto found =
        std::find_if(presets.begin(), presets.end(), [&](const auto &preset) {
          return preset.at("id") == preset_id;
        });
    if (found != presets.end()) {
      std::vector<const char *> preset_names;
      preset_names.reserve(presets.size());
      for (const auto &preset : presets) {
        preset_names.push_back(
            preset.at("name").get_ref<const std::string &>().c_str());
      }
      int preset_idx = static_cast<int>(std::distance(presets.begin(), found));
      if (UI::Authoring::comboRow("preset", "Preset", &preset_idx,
                                  preset_names.data(),
                                  static_cast<int>(preset_names.size()))) {
        const auto &chosen = presets[static_cast<size_t>(preset_idx)];
        cue["preset"] = chosen.at("id");
        cue["duration_seconds"] = chosen.value("duration_seconds", 0.25f);
      }
    } else if (ImGui::BeginCombo("Preset", preset_id.c_str())) {
      for (const auto &preset : presets) {
        const auto &key = preset.at("id").get_ref<const std::string &>();
        const auto &label = preset.at("name").get_ref<const std::string &>();
        if (ImGui::Selectable(label.c_str(), key == preset_id)) {
          cue["preset"] = key;
          cue["duration_seconds"] = preset.value("duration_seconds", 0.25f);
        }
      }
      ImGui::EndCombo();
    }

    int variants = cue.value("variants", 4);
    if (UI::Authoring::intRow("variants", "Variants", &variants, 1, 8)) {
      cue["variants"] = variants;
    }

    float duration = cue.value("duration_seconds",
                               found == presets.end()
                                   ? 0.25f
                                   : found->value("duration_seconds", 0.25f));
    if (UI::Authoring::sliderFloatRow("duration", "Duration", &duration, 0.05f,
                                      1.0f, "%.2f", {.unit = "s"})) {
      cue["duration_seconds"] = duration;
    }

    auto seed = cue.value("seed", std::uint32_t{1});
    if (ImGui::InputScalar("Seed", ImGuiDataType_U32, &seed)) {
      cue["seed"] = seed;
    }

    ImGui::BeginDisabled(draft != saved);
    if (ImGui::Button("Preview")) {
      json output;
      report(rtapi::gameSessionCommand("audio_cues.preview", {{"id", id}},
                                       output));
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool remove = ImGui::Button("Remove");
    ImGui::PopID();
    if (remove) {
      draft.erase(draft.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
    ImGui::Separator();
  }

  ImGui::BeginDisabled(draft.size() >= 32);
  if (ImGui::Button("Add cue")) {
    draft.push_back({{"id", ""}, {"preset", "balloon_pop"}, {"variants", 4}});
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(draft == saved);
  if (ImGui::Button("Apply audio cues")) {
    json output;
    report(rtapi::gameSessionCommand("audio_cues.configure", {{"cues", draft}},
                                     output));
  }
  ImGui::EndDisabled();

  UI::Authoring::endCard();
}

void drawGameSession() {
  const auto *context = rtapi::boundContext();
  if (!context) {
    return;
  }

  json status;
  const auto result =
      rtapi::gameSessionCommand("authored.status", json::object(), status);
  const bool configured =
      result.ok && status.contains("config") && !status.at("config").is_null();

  UI::Authoring::CardOptions opts;
  opts.badge = configured ? "Configured" : nullptr;
  opts.default_open = configured;
  opts.tooltip = "Game session timers and automatic play/reset flow";
  if (!UI::Authoring::beginCard("game_session", "Game Session", opts)) {
    return;
  }

  if (!result.ok) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    result.error.c_str());
    UI::Authoring::endCard();
    return;
  }

  static std::string project;
  static json saved;
  static bool initialized = false;
  static bool start_on_play = true;
  static bool auto_start = false;
  static float duration = 180.0f;
  static float finale = 8.0f;
  static float reset = 3.0f;
  // Optional metric goal: ends play early when a module metric reaches it.
  static bool goal_enabled = false;
  static std::string goal_metric = "coverage";
  static float goal_at_least = 0.65f;
  const auto &config = status.at("config");
  if (!initialized || project != context->active_model_path ||
      saved != config) {
    initialized = true;
    project = context->active_model_path;
    saved = config;
    const json values = config.is_object() ? config : json::object();
    start_on_play = values.value("start_on_play", true);
    auto_start = values.value("auto_start", false);
    duration = values.value("duration_seconds", 180.0f);
    finale = values.value("finale_seconds", 8.0f);
    reset = values.value("reset_seconds", 3.0f);
    const json goal = values.value("goal", json());
    goal_enabled = goal.is_object();
    goal_metric = goal_enabled ? goal.value("metric", std::string("coverage")) : "coverage";
    goal_at_least = goal_enabled ? goal.value("at_least", 0.65f) : 0.65f;
  }

  UI::Authoring::validationBanner(UI::Authoring::Severity::Info,
                                  "Tip: Author gameplay rules visually in "
                                  "Game Editors -> Gameplay Rules.");

  UI::Authoring::checkboxRow("start_on_play", "Start on Play", &start_on_play);
  UI::Authoring::checkboxRow(
      "auto_start", "Auto-start on person", &auto_start,
      {.tooltip = "Start when a tracked person appears"});
  UI::Authoring::floatRow("duration", "Duration", &duration, 0.25f, 0.25f,
                          3600.0f, "%.2f", {.unit = "s"});
  UI::Authoring::floatRow("finale", "Finale", &finale, 0.25f, 0.25f, 3600.0f,
                          "%.2f", {.unit = "s"});
  UI::Authoring::floatRow("reset_delay", "Reset delay", &reset, 0.25f, 0.25f,
                          3600.0f, "%.2f", {.unit = "s"});
  UI::Authoring::checkboxRow(
      "goal_enabled", "End on metric goal", &goal_enabled,
      {.tooltip = "End play early when a module metric (e.g. paint coverage) "
                  "reaches the value; posts goal.reached"});
  if (goal_enabled) {
    UI::Authoring::textRow("goal_metric", "Goal metric", goal_metric, "coverage",
                           {.tooltip = "Metric name a game module reports "
                                       "(see blackboard scene scope)"});
    UI::Authoring::floatRow("goal_at_least", "At least", &goal_at_least, 0.005f,
                            -1.0e9f, 1.0e9f, "%.3f");
  }

  if (ImGui::Button("Apply game session")) {
    json draft_json = config.is_object() ? config : json::object();
    draft_json["start_on_play"] = start_on_play;
    draft_json["auto_start"] = auto_start;
    draft_json["duration_seconds"] = duration;
    draft_json["finale_seconds"] = finale;
    draft_json["reset_seconds"] = reset;
    if (goal_enabled && !goal_metric.empty()) {
      draft_json["goal"] = {{"metric", goal_metric}, {"at_least", goal_at_least}};
    } else {
      draft_json["goal"] = nullptr;
    }
    json output;
    const auto applied =
        rtapi::gameSessionCommand("authored.configure", draft_json, output);
    report(applied);
    if (applied.ok) {
      initialized = false;
    }
  }
  if (!config.is_null()) {
    ImGui::SameLine();
    if (ImGui::Button("Remove game session")) {
      json output;
      const auto removed =
          rtapi::gameSessionCommand("authored.clear", json::object(), output);
      report(removed);
      if (removed.ok) {
        initialized = false;
      }
    }
  }

  UI::Authoring::endCard();
}

void drawInteractionTargets(const std::string &selected_object) {
  json status;
  const auto result =
      rtapi::gameSessionCommand("interaction.status", json::object(), status);
  const size_t target_count =
      (result.ok && status.contains("targets") && status["targets"].is_array())
          ? status["targets"].size()
          : 0;
  char badge_buf[24] = {};
  if (target_count > 0) {
    std::snprintf(badge_buf, sizeof(badge_buf), "%zu", target_count);
  }

  UI::Authoring::CardOptions opts;
  opts.badge = target_count > 0 ? badge_buf : nullptr;
  opts.default_open = target_count > 0;
  opts.tooltip =
      "Interactive scene objects such as doors and hinge opening angles";
  if (!UI::Authoring::beginCard("interaction_targets", "Interaction Targets",
                                opts)) {
    return;
  }

  if (!result.ok) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    result.error.c_str());
    UI::Authoring::endCard();
    return;
  }

  const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
  auto &targets = status.at("targets");
  const auto apply = [&status]() {
    json output;
    report(rtapi::gameSessionCommand(
        "interaction.configure", {{"targets", status.at("targets")}}, output));
  };
  const auto selected =
      std::find_if(targets.begin(), targets.end(), [&](const auto &target) {
        return target.at("object") == selected_object;
      });
  const float saved_yaw = selected == targets.end()
                              ? 90.0f
                              : selected->at("open_yaw_degrees").get<float>();
  static float opening_yaw = 90.0f;
  static float previous_yaw = 90.0f;
  static std::string previous_object;
  if (previous_object != selected_object || previous_yaw != saved_yaw) {
    previous_object = selected_object;
    previous_yaw = opening_yaw = saved_yaw;
  }

  if (!selected_object.empty()) {
    UI::Authoring::chip(selected_object.c_str(), tokens.accent);
    UI::Authoring::floatRow("door_yaw", "Door opening angle", &opening_yaw,
                            1.0f, -180.0f, 180.0f, "%.0f", {.unit = "deg"});
    const char *btn_label = (selected == targets.end()) ? "Add selected as door"
                                                        : "Apply door settings";
    if (ImGui::Button(btn_label)) {
      json target = {{"object", selected_object},
                     {"type", "door"},
                     {"open_yaw_degrees", opening_yaw}};
      if (selected == targets.end()) {
        targets.push_back(std::move(target));
      } else {
        *selected = std::move(target);
      }
      apply();
      UI::Authoring::endCard();
      return;
    }
  } else {
    ImGui::TextColored(tokens.text_muted,
                       "Select a door mesh with its pivot at the hinge.");
  }

  for (auto it = targets.begin(); it != targets.end(); ++it) {
    const auto &name = it->at("object").get_ref<const std::string &>();
    ImGui::PushID(name.c_str());
    const bool remove = ImGui::SmallButton("Remove");
    ImGui::SameLine();
    ImGui::TextUnformatted(name.c_str());
    ImGui::PopID();
    if (remove) {
      targets.erase(it);
      apply();
      UI::Authoring::endCard();
      return;
    }
  }

  UI::Authoring::endCard();
}

void drawPlayerInputBindings(AppRuntime::PlayerInputBindings &bindings) {
  if (!UI::Authoring::beginAdvanced("input_bindings", "Input Bindings")) {
    return;
  }

  constexpr std::array labels{"Move forward", "Move back", "Move left",
                              "Move right",   "Sprint",    "Interact",
                              "Jump",         "Crouch",
                              "Fire",         "Aim (hold)", "Reload",
                              "Lean left",    "Lean right"};
  static_assert(labels.size() ==
                static_cast<size_t>(AppRuntime::PlayerInputAction::Count));
  for (size_t action = 0; action < labels.size(); ++action) {
    auto &keys = bindings.keys[action];
    ImGui::PushID(static_cast<int>(action));
    const char *first_key =
        keys.empty() ? "Unbound" : SDL_GetScancodeName(keys.front());
    if (ImGui::BeginCombo(labels[action], first_key)) {
      for (auto key = keys.begin(); key != keys.end(); ++key) {
        ImGui::PushID(static_cast<int>(*key));
        ImGui::TextUnformatted(SDL_GetScancodeName(*key));
        ImGui::SameLine();
        const bool remove = ImGui::SmallButton("Remove");
        ImGui::PopID();
        if (remove) {
          keys.erase(key);
          break;
        }
      }
      ImGui::Separator();
      for (int code = SDL_SCANCODE_UNKNOWN + 1; code < SDL_NUM_SCANCODES;
           ++code) {
        const auto scancode = static_cast<SDL_Scancode>(code);
        if (!AppRuntime::isPlayerInputScancode(scancode) ||
            std::find(keys.begin(), keys.end(), scancode) != keys.end()) {
          continue;
        }
        const char *name = SDL_GetScancodeName(scancode);
        if (SDL_GetScancodeFromName(name) != scancode) {
          continue;
        }
        const bool already_bound =
            std::any_of(bindings.keys.begin(), bindings.keys.end(),
                        [scancode](const auto &assigned) {
                          return std::find(assigned.begin(), assigned.end(),
                                           scancode) != assigned.end();
                        });
        ImGui::PushID(code);
        const bool add =
            ImGui::Selectable(name, false,
                              already_bound ? ImGuiSelectableFlags_Disabled
                                            : ImGuiSelectableFlags_None);
        ImGui::PopID();
        if (add) {
          keys.push_back(scancode);
          break;
        }
      }
      ImGui::EndCombo();
    }
    if (keys.size() > 1) {
      ImGui::SameLine();
      ImGui::TextDisabled("+%d", static_cast<int>(keys.size() - 1));
    }
    ImGui::PopID();
  }

  constexpr std::array<Uint8, 4> mouse_buttons{
      0, SDL_BUTTON_LEFT, SDL_BUTTON_RIGHT, SDL_BUTTON_MIDDLE};
  constexpr std::array mouse_labels{"Unbound", "Left", "Right", "Middle"};
  const auto draw_mouse_binding = [&](const char *label, Uint8 &binding) {
    const auto current =
        std::find(mouse_buttons.begin(), mouse_buttons.end(), binding);
    const size_t index =
        current == mouse_buttons.end()
            ? 0
            : static_cast<size_t>(current - mouse_buttons.begin());
    if (ImGui::BeginCombo(label, mouse_labels[index])) {
      for (size_t button = 0; button < mouse_buttons.size(); ++button) {
        if (ImGui::Selectable(mouse_labels[button], button == index)) {
          binding = mouse_buttons[button];
        }
      }
      ImGui::EndCombo();
    }
  };
  draw_mouse_binding("Mouse interact", bindings.interact_mouse_button);
  draw_mouse_binding("Mouse look (hold)", bindings.look_mouse_button);
  draw_mouse_binding("Mouse fire", bindings.fire_mouse_button);
  draw_mouse_binding("Mouse aim (hold)", bindings.aim_mouse_button);
  if (ImGui::Button("Restore default bindings")) {
    bindings = AppRuntime::PlayerInputBindings{};
  }

  UI::Authoring::endAdvanced();
}

void drawPlayerController(const std::string &selected_object) {
  auto *context = rtapi::boundContext();
  if (!context) {
    return;
  }

  json status;
  const auto result =
      rtapi::gameSessionCommand("controller.status", json::object(), status);

  static json previous;
  static AppRuntime::CharacterControllerConfig draft;
  const auto &project = context->active_model_path;
  static std::string previous_project;
  if (result.ok && status.contains("character_controller")) {
    const auto &saved = status.at("character_controller");
    if (previous != saved || previous_project != project) {
      previous = saved;
      previous_project = project;
      draft = {};
      if (!saved.is_null()) {
        try {
          draft = AppRuntime::parseCharacterControllerConfig(saved);
        } catch (const std::exception &error) {
          last_error = error.what();
        }
      }
    }
  }

  const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
  UI::Authoring::CardOptions opts;
  opts.badge = draft.enabled ? "Enabled" : nullptr;
  opts.badge_color =
      draft.enabled ? tokens.success : ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
  opts.default_open = draft.enabled;
  opts.tooltip =
      "Player character, camera rig, colliders, and input bindings";
  if (!UI::Authoring::beginCard("player_controller",
                                "Player Character & Camera", opts)) {
    return;
  }

  if (!result.ok) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    result.error.c_str());
    UI::Authoring::endCard();
    return;
  }

  UI::Authoring::checkboxRow(
      "enable_tp", "Enable player character", &draft.enabled,
      {.tooltip = "Enable character control in Playtest and Player"});

  int view = static_cast<int>(draft.view);
  if (UI::Authoring::segmentedRow(
          "view", "View", &view, AppRuntime::characterViewNames.data(),
          static_cast<int>(AppRuntime::characterViewNames.size()),
          {.tooltip = "third_person: orbit/shoulder camera around a character. "
                      "first_person: eye camera; the character is optional"})) {
    draft.view = static_cast<AppRuntime::CharacterView>(view);
  }

  std::vector<std::string> animated_models;
  for (const auto &model : context->scene.importedModelContexts) {
    if (model.animator) {
      animated_models.push_back(model.importName);
    }
  }
  const std::string prev_character = draft.character;
  if (UI::Authoring::referencePickerRow(
          "character", "Character", draft.character, animated_models, "None")) {
    if (draft.character != prev_character) {
      draft.animation_clips = {};
    }
  }

  const auto actor = std::find_if(
      context->scene.importedModelContexts.begin(),
      context->scene.importedModelContexts.end(),
      [&](const auto &model) { return model.importName == draft.character; });
  if (actor != context->scene.importedModelContexts.end() && actor->animator &&
      UI::Authoring::beginAdvanced("anim_clips", "Animation Clips")) {
    std::vector<std::string> clip_names;
    for (const auto &clip : actor->animator->getAllClips()) {
      clip_names.push_back(clip.name);
    }
    for (size_t i = 0; i < AppRuntime::characterClipSlots.size(); ++i) {
      auto &selected = draft.animation_clips[i];
      UI::Authoring::referencePickerRow(AppRuntime::characterClipSlots[i],
                                        AppRuntime::characterClipSlots[i],
                                        selected, clip_names, "Automatic");
    }
    UI::Authoring::endAdvanced();
  }

  float spawn[3] = {draft.spawn.x, draft.spawn.y, draft.spawn.z};
  if (UI::Authoring::vec3Row("spawn_pos", "Spawn position", spawn, 0.05f,
                             "%.2f", {.unit = "m"})) {
    draft.spawn = Vec3(spawn[0], spawn[1], spawn[2]);
    draft.has_spawn = true;
  }

  UI::Authoring::checkboxRow("radial_gravity", "Radial gravity", &draft.radial);
  if (draft.radial) {
    float center[3] = {draft.world_center.x, draft.world_center.y,
                       draft.world_center.z};
    if (UI::Authoring::vec3Row("gravity_center", "Gravity center", center,
                               0.05f, "%.2f", {.unit = "m"})) {
      draft.world_center = Vec3(center[0], center[1], center[2]);
    }
  }

  int collider_mode = static_cast<int>(draft.collider_mode);
  if (UI::Authoring::segmentedRow(
          "collider_mode", "Colliders", &collider_mode,
          AppRuntime::colliderModeNames.data(),
          static_cast<int>(AppRuntime::colliderModeNames.size()),
          {.tooltip = "list: only the listed meshes have physics (any other mesh is a "
                      "ghost). all_static: every visible mesh without a rigid body "
                      "collides, except the exclude list, the view-model and the "
                      "character body"})) {
    draft.collider_mode = static_cast<AppRuntime::ColliderMode>(collider_mode);
    draft.colliders_object_form = true;
  }
  const bool all_static =
      draft.collider_mode == AppRuntime::ColliderMode::AllStatic;
  if (ImGui::Button(all_static ? "Always include selected"
                               : "Add selected floor or collider") &&
      !selected_object.empty() &&
      std::find(draft.colliders.begin(), draft.colliders.end(),
                selected_object) == draft.colliders.end()) {
    draft.colliders.push_back(selected_object);
  }
  for (size_t i = 0; i < draft.colliders.size(); ++i) {
    ImGui::PushID(static_cast<int>(i));
    const bool remove = ImGui::SmallButton("Remove");
    ImGui::SameLine();
    ImGui::TextUnformatted(draft.colliders[i].c_str());
    ImGui::PopID();
    if (remove) {
      draft.colliders.erase(draft.colliders.begin() +
                            static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  if (ImGui::Button("Exclude selected") && !selected_object.empty() &&
      std::find(draft.collider_exclude.begin(), draft.collider_exclude.end(),
                selected_object) == draft.collider_exclude.end()) {
    draft.collider_exclude.push_back(selected_object);
    draft.colliders_object_form = true;
  }
  for (size_t i = 0; i < draft.collider_exclude.size(); ++i) {
    ImGui::PushID(static_cast<int>(1000 + i));
    const bool remove = ImGui::SmallButton("Remove");
    ImGui::SameLine();
    ImGui::Text("excluded: %s", draft.collider_exclude[i].c_str());
    ImGui::PopID();
    if (remove) {
      draft.collider_exclude.erase(draft.collider_exclude.begin() +
                                   static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  {
    const auto &live = AppRuntime::characterController();
    if (live.ready()) {
      ImGui::TextDisabled("%zu visible meshes without collider",
                          live.ghostMeshCount());
      for (const auto &name : live.ghostMeshSample()) {
        ImGui::BulletText("%s", name.c_str());
      }
    } else {
      ImGui::TextDisabled("Visible meshes without collider: start Playtest to measure");
    }
  }

  // Every field controller.configure accepts is editable here (CLAUDE.md §1, reverse
  // direction). Ranges match parseCharacterControllerConfig.
  UI::Authoring::floatRow("walk_speed", "Walk speed", &draft.move_speed, 0.05f,
                          0.0f, 50.0f, "%.2f", {.unit = "m/s"});
  UI::Authoring::floatRow("run_speed", "Run speed", &draft.run_speed, 0.05f,
                          draft.move_speed, 50.0f, "%.2f", {.unit = "m/s"});
  UI::Authoring::floatRow("spawn_yaw", "Spawn yaw", &draft.spawn_yaw, 1.0f,
                          -360.0f, 360.0f, "%.0f", {.unit = "deg"});
  UI::Authoring::checkboxRow("cam_rel_move", "Camera-relative move",
                             &draft.camera_relative_movement);
  UI::Authoring::floatRow("reach_dist", "Interaction reach",
                          &draft.reach_distance, 0.05f, 0.0f, 10.0f, "%.2f",
                          {.unit = "m"});

  if (draft.view == AppRuntime::CharacterView::FirstPerson &&
      UI::Authoring::beginAdvanced("fp_camera", "First-person camera")) {
    auto &fp = draft.first_person;
    UI::Authoring::floatRow("fp_eye", "Eye height", &fp.eye_height, 0.01f, 0.1f,
                            draft.capsule_height + 0.5f, "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("fp_crouch_eye", "Crouched eye height",
                            &fp.crouch_eye_height, 0.01f, 0.1f, fp.eye_height,
                            "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("fp_fov", "Field of view", &fp.fov_deg, 0.5f, 0.0f,
                            150.0f, "%.1f",
                            {.tooltip = "Vertical. 0 keeps the scene camera FOV; "
                                        "otherwise 10..150",
                             .unit = "deg"});
    UI::Authoring::floatRow("fp_pitch_min", "Pitch down limit", &fp.pitch_min_deg,
                            0.5f, -89.0f, 0.0f, "%.0f", {.unit = "deg"});
    UI::Authoring::floatRow("fp_pitch_max", "Pitch up limit", &fp.pitch_max_deg,
                            0.5f, 0.0f, 89.0f, "%.0f", {.unit = "deg"});
    int body = static_cast<int>(fp.body);
    if (UI::Authoring::segmentedRow(
            "fp_body", "Body", &body, AppRuntime::firstPersonBodyNames.data(),
            static_cast<int>(AppRuntime::firstPersonBodyNames.size()),
            {.tooltip = "Character meshes during play. hidden: gone, shadow too. "
                        "visible: drawn. shadow_only: the camera does not see them "
                        "but they cast shadows (Vulkan; OptiX shows them)"})) {
      fp.body = static_cast<AppRuntime::FirstPersonBody>(body);
    }
    UI::Authoring::floatRow("fp_bob_amp", "Head bob height", &fp.head_bob.amplitude,
                            0.002f, 0.0f, 0.3f, "%.3f",
                            {.tooltip = "Vertical bob while walking; 0 with sway 0 = off. "
                                        "The interaction ray never bobs",
                             .unit = "m"});
    UI::Authoring::floatRow("fp_bob_sway", "Head bob sway", &fp.head_bob.sway, 0.002f,
                            0.0f, 0.3f, "%.3f", {.unit = "m"});
    UI::Authoring::floatRow("fp_bob_cycle", "Bob cycle length",
                            &fp.head_bob.cycle_length, 0.05f, 0.2f, 10.0f, "%.2f",
                            {.tooltip = "Distance walked per full left-right cycle",
                             .unit = "m"});
    UI::Authoring::floatRow("fp_dip_k", "Landing dip per speed", &fp.land_dip.per_speed,
                            0.001f, 0.0f, 0.2f, "%.3f",
                            {.tooltip = "Eye dip per m/s of landing speed; 0 = off",
                             .unit = "m per m/s"});
    UI::Authoring::floatRow("fp_dip_max", "Landing dip max", &fp.land_dip.max, 0.01f,
                            0.0f, 1.0f, "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("fp_dip_recover", "Landing dip recover",
                            &fp.land_dip.recover_s, 0.01f, 0.05f, 3.0f, "%.2f",
                            {.unit = "s"});
    // View-model (F6): a scene object held in front of the eye.
    auto &vm = fp.view_model;
    UI::Authoring::textRow(
        "fp_vm_object", "View-model object", vm.object, "Off",
        {.tooltip = "Scene object name held in front of the eye; empty = off"});
    float vm_offset[3] = {vm.offset.x, vm.offset.y, vm.offset.z};
    if (UI::Authoring::vec3Row("fp_vm_offset", "View-model offset", vm_offset,
                               0.01f, "%.2f",
                               {.tooltip = "Camera space: x right, y up, z back",
                                .unit = "m"})) {
      vm.offset = Vec3(std::clamp(vm_offset[0], -2.0f, 2.0f),
                       std::clamp(vm_offset[1], -2.0f, 2.0f),
                       std::clamp(vm_offset[2], -2.0f, 2.0f));
    }
    float vm_rot[3] = {vm.rotation_deg.x, vm.rotation_deg.y, vm.rotation_deg.z};
    if (UI::Authoring::vec3Row("fp_vm_rot", "View-model rotation", vm_rot, 1.0f,
                               "%.1f", {.unit = "deg"})) {
      vm.rotation_deg = Vec3(std::clamp(vm_rot[0], -360.0f, 360.0f),
                             std::clamp(vm_rot[1], -360.0f, 360.0f),
                             std::clamp(vm_rot[2], -360.0f, 360.0f));
    }
    UI::Authoring::floatRow("fp_vm_fov", "View-model FOV", &vm.fov_deg, 0.5f, 0.0f,
                            150.0f, "%.1f",
                            {.tooltip = "0 = camera FOV", .unit = "deg"});
    UI::Authoring::floatRow(
        "fp_vm_depth", "View-model depth scale", &vm.depth_scale, 0.005f, 0.01f,
        1.0f, "%.3f",
        {.tooltip = "Pulls the item toward the eye so it never sinks into walls; "
                    "1 = true size"});
    // Held-tool clearance (P2): retract and tilt the item when a wall is ahead.
    auto &vc = vm.clearance;
    UI::Authoring::floatRow(
        "fp_vm_clr_len", "Clearance reach", &vc.length_m, 0.01f, 0.0f, 2.0f, "%.2f",
        {.tooltip = "True-scale probe length from the eye along the view; the held "
                    "item retracts and tilts up as a wall enters it. 0 = off",
         .unit = "m"});
    UI::Authoring::floatRow(
        "fp_vm_clr_radius", "Clearance radius", &vc.radius_m, 0.005f, 0.005f, 0.3f,
        "%.3f", {.tooltip = "Radius of the probe sphere", .unit = "m"});
    UI::Authoring::floatRow(
        "fp_vm_clr_raise", "Clearance raise", &vc.raise_deg, 0.5f, 0.0f, 80.0f, "%.1f",
        {.tooltip = "Muzzle-up tilt at full obstruction", .unit = "deg"});
    UI::Authoring::floatRow(
        "fp_vm_clr_retract", "Clearance retract", &vc.retract_m, 0.01f, 0.0f, 2.0f,
        "%.2f",
        {.tooltip = "Pull toward the eye at full obstruction; 0 = 60% of the reach",
         .unit = "m"});
    UI::Authoring::floatRow(
        "fp_vm_clr_resp", "Clearance response", &vc.response_s, 0.005f, 0.0f, 1.0f,
        "%.3f", {.tooltip = "Smoothing time; 0 = snap", .unit = "s"});
    UI::Authoring::floatRow(
        "fp_vm_clr_fire", "Clearance fire block", &vc.fire_block, 0.01f, 0.0f, 1.01f,
        "%.2f",
        {.tooltip = "Obstruction at or above this refuses firing "
                    "(character.fire_blocked, other = clearance); above 1 = never"});
    drawViewModelAnimation(vm);
    drawFirstPersonEffects(fp, selected_object);
    UI::Authoring::endAdvanced();
  }

  if (draft.view == AppRuntime::CharacterView::ThirdPerson &&
      UI::Authoring::beginAdvanced("tp_camera", "Third-person camera")) {
    UI::Authoring::floatRow("cam_dist", "Distance", &draft.third_person.distance,
                            0.05f, 0.5f, 30.0f, "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("cam_height", "Height", &draft.third_person.height,
                            0.05f, 0.0f, 10.0f, "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("cam_shoulder", "Shoulder offset",
                            &draft.third_person.shoulder, 0.01f, -5.0f, 5.0f,
                            "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("cam_smoothing", "Smoothing",
                            &draft.third_person.smoothing, 0.1f, 0.0f, 40.0f,
                            "%.1f", {.unit = "1/s"});
    UI::Authoring::endAdvanced();
  }

  if (UI::Authoring::beginAdvanced("look", "Look")) {
    UI::Authoring::checkboxRow("free_look", "Free mouse look",
                               &draft.mouse_look_without_button);
    UI::Authoring::checkboxRow("invert_y", "Invert mouse Y",
                               &draft.invert_mouse_y);
    UI::Authoring::floatRow("mouse_sens", "Mouse sensitivity",
                            &draft.mouse_sensitivity, 0.0001f, 0.0005f, 0.025f,
                            "%.4f", {.unit = "rad/count"});
    UI::Authoring::endAdvanced();
  }

  if (UI::Authoring::beginAdvanced("motor", "Movement & collision")) {
    UI::Authoring::floatRow("capsule_r", "Capsule radius",
                            &draft.capsule_radius, 0.01f, 0.1f, 1.0f, "%.2f",
                            {.unit = "m"});
    UI::Authoring::floatRow("capsule_h", "Capsule height",
                            &draft.capsule_height, 0.01f,
                            2.0f * draft.capsule_radius, 4.0f, "%.2f",
                            {.unit = "m"});
    UI::Authoring::floatRow("jump_speed", "Jump speed", &draft.jump_speed,
                            0.05f, 0.0f, 20.0f, "%.2f", {.unit = "m/s"});
    UI::Authoring::floatRow("gravity", "Gravity", &draft.gravity, 0.05f, 0.0f,
                            100.0f, "%.2f", {.unit = "m/s^2"});
    UI::Authoring::floatRow("max_slope", "Max walkable slope",
                            &draft.max_slope_deg, 0.5f, 1.0f, 89.0f, "%.1f",
                            {.unit = "deg"});
    UI::Authoring::floatRow("step_height", "Step height", &draft.step_height,
                            0.01f, 0.0f, 2.0f, "%.2f", {.unit = "m"});
    UI::Authoring::floatRow("char_mass", "Character mass", &draft.mass_kg, 0.5f, 1.0f,
                            1000.0f, "%.1f", {.unit = "kg"});
    UI::Authoring::floatRow("push_strength", "Push strength", &draft.push_strength_n, 5.0f,
                            0.0f, 20000.0f, "%.0f", {.unit = "N"});
    UI::Authoring::floatRow("ground_snap", "Ground snap", &draft.ground_snap,
                            0.01f, 0.05f, 10.0f, "%.2f", {.unit = "m"});
    UI::Authoring::endAdvanced();
  }

  if (UI::Authoring::beginAdvanced("feel", "Movement feel")) {
    UI::Authoring::floatRow(
        "ground_accel", "Ground acceleration", &draft.ground_accel, 0.5f, 0.0f,
        500.0f, "%.1f",
        {.tooltip = "0 = instant (legacy). FPS-like: 40..80", .unit = "m/s^2"});
    UI::Authoring::floatRow(
        "ground_decel", "Ground deceleration", &draft.ground_decel, 0.5f, 0.0f,
        500.0f, "%.1f",
        {.tooltip = "Used with no input; 0 = same as acceleration",
         .unit = "m/s^2"});
    UI::Authoring::floatRow(
        "air_control", "Air control", &draft.air_control, 0.01f, 0.0f, 1.0f,
        "%.2f",
        {.tooltip = "Fraction of ground acceleration available in the air "
                    "(only with acceleration > 0)"});
    UI::Authoring::floatRow(
        "coyote", "Coyote time", &draft.coyote_time_s, 0.005f, 0.0f, 0.5f,
        "%.3f",
        {.tooltip = "Jump still allowed this long after leaving a ledge",
         .unit = "s"});
    UI::Authoring::floatRow(
        "jump_buffer", "Jump buffer", &draft.jump_buffer_s, 0.005f, 0.0f, 0.5f,
        "%.3f",
        {.tooltip = "A jump pressed this long before landing still fires",
         .unit = "s"});
    UI::Authoring::floatRow(
        "footstep", "Footstep stride", &draft.footstep_stride, 0.05f, 0.0f,
        10.0f, "%.2f",
        {.tooltip = "Distance between character.footstep events; 0 = none",
         .unit = "m"});
    UI::Authoring::endAdvanced();
  }

  if (UI::Authoring::beginAdvanced("crouch", "Crouch")) {
    UI::Authoring::floatRow(
        "crouch_h", "Crouched capsule height", &draft.crouch_height, 0.01f, 0.0f,
        draft.capsule_height, "%.2f",
        {.tooltip = "0 disables crouching; otherwise at least 2 x capsule radius",
         .unit = "m"});
    UI::Authoring::floatRow("crouch_speed", "Crouch speed", &draft.crouch_speed,
                            0.05f, 0.0f, 50.0f, "%.2f", {.unit = "m/s"});
    UI::Authoring::checkboxRow("crouch_toggle", "Toggle (not hold)",
                               &draft.crouch_toggle);
    UI::Authoring::floatRow("crouch_blend", "Eye blend time",
                            &draft.crouch_transition_s, 0.01f, 0.0f, 2.0f,
                            "%.2f", {.unit = "s"});
    UI::Authoring::endAdvanced();
  }

  if (UI::Authoring::beginAdvanced("fire_aim", "Fire and aim")) {
    UI::Authoring::floatRow(
        "fire_range", "Fire range", &draft.fire.range, 0.5f, 0.0f, 1000.0f, "%.1f",
        {.tooltip = "m; 0 = fire off. Ray from the steady eye vs. Jolt colliders; "
                    "posts character.fire / character.hit",
         .unit = "m"});
    UI::Authoring::floatRow("fire_cooldown", "Fire cooldown", &draft.fire.cooldown_s,
                            0.01f, 0.0f, 10.0f, "%.2f", {.unit = "s"});
    drawFireMode(draft.fire);
    drawFireCost(draft.fire.cost);
    UI::Authoring::floatRow("aim_fov", "Aim FOV", &draft.aim.fov_deg, 0.5f, 0.0f,
                            150.0f, "%.1f",
                            {.tooltip = "0 = no zoom; otherwise 5..150",
                             .unit = "deg"});
    if (draft.aim.fov_deg > 0.0f && draft.aim.fov_deg < 5.0f) {
      draft.aim.fov_deg = 5.0f;   // the parser accepts 0 or 5..150
    }
    UI::Authoring::floatRow("aim_blend", "Aim transition", &draft.aim.transition_s,
                            0.01f, 0.0f, 2.0f, "%.2f", {.unit = "s"});
    UI::Authoring::floatRow("aim_look", "Aim look scale", &draft.aim.look_scale,
                            0.01f, 0.05f, 2.0f, "%.2f",
                            {.tooltip = "Look sensitivity multiplier while aiming"});
    drawAimDepthOfField(draft.aim.dof);
    UI::Authoring::endAdvanced();
  }

  if (UI::Authoring::beginAdvanced("gamepad", "Gamepad")) {
    auto &pad = draft.gamepad;
    UI::Authoring::checkboxRow(
        "pad_on", "Enabled", &pad.enabled,
        {.tooltip = "Left stick move, right stick look, A jump, B crouch, "
                    "L3 sprint"});
    UI::Authoring::floatRow("pad_dead", "Deadzone", &pad.deadzone, 0.01f, 0.0f,
                            0.9f, "%.2f");
    UI::Authoring::floatRow("pad_speed", "Look speed", &pad.look_speed_deg, 1.0f,
                            10.0f, 1080.0f, "%.0f", {.unit = "deg/s"});
    UI::Authoring::floatRow("pad_curve", "Response exponent",
                            &pad.response_exponent, 0.05f, 1.0f, 4.0f, "%.2f");
    UI::Authoring::checkboxRow("pad_invert", "Invert Y", &pad.invert_y);
    UI::Authoring::endAdvanced();
  }

  if (draft.reach_distance > 0.0f &&
      UI::Authoring::beginAdvanced("reach", "Reach animation")) {
    UI::Authoring::floatRow("reach_jump", "Reach jump height",
                            &draft.reach_jump_height, 0.01f, 0.0f, 1.0f, "%.2f",
                            {.unit = "m"});
    UI::Authoring::floatRow("reach_dur", "Reach duration",
                            &draft.reach_duration, 0.01f, 0.1f, 2.0f, "%.2f",
                            {.unit = "s"});
    UI::Authoring::floatRow("reach_contact", "Contact fraction",
                            &draft.reach_contact_fraction, 0.01f, 0.05f, 0.95f,
                            "%.2f");
    UI::Authoring::endAdvanced();
  }

  drawPlayerInputBindings(draft.input_bindings);

  if (ImGui::Button("Apply player settings")) {
    json output;
    report(rtapi::gameSessionCommand("controller.configure",
                                     AppRuntime::characterControllerConfigJson(draft),
                                     output));
  }

  UI::Authoring::endCard();
}

// Multi-line text box over a std::string (no imgui_stdlib dependency).
bool inputMultilineString(const char *id, std::string &text, float height) {
  std::vector<char> buffer(std::max<size_t>(4096, text.size() + 512), '\0');
  std::copy(text.begin(), text.end(), buffer.begin());
  if (ImGui::InputTextMultiline(id, buffer.data(), buffer.size(),
                                ImVec2(-1.0f, height))) {
    text.assign(buffer.data());
    return true;
  }
  return false;
}

// Effect presets (module game.effects). The draft is a UI-side copy of
// game_design.effects with each action as JSON text; Apply validates it through
// Game::setAuthoredEffects and only then does the core change.
struct EffectPresetDraft {
  std::string name;
  std::string description;
  std::vector<std::string> actions; // one JSON object per entry
  std::string actorCopyKey;
};

#include "VfxComposer.inl"

void drawGameEffects(bool inspector = false) {
  auto *context = rtapi::boundContext();
  if (!context) {
    return;
  }

  const json &saved = Game::authoredEffects();
  static std::string project;
  static json loaded;
  static std::vector<EffectPresetDraft> draft;
  static bool dirty = false;
  static int selected = 0;
  static std::string apply_error;
  static std::string play_error;
  static std::string new_name;

  if (project != context->active_model_path || (!dirty && loaded != saved)) {
    project = context->active_model_path;
    loaded = saved;
    dirty = false;
    apply_error.clear();
    draft.clear();
    if (saved.is_object()) {
      for (auto it = saved.begin(); it != saved.end(); ++it) {
        EffectPresetDraft preset;
        preset.name = it.key();
        if (it.value().is_object()) {
          preset.description = it.value().value("description", std::string());
          const auto found = it.value().find("actions");
          if (found != it.value().end() && found->is_array()) {
            for (const auto &action : *found) {
              preset.actions.push_back(action.dump(2));
            }
          }
        }
        draft.push_back(std::move(preset));
      }
    }
    selected = std::clamp(selected, 0,
                          std::max(0, static_cast<int>(draft.size()) - 1));
  }

  char badge_buf[24] = {};
  if (!draft.empty()) {
    std::snprintf(badge_buf, sizeof(badge_buf), "%zu", draft.size());
  }
  UI::Authoring::CardOptions opts;
  opts.badge = draft.empty() ? nullptr : badge_buf;
  opts.default_open = !draft.empty();
  opts.tooltip = "Named, reusable action lists played by the effect.play rule "
                 "action (hit flash, pickup sparkle, door slam)";
  if (!inspector && !UI::Authoring::beginCard("game_effects", "Effects", opts)) {
    return;
  }

  const bool playtest = Game::playtestActive();
  if (playtest) {
    ImGui::TextDisabled("Editing is locked during playtest.");
  }

  ImGui::BeginDisabled(playtest);

  if (inspector) {
      Composer::begin(project, draft, selected, dirty, apply_error);
  }
  const bool stale = dirty && loaded != saved;
  const bool incomplete = dirty && Composer::incomplete(draft);
  const auto commands = VfxLibraryUI::toolbar(inspector, dirty, apply_error, stale, incomplete);
  std::vector<std::string> names;
  for (const auto &preset : draft) {
    names.push_back(preset.name);
  }
  if (!draft.empty()) {
    selected = std::clamp(selected, 0, static_cast<int>(draft.size()) - 1);
    if (ImGui::BeginCombo("Preset", draft[static_cast<size_t>(selected)].name.c_str())) {
      for (size_t i = 0; i < draft.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::Selectable(draft[i].name.c_str(),
                              static_cast<int>(i) == selected)) {
          selected = static_cast<int>(i);
        }
        ImGui::PopID();
      }
      ImGui::EndCombo();
    }
  } else {
    ImGui::TextDisabled("No effect presets.");
  }

  // Add preset.
  UI::Authoring::textRow("effect_new_name", "New preset", new_name, "preset name");
  const bool name_taken =
      std::find(names.begin(), names.end(), new_name) != names.end();
  ImGui::BeginDisabled(new_name.empty() || name_taken);
  if (ImGui::Button("Add preset")) {
    draft.push_back({new_name, std::string(), {}});
    selected = static_cast<int>(draft.size()) - 1;
    new_name.clear();
    dirty = true;
  }
  ImGui::EndDisabled();

  if (!draft.empty()) {
    auto &preset = draft[static_cast<size_t>(selected)];
    if (inspector) {
        Composer::link(preset, dirty, apply_error);
    }
    if (!inspector) {
        VfxLibraryUI::beside("Rename to new name");
    }
    const bool rename_blocked =
        new_name.empty() || name_taken;
    ImGui::BeginDisabled(rename_blocked);
    if (ImGui::Button("Rename to new name")) {
      preset.name = new_name;
      new_name.clear();
      dirty = true;
    }
    ImGui::EndDisabled();
    VfxLibraryUI::beside("Delete preset");
    const bool remove_preset = ImGui::Button("Delete preset");

    ImGui::PushID(static_cast<int>(selected));
    dirty |= UI::Authoring::textRow("effect_desc", "Description", preset.description,
                           "what this effect is for");

    int remove_at = -1;
    int move_from = -1;
    int move_to = -1;
    for (size_t i = 0; i < preset.actions.size(); ++i) {
      ImGui::PushID(static_cast<int>(i));
      ImGui::Separator();
      ImGui::Text("Action %zu", i + 1);
      VfxLibraryUI::beside("Up");
      if (ImGui::SmallButton("Up") && i > 0) {
        move_from = static_cast<int>(i);
        move_to = static_cast<int>(i) - 1;
      }
      VfxLibraryUI::beside("Down");
      if (ImGui::SmallButton("Down") && i + 1 < preset.actions.size()) {
        move_from = static_cast<int>(i);
        move_to = static_cast<int>(i) + 1;
      }
      VfxLibraryUI::beside("Remove");
      if (ImGui::SmallButton("Remove")) {
        remove_at = static_cast<int>(i);
      }
      dirty |= TransientVfxUI::draw(preset.actions[i], inspector && i == 0 && Composer::focusCurves,
                                    inspector ? Composer::actorFor(preset) : std::string());
      if ((!inspector || ImGui::CollapsingHeader("Action JSON")) &&
          inputMultilineString("##action_json", preset.actions[i],
                               ImGui::GetTextLineHeight() * 6.0f)) {
        dirty = true;
      }
      json parsed = json::parse(preset.actions[i], nullptr, false);
      if (parsed.is_discarded() || !parsed.is_object()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Warning,
                                        "Not a valid JSON object yet.");
      }
      ImGui::PopID();
    }
    if (remove_at >= 0) {
      preset.actions.erase(preset.actions.begin() + remove_at);
      dirty = true;
    }
    if (move_from >= 0) {
      std::swap(preset.actions[static_cast<size_t>(move_from)],
                preset.actions[static_cast<size_t>(move_to)]);
      dirty = true;
    }
    ImGui::Separator();
    dirty |= TransientVfxUI::add(preset.actions);
    if (ImGui::Button("Add action")) {
      preset.actions.push_back(
          "{\n  \"type\": \"light.pulse\",\n  \"lights\": \"\",\n  "
          "\"intensity\": 5.0,\n  \"duration_s\": 0.3\n}");
      dirty = true;
    }
    ImGui::PopID();

    if (remove_preset) {
      draft.erase(draft.begin() + selected);
      selected = std::max(0, selected - 1);
      dirty = true;
    }
  }

  ImGui::BeginDisabled(!dirty);
  if ((!inspector && ImGui::Button("Discard preset edits")) || commands.discard) {
    apply_error.clear();
    dirty = false;
    loaded = nullptr;
  }
  ImGui::BeginDisabled(stale || incomplete);
  if ((!inspector && ImGui::Button("Apply")) || commands.apply) {
    apply_error.clear();
    json built = json::object();
    bool ok = true;
    for (const auto &preset : draft) {
      json entry = json::object();
      if (!preset.description.empty()) {
        entry["description"] = preset.description;
      }
      entry["actions"] = json::array();
      for (size_t i = 0; i < preset.actions.size(); ++i) {
        json action = json::parse(preset.actions[i], nullptr, false);
        if (action.is_discarded()) {
          apply_error = "preset '" + preset.name + "' action " +
                        std::to_string(i + 1) + ": invalid JSON";
          ok = false;
          break;
        }
        entry["actions"].push_back(std::move(action));
      }
      if (!ok) {
        break;
      }
      built[preset.name] = std::move(entry);
    }
    if (ok) {
      std::string error;
      if (Game::setAuthoredEffects(built, error)) {
        ProjectManager::getInstance().markModified();
        dirty = false;
      } else {
        apply_error = error; // keep the draft so the author can fix it
      }
    }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  ImGui::EndDisabled(); // playtest lock

  if (!apply_error.empty()) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    apply_error.c_str());
  }

  // Test play: only meaningful while the playtest runs the rule world.
  VfxLibraryUI::beside("Play at origin");
  ImGui::BeginDisabled(!playtest || draft.empty() || dirty);
  if (ImGui::Button("Play at origin")) {
    play_error.clear();
    std::string error;
    if (!Game::playEffect(context->scene,
                          draft[static_cast<size_t>(selected)].name,
                          Game::Event{}, error)) {
      play_error = error;
    }
  }
  ImGui::EndDisabled();
  if (!play_error.empty()) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    play_error.c_str());
  }
  if (dirty) {
    ImGui::TextDisabled("Unapplied changes. Apply before playing.");
  }

  if (!inspector) {
      UI::Authoring::endCard();
  }
}

// Entity pools (module game.pools). Pools are defined by `pool:<name>` entity tags, so the
// card lists what the tags currently define and tags/untags the selected object through the
// same authored-components patch the IPC uses (undo + project dirty included).
void drawGamePools(const std::string &selected_object) {
  const bool playtest = Game::playtestActive();
  const json status = Game::poolsStatus();
  const json pools = status.contains("pools") ? status["pools"] : json::object();
  char badge_buf[24] = {};
  if (!pools.empty()) {
    std::snprintf(badge_buf, sizeof(badge_buf), "%zu", pools.size());
  }
  UI::Authoring::CardOptions opts;
  opts.badge = pools.empty() ? nullptr : badge_buf;
  opts.default_open = !pools.empty();
  opts.tooltip = "Pre-placed hidden objects tagged pool:<name>, activated and recycled by "
                 "the entity.activate / entity.release rule actions";
  if (!UI::Authoring::beginCard("game_pools", "Pools", opts)) {
    return;
  }
  if (pools.empty()) {
    ImGui::TextDisabled("No object is tagged pool:<name>.");
  }
  for (auto it = pools.begin(); it != pools.end(); ++it) {
    const json &pool = it.value();
    if (playtest) {
      ImGui::Text("%s: %d members, %d active, %d free, %llu recycled", it.key().c_str(),
                  pool.value("members", 0), pool.value("active", 0), pool.value("free", 0),
                  static_cast<unsigned long long>(pool.value("recycled", 0ull)));
    } else {
      ImGui::Text("%s: %d members", it.key().c_str(), pool.value("members", 0));
    }
    if (pool.value("missing", 0) > 0) {
      ImGui::SameLine();
      ImGui::TextDisabled("(%d tagged names are not scene objects)", pool.value("missing", 0));
    }
  }

  ImGui::BeginDisabled(playtest);
  static std::string pool_name;
  UI::Authoring::textRow("pool_new_name", "Pool", pool_name, "pool name");
  const std::string current_pool =
      selected_object.empty() ? std::string() : Game::poolOfEntity(selected_object);
  const bool name_ok =
      !pool_name.empty() && pool_name.size() <= 64 &&
      std::all_of(pool_name.begin(), pool_name.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.';
      });
  const auto patchTags = [&](const std::vector<std::string> &tags) {
    json entity = json::object();
    const json &authored = Game::authoredComponents();
    if (const auto found = authored.find(selected_object);
        found != authored.end() && found->is_object()) {
      entity = *found;
    }
    entity["tags"] = tags;
    json output;
    report(rtapi::gameComponentsCommand(
        "authored.patch", json{{"entities", json{{selected_object, std::move(entity)}}}},
        output));
    Game::poolsRefresh();
  };
  const auto currentTags = [&]() {
    std::vector<std::string> tags;
    const json &authored = Game::authoredComponents();
    if (const auto found = authored.find(selected_object); found != authored.end()) {
      const auto list = found->find("tags");
      if (list != found->end() && list->is_array()) {
        for (const auto &tag : *list) {
          if (tag.is_string()) {
            tags.push_back(tag.get<std::string>());
          }
        }
      }
    }
    return tags;
  };
  ImGui::BeginDisabled(selected_object.empty() || !name_ok);
  const std::string tag_label = selected_object.empty() ? std::string("Tag selected object")
                                                        : "Tag '" + selected_object + "'";
  if (ImGui::Button(tag_label.c_str())) {
    auto tags = currentTags();
    const std::string tag = "pool:" + pool_name;
    if (std::find(tags.begin(), tags.end(), tag) == tags.end()) {
      tags.push_back(tag);
    }
    patchTags(tags);
  }
  ImGui::EndDisabled();
  if (!current_pool.empty()) {
    ImGui::SameLine();
    if (ImGui::Button("Untag")) {
      auto tags = currentTags();
      tags.erase(std::remove(tags.begin(), tags.end(), "pool:" + current_pool), tags.end());
      patchTags(tags);
    }
    ImGui::TextDisabled("Selected object is in pool '%s'.", current_pool.c_str());
  }
  ImGui::EndDisabled();
  if (playtest) {
    ImGui::TextDisabled("Tagging is locked during playtest.");
  }
  UI::Authoring::endCard();
}

bool addPaintMaterial(const std::string &object, rtapi::MaterialInfo material,
                      int resolution) {
  for (const auto &other : rtapi::listObjects()) {
    if (other == object) {
      continue;
    }
    const auto slots = rtapi::objectMaterials(other);
    if (std::find(slots.begin(), slots.end(), material.name) == slots.end()) {
      continue;
    }
    std::string clone;
    auto result =
        rtapi::createMaterial(material.type, object + "_Paint_" + material.name,
                              clone, material.name);
    if (result.ok) {
      result = rtapi::assignMaterial(object, clone, material.name);
    }
    if (result.ok) {
      result = rtapi::getMaterial(clone, material);
    }
    if (!result.ok) {
      report(result);
      return false;
    }
    break;
  }
  rtapi::WetPaintSurfaceRuntimeInfo info;
  const auto result =
      rtapi::addWetPaintSurface(object, material.id, resolution, info);
  report(result);
  return result.ok;
}

// Unsent demo form. Re-read from the live demo whenever it is (re)configured
// elsewhere (IPC, project load), so the form never contradicts the core.
struct DemoDraft {
  int balloons = 5;
  int particles_per_balloon = 1800;
  int seed = 417;
  float interval_min = 2.5f;
  float interval_max = 5.0f;
  float respawn_seconds = 3.5f;
  float birth_seconds = 0.75f;
  bool autostart = false;
  std::string interaction_mode = "carry";
  bool body_controls = false;
  // Body proxy (Paint/BalloonBodyProxy.h); body controls always run on Jolt.
  bool jolt_drop_cycle = false;
  std::string hand_contact = "auto";
  float body_pop_speed = 1.8f;
  std::string body_pop_bones = "hands";
  bool jolt_motion = false;
  bool impact_soft_body = true;
  float wind_strength = 0.25f;
  float size_min = 1.0f;
  float size_max = 1.0f;
  float idle_reset_seconds = 0.0f;          // 0 = off
  std::vector<std::array<float, 3>> colors; // empty: the core's default palette
  std::string pop_sound;      // audio source id; empty = silent pops
  std::string surprise_sound; // empty: the pop sound, brighter
  float surprise_chance = 0.1f;
  int sparkles =
      90; // firework sparks per surprise pop / milestone burst, 0 = off
  bool sparkle_trails = true;
  float drop_sparks =
      0.25f; // chance a sampled paint drop contact sparks, 0 = off
  bool drop_trails = true; // paint drops leave trails in their colour
  float burst_clumpiness =
      0.7f; // pop shape: 0 = even fine spray, 1 = ligaments/clumps/blobs
  int burst_jets_max = 10;            // ligaments per pop drawn from 3..this
  float room_goal = 0.5f;             // 0 = no shared goal
  float finale_reset_seconds = 10.0f; // 0 = no auto reset after the finale
  std::string celebrate_sound;
  float float_amplitude = 0.08f; // m, 0 = still
  float drift_speed = 0.12f;     // m/s, 0 = no wandering
  bool spawn_auto = true;        // from the paint surfaces
  float spawn_min[3] = {-3.0f, 0.8f, -3.0f};
  float spawn_max[3] = {3.0f, 2.8f, 2.8f};
  std::vector<std::string> visual_nodes; // empty: particle balloons
  std::string synced_from; // config dump the draft was last loaded from
};
DemoDraft draft;

json demoCommand(const char *operation, const json &config = json::object(),
                 bool report_result = true) {
  std::string output;
  const auto result =
      rtapi::wetPaintDemoCommand(operation, config.dump(), output);
  if (report_result) {
    report(result); // the per-frame status read must not wipe the last error
  }
  if (!result.ok) {
    return json();
  }
  try {
    return json::parse(output);
  } catch (...) {
    return json();
  }
}

void syncDraft(const json &config) {
  if (!config.is_object() || config.empty()) {
    return;
  }
  const std::string dump = config.dump();
  if (dump == draft.synced_from) {
    return;
  }
  draft.synced_from = dump;
  draft.balloons = config.value("balloons", draft.balloons);
  draft.particles_per_balloon =
      config.value("particles_per_balloon", draft.particles_per_balloon);
  draft.seed = config.value("seed", draft.seed);
  draft.interval_min = config.value("interval_min", draft.interval_min);
  draft.interval_max = config.value("interval_max", draft.interval_max);
  draft.respawn_seconds = config.value("respawn_seconds", 3.5f);
  draft.birth_seconds = config.value("birth_seconds", 0.75f);
  draft.autostart = config.value("autostart", draft.autostart);
  draft.body_controls = config.value("body_controls", false);
  draft.jolt_drop_cycle = config.value("jolt_drop_cycle", false);
  draft.hand_contact = config.value("hand_contact", std::string("auto"));
  draft.body_pop_speed = config.value("body_pop_speed", 1.8f);
  draft.body_pop_bones = config.value("body_pop_bones", std::string("hands"));
  draft.jolt_motion = config.value("jolt_motion", false);
  draft.impact_soft_body = config.value("impact_soft_body", true);
  draft.wind_strength = config.value("wind_strength", 0.25f);
  draft.interaction_mode = config.value(
      "interaction_mode", config.contains("visual_nodes") ? std::string("carry")
                                                          : std::string("pop"));
  draft.size_min = config.value("size_min", 1.0f);
  draft.size_max = config.value("size_max", 1.0f);
  draft.idle_reset_seconds = config.value("idle_reset_seconds", 0.0f);
  draft.colors.clear();
  if (config.contains("colors") && config["colors"].is_array()) {
    for (const auto &c : config["colors"]) {
      if (c.is_array() && c.size() == 3 && c[0].is_number() &&
          c[1].is_number() && c[2].is_number()) {
        draft.colors.push_back(
            {c[0].get<float>(), c[1].get<float>(), c[2].get<float>()});
      }
    }
  }
  draft.pop_sound = config.value("pop_sound", std::string());
  draft.surprise_sound = config.value("surprise_sound", std::string());
  draft.surprise_chance = config.value("surprise_chance", 0.1f);
  draft.sparkles = config.value("sparkles", 90);
  draft.sparkle_trails = config.value("sparkle_trails", true);
  draft.drop_sparks = config.value("drop_sparks", 0.25f);
  draft.drop_trails = config.value("drop_trails", true);
  draft.burst_clumpiness = config.value("burst_clumpiness", 0.7f);
  draft.burst_jets_max = config.value("burst_jets_max", 10);
  draft.room_goal = config.value("room_goal", 0.5f);
  draft.finale_reset_seconds = config.value("finale_reset_seconds", 10.0f);
  draft.celebrate_sound = config.value("celebrate_sound", std::string());
  draft.float_amplitude = config.value("float_amplitude", 0.08f);
  draft.drift_speed = config.value("drift_speed", 0.12f);
  draft.spawn_auto = !config.contains("spawn_min");
  if (!draft.spawn_auto && config["spawn_min"].is_array() &&
      config["spawn_max"].is_array()) {
    for (int k = 0; k < 3; ++k) {
      draft.spawn_min[k] = config["spawn_min"][k].get<float>();
      draft.spawn_max[k] = config["spawn_max"][k].get<float>();
    }
  }
  draft.visual_nodes.clear();
  if (config.contains("visual_nodes") && config["visual_nodes"].is_array()) {
    for (const auto &node : config["visual_nodes"]) {
      if (node.is_string())
        draft.visual_nodes.push_back(node.get<std::string>());
    }
  }
}

json draftConfig() {
  json config = {
      {"balloons", draft.balloons},
      {"particles_per_balloon", draft.particles_per_balloon},
      {"seed", draft.seed},
      {"interval_min", draft.interval_min},
      {"interval_max", draft.interval_max},
      {"respawn_seconds", std::clamp(draft.respawn_seconds, 0.25f, 60.0f)},
      {"birth_seconds", std::clamp(draft.birth_seconds, 0.0f, 3.0f)},
      {"autostart", draft.autostart},
      {"interaction_mode",
       (!draft.visual_nodes.empty() && draft.interaction_mode == "carry")
           ? "carry"
           : "pop"},
      {"body_controls", !draft.visual_nodes.empty() && draft.body_controls},
      {"size_min", draft.size_min},
      {"size_max", draft.size_max},
      // 0 = off; 1..9 is not a valid setting, round it up.
      {"idle_reset_seconds",
       draft.idle_reset_seconds <= 0.0f
           ? 0.0f
           : (std::max)(10.0f, draft.idle_reset_seconds)}};
  if (!draft.pop_sound.empty()) {
    config["pop_sound"] = draft.pop_sound;
  }
  if (!draft.surprise_sound.empty()) {
    config["surprise_sound"] = draft.surprise_sound;
  }
  config["surprise_chance"] = draft.surprise_chance;
  config["sparkles"] = std::clamp(draft.sparkles, 0, 400);
  config["sparkle_trails"] = draft.sparkle_trails;
  config["drop_sparks"] = std::clamp(draft.drop_sparks, 0.0f, 1.0f);
  config["drop_trails"] = draft.drop_trails;
  config["burst_clumpiness"] = std::clamp(draft.burst_clumpiness, 0.0f, 1.0f);
  config["burst_jets_max"] = std::clamp(draft.burst_jets_max, 3, 24);
  // Below the valid minimum means off, never an out-of-range config.
  config["room_goal"] = draft.room_goal < 0.05f ? 0.0f : draft.room_goal;
  config["finale_reset_seconds"] =
      draft.finale_reset_seconds < 3.0f ? 0.0f : draft.finale_reset_seconds;
  if (!draft.celebrate_sound.empty()) {
    config["celebrate_sound"] = draft.celebrate_sound;
  }
  config["float_amplitude"] = draft.float_amplitude;
  config["drift_speed"] = draft.drift_speed;
  if (!draft.spawn_auto) {
    // Keep at least the 0.2 m the core requires on every axis.
    json mn = json::array(), mx = json::array();
    for (int k = 0; k < 3; ++k) {
      mn.push_back(draft.spawn_min[k]);
      mx.push_back((std::max)(draft.spawn_max[k], draft.spawn_min[k] + 0.2f));
    }
    config["spawn_min"] = mn;
    config["spawn_max"] = mx;
  }
  if (draft.colors.size() >= 2) {
    json colors = json::array();
    for (const auto &c : draft.colors)
      colors.push_back({c[0], c[1], c[2]});
    config["colors"] = colors;
  }
  if (!draft.visual_nodes.empty()) {
    // One mesh per balloon: the list decides the count.
    config["balloons"] = static_cast<int>(draft.visual_nodes.size());
    config["visual_nodes"] = draft.visual_nodes; // absent: particle balloons
    config["jolt_motion"] = draft.jolt_motion;
    config["jolt_drop_cycle"] = draft.jolt_drop_cycle;
    config["hand_contact"] = draft.hand_contact;
    config["body_pop_speed"] = std::clamp(draft.body_pop_speed, 0.3f, 6.0f);
    config["body_pop_bones"] = draft.body_pop_bones;
    config["impact_soft_body"] = draft.impact_soft_body;
    config["wind_strength"] = draft.wind_strength;
  }
  return config;
}

// Long object lists scroll inside a box of at most `rows` lines instead of
// growing the panel.
bool beginListBox(const char *id, size_t count, int rows = 5) {
  const float line = ImGui::GetFrameHeightWithSpacing();
  const size_t clamped_rows =
      (std::min)((std::max)(count, static_cast<size_t>(1)),
                 static_cast<size_t>(rows));
  const float height = line * static_cast<float>(clamped_rows) +
                       ImGui::GetStyle().WindowPadding.y;
  return ImGui::BeginChild(id, ImVec2(0.0f, height), ImGuiChildFlags_Borders);
}

// A combo listing the scene's objects (rtapi::listObjects, read only while the
// list is open). Returns the picked name, empty when nothing was picked.
std::string pickSceneObject(const char *label,
                            const std::vector<std::string> &exclude) {
  std::string picked;
  if (ImGui::BeginCombo(label, "Pick from scene...",
                        ImGuiComboFlags_HeightLarge)) {
    static char filter[64] = "";
    ImGui::InputTextWithHint("##filter", "filter", filter, sizeof(filter));
    std::string needle(filter);
    std::transform(
        needle.begin(), needle.end(), needle.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const auto &name : rtapi::listObjects()) {
      if (std::find(exclude.begin(), exclude.end(), name) != exclude.end())
        continue;
      if (!needle.empty()) {
        std::string lower = name;
        std::transform(
            lower.begin(), lower.end(), lower.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower.find(needle) == std::string::npos)
          continue;
      }
      if (ImGui::Selectable(name.c_str()))
        picked = name;
    }
    ImGui::EndCombo();
  }
  return picked;
}

// The balloon mesh list: add the selected object or one from the scene list,
// remove with x. Names are never typed.
void drawBalloonMeshes(const std::string &selected_object,
                       const std::vector<std::string> &surfaces) {
  ImGui::Text("Balloon meshes (%zu)", draft.visual_nodes.size());
  if (draft.visual_nodes.empty()) {
    ImGui::TextDisabled("None: particle balloons.");
  }
  if (!draft.visual_nodes.empty()) {
    if (beginListBox("##balloon_list", draft.visual_nodes.size())) {
      for (size_t i = 0; i < draft.visual_nodes.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::SmallButton("x")) {
          draft.visual_nodes.erase(draft.visual_nodes.begin() +
                                   static_cast<std::ptrdiff_t>(i));
          ImGui::PopID();
          break;
        }
        ImGui::SameLine();
        ImGui::TextUnformatted(draft.visual_nodes[i].c_str());
        ImGui::PopID();
      }
    }
    ImGui::EndChild();
  }
  // A paint surface cannot also be a balloon (the core refuses it).
  std::vector<std::string> exclude = draft.visual_nodes;
  exclude.insert(exclude.end(), surfaces.begin(), surfaces.end());
  const bool full = draft.visual_nodes.size() >= 24;
  const bool can_add_selected = !full && !selected_object.empty() &&
                                std::find(exclude.begin(), exclude.end(),
                                          selected_object) == exclude.end();
  ImGui::BeginDisabled(!can_add_selected);
  if (ImGui::Button("Add selected")) {
    draft.visual_nodes.push_back(selected_object);
  }
  ImGui::EndDisabled();
  if (!full) {
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-1.0f);
    const std::string picked = pickSceneObject("##balloon_pick", exclude);
    if (!picked.empty())
      draft.visual_nodes.push_back(picked);
  }
  if (!draft.visual_nodes.empty() && ImGui::SmallButton("Clear list")) {
    draft.visual_nodes.clear();
  }
}

// Every field paint.wet_set_settings writes; same ranges as the API.
void drawSurfaceSettings(const rtapi::WetPaintSurfaceRuntimeInfo &surface) {
  rtapi::WetPaintSurfaceSettingsInfo s = surface.settings;
  bool changed = false;
  // Read-only: the material decides it (base texture + UV tiling), same value
  // as paint.wet_status surfaces[].canvas_mode. docs/dev/WET_PAINT_CANVAS_UV.md
  if (surface.canvas_overlay) {
    ImGui::TextDisabled("Canvas over tiled base: %s",
                        surface.base_texture.c_str());
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("The material's UV tiling repeats only this base "
                        "texture; paint and the "
                        "hidden picture cover the surface once. Set the tiling "
                        "to 1 to go back.");
    }
  }
  changed |= ImGui::SliderFloat("Wetness", &s.wetness, 0.0f, 1.0f);
  changed |= ImGui::DragFloat("Open time (s)", &s.lifetime_seconds, 0.1f, 0.05f,
                              600.0f, "%.2f");
  changed |= ImGui::SliderFloat("Diffusion", &s.diffusion, 0.0f, 2.0f);
  changed |= ImGui::SliderFloat("Runoff", &s.runoff, 0.0f, 2.0f);
  changed |= ImGui::SliderFloat("Absorption", &s.absorption, 0.0f, 1.0f);
  changed |= ImGui::SliderFloat("Drip head", &s.drip_head, 0.0f, 1.5f);
  changed |= ImGui::SliderFloat("Falloff", &s.falloff, 0.0f, 1.0f);
  changed |= ImGui::SliderFloat("Paint load", &s.paint_load, 0.0f, 1.0f);
  changed |= ImGui::SliderFloat("Deposit rate", &s.deposit_rate, 0.0f, 1.0f);
  changed |= ImGui::SliderFloat("Pickup rate", &s.pickup_rate, 0.0f, 1.0f);
  changed |= ImGui::DragFloat("Trail radius (px@1024)", &s.brush_radius, 0.1f,
                              0.01f, 256.0f, "%.2f");
  changed |= ImGui::Checkbox("Oil paint", &s.oil);
  ImGui::SeparatorText("Material channels");
  changed |= ImGui::Checkbox("Reveal object with paint", &s.reveal_opacity);
  if (s.reveal_opacity) {
    ImGui::TextWrapped(
        "Unpainted areas are invisible. Clear paint hides the object again. "
        "This mode replaces the opacity map on solid geometry.");
  }
  ImGui::SeparatorText("Hidden picture");
  {
    char picture[1024];
    std::snprintf(picture, sizeof(picture), "%s", s.reveal_picture.c_str());
    if (ImGui::InputText("Image path (empty: off)", picture, sizeof(picture),
                         ImGuiInputTextFlags_EnterReturnsTrue)) {
      s.reveal_picture = picture;
      changed = true;
    }
    if (ImGui::Button("Browse...")) {
      const std::string chosen = SceneUI::openFileDialogW(
          L"Images (PNG, JPG, TGA)\0*.png;*.jpg;*.jpeg;*.tga\0All "
          L"Files\0*.*\0");
      if (!chosen.empty()) {
        s.reveal_picture = chosen;
        changed = true;
      }
    }
    bool use_base = (s.reveal_picture == "@base");
    if (ImGui::Checkbox("Use wall texture as picture", &use_base)) {
      s.reveal_picture = use_base ? "@base" : "";
      changed = true;
    }
    if (use_base) {
      changed |= ImGui::ColorEdit3("Blank wall colour", s.picture_blank);
    }
    if (!s.reveal_picture.empty()) {
      changed |= ImGui::SliderFloat("Hue tolerance (deg)", &s.picture_tolerance,
                                    5.0f, 90.0f);
      changed |= ImGui::SliderFloat("Hint", &s.picture_hint, 0.0f, 1.0f);
      changed |= ImGui::SliderFloat("Outline visibility", &s.picture_outline,
                                    0.0f, 1.0f);
    }
  }
  changed |= ImGui::Checkbox("Roughness while wet", &s.roughness_channel);
  if (s.roughness_channel) {
    changed |=
        ImGui::SliderFloat("Wet roughness", &s.wet_roughness, 0.0f, 1.0f);
    changed |=
        ImGui::SliderFloat("Dry roughness", &s.dry_roughness, 0.0f, 1.0f);
  }
  changed |= ImGui::Checkbox("Raised paint (height + normal)",
                             &s.height_normal_channel);
  if (s.height_normal_channel) {
    changed |= ImGui::SliderFloat("Height", &s.height_contribution, 0.0f, 1.0f);
    changed |=
        ImGui::SliderFloat("Normal strength", &s.normal_strength, 0.0f, 8.0f);
  }
  if (changed) {
    report(rtapi::setWetPaintSurfaceSettings(surface.object,
                                             surface.material_id, s));
  }
}

void drawSplat(const rtapi::WetPaintSplatInfo &current) {
  rtapi::WetPaintSplatInfo s = current;
  bool changed = false;
  changed |=
      ImGui::Checkbox("Particles paint on contact", &s.consume_particles);
  char system[128];
  std::snprintf(system, sizeof(system), "%s", s.particle_system.c_str());
  if (ImGui::InputText("Only system (empty: all)", system, sizeof(system),
                       ImGuiInputTextFlags_EnterReturnsTrue)) {
    s.particle_system = system;
    changed = true;
  }
  changed |= ImGui::DragFloat("Splat radius (m)", &s.radius, 0.005f, 0.001f,
                              10.0f, "%.3f");
  changed |= ImGui::SliderFloat("Splat amount", &s.amount, 0.0f, 1.0f);
  changed |= ImGui::DragFloat("Min impact speed", &s.min_speed, 0.05f, 0.0f,
                              1000.0f, "%.2f");
  changed |= ImGui::SliderFloat("Min facing", &s.facing_min, -1.0f, 1.0f);
  int max_events = static_cast<int>(
      (std::min)(s.max_events_per_tick, static_cast<uint32_t>(1u << 20)));
  if (ImGui::DragInt("Max contacts / tick", &max_events, 64.0f, 1, 1 << 20)) {
    s.max_events_per_tick =
        static_cast<uint32_t>(std::clamp(max_events, 1, 1 << 20));
    changed = true;
  }
  if (changed) {
    report(rtapi::setWetPaintSplat(s));
  }
}

// Audio sources (id, name) read from the scene's audio service. Values only.
std::vector<std::pair<std::string, std::string>> audioSources() {
  std::vector<std::pair<std::string, std::string>> out;
  auto *context = rtapi::boundContext();
  if (!context || !context->scene.audio)
    return out;
  try {
    const json data = context->scene.audio->invoke("list", json::object());
    for (const auto &e : data.value("emitters", json::array())) {
      if (!e.is_object() || !e.contains("id") || !e["id"].is_string())
        continue;
      const std::string name = AudioUI::sourceLabel(e, data);
      out.emplace_back(e["id"].get<std::string>(), name);
    }
  } catch (...) {
  }
  return out;
}

// Balloon/paint palette (linear RGB, like material base_color). 2..8 colours.
void drawPalette(const json &demo_status) {
  if (draft.colors.empty() && demo_status.is_object() &&
      demo_status.contains("palette")) {
    // The live palette (the core default when the config has none).
    for (const auto &c : demo_status["palette"]) {
      if (c.is_array() && c.size() == 3) {
        draft.colors.push_back(
            {c[0].get<float>(), c[1].get<float>(), c[2].get<float>()});
      }
    }
  }
  ImGui::Text("Colours (%zu)", draft.colors.size());
  for (size_t i = 0; i < draft.colors.size(); ++i) {
    ImGui::PushID(static_cast<int>(i));
    if (i % 4 != 0)
      ImGui::SameLine();
    ImGui::ColorEdit3("##colour", draft.colors[i].data(),
                      ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_Float);
    if (draft.colors.size() > 2 &&
        ImGui::BeginPopupContextItem("##colour_menu")) {
      if (ImGui::MenuItem("Remove colour")) {
        draft.colors.erase(draft.colors.begin() +
                           static_cast<std::ptrdiff_t>(i));
        ImGui::EndPopup();
        ImGui::PopID();
        break;
      }
      ImGui::EndPopup();
    }
    ImGui::PopID();
  }
  if (draft.colors.size() < 8) {
    if (!draft.colors.empty())
      ImGui::SameLine();
    if (ImGui::Button("+##add_colour"))
      draft.colors.push_back({1.0f, 0.05f, 0.4f});
  }
}

void drawSoundPicker(const char *label, std::string &selected,
                     const char *none_label) {
  std::string preview = selected.empty() ? std::string(none_label) : selected;
  const auto sources = audioSources();
  for (const auto &[id, name] : sources) {
    if (id == selected)
      preview = name;
  }
  if (ImGui::BeginCombo(label, preview.c_str())) {
    if (ImGui::Selectable(none_label, selected.empty()))
      selected.clear();
    for (const auto &[id, name] : sources) {
      if (ImGui::Selectable((name + "##" + id).c_str(), id == selected)) {
        selected = id;
      }
    }
    ImGui::EndCombo();
  }
}

void drawPopSound() {
  drawSoundPicker("Pop sound", draft.pop_sound, "None (silent)");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "An Audio source (mono asset). Every popped balloon plays it once at\n"
        "its own position; pops at the same moment do not cut each other.");
  }
}

// Droplet colliders: the existing particle collider assignment of the four
// droplet systems. The selected object's collider is set here for all four.
void drawColliders(const std::string &selected_object,
                   const json &demo_status) {
  const json rows = demo_status.is_object()
                        ? demo_status.value("colliders", json::array())
                        : json::array();
  if (!rows.empty() && beginListBox("##collider_list", rows.size())) {
    for (const auto &row : rows) {
      const bool ready = row.value("ready", true);
      ImGui::Text(
          "%s  [%s%s]%s", row.value("object", std::string("-")).c_str(),
          row.value("mode", std::string("?")).c_str(), ready ? "" : ", cooking",
          row.value("in_all_systems", true) ? "" : "  (not in all 4 systems)");
    }
  }
  if (!rows.empty())
    ImGui::EndChild();
  if (rows.empty()) {
    ImGui::TextDisabled("No droplet collider: drops fly through everything.");
  }
  if (selected_object.empty()) {
    ImGui::TextDisabled(
        "Select an object to give the droplets a collider on it.");
    return;
  }
  // Current managed collider of the selected object, if any.
  static const char *modes[] = {"none", "aabb", "obb", "mesh_sdf"};
  int current = 0;
  int sdf_res = 1;
  for (const auto &row : rows) {
    if (row.value("managed", false) &&
        row.value("object", std::string()) == selected_object) {
      const std::string mode = row.value("mode", std::string("none"));
      for (int i = 0; i < 4; ++i)
        if (mode == modes[i])
          current = i;
      sdf_res = row.value("sdf_resolution_mode", 1);
    }
  }
  int chosen = current;
  ImGui::Text("Collider for %s", selected_object.c_str());
  bool changed = ImGui::Combo("Shape##collider", &chosen, modes, 4);
  if (chosen == 3) {
    static const char *resolutions[] = {"32^3", "64^3", "128^3"};
    changed |= ImGui::Combo("SDF resolution", &sdf_res, resolutions, 3);
  }
  if (changed) {
    demoCommand("set_collider", json{{"object", selected_object},
                                     {"mode", modes[chosen]},
                                     {"sdf_resolution_mode", sdf_res}});
  }
}

void drawDemo(const std::string &selected_object,
              const std::vector<std::string> &surfaces, const json &status) {
  const bool has_surfaces = !surfaces.empty();
  const bool prepared = status.is_object() && status.value("prepared", false);
  const bool running = status.is_object() && status.value("running", false);
  if (prepared) {
    syncDraft(status.value("config", json::object()));
    ImGui::Text("Prepared, %s | %s balloons | events %llu",
                running ? "running" : "stopped",
                status.value("visual_mode", std::string("?")).c_str(),
                static_cast<unsigned long long>(
                    status.value("events_total", uint64_t{0})));
  } else {
    ImGui::TextDisabled("Not prepared");
  }
  if (status.is_object() && !status.value("error", std::string()).empty()) {
    const std::string demo_error =
        "Demo: " + status["error"].get<std::string>();
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    demo_error.c_str());
  }
  if (draft.visual_nodes.empty()) {
    ImGui::DragInt("Balloons", &draft.balloons, 0.1f, 3, 24);
  } else {
    ImGui::TextDisabled("Balloons: %zu (one per mesh, 3..24)",
                        draft.visual_nodes.size());
  }
  ImGui::DragInt("Drops per balloon", &draft.particles_per_balloon, 8.0f, 32,
                 8192);
  ImGui::SliderFloat("Pop clumpiness", &draft.burst_clumpiness, 0.0f, 1.0f,
                     "%.2f");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "How the paint leaves a popped balloon (drawn anew every pop).\n"
        "0 = even fine spray; 1 = uneven ligaments, clumps and heavy blobs.");
  }
  ImGui::SliderInt("Pop ligaments (max)", &draft.burst_jets_max, 3, 24);
  ImGui::DragInt("Seed", &draft.seed, 1.0f, 0, 2147483647);
  ImGui::DragFloatRange2("Pop interval (s)", &draft.interval_min,
                         &draft.interval_max, 0.05f, 2.0f, 30.0f, "%.1f",
                         "%.1f");
  ImGui::DragFloat("Respawn delay (s)", &draft.respawn_seconds, 0.1f, 0.25f,
                   60.0f, "%.2f");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "How long a popped balloon waits before appearing again (0.25..60 s).");
  }
  ImGui::DragFloat("Inflate / birth time (s)", &draft.birth_seconds, 0.05f,
                   0.0f, 3.0f,
                   draft.birth_seconds <= 0.0f ? "instant" : "%.2f");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Mesh balloons grow from tiny, bounce and settle.\n"
                      "0 means an instant appearance.");
  }
  ImGui::Checkbox("Start automatically", &draft.autostart);
  {
    const bool has_meshes = !draft.visual_nodes.empty();
    int mode_index = (has_meshes && draft.interaction_mode == "carry") ? 1 : 0;
    static const char *modes[] = {"pop", "carry"};
    ImGui::BeginDisabled(!has_meshes);
    if (ImGui::Combo("Interaction mode", &mode_index, modes, 2)) {
      draft.interaction_mode = modes[mode_index];
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
      ImGui::SetTooltip("pop: click or touch pops balloons.\n"
                        "carry: click pops, hold drags mesh balloons\n"
                        "(requires balloon meshes).");
    }
  }
  ImGui::BeginDisabled(draft.visual_nodes.empty());
  ImGui::Checkbox("Body balloon controls (camera tracking)", &draft.body_controls);
  ImGui::BeginDisabled(!draft.body_controls);
  ImGui::SliderFloat("Body pop speed", &draft.body_pop_speed, 0.3f, 6.0f,
                     "%.2f m/s");
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    ImGui::SetTooltip("A pop body part hitting a balloon at least this fast "
                      "pops it;\nslower contact pushes it (body proxy, Jolt).");
  }
  {
    static const char *bone_sets[] = {"hands", "hands_head", "all"};
    int bone_index = draft.body_pop_bones == "all"
                         ? 2
                         : (draft.body_pop_bones == "hands_head" ? 1 : 0);
    if (ImGui::Combo("Body parts that pop", &bone_index, bone_sets, 3)) {
      draft.body_pop_bones = bone_sets[bone_index];
    }
    static const char *hand_modes[] = {"auto", "solid", "sensor"};
    int hand_index = draft.hand_contact == "solid"
                         ? 1
                         : (draft.hand_contact == "sensor" ? 2 : 0);
    if (ImGui::Combo("Hand contact", &hand_index, hand_modes, 3)) {
      draft.hand_contact = hand_modes[hand_index];
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
      ImGui::SetTooltip("solid: hands push balloons. sensor: hands only touch "
                        "(a two-hand carry grip\nneeds that). auto: sensor in "
                        "carry mode, solid in pop mode.");
    }
  }
  ImGui::EndDisabled();
  ImGui::EndDisabled();
  drawPalette(status);
  ImGui::DragFloatRange2("Balloon size", &draft.size_min, &draft.size_max,
                         0.01f, 0.3f, 2.0f, "%.2fx", "%.2fx");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Each respawn picks a size in this range (x the mesh).\n"
                      "Paint drops scale with the surface (size^2); bigger "
                      "pops sound lower.");
  }
  ImGui::DragFloat("Idle reset (s)", &draft.idle_reset_seconds, 1.0f, 0.0f,
                   3600.0f,
                   draft.idle_reset_seconds <= 0.0f ? "off" : "%.0f s");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Clean room after this long without a player pop (0 = off, min 10 s).\n"
        "Player: F9 resets now. A game session resets at its end.");
  }
  drawPopSound();
  ImGui::SliderFloat("Surprise chance", &draft.surprise_chance, 0.0f, 0.5f,
                     "%.2f");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Share of balloons that come back as a gold surprise:\n"
        "rainbow paint (all colours, 1.5x drops), confetti, its own sound.");
  }
  if (draft.surprise_chance > 0.0f) {
    drawSoundPicker("Surprise sound", draft.surprise_sound,
                    "Pop sound, brighter");
  }
  ImGui::SliderInt("Sparkles", &draft.sparkles, 0, 400);
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Firework sparks per surprise pop and per milestone burst (0 = off).\n"
        "They fade slowly (never flash) and bounce off the room like the "
        "confetti.");
  }
  if (draft.sparkles > 0) {
    ImGui::Checkbox("Sparkle trails", &draft.sparkle_trails);
  }
  ImGui::Checkbox("Paint drop trails", &draft.drop_trails);
  ImGui::SliderFloat("Paint drop sparks", &draft.drop_sparks, 0.0f, 1.0f,
                     "%.2f");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Sparks where paint drops land (0 = off): chance per sampled contact.\n"
        "Up to 64 contacts per droplet system are sampled each frame.");
  }
  ImGui::SeparatorText("Floating");
  ImGui::BeginDisabled(draft.visual_nodes.empty());
  ImGui::Checkbox("Jolt balloon motion", &draft.jolt_motion);
  if (draft.body_controls) {
    ImGui::SameLine();
    ImGui::TextDisabled("(always on with body controls)");
  }
  ImGui::BeginDisabled(!draft.jolt_motion && !draft.body_controls);
  ImGui::Checkbox("Simulate soft impact shells", &draft.impact_soft_body);
  ImGui::Checkbox("Periodic drop (off = hover and bob)", &draft.jolt_drop_cycle);
  ImGui::EndDisabled();
  if (!draft.visual_nodes.empty()) {
    ImGui::TextDisabled(
        "Motion changes take effect when the demo is prepared again.");
  }
  ImGui::EndDisabled();
  if (status.contains("jolt_motion") && status["jolt_motion"].is_object()) {
    const auto &jolt = status["jolt_motion"];
    if (jolt.value("enabled", false)) {
      ImGui::Text("Jolt update %.2f ms (peak %.2f ms), shell step peak %.2f ms",
                  jolt.value("last_ms", 0.0), jolt.value("max_ms", 0.0),
                  jolt.value("shell_step_ms_max", 0.0));
    }
  }
  ImGui::BeginDisabled(draft.jolt_motion && !draft.visual_nodes.empty());
  ImGui::SliderFloat("Bob height (m)", &draft.float_amplitude, 0.0f, 0.5f,
                     "%.2f");
  ImGui::SliderFloat("Drift speed (m/s)", &draft.drift_speed, 0.0f, 1.0f,
                     "%.2f");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Balloons wander slowly (big ones slower), keep off the walls and\n"
        "each other. Mesh balloons only.");
  }
  ImGui::EndDisabled();
  bool spawn_auto = draft.spawn_auto;
  if (ImGui::Checkbox("Balloon area from the room", &spawn_auto)) {
    draft.spawn_auto = spawn_auto;
    if (!spawn_auto && status.is_object() && status.contains("spawn_min")) {
      for (int k = 0; k < 3; ++k) { // start from what the room gave
        draft.spawn_min[k] = status["spawn_min"][k].get<float>();
        draft.spawn_max[k] = status["spawn_max"][k].get<float>();
      }
    }
  }
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Automatic: the paint surfaces' bounds, 0.9 m in from the walls,\n"
        "0.8 m above the floor, 1 m under the ceiling.");
  }
  if (!draft.spawn_auto) {
    ImGui::DragFloat3("Area min", draft.spawn_min, 0.05f);
    ImGui::DragFloat3("Area max", draft.spawn_max, 0.05f);
  } else if (prepared && status.contains("spawn_min")) {
    ImGui::TextDisabled("Area y %.1f..%.1f m, x %.1f..%.1f, z %.1f..%.1f",
                        status["spawn_min"][1].get<float>(),
                        status["spawn_max"][1].get<float>(),
                        status["spawn_min"][0].get<float>(),
                        status["spawn_max"][0].get<float>(),
                        status["spawn_min"][2].get<float>(),
                        status["spawn_max"][2].get<float>());
  }
  if (prepared) {
    ImGui::TextDisabled("Motion cost %.2f ms max per 30 Hz push",
                        status.value("motion_ms_max", 0.0));
  }

  ImGui::SeparatorText("Shared room goal");
  ImGui::SliderFloat("Room goal", &draft.room_goal, 0.0f, 1.0f,
                     draft.room_goal < 0.05f ? "off" : "%.2f of the walls");
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Children fill the room together. At 25/50/75 %% of this "
                      "goal: confetti\n"
                      "bursts; at 100 %%: confetti rain, every balloon pops in "
                      "a cascade, then\n"
                      "the room cleans itself for the next group. No flashes.");
  }
  if (draft.room_goal >= 0.05f) {
    ImGui::DragFloat("Clean after finale (s)", &draft.finale_reset_seconds,
                     0.5f, 0.0f, 120.0f,
                     draft.finale_reset_seconds < 3.0f ? "never" : "%.0f s");
    drawSoundPicker("Celebrate sound", draft.celebrate_sound, "None");
    if (prepared) {
      const float progress = status.value("room_progress", 0.0f);
      char label[48];
      std::snprintf(label, sizeof(label), "%.0f %%  (%d/4)", progress * 100.0f,
                    status.value("milestones", 0));
      ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f), label);
    }
  }
  drawBalloonMeshes(selected_object, surfaces);
  ImGui::BeginDisabled(!has_surfaces);
  if (ImGui::Button(prepared ? "Reconfigure" : "Prepare demo")) {
    // No surface list: the demo paints this scene's wet paint surfaces as set
    // above.
    auto config = draftConfig();
    if (prepared && status.contains("config") && status["config"].is_object() &&
        status["config"].contains("park_life")) {
      config["park_life"] = status["config"]["park_life"];
    }
    demoCommand("configure", config);
  }
  ImGui::EndDisabled();
  if (!has_surfaces &&
      ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    ImGui::SetTooltip("Make at least one object a wet paint surface first.");
  }
  if (prepared) {
    ImGui::SameLine();
    if (ImGui::Button(running ? "Stop" : "Start")) {
      demoCommand(running ? "stop" : "start");
    }
    ImGui::SameLine();
    if (ImGui::Button("Pop one")) {
      demoCommand("burst", json{{"count", 1}});
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset room")) {
      demoCommand("reset");
    }
  }
}

void drawPaintModule(const std::string &selected_object) {
  rtapi::WetPaintStatusInfo status;
  const bool have_status = rtapi::getWetPaintStatus(status).ok;
  const std::vector<rtapi::WetPaintSurfaceRuntimeInfo> no_surfaces;
  const auto &listed = have_status ? status.surface_list : no_surfaces;

  const json demo_status = demoCommand("status", json::object(), false);
  const bool demo_prepared =
      demo_status.is_object() && demo_status.value("prepared", false);
  const bool has_paint = !listed.empty() || demo_prepared;

  const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
  UI::Authoring::CardOptions paint_opts;
  paint_opts.badge = has_paint ? "Active" : "Optional";
  paint_opts.badge_color =
      has_paint ? tokens.success : ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
  paint_opts.default_open = has_paint;
  paint_opts.tooltip = "Optional wet paint surfaces and balloon demo module";
  if (!UI::Authoring::beginCard("paint_module", "Paint Module (Boyama Odasi)",
                                paint_opts)) {
    return;
  }

  ImGui::SeparatorText("Wet paint surfaces");
  // Start from the actual size; the selection is a request until Apply is
  // pressed.
  static int resolution_index = 1;
  static bool resolution_touched = false;
  if (!resolution_touched && have_status && !status.surface_list.empty()) {
    const int existing = status.surface_list.front().resolution;
    resolution_index = existing <= 512 ? 0 : (existing <= 1024 ? 1 : 2);
  }

  std::vector<std::string> surface_names;
  if (have_status) {
    surface_names.reserve(status.surface_list.size());
    for (const auto &surface : status.surface_list) {
      surface_names.push_back(surface.object);
    }
  }

  const auto materials = rtapi::listMaterials();
  static std::string inspected_object;
  static int inspected_material = -1;
  const auto surface_label = [&](const auto &surface) {
    const auto material =
        std::find_if(materials.begin(), materials.end(), [&](const auto &m) {
          return m.id == surface.material_id;
        });
    return surface.object + " / " +
           (material == materials.end() ? std::to_string(surface.material_id)
                                        : material->name);
  };
  const auto is_registered = [&](const std::string &object, int material_id) {
    return std::any_of(listed.begin(), listed.end(), [&](const auto &surface) {
      return surface.object == object && surface.material_id == material_id;
    });
  };
  const auto missing_materials = [&](const std::string &object) {
    std::vector<rtapi::MaterialInfo> missing;
    for (const auto &name : rtapi::objectMaterials(object)) {
      rtapi::MaterialInfo material;
      if (rtapi::getMaterial(name, material).ok &&
          !is_registered(object, material.id)) {
        missing.push_back(std::move(material));
      }
    }
    return missing;
  };
  const auto add_missing = [](const std::string &object, const auto &missing) {
    for (const auto &material : missing) {
      if (!addPaintMaterial(object, material, 512 << resolution_index)) {
        break;
      }
    }
  };

  if (!listed.empty()) {
    ImGui::TextDisabled(
        "%zu material slots. Select a row to edit its paint settings.",
        listed.size());
    if (beginListBox("##surface_list", listed.size())) {
      for (const auto &surface : listed) {
        ImGui::PushID(surface.object.c_str());
        ImGui::PushID(surface.material_id);
        const bool inspecting = inspected_object == surface.object &&
                                inspected_material == surface.material_id;
        if (ImGui::SmallButton("x")) {
          const auto result =
              rtapi::removeWetPaintSurface(surface.object, surface.material_id);
          report(result);
          if (result.ok && inspecting) {
            inspected_object.clear();
            inspected_material = -1;
          }
        }
        ImGui::SameLine();
        const std::string label = surface_label(surface);
        if (ImGui::Selectable(label.c_str(), inspecting)) {
          inspected_object = surface.object;
          inspected_material = surface.material_id;
        }
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip("%s", label.c_str());
        }
        ImGui::PopID();
        ImGui::PopID();
      }
    }
    ImGui::EndChild();
  }

  const auto inspected =
      std::find_if(listed.begin(), listed.end(), [&](const auto &surface) {
        return surface.object == inspected_object &&
               surface.material_id == inspected_material;
      });
  if (inspected != listed.end()) {
    ImGui::TextWrapped("%s (%d px)", surface_label(*inspected).c_str(),
                       inspected->resolution);
    ImGui::PushID("registered_paint_slot");
    ImGui::PushID(inspected->object.c_str());
    ImGui::PushID(inspected->material_id);
    drawSurfaceSettings(*inspected);
    ImGui::PopID();
    ImGui::PopID();
    ImGui::PopID();
  } else {
    inspected_object.clear();
    inspected_material = -1;
  }

  if (surface_names.empty()) {
    ImGui::TextDisabled("None yet. Droplets paint only these surfaces.");
  }

  const char *resolutions[] = {"512", "1024", "2048"};
  resolution_touched |=
      ImGui::Combo("Paint texture size", &resolution_index, resolutions, 3);
  if (!listed.empty()) {
    const int first = listed.front().resolution;
    const bool mixed =
        std::any_of(listed.begin(), listed.end(),
                    [first](const auto &s) { return s.resolution != first; });
    if (mixed) {
      ImGui::TextDisabled("Current surfaces: mixed sizes");
    } else {
      ImGui::TextDisabled("Current surfaces: %d px", first);
    }
    ImGui::TextDisabled("Apply resizes all surfaces and clears wet paint.");
    if (ImGui::Button("Apply to all surfaces")) {
      report(rtapi::resizeWetPaintSurfaces(512 << resolution_index));
      UI::Authoring::endCard();
      return; // Refresh status on the next frame.
    }
  }

  ImGui::TextDisabled("New surfaces also use the selected size.");
  const bool selected_is_target =
      !selected_object.empty() &&
      std::find(draft.visual_nodes.begin(), draft.visual_nodes.end(),
                selected_object) == draft.visual_nodes.end();
  const auto missing = selected_is_target ? missing_materials(selected_object)
                                          : std::vector<rtapi::MaterialInfo>{};
  ImGui::BeginDisabled(!have_status || missing.empty());
  const bool add_selected = ImGui::Button("Add missing slots");
  ImGui::EndDisabled();
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip(
        "Copies shared materials for this object. Clears wet paint.");
  }
  if (add_selected) {
    add_missing(selected_object, missing);
    UI::Authoring::endCard();
    return;
  }

  ImGui::SameLine();
  ImGui::SetNextItemWidth(-1.0f);
  {
    // Balloon meshes cannot also be paint surfaces (the core refuses it).
    std::vector<std::string> exclude = surface_names;
    exclude.insert(exclude.end(), draft.visual_nodes.begin(),
                   draft.visual_nodes.end());
    const std::string picked = pickSceneObject("##surface_pick", exclude);
    if (!picked.empty() && have_status) {
      add_missing(picked, missing_materials(picked));
      UI::Authoring::endCard();
      return;
    }
  }

  if (!surface_names.empty() && ImGui::Button("Clear paint")) {
    report(rtapi::resetWetPaint());
  }

  if (have_status && selected_is_target) {
    ImGui::SeparatorText("Selected object's paint slots");
    ImGui::PushID(selected_object.c_str());
    for (const auto &name : rtapi::objectMaterials(selected_object)) {
      rtapi::MaterialInfo material;
      if (!rtapi::getMaterial(name, material).ok) {
        continue;
      }
      const auto slot =
          std::find_if(listed.begin(), listed.end(), [&](const auto &surface) {
            return surface.object == selected_object &&
                   surface.material_id == material.id;
          });
      ImGui::PushID(material.id);
      if (slot == listed.end()) {
        if (ImGui::SmallButton("Add slot")) {
          addPaintMaterial(selected_object, material, 512 << resolution_index);
        }
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip(
              "Copies shared materials for this object. Clears wet paint.");
        }
        ImGui::SameLine();
        ImGui::TextUnformatted(name.c_str());
      } else if (ImGui::TreeNode("settings", "%s (%d px)", name.c_str(),
                                 slot->resolution)) {
        drawSurfaceSettings(*slot);
        ImGui::TreePop();
      }
      ImGui::PopID();
    }
    ImGui::PopID();
  } else if (!surface_names.empty()) {
    ImGui::TextDisabled(
        "Select a surface in the scene to edit its paint model.");
  }

  if (have_status && !status.surface_list.empty()) {
    ImGui::SeparatorText("Particle contacts");
    ImGui::PushID("splat");
    drawSplat(status.splat);
    ImGui::PopID();
  }

  ImGui::SeparatorText("Droplet colliders");
  ImGui::PushID("colliders");
  drawColliders(selected_object, demo_status);
  ImGui::PopID();

  ImGui::SeparatorText("Balloon demo");
  ImGui::PushID("demo");
  drawDemo(selected_object, surface_names, demo_status);
  ImGui::PopID();

  UI::Authoring::endCard();
}


} // namespace

void drawVfxInspector() {
    drawGameEffects(true);
}

void drawSection(const std::string &selected_object) {
  const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
  if (!UIWidgets::BeginSection("Game Design", tokens.accent, true)) {
    return;
  }

  rtapi::GameDesignInfo design;
  if (rtapi::getGameDesign(design).ok) {
    const std::string missing_surface = "flat paint surface not found: ";
    if (last_error.rfind(missing_surface, 0) == 0) {
      const auto object = last_error.substr(missing_surface.size());
      auto *context = rtapi::boundContext();
      if (context && (context->scene.isEditorPendingDeleteObjectName(object) ||
                      !context->scene.getFlatNodeMesh(object))) {
        // The shared service has removed this obsolete registration.
        last_error.clear();
      }
    }
    if (design.pending) {
      ImGui::TextColored(tokens.text_muted,
                         "Loading the project's game design...");
    } else if (!design.status.empty()) {
      UI::Authoring::validationBanner(UI::Authoring::Severity::Info,
                                      design.status.c_str());
    }
  }

  ImGui::TextColored(tokens.text_muted,
                     "Saved with the project. Use the top Play Transport bar "
                     "to test in Studio.");

  {
    nlohmann::json play;
    if (rtapi::gamePlaytest("status", play).ok && play.value("active", false)) {
      char msg[128];
      std::snprintf(msg, sizeof(msg),
                    "Playtest active (%.0f s) — stop or pause from the top "
                    "Play Transport bar.",
                    play.value("seconds", 0.0));
      UI::Authoring::validationBanner(UI::Authoring::Severity::Success, msg);
    }
  }

  ImGui::Spacing();

  GameToolsUI::drawGameplayAuthoringLinks();
  ImGui::Spacing();

  {
    nlohmann::json cam_info;
    if (rtapi::gamePlayerCamera("status", nlohmann::json::object(), cam_info)
            .ok &&
        cam_info.is_object()) {
      const std::string mode = cam_info.value("mode", std::string("auto"));
      const std::string resolved =
          cam_info.value("resolved_mode", std::string("free"));
      static constexpr const char *kModeIds[] = {"auto", "free", "bounded",
                                                 "fixed"};
      static constexpr const char *kModeLabels[] = {
          "Auto (Module Default)", "Free Orbit", "Bounded (Kiosk)", "Fixed"};
      int mode_idx = 0;
      for (int i = 0; i < 4; ++i) {
        if (mode == kModeIds[i]) {
          mode_idx = i;
          break;
        }
      }
      UI::Authoring::FieldMeta cam_meta;
      cam_meta.tooltip =
          "Player camera when no third-person character is active. "
          "Auto uses Bounded for kiosk/paint modules and Free Orbit otherwise.";
      if (UI::Authoring::comboRow("player_camera_mode", "Player camera",
                                  &mode_idx, kModeLabels, 4, cam_meta)) {
        nlohmann::json out;
        report(rtapi::gamePlayerCamera("set", {{"mode", kModeIds[mode_idx]}},
                                       out));
      }
      if (mode == "auto") {
        ImGui::TextDisabled("Active in Player: %s", resolved.c_str());
      }
    }
  }

  ImGui::PushID("third-person-authoring");
  drawPlayerController(selected_object);
  ImGui::PopID();

  if (const auto* context = rtapi::boundContext()) {
      drawBreathing(context->active_model_path);
  }
  ImGui::PushID("game-audio-cue-authoring");
  drawGameAudioCues();
  ImGui::PopID();

  ImGui::PushID("interaction-authoring");
  drawInteractionTargets(selected_object);
  ImGui::PopID();

  ImGui::PushID("game-session-authoring");
  drawGameSession();
  ImGui::PopID();

  ImGui::PushID("game-effects-authoring");
  drawGameEffects();
  ImGui::PopID();

  ImGui::PushID("game-pools-authoring");
  drawGamePools(selected_object);
  ImGui::PopID();

  ImGui::PushID("game-hazards-authoring");
  GameHazardsUI::draw(selected_object);
  ImGui::PopID();

  ImGui::PushID("game-identity-authoring");
  GameIdentityUI::draw();
  ImGui::PopID();

  ImGui::PushID("game-objectives-authoring");
  GameObjectivesUI::draw();
  ImGui::PopID();

  ImGui::PushID("game-state-authoring");
  GameStateUI::draw();
  ImGui::PopID();

  std::vector<std::string> enabled_modules;
  {
    nlohmann::json mod_info;
    if (rtapi::gameModules(mod_info).ok && mod_info.is_object()) {
      if (mod_info.contains("enabled_modules") &&
          mod_info["enabled_modules"].is_array()) {
        for (const auto &entry : mod_info["enabled_modules"]) {
          if (entry.is_string()) {
            enabled_modules.push_back(entry.get<std::string>());
          }
        }
      }
      UI::Authoring::CardOptions mod_opts;
      mod_opts.default_open = !enabled_modules.empty();
      mod_opts.tooltip =
          "Enable optional engine modules (addons) for this project. "
          "Disabled modules do not run or clutter this panel.";
      if (UI::Authoring::beginCard("project_modules",
                                   "Project Addons / Modules", mod_opts)) {
        bool any_optional = false;
        if (mod_info.contains("catalog") && mod_info["catalog"].is_array()) {
          for (const auto &item : mod_info["catalog"]) {
            if (!item.is_object() || !item.value("optional", false)) {
              continue;
            }
            any_optional = true;
            const std::string id = item.value("id", std::string());
            const std::string label = item.value("display_name", id);
            const std::string desc = item.value("description", std::string());
            bool enabled = item.value("enabled", false);
            UI::Authoring::FieldMeta row_opts;
            row_opts.tooltip = desc.empty() ? nullptr : desc.c_str();
            if (UI::Authoring::checkboxRow(id.c_str(), label.c_str(), &enabled,
                                           row_opts)) {
              nlohmann::json out;
              const auto toggled =
                  rtapi::setGameModuleEnabled(id, enabled, out);
              report(toggled);
              if (toggled.ok) {
                enabled_modules.clear();
                if (out.contains("enabled_modules") &&
                    out["enabled_modules"].is_array()) {
                  for (const auto &e : out["enabled_modules"]) {
                    if (e.is_string()) {
                      enabled_modules.push_back(e.get<std::string>());
                    }
                  }
                }
              }
            }
          }
        }
        if (!any_optional) {
          ImGui::TextDisabled("No optional modules registered.");
        }
        UI::Authoring::endCard();
      }
    }
  }

  ModuleInspectorUI::draw();

  const bool paint_enabled =
      std::find(enabled_modules.begin(), enabled_modules.end(), "paint") !=
      enabled_modules.end();
  if (paint_enabled) {
    ImGui::PushID("paint-module-authoring");
    drawPaintModule(selected_object);
    ImGui::PopID();
  }

  if (!last_error.empty()) {
    UI::Authoring::validationBanner(UI::Authoring::Severity::Error,
                                    last_error.c_str());
  }

  UIWidgets::EndSection();
}

} // namespace GameDesignUI
