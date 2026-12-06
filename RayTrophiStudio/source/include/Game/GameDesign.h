#pragma once

#include "json.hpp"
#include <cstdint>
#include <string>

struct SceneData;

namespace Game {

// The game setup a project carries (project key "game_design"). The document
// is an object of top-level sections:
//   - generic, owned here: third_person_controller, interaction_targets,
//     audio_cues, game_session;
//   - module sections, owned by the module that registered design_* hooks
//     (Game/GameModule.h), e.g. the paint module's wet_paint, balloon_demo,
//     hidden_objects.
// There is no second copy of the state: saving reads the live state, loading
// queues the document and the shared simulation clock applies it on its next
// tick (module "game.core" setup hooks), in Studio and in the Player alike.

// Null when neither the core nor any module has authored configuration.
// When project_filepath is non-empty, modules may copy external files next to
// the project and store relative paths (see design_save).
nlohmann::json saveGameDesign(const std::string &project_filepath = {},
                              const std::string &source_project_filepath = {});
// After the main project save succeeded: modules rebase live references.
void gameDesignSaved(const nlohmann::json &saved_design);
// Project load: the document to apply at the next simulation clock tick.
void queueGameDesign(const nlohmann::json &design);
// Project replacement: drop a queued document and the last apply report.
void resetGameDesign();
// True between queueGameDesign and the tick that applies it (core part only;
// a module may stay pending longer through its own setup_pending hook).
bool gameDesignPending();
// Empty: nothing applied, or no problem in the generic sections.
std::string gameDesignStatus();

const nlohmann::json &authoredThirdPersonController();
bool setAuthoredThirdPersonController(SceneData &scene, const nlohmann::json &config,
                                      std::string &error);
const std::string &authoredPlayerCameraMode();
bool setAuthoredPlayerCameraMode(const std::string &mode, std::string &error);
std::string resolvedPlayerCameraMode();
const nlohmann::json &authoredInteractionTargets();
std::uint64_t authoredInteractionRevision();
bool setAuthoredInteractionTargets(SceneData &scene, const nlohmann::json &targets,
                                   std::string &error);
const nlohmann::json &authoredAudioCues();
bool setAuthoredAudioCues(SceneData &scene, const nlohmann::json &cues, std::string &error);
const nlohmann::json &authoredVariables();
bool setAuthoredVariables(const nlohmann::json &variables, std::string &error);
const nlohmann::json &authoredComponents();
bool setAuthoredComponents(const nlohmann::json &components, std::string &error);
// Add fresh entity records, or remove entities with null values. Preserve the
// live state of every untouched entity when publishing the authored delta.
bool patchAuthoredComponents(const nlohmann::json &delta, std::string &error,
                             bool replace_existing = false);
const nlohmann::json &authoredRulesV2();
bool setAuthoredRulesV2(const nlohmann::json &rules, std::string &error);
const nlohmann::json &authoredHud();
bool setAuthoredHud(const nlohmann::json &hud, std::string &error);
const nlohmann::json &authoredGameplayScript();
bool setAuthoredGameplayScript(const nlohmann::json &script, std::string &error);
const nlohmann::json &authoredWindowsBuildProfile();
bool setAuthoredWindowsBuildProfile(const nlohmann::json &profile, std::string &error);

// Registered as "game.core" hooks by registerCoreGameModule:
// prune interaction targets of deleted objects / apply the queued document.
bool reconcileGameDesign(SceneData &scene);
void tickGameDesign(SceneData &scene);

} // namespace Game
