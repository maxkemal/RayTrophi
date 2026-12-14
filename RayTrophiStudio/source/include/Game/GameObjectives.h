#pragma once

// Objectives and checkpoints (module "game.objectives"). Engine-generic: the engine knows no
// objective names.
//
// game_design.objectives:
//   {"items":[{"id","text","count","auto_start","after":[ids],"hidden","optional"}],
//    "checkpoints":[{"id","position":[x,y,z],"yaw_deg","object","radius_m"}],
//    "complete_when":"all_required"}
//
// Item states: inactive -> active -> completed | failed. An item whose `after` list is fully
// completed activates by itself (also when auto_start is set and `after` is empty).
// Rule actions: objective.activate|complete|fail|progress|reset, checkpoint.set,
// checkpoint.respawn.
// Events: objective.activated|progressed|completed|failed (target = id, value = progress),
// objectives.completed, checkpoint.reached (target = id).
// Blackboard (scope "scene"): objective.<id>.state|progress|count|text, objective.current.text|
// progress|count, objective.completed_count, objective.required_count, checkpoint.current.
// Scripting: rtapi::gameObjectivesCommand (IPC game.objectives).

#include "Vec3.h"
#include "json.hpp"

#include <optional>
#include <string>

struct SceneData;

namespace Game {

class ModuleRegistry;

// Registers module "game.objectives" (actions, events, hooks). Called from registry().
void registerObjectivesGameModule(ModuleRegistry &registry);

// {count, checkpoint_count, session_active, complete_when, completed, required_count,
//  completed_count, active_checkpoint, current, items:[...], checkpoints:[...]}
nlohmann::json objectivesStatus();

// The authored document exactly as the project saves it (null when empty).
nlohmann::json objectivesAuthored();

// Replaces the authored document (strictly validated; null clears). Resets runtime state.
// False + error on a malformed document; the previous document stays in force.
bool objectivesConfigure(const nlohmann::json &document, std::string &error);

// Runtime operations. They need a live session (Studio Playtest, or the Player).
// `changed` is false when the call was accepted but there was nothing to do (e.g. completing
// an already completed objective).
bool objectiveActivate(const std::string &id, bool &changed, std::string &error);
bool objectiveComplete(const std::string &id, bool &changed, std::string &error);
bool objectiveFail(const std::string &id, bool &changed, std::string &error);
bool objectiveProgress(const std::string &id, int amount, bool &changed, std::string &error);
// Empty id: every objective and the active checkpoint return to the authored initial state.
bool objectiveReset(const std::string &id, std::string &error);
bool checkpointSet(const std::string &id, std::string &error);

// World pose of the active checkpoint (object-relative checkpoints resolved against the scene).
struct CheckpointPose {
    std::string id;
    Vec3 position{0.0f};
    float yaw_deg = 0.0f; // authored facing; the character controller has no yaw setter yet
};
std::optional<CheckpointPose> activeCheckpointPose(SceneData &scene);

// Moves the player to the active checkpoint. False + error without one.
bool checkpointRespawnPlayer(SceneData &scene, std::string &error);

// Restores the authored initial state (all inactive, no active checkpoint).
void objectivesReset();

} // namespace Game
