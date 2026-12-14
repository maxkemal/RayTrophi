#pragma once

// Hazard zones (module "game.hazards"). Engine-generic: the engine knows no hazard names.
//
// A hazard zone is an authored volume in game_design.hazards (box, sphere, or derived from a
// scene object's world AABB) that emits hazard.enter / hazard.tick / hazard.exit events and
// optionally applies periodic damage to the player and/or non-player entities with Health.
//
// Rule actions: hazard.enable, hazard.disable, hazard.toggle.
// Events: hazard.enter, hazard.exit, hazard.tick.
// Scripting: rtapi::gameHazardsCommand (IPC game.hazards).

#include "json.hpp"

#include <string>

namespace Game {

class ModuleRegistry;

// Registers module "game.hazards" (actions, events, hooks). Called from registry().
void registerHazardsGameModule(ModuleRegistry &registry);

// {count, session_active, zones:[{id, shape, ..., occupants:[...], ticks_applied, damage_dealt}]}
nlohmann::json hazardsStatus();

// Enables or disables a hazard zone by id. False + error when unknown.
bool hazardSetEnabled(const std::string &id, bool enabled, std::string &error);

// Authored zones as the design array (same shape game_design.hazards stores); [] when none.
nlohmann::json hazardsAuthored();

// Replaces ALL authored zones (null or [] clears). Validates like project load; on error
// nothing changes. Runtime counters/occupancy of replaced zones are dropped.
bool setHazardsAuthored(const nlohmann::json &zones, std::string &error);

// Restores initial enabled states and clears occupancy, timers, and runtime counters.
void hazardsReset();

} // namespace Game
