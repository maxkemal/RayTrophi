#pragma once

// Effect presets (module "game.effects"). Engine-generic: the engine knows no effect names.
//
// A preset is a named, reusable list of rule actions authored in the project's game_design
// document under "effects": { "<name>": { "actions": [ ... ] } }. Rule action
// effect.play {preset} runs the list with the TRIGGERING event, so "$position", "$normal" and
// "$target" inside the preset resolve exactly as they would in the rule itself. A hit flash,
// a pickup sparkle, a door slam: one rule line each, edited in one place.
//
// light.pulse is the self-extinguishing light a preset usually needs: it takes a light from
// an authored pool, places it, and fades it back to its resting intensity over duration_s
// (no timer/rule pair to switch it off; a busy pool reuses the oldest pulse).
//
// Scripting: rtapi::gameEffectsCommand (IPC game.effects) — status / configure / play.

#include "json.hpp"

#include <string>

struct SceneData;

namespace Game {

struct Event;
class ModuleRegistry;

// Registers module "game.effects" (actions, events, hooks). Called from registry().
void registerEffectsGameModule(ModuleRegistry &registry);

// Authored presets ({} when none), as saved in game_design.effects.
const nlohmann::json &authoredEffects();
// Validates every preset (and every action inside it) and replaces the set.
bool setAuthoredEffects(const nlohmann::json &effects, std::string &error);
// Runs a preset now with `event` as the triggering event. False + error on an unknown
// preset or a failing action (actions before the failure have run).
bool playEffect(SceneData &scene, const std::string &preset, const Event &event,
                std::string &error);
// {presets:[names], active_pulses:[{light, remaining_s, peak}], played}
nlohmann::json effectsStatus();
// Ends every running pulse and restores the lights' resting intensity.
void stopAllEffectPulses(SceneData &scene);

} // namespace Game
