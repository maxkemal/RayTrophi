#pragma once

// Game state machine (module "game.state"). Engine-generic: the engine knows no game screens.
//
// An authored game_design.game_state section declares a set of named states (title, playing,
// paused, won, lost by default), an initial state and what pausing does. The machine lives
// BESIDE the kiosk GameSession (attract/playing/finale/resetting), never replacing it, and is
// completely inert when no game_state section is authored: nothing changes for such games.
//
//   game_design.game_state = {
//     "initial": "playing",
//     "states": ["title", "playing", "paused", "won", "lost"],
//     "pause_freezes_simulation": true,
//     "restart": "reload_scene" | "reset_modules",
//     "allow_pause_in": ["playing"],
//     "freeze_in": ["paused"],        // optional: states that freeze gameplay (default paused)
//     "pause_on_escape": true         // optional: Player Esc toggles pause (default true)
//   }
//
// Rule actions: game_state.set {state}, .pause, .resume, .toggle_pause, .restart, .win,
//               .lose {reason?}.
// Events: game_state.entered, game_state.exited (target = state name, other = the other state).
// Blackboard (scene scope): game_state.current, .previous, .time_in_state, .lose_reason.
// Scripting: rtapi::gameStateCommand (IPC game.state, Python rt.game.state).
//
// Freezing: while gameplayFrozen() the simulation clock, NPCs, rule timers, module live ticks and
// the character controller stop; HUD ticks and the rule event queue keep running so rules still
// react to game_state events.

#include "json.hpp"

#include <string>

struct SceneData;
union SDL_Event;

namespace Game {

class ModuleRegistry;

// Registers module "game.state" (actions, events, hooks). Called from registry().
void registerGameStateModule(ModuleRegistry &registry);

// True while an authored freezing state (default: paused) is current in a live session.
// Studio: only during a Playtest. Player: always live. Always false without a game_state section.
bool gameplayFrozen();

// Frame-loop side (Game::tickRuntime): advances time_in_state on wall dt, announces the initial
// state once and performs a queued soft restart. Runs even while gameplay is frozen.
void gameStateTick(SceneData &scene, double dt);

// Player: Esc toggles pause when the authored game_state allows it. True when the event was
// consumed (a transition happened); false leaves the legacy Esc behaviour untouched.
bool gameStateRoutePauseKey(const SDL_Event &event);

// {configured, session_active, current, previous, time_in_state_s, lose_reason, frozen, ...}
nlohmann::json gameStateStatus();

// Operations (IPC game.state, rule actions, panel buttons all call these). False + error code
// on refusal (no section, no live session, unknown state, pause not allowed, ...).
bool gameStateSet(const std::string &state, std::string &error);
bool gameStatePause(std::string &error);
bool gameStateResume(std::string &error);
bool gameStateTogglePause(std::string &error);
bool gameStateStop(std::string &error);
bool gameStateWin(std::string &error);
bool gameStateLose(const std::string &reason, std::string &error);
// reload_scene: queues the scene load in the Player; Studio never reloads, so it (and the
// reset_modules mode) performs a soft reset on the next frame: Playtest snapshot restore,
// module playtest_stop/start hooks, player teleported to the controller spawn.
bool gameStateRestart(std::string &error);

// Universal runtime pause/stop/restart controls (work even when no game_state section is
// authored, keeping Player Game Menu and runtime freeze consistent across every .rtp project).
bool runtimePaused();
bool runtimeStopped();
void setRuntimePaused(bool paused);
void setRuntimeStopped(bool stopped);
void requestRuntimeSoftRestart();
// Restores the last Checkpoint Snapshot if one was captured, otherwise falls back
// to a full soft restart from the initial baseline snapshot.
void requestRuntimeCheckpointRespawn();
void clearRuntimeControlState();

// Authored section (empty object when none). setGameStateAuthored validates strictly; null
// clears the section and resets the runtime to the initial state. On error nothing changes.
const nlohmann::json &gameStateAuthored();
bool setGameStateAuthored(const nlohmann::json &section, std::string &error);

} // namespace Game
