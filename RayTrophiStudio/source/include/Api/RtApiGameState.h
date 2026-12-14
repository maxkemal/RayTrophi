#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Game state machine (Game/GameStateMachine.h), IPC game.state.
//   status                  -> {configured, current, previous, frozen, time_in_state_s, ...}
//   get_authored            -> {game_state: {...}} the authored section
//   configure {game_state}  -> replaces the authored section (null clears); one undo entry
//   set {state}             -> switch to a declared state
//   pause | resume          -> pause (when allowed) / leave "paused"
//   restart                 -> reload_scene (Player queue) or soft reset (Studio, reset_modules)
//   win | lose {reason?}    -> enter "won" / "lost"
// Mutating runtime operations need a live session (Studio Playtest, or the Player).
Result gameStateCommand(const std::string &operation, const nlohmann::json &config,
                        nlohmann::json &output);

} // namespace rtapi
