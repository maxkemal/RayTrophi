#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Objectives and checkpoints (Game/GameObjectives.h), IPC game.objectives.
//   status                          -> {items:[...], checkpoints:[...], current, ...}
//   configure {items?, checkpoints?, complete_when?}
//                                   -> replaces game_design.objectives (Studio, Playtest
//                                      stopped; strictly validated; undoable); null/{} clears
//   activate|complete|fail {id}     -> state transition (needs a running Playtest / Player)
//   progress {id, amount?}          -> adds progress (default 1); reaching count completes
//   reset {id?}                     -> one objective, or everything plus the checkpoint
//   set_checkpoint {id}             -> makes a checkpoint the active respawn point
//   respawn                         -> teleports the player to the active checkpoint
// Mutating runtime operations report `changed` (false: accepted, nothing to do).
Result gameObjectivesCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output);

} // namespace rtapi
