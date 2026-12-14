#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Hazard zones (Game/GameHazards.h), IPC game.hazards.
//   status                      -> {count, session_active, zones:[...]}
//   get_authored                -> {zones:[...]} authored design array
//   configure {zones:[...]}     -> replaces all authored zones (validated, undoable)
//   set_enabled {id, enabled}   -> enables or disables a zone by id
//   reset                       -> restores initial enabled states and clears occupancy/timers
Result gameHazardsCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output);

} // namespace rtapi
