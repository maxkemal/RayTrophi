#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Effect presets (Game/GameEffects.h), IPC game.effects / Python rt.game.effects.
//   status                      -> {presets, active_pulses, played, authored}
//   configure {effects}         -> replaces the authored presets (Studio, Playtest stopped)
//   play {preset, position?, normal?, target?}
//                               -> runs a preset now as if an event at position had fired
//   stop                        -> ends running light pulses, restoring resting intensities
Result gameEffectsCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output);

} // namespace rtapi
