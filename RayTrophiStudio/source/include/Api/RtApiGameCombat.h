#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Combat loop (Game/GameCombat.h), IPC game.combat / Python rt.game.combat.
//   status           -> {session_active, clock_s, total_shots, total_hits, total_respawns,
//                       weapons:[...], dead:[...], respawns:[...]}
//   fire_now {npc}   -> forces `npc` to fire one shot at its target now;
//                       needs a running Playtest/Player session
//   reset {seed?}    -> clears combat counters, timers, pending respawns, and reseeds RNG
Result gameCombatCommand(const std::string &operation, const nlohmann::json &config,
                         nlohmann::json &output);

} // namespace rtapi
