#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

// Entity pools (Game/GamePools.h), IPC game.pools / Python rt.game.pools.
//   status                          -> {initialized, session_active, pools{name:{members,
//                                      active, free, recycled, activations, missing,
//                                      active_members}}, last, fracture_groups[{group,
//                                      shard_count, broken_count, intact_count, broken}]}
//   refresh                         -> re-reads the pool:<name> tags (no session needed)
//   activate {pool, position, normal?, align?, impulse? | magnitude+direction?, lifetime_s?}
//                                   -> same validation as the entity.activate rule action;
//                                      needs a running Playtest/Player session
//   release {entity | pool}         -> releases one member or every active member of a pool
//   release_all                     -> releases every active member of every pool
Result gamePoolsCommand(const std::string &operation, const nlohmann::json &config,
                        nlohmann::json &output);

} // namespace rtapi
