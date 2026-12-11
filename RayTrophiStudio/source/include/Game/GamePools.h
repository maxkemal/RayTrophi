#pragma once

// Entity pools (module "game.pools"). Engine-generic: the engine knows no pool names.
//
// A pool is a set of pre-placed scene objects tagged `pool:<name>` in the entity
// components (tag editing: entity.tag_add, game.components, Game Design panel). There is
// no runtime instancing (the Player cannot spawn): bullets, pickups, enemies and debris
// are authored once, hidden, and recycled.
//
// Lifecycle (only while a Playtest/Player session runs; the authored scene is never
// touched outside it):
//   playtest start -> every member is hidden and its rigid body disabled (inactive)
//   entity.activate -> a free member (else the OLDEST active one, "recycled") is placed
//                      at the position, shown, its body re-enabled and optionally pushed
//   lifetime_s / entity.release -> hidden and its body disabled again
//   playtest stop  -> authored visibility, body enabled flag and transform are restored
//
// Rigid members are teleported by destroying their Jolt body, restoring the baked rest
// mesh, moving the transform and letting the physics step recreate the body there (the
// body spawn pose is the mesh pose at creation time).
//
// Scripting: rtapi::gamePoolsCommand (IPC game.pools, Python rt.game.pools).

#include "Vec3.h"
#include "json.hpp"

#include <string>

struct SceneData;

namespace Game {

class ModuleRegistry;

// Registers module "game.pools" (actions entity.activate / entity.release, events
// entity.activated / entity.released, hooks). Called from registry().
void registerPoolsGameModule(ModuleRegistry &registry);

struct PoolSpawn {
    Vec3 position{0.0f};
    bool has_normal = false;
    Vec3 normal{0.0f, 1.0f, 0.0f};
    bool align = false;          // rotate the member so its +Y axis follows `normal`
    bool has_impulse = false;
    Vec3 impulse{0.0f};          // kg*m/s, world space (rigid members only)
    float lifetime_s = 0.0f;     // 0 = until released
};

// Discovers the pools from entity tags without touching the scene (reads
// components()). Idempotent. Call after tagging objects outside a session.
void poolsRefresh();
// Per pool: {members, active, free, recycled, activations} + "initialized".
nlohmann::json poolsStatus();
// Activates one member of `pool`. Requires an active Playtest. On success `member`
// names the object and `recycled` tells whether the oldest active member was taken.
bool poolActivate(SceneData &scene, const std::string &pool, const PoolSpawn &spawn,
                  std::string &member, bool &recycled, std::string &error);
// Releases one member (by object name) or every active member of a pool (by pool name).
// `released` counts what changed; releasing an already-free member is not an error.
bool poolRelease(SceneData &scene, const std::string &entity_or_pool, int &released,
                 std::string &error);
// Releases every active member of every pool.
int poolReleaseAll(SceneData &scene);
// Name of the pool a scene object belongs to ("" when it is in none).
std::string poolOfEntity(const std::string &entity);

} // namespace Game
