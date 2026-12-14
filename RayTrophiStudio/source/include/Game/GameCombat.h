#pragma once

// Combat loop, part 1 (module "game.combat"). Engine-generic: the engine knows no weapon, no
// enemy and no damage type.
//
//  * NPC weapon: an optional `weapon` object inside an entity's npc_agent component.
//    An NPC whose role engages (guard / chase) and that has sight of its target aims for
//    weapon.aim_time_s, then fires rays from its muzzle at the target through a random cone,
//    against the shared Jolt world (the same raycast the player's fire path uses). A ray that
//    reaches the target's capsule damages the target's health component.
//  * Events: npc.fired, npc.hit. Damage reuses the existing entity.damaged / entity.died
//    events (target = the damaged entity, other = the shooter, position = hit point), so a
//    rule written for the player's own hits works for NPC hits too.
//  * Death and respawn: rule action entity.respawn {entity, at?, health?, delay_s?} and the
//    entity.respawned event. A dead entity (health.dead) with a character controller has its
//    input suspended by the controller until the respawn.
//
// Scripting: rtapi::gameCombatCommand (IPC game.combat) - status / fire_now / reset.

#include "json.hpp"

#include <string>

struct SceneData;

namespace Game {

class ModuleRegistry;

// Registers module "game.combat" (actions, events, hooks). Called from registry().
void registerCombatGameModule(ModuleRegistry &registry);

// Validates a weapon object and writes the normalized form (defaults filled) to `out`.
// Called by the npc_agent parser; false + stable error code on a bad field.
bool normalizeNpcWeaponJson(const std::string &entity_id, const nlohmann::json &spec,
                            nlohmann::json &out, std::string &error);

// {weapons:[{npc, state, shots, hits, last_hit, ...}], dead:[...], respawns:[...], ...}
nlohmann::json combatStatus();
// Forces `npc` to fire one shot at its target now (ignores role, sight, aim time, cooldown,
// range and cost; still raycasts). Returns the shot report.
bool combatFireNow(SceneData &scene, const std::string &npc, nlohmann::json &report,
                   std::string &error);
// Weapon phase of `npc` for presentation: "idle" | "aiming" | "cooldown" and the game-clock
// time of its last shot. False when the NPC has no weapon runtime yet.
bool npcWeaponPhase(const std::string &npc, std::string &state, double &last_fire_time_s);
// Clears counters, timers and the RNG (reseeded with `seed` when given).
void combatReset(const unsigned *seed = nullptr);

// Defined in GameRuntime.cpp: the game clock the components use for invulnerability.
double runtimeClockSeconds();

} // namespace Game
