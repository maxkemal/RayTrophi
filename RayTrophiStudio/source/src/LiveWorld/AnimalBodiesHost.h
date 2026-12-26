#pragma once

#include <cstdint>
#include <vector>

struct SceneData;

// Owns the animals' kinematic capsules (LiveWorld/AnimalBodies.h) for the character's current
// collision world, and is the only writer of a world's suspended-agent set.
namespace LiveWorld {
// Bodies NPCs want out of the way; applied together with the pool's free slots.
void setNpcSuspendedBodies(std::vector<uint32_t> handles);
// Once per simulation tick, after the animals moved and before the physics step.
void tickAnimalBodies(SceneData& scene, double dt);
// Project reset, playtest stop, or before the collision world goes away.
void clearAnimalBodies();
} // namespace LiveWorld
