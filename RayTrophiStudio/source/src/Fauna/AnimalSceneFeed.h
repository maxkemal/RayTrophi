#pragma once
#include "Fauna/AnimalWorld.h"
#include "Tracks/TrackBuffer.h"

#include <span>

struct SceneData;

// Feeds the animal core from the live scene: clock, viewer, player and the pasture map.
namespace Fauna {
enum class FootSurface : uint8_t { Unknown, Snow, Mud, Sand, Grass, Rock };
FootSurface footSurface(const Vec3& at);
// Call right after tickFaunaForScene, with the same dt. Free while animals are off.
void tickAnimalsForScene(SceneData& scene, double dt);
// Project reset: settings back to off, population and pasture map dropped.
std::span<const Tracks::TrackPoint> animalTracks() noexcept;
void resetAnimals() noexcept;
void birdStrike(const LiveWorld::EntityKey& key, float damage);

// For drawing. Read between ticks; valid until the next tick, load or settings change.
std::span<const AnimalPose> animalPoses() noexcept;
std::span<const AnimalSpeciesInfo> animalSpecies() noexcept; // AnimalPose::species indexes it
// Live habitat map (water, cover, pasture) when built; null otherwise.
const LiveWorld::Habitat* sceneHabitat() noexcept;
} // namespace Fauna
