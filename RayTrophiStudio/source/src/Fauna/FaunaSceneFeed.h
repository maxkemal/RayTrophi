#pragma once

#include "Fauna/FaunaTypes.h"

#include <cstdint>
#include <string>
#include <vector>

struct SceneData;
struct InstanceGroup;
class World;

// Feeds the fauna host from the live scene. Main thread only.
namespace Fauna {
// The renderer's World (SceneData does not hold it). Null: climate readings are unknown.
void setFaunaWorld(const World* world) noexcept;
// Call right after LiveWorld::tickWorld, with the same dt.
void tickFaunaForScene(SceneData& scene, double dt);
void resetFaunaFeed() noexcept;
// Rises with every reset. Panels drop their cached replies when it changes.
unsigned faunaSceneGeneration() noexcept;

// Shared with the animal feed.
const World* faunaWorld() noexcept;
// Day fraction the sky shows: 0.25 sunrise, 0.5 noon.
double dayFromSky(const SceneData& scene, const World* world);
// 0 no moon, 1 a full moon overhead, < 0 the sky has no moon of its own.
float moonLight(const World* world);
// Changes when scatter placement changes, not with wind or ledger visibility.
uint64_t scatterPlacementKey(const std::vector<InstanceGroup>& groups, uint64_t shoreVersion);
// The player as a threat; false while nobody is playing.
bool playerThreat(Threat& player);
// Frightens every group near a point for some world seconds (gunshots, walking NPCs).
enum class AlertSource : uint8_t;
void alertFauna(const Vec3& at, float radius, AlertSource source, double seconds);
// Evaluates a named terrain splat channel (splat.0..3) or analysis field (terrain.slope, ...).
bool evaluateSceneTerrainMask(const std::string& mask, float x, float z,
                              bool& knownMask, void* user);
} // namespace Fauna
