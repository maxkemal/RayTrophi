#pragma once

// W6a: reads the static scene (terrain heightmaps, meshes, scattered rocks)
// under every river and publishes its flow field (WaterRiverFlow.h).
// Main thread only. Re-bakes when a river or the static scene changes, after
// a short quiet period; a bake that finds the same ground keeps its field.

#include "Water/WaterRiverFlow.h"

struct SceneData;

namespace Water {

// Once per frame from the app loop, next to serviceShoreBake.
void serviceRiverFlowBake(const SceneData& scene, double nowSeconds, bool sceneLoading);

// Now, every enabled river (IPC water.rebuild_river_flow, panel button).
// Returns the number of rivers with a field.
uint32_t bakeRiverFlowFromScene(const SceneData& scene, bool force);

} // namespace Water
