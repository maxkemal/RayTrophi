#pragma once

#include "json.hpp"
#include <string>

struct SceneData;

namespace Game {

struct SurfaceSample {
    bool valid = false;
    float height = 0.0f;
    std::string material_tag = "ground"; // grass | rock | mud | ice | snow | water | ground
    float friction_multiplier = 1.0f;
    float wetness = 0.0f;
    float ice = 0.0f;
    float snow_depth = 0.0f;
    float flow = 0.0f;
};

// Queries TerrainManager (height, splat channels, analysis fields: Wetness, Ice,
// SnowDepth, Flow) and active fluid domains at world (x, z).
SurfaceSample querySurface(const SceneData &scene, float world_x, float world_z);

nlohmann::json surfaceSampleToJson(const SurfaceSample &sample);

} // namespace Game
