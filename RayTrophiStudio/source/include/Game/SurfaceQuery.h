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

// Game-thread point contact. Navigation keeps using the terrain-only sample.
struct SurfaceContact {
    SurfaceSample surface;
    std::string source;
    std::string sound_tag = "ground";
    float water_mm = 0.f;
    float snow_depth_m = 0.f;
    float relief = 0.f;
    bool covered = false;
};

SurfaceContact queryContact(const SceneData& scene, float x, float y, float z,
                            const std::string& actor = {});
bool describeContact(const SceneData& scene, const nlohmann::json& config,
                     float x, float z, nlohmann::json& output, std::string& error);
bool validateSurfaceCues(const nlohmann::json& action, std::string& error);
void selectSurfaceCue(const SurfaceContact& contact, const nlohmann::json& action,
                      bool npc, float speed, std::string& id, float& gain, float& pitch);

} // namespace Game
