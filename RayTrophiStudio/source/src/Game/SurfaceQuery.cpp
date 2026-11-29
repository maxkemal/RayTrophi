#include "Game/SurfaceQuery.h"
#include "TerrainManager.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>

namespace Game {

SurfaceSample querySurface(const SceneData &scene, float world_x, float world_z) {
    SurfaceSample out;
    auto &terrain = TerrainManager::getInstance();
    if (!terrain.getTerrains().empty()) {
        out.valid = true;
        out.height = terrain.sampleHeight(world_x, world_z);
        out.wetness = std::clamp(terrain.sampleAnalysisField(world_x, world_z, "Wetness"), 0.0f, 1.0f);
        out.ice = std::clamp(terrain.sampleAnalysisField(world_x, world_z, "Ice"), 0.0f, 1.0f);
        out.snow_depth = (std::max)(0.0f, terrain.sampleAnalysisField(world_x, world_z, "SnowDepth"));
        out.flow = (std::max)(0.0f, terrain.sampleAnalysisField(world_x, world_z, "Flow"));

        const float splat0 = terrain.sampleSplatChannel(world_x, world_z, 0);
        const float splat1 = terrain.sampleSplatChannel(world_x, world_z, 1);

        if (out.flow > 0.35f) {
            out.material_tag = "water";
            out.friction_multiplier = 0.60f;
        } else if (out.ice > 0.35f) {
            out.material_tag = "ice";
            out.friction_multiplier = 0.25f;
        } else if (out.snow_depth > 0.25f) {
            out.material_tag = "snow";
            out.friction_multiplier = 0.75f;
        } else if (out.wetness > 0.50f) {
            out.material_tag = "mud";
            out.friction_multiplier = 0.65f;
        } else if (splat1 > splat0 && splat1 > 0.35f) {
            out.material_tag = "rock";
            out.friction_multiplier = 1.05f;
        } else {
            out.material_tag = "grass";
            out.friction_multiplier = 1.0f;
        }
    }

    // Check active fluid domain bounding boxes for submerged water contact.
    for (const auto &fluid : scene.fluid_objects) {
        const Vec3 lo = fluid.domain_min;
        const Vec3 hi = fluid.domain_max;
        if (world_x >= lo.x && world_x <= hi.x && world_z >= lo.z && world_z <= hi.z) {
            if (!out.valid || (out.height >= lo.y - 0.5f && out.height <= hi.y)) {
                out.valid = true;
                out.material_tag = "water";
                out.friction_multiplier = 0.60f;
                out.wetness = 1.0f;
                break;
            }
        }
    }

    return out;
}

nlohmann::json surfaceSampleToJson(const SurfaceSample &sample) {
    nlohmann::json j = nlohmann::json::object();
    j["valid"] = sample.valid;
    j["height"] = sample.height;
    j["material_tag"] = sample.material_tag;
    j["friction_multiplier"] = sample.friction_multiplier;
    j["wetness"] = sample.wetness;
    j["ice"] = sample.ice;
    j["snow_depth"] = sample.snow_depth;
    j["flow"] = sample.flow;
    return j;
}

} // namespace Game
