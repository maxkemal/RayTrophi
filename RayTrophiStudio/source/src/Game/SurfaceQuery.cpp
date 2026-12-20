#include "Game/SurfaceQuery.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "TerrainManager.h"
#include "Water/WaterQuery.h"
#include "Water/WaterWorld.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <iterator>
#include <string_view>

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

    // Check unified Water V4 bodies (Ocean, Lake, River; excludes Clip volumes).
    const Water::WaterWorld& waterWorld = Water::WaterWorld::global();
    if (!waterWorld.bodies().empty()) {
        const float sampleY = out.valid ? out.height : 0.0f;
        const Water::WaterQuerySample ws =
            Water::queryWaterAt(waterWorld, Vec3(world_x, sampleY, world_z));
        if (ws.valid && !ws.clipped && (!out.valid || out.height <= ws.height + 0.15f)) {
            out.valid = true;
            out.material_tag = "water";
            out.friction_multiplier = 0.60f;
            out.wetness = 1.0f;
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

namespace {
using Json = nlohmann::json;

std::string supportMaterial(std::string name) {
    for (auto& ch : name) {
        ch = char(std::tolower(static_cast<unsigned char>(ch)));
    }
    const auto has = [&](const char* token) { return name.find(token) != std::string::npos; };
    if (has("terrain") || has("heightfield")) {
        return {};
    }
    if (has("wood") || has("plank") || has("timber") || has("parquet")) {
        return "wood";
    }
    if (has("metal") || has("steel") || has("grate") || has("iron") || has("catwalk")) {
        return "metal";
    }
    if (has("gravel") || has("stone") || has("rock")) {
        return "rock";
    }
    if (has("concrete") || has("floor") || has("asphalt") || has("pavement") ||
        has("road") || has("stair")) {
        return "concrete";
    }
    return {};
}

SurfaceContact resolveContact(const SceneData& scene, float x, float y, float z,
                              const std::string& actor, const SurfaceSample& terrain) {
    SurfaceContact out;
    auto& surface = out.surface;
    if (terrain.valid && std::abs(y - terrain.height) <= 0.32f) {
        surface = terrain;
    }
    auto* physics = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (physics) {
        namespace jolt = RayTrophiSim::JoltIntegration;
        auto ignore = jolt::kInvalidBody;
        if (!actor.empty()) {
            for (const auto& body : scene.rigid_bodies) {
                if (body.created && body.source_name == actor) {
                    ignore = body.handle;
                    break;
                }
            }
        }
        jolt::RaycastHit hit;
        if (physics->raycastIgnoring(Vec3(x, y + 0.18f, z), Vec3(0.f, -1.f, 0.f),
                                     0.50f, ignore, hit)) {
            out.source = scene.rigid_body_system->sourceNameForHandle(hit.body);
            const auto tag = supportMaterial(out.source);
            if (!tag.empty()) {
                surface = SurfaceSample{};
                surface.material_tag = tag;
            }
            surface.valid = true;
            surface.height = hit.point.y;
        }
    }
    if (!surface.valid) {
        return out;
    }
    const auto local = atmosphere::surface::sampleContact(x, surface.height, z);
    out.covered = local.covered;
    out.water_mm = local.water_mm;
    out.snow_depth_m = local.snow_depth_m;
    out.relief = local.relief;
    surface.wetness = (std::max)(surface.wetness, local.wetness);
    out.sound_tag = surface.material_tag;
    if (out.snow_depth_m >= 0.003f) {
        out.sound_tag = out.relief < -0.20f ? "snow_packed" : "snow";
    } else if (surface.material_tag == "water" || out.water_mm >= 0.75f) {
        out.sound_tag = "water";
    } else if (surface.wetness >= 0.18f && surface.material_tag != "ice" &&
               surface.material_tag != "snow") {
        const bool soil = surface.material_tag == "grass" || surface.material_tag == "mud";
        out.sound_tag = soil && surface.wetness >= 0.55f ? "mud" : "wet";
    }
    return out;
}

bool coordinate(double value) {
    return std::isfinite(value) && std::abs(value) <= 1.e6;
}
} // namespace

SurfaceContact queryContact(const SceneData& scene, float x, float y, float z,
                            const std::string& actor) {
    if (!coordinate(x) || !coordinate(y) || !coordinate(z)) {
        return {};
    }
    return resolveContact(scene, x, y, z, actor, querySurface(scene, x, z));
}

bool describeContact(const SceneData& scene, const Json& config, float x, float z,
                     Json& output, std::string& error) {
    const bool position = config.contains("position");
    if (position) {
        const auto& p = config.at("position");
        if (!p.is_array() || p.size() != 3 || !p[0].is_number() ||
            !p[1].is_number() || !p[2].is_number() || !coordinate(p[1].get<double>())) {
            error = "Expected position [x, y, z] in world metres";
            return false;
        }
    } else if ((config.contains("x") || config.contains("z")) &&
               (!config.contains("x") || !config.contains("z") ||
                !config["x"].is_number() || !config["z"].is_number())) {
        error = "Expected numeric x and z";
        return false;
    }
    if (!coordinate(x) || !coordinate(z) ||
        (config.contains("actor") && !config["actor"].is_string())) {
        error = "Coordinates must be within +/-1000000 m and actor must be a string";
        return false;
    }
    const auto sample = querySurface(scene, x, z);
    const float y = position ? config["position"][1].get<float>() : sample.height;
    const auto contact = resolveContact(scene, x, y, z, config.value("actor", ""), sample);
    output = surfaceSampleToJson(sample);
    output["x"] = x;
    output["z"] = z;
    auto& info = output["contact"];
    info = surfaceSampleToJson(contact.surface);
    info["source"] = contact.source;
    info["sound_tag"] = contact.sound_tag;
    info["snow_depth_m"] = contact.snow_depth_m;
    info["water_mm"] = contact.water_mm;
    info["track_relief"] = contact.relief;
    info["covered"] = contact.covered;
    return true;
}

bool validateSurfaceCues(const Json& action, std::string& error) {
    if (!action.contains("surface_cues")) {
        if (action.contains("npc_gain")) {
            error = "npc_gain_requires_surface_cues";
            return false;
        }
        return true;
    }
    const auto& cues = action.at("surface_cues");
    if (!cues.is_object() || cues.empty()) {
        error = "surface_cues_expected_nonempty_object";
        return false;
    }
    constexpr std::string_view tags[] = {"ground", "grass", "rock", "mud", "ice", "snow",
        "snow_packed", "water", "wood", "metal", "concrete", "wet"};
    for (auto it = cues.begin(); it != cues.end(); ++it) {
        if (std::find(std::begin(tags), std::end(tags), std::string_view(it.key())) ==
                std::end(tags) || !it.value().is_string() ||
            it.value().get_ref<const std::string&>().empty() ||
            it.value().get_ref<const std::string&>().size() > 64) {
            error = "invalid_surface_cue:" + it.key();
            return false;
        }
    }
    return true;
}

void selectSurfaceCue(const SurfaceContact& contact, const Json& action, bool npc,
                      float speed, std::string& id, float& gain, float& pitch) {
    const auto& cues = action.at("surface_cues");
    const auto it = cues.find(contact.sound_tag);
    if (it != cues.end()) {
        id = it->get<std::string>();
    }
    const float pace = std::clamp((speed - 1.f) / 4.f, 0.f, 1.f);
    const float mixGain = npc ? action.value("npc_gain", 1.f) : 1.f;
    gain = std::clamp(gain * mixGain * (0.78f + 0.50f * pace), 0.f, 4.f);
    pitch = std::clamp(pitch * (0.93f + 0.16f * pace), 0.25f, 4.f);
}

} // namespace Game
