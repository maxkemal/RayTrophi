#include "Game/GameSimBridge.h"
#include "Game/GameBlackboard.h"
#include "Game/SurfaceQuery.h"
#include "Light.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>

namespace Game {

void SimBridge::reset() {
    surface_poll_accum_s_ = 0.0;
    hazard_poll_accum_s_ = 0.0;
    player_in_fluid_ = false;
    player_in_fire_ = false;
}

void SimBridge::tick(SceneData &scene, double dt, double current_time_s, const Vec3 *player_feet,
                     std::vector<Event> &emitted) {
    if (!player_feet || !std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    const double step = (std::min)(dt, 0.25);
    surface_poll_accum_s_ += step;
    hazard_poll_accum_s_ += step;

    // 1. Sample player ground surface at 5 Hz and publish to scene blackboard.
    if (surface_poll_accum_s_ >= 0.2) {
        surface_poll_accum_s_ = 0.0;
        const SurfaceSample sample = querySurface(scene, player_feet->x, player_feet->z);
        if (sample.valid) {
            std::string ignored;
            auto &bb = blackboard();
            (void)bb.set("scene", "surface.material", sample.material_tag, ignored);
            (void)bb.set("scene", "surface.friction", static_cast<double>(sample.friction_multiplier),
                         ignored);
            (void)bb.set("scene", "surface.wetness", static_cast<double>(sample.wetness), ignored);
            (void)bb.set("scene", "surface.height", static_cast<double>(sample.height), ignored);
        }
    }

    // 2. Probe fluid / gas hazard domains at 5 Hz and emit transition events.
    if (hazard_poll_accum_s_ >= 0.2) {
        hazard_poll_accum_s_ = 0.0;

        bool now_in_fluid = false;
        std::string fluid_name;
        for (const auto &fluid : scene.fluid_objects) {
            const Vec3 &lo = fluid.domain_min;
            const Vec3 &hi = fluid.domain_max;
            if (player_feet->x >= lo.x && player_feet->x <= hi.x && player_feet->y >= lo.y &&
                player_feet->y <= hi.y && player_feet->z >= lo.z && player_feet->z <= hi.z) {
                now_in_fluid = true;
                fluid_name = fluid.name;
                break;
            }
        }
        if (now_in_fluid && !player_in_fluid_) {
            Event ev;
            ev.type = "fluid.submerged";
            ev.target = fluid_name.empty() ? "fluid" : fluid_name;
            ev.position[0] = player_feet->x;
            ev.position[1] = player_feet->y;
            ev.position[2] = player_feet->z;
            ev.value = 1.0f;
            ev.time_s = current_time_s;
            emitted.push_back(std::move(ev));
        }
        player_in_fluid_ = now_in_fluid;

        bool now_in_fire = false;
        std::string gas_name;
        for (const auto &gas : scene.gas_volumes) {
            if (!gas) {
                continue;
            }
            AABB box;
            if (gas->bounding_box(0.0f, 0.0f, box)) {
                if (player_feet->x >= box.min.x && player_feet->x <= box.max.x &&
                    player_feet->y >= box.min.y && player_feet->y <= box.max.y &&
                    player_feet->z >= box.min.z && player_feet->z <= box.max.z) {
                    now_in_fire = true;
                    gas_name = gas->getName();
                    break;
                }
            }
        }
        if (now_in_fire && !player_in_fire_) {
            Event ev;
            ev.type = "hazard.fire";
            ev.target = gas_name.empty() ? "gas" : gas_name;
            ev.position[0] = player_feet->x;
            ev.position[1] = player_feet->y;
            ev.position[2] = player_feet->z;
            ev.value = 1.0f;
            ev.time_s = current_time_s;
            emitted.push_back(std::move(ev));
        }
        player_in_fire_ = now_in_fire;
    }
}

bool SimBridge::applyPhysicsImpulse(SceneData &scene, const std::string &entity,
                                    const Vec3 &impulse, std::string &error) {
    if (!scene.rigid_body_system) {
        error = "rigid_body_system_unavailable";
        return false;
    }
    auto *world = scene.rigid_body_system->sharedWorld();
    if (!world) {
        error = "shared_jolt_world_not_initialized";
        return false;
    }
    for (const auto &rb : scene.rigid_bodies) {
        if (rb.source_name == entity && rb.created && rb.handle != 0xffffffffu) {
            // A real impulse (kg*m/s): heavy bodies move less. Until 2026-11-30 this
            // added the value straight to the velocity (a mass-independent push).
            world->addImpulse(rb.handle, impulse);
            return true;
        }
    }
    error = "rigid_body_not_found: " + entity;
    return false;
}

bool SimBridge::setLightParams(SceneData &scene, const nlohmann::json &action, std::string &error) {
    std::shared_ptr<Light> target;
    if (action.contains("index") && action["index"].is_number_integer()) {
        const int idx = action["index"].get<int>();
        if (idx < 0 || static_cast<size_t>(idx) >= scene.lights.size()) {
            error = "light_index_out_of_range";
            return false;
        }
        target = scene.lights[static_cast<size_t>(idx)];
    } else if (action.contains("light") && action["light"].is_string()) {
        const auto &name = action["light"].get_ref<const std::string &>();
        for (const auto &l : scene.lights) {
            if (l && l->nodeName == name) {
                target = l;
                break;
            }
        }
    }
    if (!target) {
        error = "light_not_found";
        return false;
    }
    if (action.contains("intensity") && action["intensity"].is_number()) {
        target->intensity = (std::max)(0.0f, action["intensity"].get<float>());
    }
    if (action.contains("visible") && action["visible"].is_boolean()) {
        target->visible = action["visible"].get<bool>();
    }
    if (action.contains("cast_shadows") && action["cast_shadows"].is_boolean()) {
        target->cast_shadows = action["cast_shadows"].get<bool>();
    }
    if (action.contains("color") && action["color"].is_array() && action["color"].size() == 3) {
        target->color = Vec3(action["color"][0].get<float>(), action["color"][1].get<float>(),
                             action["color"][2].get<float>());
    }
    g_lights_dirty = true;
    return true;
}

SimBridge &simBridge() {
    static SimBridge instance;
    return instance;
}

} // namespace Game
