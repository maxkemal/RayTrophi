#include "Game/GameSimBridge.h"
#include "CameraSpot.h"
#include "LightEmission.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "Fluid/DomainProbe.h"
#include "Game/GameBlackboard.h"
#include "Game/SurfaceQuery.h"
#include "Light.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace Game {

namespace {

// A probe channel answers one of three things, and the bridge must not treat
// them alike: a MEASUREMENT (use the value), a definite ABSENCE ("no_sources":
// nothing simulates this channel there, so "none" is the truth) or NO DATA
// (hold the previous state: a reading that was never taken is not a zero).
enum class Reading { Measured, Absent, NoData };

Reading readingOf(const std::string &status) {
    if (status == "measured") return Reading::Measured;
    if (status == "no_sources") return Reading::Absent;
    return Reading::NoData;
}

const char *kProbeKeys[] = {"sim.liquid_depth", "sim.liquid_fraction", "sim.temperature_k",
                            "sim.fire_intensity", "sim.surface_temperature_k",
                            "sim.probe_status"};

void clearSurface() {
    for (const char* key : {"surface.material", "surface.friction", "surface.height",
                            "surface.wetness", "surface.sound_tag", "surface.snow_depth_m",
                            "surface.water_mm", "surface.covered"}) {
        (void)blackboard().remove("scene", key);
    }
}

void setNumber(const char *key, double value) {
    std::string ignored;
    (void)blackboard().set("scene", key, value, ignored);
}

Event makeEvent(const char *type, const std::string &target, const Vec3 &at, float value,
                double time_s) {
    Event ev;
    ev.type = type;
    ev.target = target;
    ev.position[0] = at.x;
    ev.position[1] = at.y;
    ev.position[2] = at.z;
    ev.value = value;
    ev.time_s = time_s;
    return ev;
}

} // namespace

void SimBridge::reset() {
    CameraSpot::reset();
    surface_poll_accum_s_ = 0.0;
    hazard_poll_accum_s_ = 0.0;
    melt_poll_accum_s_ = 0.0;
    player_in_fluid_ = false;
    player_in_fire_ = false;
    melted_objects_.clear();
    last_probe_ = nlohmann::json::object();
    clearSurface();
    // A stale value from the previous run is a lie to the next one.
    for (const char *key : kProbeKeys) {
        (void)blackboard().remove("scene", key);
    }
}

void SimBridge::tick(SceneData &scene, double dt, double current_time_s, const Vec3 *player_feet,
                     std::vector<Event> &emitted) {
    if (!std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    const double step = (std::min)(dt, 0.25);
    CameraSpot::tick(scene);
    surface_poll_accum_s_ += step;
    hazard_poll_accum_s_ += step;
    melt_poll_accum_s_ += step;

    // structure.melted: per-object melt state from the MSF host mirror (needs no
    // player). 2 Hz, because each poll also asks the MSF for a fresh readback.
    if (melt_poll_accum_s_ >= 0.5) {
        melt_poll_accum_s_ = 0.0;
        for (const auto &m : RayTrophiSim::Fluid::sampleMeltedStructures(scene, true)) {
            if (m.status != "measured") {
                continue;   // no data: keep the armed/disarmed state as it was
            }
            const auto it = std::find(melted_objects_.begin(), melted_objects_.end(), m.object);
            if (m.melted_fraction >= config_.melt_on && it == melted_objects_.end()) {
                melted_objects_.push_back(m.object);
                emitted.push_back(makeEvent("structure.melted", m.object, m.centroid,
                                            m.melted_fraction, current_time_s));
            } else if (m.melted_fraction <= config_.melt_off && it != melted_objects_.end()) {
                melted_objects_.erase(it);   // re-armed (the field was reset)
            }
        }
    }

    if (!player_feet) {
        if (surface_poll_accum_s_ >= 0.2) {
            surface_poll_accum_s_ = 0.0;
            clearSurface();
        }
        return;
    }

    // 1. Sample player ground surface at 5 Hz and publish to scene blackboard.
    if (surface_poll_accum_s_ >= 0.2) {
        surface_poll_accum_s_ = 0.0;
        const auto contact = queryContact(scene, player_feet->x, player_feet->y,
                                          player_feet->z, "player");
        const auto& sample = contact.surface;
        if (!sample.valid) {
            clearSurface();
        } else {
            atmosphere::surface::footsteps(player_feet->x, player_feet->y, player_feet->z);
            std::string ignored;
            auto &bb = blackboard();
            (void)bb.set("scene", "surface.sound_tag", contact.sound_tag, ignored);
            (void)bb.set("scene", "surface.covered", contact.covered, ignored);
            setNumber("surface.water_mm", contact.water_mm);
            setNumber("surface.snow_depth_m", contact.snow_depth_m);
            (void)bb.set("scene", "surface.material", sample.material_tag, ignored);
            (void)bb.set("scene", "surface.friction", static_cast<double>(sample.friction_multiplier),
                         ignored);
            (void)bb.set("scene", "surface.wetness", static_cast<double>(sample.wetness), ignored);
            (void)bb.set("scene", "surface.height", static_cast<double>(sample.height), ignored);
        }
    }

    // 2. Probe the unified domains at 5 Hz and emit hysteresis transitions.
    if (hazard_poll_accum_s_ >= 0.2) {
        hazard_poll_accum_s_ = 0.0;
        const auto feet = RayTrophiSim::Fluid::sampleDomainProbe(
            scene, "game.feet", *player_feet + Vec3(0.0f, 0.15f, 0.0f), config_.feet_probe_radius_m);
        const auto body = RayTrophiSim::Fluid::sampleDomainProbe(
            scene, "game.body", *player_feet + Vec3(0.0f, config_.body_probe_height_m, 0.0f),
            config_.body_probe_radius_m);
        last_probe_ = {{"feet", RayTrophiSim::Fluid::toJson(feet)}, {"body", RayTrophiSim::Fluid::toJson(body)}};

        // --- liquid: occupancy of the feet sphere, with a hysteresis band ---
        const Reading liquid = readingOf(feet.liquid_status);
        if (liquid != Reading::NoData) {
            const float fraction = liquid == Reading::Measured ? feet.liquid_fraction : 0.0f;
            const bool now_in = player_in_fluid_ ? fraction > config_.liquid_off
                                                 : fraction >= config_.liquid_on;
            if (now_in != player_in_fluid_) {
                emitted.push_back(makeEvent(now_in ? "fluid.submerged" : "fluid.surfaced",
                                            feet.liquid_domain.empty() ? "fluid" : feet.liquid_domain,
                                            *player_feet, fraction, current_time_s));
            }
            player_in_fluid_ = now_in;
            setNumber("sim.liquid_fraction", fraction);
            setNumber("sim.liquid_depth", liquid == Reading::Measured ? feet.liquid_depth_m : 0.0f);
        } else {
            // Unknown, not zero: remove the numbers instead of leaving old ones.
            (void)blackboard().remove("scene", "sim.liquid_fraction");
            (void)blackboard().remove("scene", "sim.liquid_depth");
        }

        // --- heat: sampled gas temperature / flame, or a hot surface at the body ---
        const Reading gas = readingOf(body.heat_status);
        const Reading gas_feet = readingOf(feet.heat_status);
        const Reading surface = readingOf(body.surface_status);
        const bool any_measured = gas == Reading::Measured || gas_feet == Reading::Measured ||
                                  surface == Reading::Measured;
        const bool all_known = gas != Reading::NoData && gas_feet != Reading::NoData &&
                               surface != Reading::NoData;
        if (any_measured || all_known) {
            float temp_k = 0.0f, flame = 0.0f, surface_k = 0.0f;
            std::string source;
            for (const auto *p : {&body, &feet}) {
                if (p->heat_status == "measured") {
                    if (p->temperature_k_max > temp_k) {
                        temp_k = p->temperature_k_max;
                    }
                    if (p->flame_max > flame) {
                        flame = p->flame_max;
                        source = p->heat_domain;
                    }
                    if (source.empty() && p->temperature_k_max >= config_.heat_on_k) {
                        source = p->heat_domain;
                    }
                }
            }
            if (body.surface_status == "measured") {
                surface_k = body.surface_temperature_k_max;
                if (source.empty() && surface_k >= config_.heat_on_k) {
                    source = body.surface_object;
                }
            }
            const float hottest = (std::max)(temp_k, surface_k);
            const bool hot = player_in_fire_ ? (flame > config_.flame_off || hottest > config_.heat_off_k)
                                             : (flame >= config_.flame_on || hottest >= config_.heat_on_k);
            if (hot != player_in_fire_) {
                emitted.push_back(makeEvent(hot ? "hazard.fire" : "hazard.fire_exit",
                                            source.empty() ? "heat" : source,
                                            body.center, hot ? (std::max)(flame, 1.0f) : 0.0f,
                                            current_time_s));
            }
            player_in_fire_ = hot;
            setNumber("sim.fire_intensity", flame);
            if (temp_k > 0.0f) {
                setNumber("sim.temperature_k", temp_k);
            } else {
                (void)blackboard().remove("scene", "sim.temperature_k");
            }
            if (surface_k > 0.0f) {
                setNumber("sim.surface_temperature_k", surface_k);
            } else {
                (void)blackboard().remove("scene", "sim.surface_temperature_k");
            }
        } else {
            for (const char *key : {"sim.fire_intensity", "sim.temperature_k", "sim.surface_temperature_k"}) {
                (void)blackboard().remove("scene", key);
            }
        }
        std::string ignored;
        (void)blackboard().set("scene", "sim.probe_status",
                               "liquid=" + feet.liquid_status + ";heat=" + body.heat_status +
                                   ";surface=" + body.surface_status,
                               ignored);
    }
}

bool SimBridge::applyPhysicsImpulse(SceneData &scene, const std::string &entity,
                                    const Vec3 &impulse, std::string &error,
                                    const Vec3 *at_point, bool require_body) {
    if (!require_body && entity.empty()) {
        return true;
    }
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
            if (at_point) {
                world->addImpulseAtPoint(rb.handle, impulse, *at_point);
            } else {
                world->addImpulse(rb.handle, impulse);
            }
            return true;
        }
    }
    if (!require_body) {
        return true;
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
    if (!LightEmission::apply(action, error)) {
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
    if (action.contains("position") && action["position"].is_array() &&
        action["position"].size() == 3) {
        target->position = Vec3(action["position"][0].get<float>(),
                                action["position"][1].get<float>(),
                                action["position"][2].get<float>());
    }
    g_lights_dirty = true;
    return true;
}

SimBridge &simBridge() {
    static SimBridge instance;
    return instance;
}

} // namespace Game
