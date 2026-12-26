#include "Game/PlaytestSnapshot.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameDesign.h"
#include "Game/HudCanvas.h"
#include "Api/RtApiPhysics.h"
#include "Api/RtApiWorld.h"
#include "Light.h"
#include "LiveWorld/SceneSpawns.h"
#include "RigidBodySystem.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>

namespace Game {

struct PlaytestSnapshot::Impl {
    std::vector<rtapi::ForceFieldInfo> force_fields;
    rtapi::WorldClimateInfo climate;
    bool has_climate = false;
    std::vector<RayTrophiSim::RigidConstraintSpec> constraints;
};

namespace {

bool sameVec(const Vec3 &a, const Vec3 &b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

std::string forceFieldKey(const rtapi::ForceFieldInfo &info) {
    return info.name.empty() ? std::to_string(info.id) : info.name;
}

// Every ForceFieldInfo member: a restore must be a no-op (no solver cache invalidation)
// when nothing changed, so the comparison has to be complete.
bool sameForceField(const rtapi::ForceFieldInfo &a, const rtapi::ForceFieldInfo &b) {
    return a.name == b.name && a.type == b.type && a.shape == b.shape && a.falloff == b.falloff &&
           a.enabled == b.enabled && a.visible == b.visible && sameVec(a.position, b.position) &&
           sameVec(a.rotation, b.rotation) && sameVec(a.scale, b.scale) &&
           sameVec(a.direction, b.direction) && sameVec(a.axis, b.axis) &&
           a.strength == b.strength && a.falloff_radius == b.falloff_radius &&
           a.inner_radius == b.inner_radius && a.use_noise == b.use_noise &&
           a.noise_octaves == b.noise_octaves && a.noise_seed == b.noise_seed &&
           a.noise_frequency == b.noise_frequency && a.noise_lacunarity == b.noise_lacunarity &&
           a.noise_persistence == b.noise_persistence && a.noise_amplitude == b.noise_amplitude &&
           a.noise_speed == b.noise_speed && a.inward_force == b.inward_force &&
           a.upward_force == b.upward_force && a.linear_drag == b.linear_drag &&
           a.quadratic_drag == b.quadratic_drag &&
           a.thermal_delta_kelvin == b.thermal_delta_kelvin &&
           a.thermal_rate_per_s == b.thermal_rate_per_s &&
           a.fluid_surface_drag == b.fluid_surface_drag &&
           a.fluid_drag_coupling == b.fluid_drag_coupling &&
           a.fluid_surface_depth == b.fluid_surface_depth &&
           a.fluid_curl_detail == b.fluid_curl_detail && a.start_frame == b.start_frame &&
           a.end_frame == b.end_frame && a.phase == b.phase && a.affects_gas == b.affects_gas &&
           a.affects_particles == b.affects_particles && a.affects_cloth == b.affects_cloth &&
           a.affects_rigidbody == b.affects_rigidbody && a.affects_fluid == b.affects_fluid;
}

bool sameClimate(const rtapi::WorldClimateInfo &a, const rtapi::WorldClimateInfo &b) {
    return a.surface_temperature_k == b.surface_temperature_k &&
           a.lapse_rate_k_per_m == b.lapse_rate_k_per_m &&
           a.surface_relative_humidity == b.surface_relative_humidity &&
           a.surface_pressure_pa == b.surface_pressure_pa &&
           sameVec(a.wind_direction, b.wind_direction) && a.wind_speed_mps == b.wind_speed_mps &&
           a.instability == b.instability;
}

bool sameConstraint(const RayTrophiSim::RigidConstraintSpec &a,
                    const RayTrophiSim::RigidConstraintSpec &b) {
    return a.id == b.id && a.body_a == b.body_a && a.body_b == b.body_b && a.type == b.type &&
           sameVec(a.anchor, b.anchor) && sameVec(a.anchor_b, b.anchor_b) &&
           sameVec(a.axis, b.axis) && a.limits_enabled == b.limits_enabled &&
           a.limit_min == b.limit_min && a.limit_max == b.limit_max &&
           a.min_distance == b.min_distance && a.max_distance == b.max_distance &&
           a.motor_max_force == b.motor_max_force && a.motor_mode == b.motor_mode &&
           a.motor_target == b.motor_target;
}

} // namespace

void PlaytestSnapshot::clear() {
    active_ = false;
    objects_.clear();
    lights_.clear();
    impl_.reset();
    blackboard_ = Blackboard{};
    components_ = EntityComponentRegistry{};
    rules_ = RulesV2{};
    authored_variables_ = nlohmann::json();
    authored_components_ = nlohmann::json();
    authored_rules_ = nlohmann::json();
    has_player_pose_ = false;
    has_player_yaw_ = false;
}

void PlaytestSnapshot::capture(SceneData &scene, const Vec3 *override_player_pos,
                               float override_player_yaw_rad, bool has_override_yaw) {
    clear();
    if (override_player_pos) {
        has_player_pose_ = true;
        player_pos_ = *override_player_pos;
        has_player_yaw_ = has_override_yaw;
        player_yaw_rad_ = override_player_yaw_rad;
    } else if (AppRuntime::characterController().ready()) {
        const auto &ctrl = AppRuntime::characterController();
        has_player_pose_ = true;
        player_pos_ = ctrl.config().has_spawn ? ctrl.config().spawn : ctrl.position();
        has_player_yaw_ = true;
        player_yaw_rad_ = ctrl.config().spawn_yaw;
    }
    report_ = Report{};
    spawn_mark_ = LiveWorld::sceneSpawns().registry().mark();
    world_ = LiveWorld::worldState();
    impl_ = std::make_shared<Impl>();

    // Flat meshes, first mesh per nodeName wins: that is the mesh getFlatNodeMesh() (and so
    // every rule action) addresses. One pass, value copies only.
    objects_.reserve(scene.world.objects.size());
    for (const auto &object : scene.world.objects) {
        const auto *mesh = dynamic_cast<const TriangleMesh *>(object.get());
        if (!mesh || mesh->nodeName.empty()) {
            continue;
        }
        auto inserted = objects_.try_emplace(mesh->nodeName);
        if (!inserted.second) {
            continue;
        }
        ObjectState &state = inserted.first->second;
        state.visible = mesh->visible;
        if (mesh->transform) {
            state.transform = mesh->transform->current;
            state.has_transform = true;
        }
    }

    lights_.reserve(scene.lights.size());
    for (const auto &light : scene.lights) {
        LightState state;
        if (light) {
            state.name = light->nodeName;
            state.intensity = light->intensity;
            state.color = light->color;
            state.position = light->position;
            state.visible = light->visible;
            state.cast_shadows = light->cast_shadows;
        }
        lights_.push_back(std::move(state));
    }

    impl_->force_fields = rtapi::listForceFields();
    captured_force_fields_ = impl_->force_fields.size();
    impl_->has_climate = rtapi::getWorldClimate(impl_->climate).ok;

    if (scene.rigid_body_system) {
        impl_->constraints = scene.rigid_body_system->constraints();
    }
    captured_constraints_ = impl_->constraints.size();

    // Game runtime state: the live objects are copied by value. Re-configuring from the
    // authored JSON would lose entities/variables created at runtime before Play (IPC
    // component patches, persistent variables) and could not reproduce cooldown/timer
    // state, so an exact copy is the only faithful "state at Play".
    blackboard_ = blackboard();
    components_ = components();
    rules_ = rulesV2();
    authored_variables_ = authoredVariables();
    authored_components_ = authoredComponents();
    authored_rules_ = authoredRulesV2();

    active_ = true;
}

void PlaytestSnapshot::restore(SceneData &scene, bool keep_snapshot) {
    if (!active_) {
        return;
    }
    Report report;
    bool refit = false;

    // 0. Objects born during the session, while nothing else has looked at the scene yet.
    report.spawned_removed = LiveWorld::despawnSince(scene, spawn_mark_);
    // What happened to generated plants during the session did not happen.
    LiveWorld::worldState() = world_;
    LiveWorld::jumpWorldTo(world_.clock.seconds);

    // 1. Physics first. Rigid bodies write their motion into mesh VERTICES (rigid baker),
    // not into the transform, so the transform snapshot below cannot undo it. resetRuntime
    // (true) bakes each driven object back to the rest pose it had when its body was
    // created, which for a body created during this session is the Play-time pose. The
    // false variant would keep the fallen vertices and only drop the Jolt bodies. Bodies
    // are rebuilt lazily from the restored scene on the next step().
    if (scene.rigid_body_system) {
        bool any_live = false;
        for (const auto &rb : scene.rigid_bodies) {
            if (rb.created) {
                any_live = true;
                break;
            }
        }
        if (any_live) {
            scene.rigid_body_system->resetRuntime(true);
            refit = true;
        }
    }

    // 2. Transforms and visibility (one pass over the scene, hash lookups only).
    for (auto &entry : objects_) {
        entry.second.seen = false;
    }
    for (const auto &object : scene.world.objects) {
        auto *mesh = dynamic_cast<TriangleMesh *>(object.get());
        if (!mesh || mesh->nodeName.empty()) {
            continue;
        }
        auto found = objects_.find(mesh->nodeName);
        if (found == objects_.end() || found->second.seen) {
            continue; // not in the snapshot (new object), or a secondary mesh of a node
        }
        ObjectState &state = found->second;
        state.seen = true;
        bool changed = false;
        if (mesh->visible != state.visible) {
            mesh->visible = state.visible;
            changed = true;
        }
        if (state.has_transform && mesh->transform && !(mesh->transform->current == state.transform)) {
            mesh->transform->setCurrent(state.transform);
            changed = true;
        }
        if (changed) {
            ++report.objects_restored;
            refit = true;
        }
    }
    for (const auto &entry : objects_) {
        if (!entry.second.seen) {
            ++report.objects_missing;
        }
    }

    // 3. Lights (light.set).
    bool lights_changed = false;
    for (size_t i = 0; i < lights_.size(); ++i) {
        const LightState &state = lights_[i];
        std::shared_ptr<Light> target;
        if (i < scene.lights.size() && scene.lights[i] && scene.lights[i]->nodeName == state.name) {
            target = scene.lights[i];
        } else {
            for (const auto &light : scene.lights) {
                if (light && !state.name.empty() && light->nodeName == state.name) {
                    target = light;
                    break;
                }
            }
        }
        if (!target) {
            continue;
        }
        if (target->intensity != state.intensity || !sameVec(target->color, state.color) ||
            !sameVec(target->position, state.position) ||
            target->visible != state.visible || target->cast_shadows != state.cast_shadows) {
            target->intensity = state.intensity;
            target->color = state.color;
            target->position = state.position;
            target->visible = state.visible;
            target->cast_shadows = state.cast_shadows;
            lights_changed = true;
            ++report.lights_restored;
        }
    }
    if (lights_changed) {
        g_lights_dirty = true;
    }

    // 4. Force fields (sim.set_force_field): only the ones whose value differs.
    for (const auto &saved : impl_->force_fields) {
        rtapi::ForceFieldInfo current;
        const std::string key = forceFieldKey(saved);
        if (!rtapi::getForceField(key, current).ok) {
            continue; // deleted during the session: not recreated
        }
        if (!sameForceField(saved, current) && rtapi::updateForceField(key, saved).ok) {
            ++report.force_fields_restored;
        }
    }

    // 5. World climate (weather.set_climate).
    if (impl_->has_climate) {
        rtapi::WorldClimateInfo current;
        if (rtapi::getWorldClimate(current).ok && !sameClimate(impl_->climate, current)) {
            const auto &c = impl_->climate;
            rtapi::WorldClimateUpdate update;
            update.surface_temperature_k = &c.surface_temperature_k;
            update.lapse_rate_k_per_m = &c.lapse_rate_k_per_m;
            update.surface_relative_humidity = &c.surface_relative_humidity;
            update.surface_pressure_pa = &c.surface_pressure_pa;
            update.wind_direction = &c.wind_direction;
            update.wind_speed_mps = &c.wind_speed_mps;
            update.instability = &c.instability;
            report.climate_restored = rtapi::updateWorldClimate(update).ok;
        }
    }

    // 6. Joint definitions (physics.set_constraint_motor changes motor mode/target).
    if (scene.rigid_body_system) {
        for (const auto &saved : impl_->constraints) {
            const auto &now = scene.rigid_body_system->constraints();
            const auto it = std::find_if(now.begin(), now.end(),
                [&](const RayTrophiSim::RigidConstraintSpec &c) { return c.id == saved.id; });
            std::string ignored;
            if (it == now.end()) {
                if (scene.rigid_body_system->addConstraint(saved, ignored)) {
                    ++report.constraints_restored;
                }
            } else if (!sameConstraint(*it, saved)) {
                const RayTrophiSim::RigidConstraintSpec copy = saved; // `it` dies on remove
                scene.rigid_body_system->removeConstraint(copy.id);
                if (scene.rigid_body_system->addConstraint(copy, ignored)) {
                    ++report.constraints_restored;
                }
            }
        }
    }

    // 7. Blackboard / components / rules. Skipped for a part whose AUTHORED document was
    // edited during the session (Studio ejected editing): the live registry then belongs
    // to the new design and rolling it back would desync it from authored_*.
    if (authoredVariables() == authored_variables_ &&
        authoredComponents() == authored_components_ && authoredRulesV2() == authored_rules_) {
        blackboard() = blackboard_;
        components() = components_;
        rulesV2() = rules_;
        report.game_state_restored = true;
    } else {
        report.game_state_skipped_authored_edit = true;
    }
    hudCanvas().clearToasts();
    hudCanvas().resetAnimations(); // runtime HUD animation state never outlives a playtest

    if (has_player_pose_ && AppRuntime::characterController().ready()) {
        auto &ctrl = AppRuntime::characterController();
        (void)ctrl.teleport(player_pos_);
        if (has_player_yaw_) {
            (void)ctrl.setYawPitch(player_yaw_rad_, 0.0f);
        }
        ctrl.clearInput();
    }

    if (refit) {
        g_gpu_refit_pending = true;
    }
    report_ = report;
    if (report.objects_missing > 0) {
        SCENE_LOG_WARN("[PlaytestSnapshot] " + std::to_string(report.objects_missing) +
                       " snapshot object(s) no longer exist; skipped");
    }

    // Keep the counts for status(); drop the heavy copies unless keep_snapshot is requested.
    const std::size_t object_count = objects_.size();
    const std::size_t light_count = lights_.size();
    const std::size_t field_count = captured_force_fields_;
    const std::size_t constraint_count = captured_constraints_;
    if (!keep_snapshot) {
        clear();
    }
    captured_force_fields_ = field_count;
    captured_constraints_ = constraint_count;
    last_object_count_ = object_count;
    last_light_count_ = light_count;
}

nlohmann::json PlaytestSnapshot::status() const {
    return {{"captured", active_},
            {"objects", active_ ? objects_.size() : last_object_count_},
            {"lights", active_ ? lights_.size() : last_light_count_},
            {"force_fields", captured_force_fields_},
            {"constraints", captured_constraints_},
            {"last_restore",
             {{"objects_restored", report_.objects_restored},
              {"objects_missing", report_.objects_missing},
              {"spawned_removed", report_.spawned_removed},
              {"lights_restored", report_.lights_restored},
              {"force_fields_restored", report_.force_fields_restored},
              {"constraints_restored", report_.constraints_restored},
              {"climate_restored", report_.climate_restored},
              {"game_state_restored", report_.game_state_restored},
              {"game_state_skipped_authored_edit", report_.game_state_skipped_authored_edit}}}};
}

PlaytestSnapshot &playtestSnapshot() {
    static PlaytestSnapshot instance;
    return instance;
}

PlaytestSnapshot &checkpointSnapshot() {
    static PlaytestSnapshot instance;
    return instance;
}

} // namespace Game
