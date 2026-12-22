#include "Api/RtApiPhysicsRuntime.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Game/GameSimBridge.h"
#include "RigidBodySystem.h"
#include "RtApiInternal.h"

#include <algorithm>
#include <cmath>
#include <set>
#include "Api/RtApiScene.h"

namespace rtapi {
namespace {

using json = nlohmann::json;
using namespace RayTrophiSim;
namespace Jolt = RayTrophiSim::JoltIntegration;

constexpr const char *kNotRunning = "physics world not running; start playtest or simulation";

bool onlyKeys(const json &cfg, const std::set<std::string> &allowed, std::string &error) {
    if (!cfg.is_object()) {
        error = "config must be an object";
        return false;
    }
    for (auto it = cfg.begin(); it != cfg.end(); ++it) {
        if (!allowed.count(it.key())) {
            error = "unknown key: " + it.key();
            return false;
        }
    }
    return true;
}

bool numberField(const json &cfg, const char *key, float &out, std::string &error,
                 bool required = false) {
    auto it = cfg.find(key);
    if (it == cfg.end()) {
        if (required) error = std::string("missing required number: ") + key;
        return !required;
    }
    if (!it->is_number()) {
        error = std::string(key) + " must be a number";
        return false;
    }
    const double v = it->get<double>();
    if (!std::isfinite(v)) {
        error = std::string(key) + " must be finite";
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

bool stringField(const json &cfg, const char *key, std::string &out, std::string &error,
                 bool required = false) {
    auto it = cfg.find(key);
    if (it == cfg.end()) {
        if (required) error = std::string("missing required string: ") + key;
        return !required;
    }
    if (!it->is_string()) {
        error = std::string(key) + " must be a string";
        return false;
    }
    out = it->get<std::string>();
    if (required && out.empty()) {
        error = std::string(key) + " must not be empty";
        return false;
    }
    return true;
}

// found=false when the key is absent (not an error unless required).
bool vec3Field(const json &cfg, const char *key, Vec3 &out, bool &found, std::string &error,
               bool required = false) {
    found = false;
    auto it = cfg.find(key);
    if (it == cfg.end()) {
        if (required) error = std::string("missing required vec3: ") + key;
        return !required;
    }
    if (!it->is_array() || it->size() != 3) {
        error = std::string(key) + " must be an array of 3 numbers";
        return false;
    }
    float v[3];
    for (int i = 0; i < 3; ++i) {
        const json &c = (*it)[static_cast<size_t>(i)];
        if (!c.is_number() || !std::isfinite(c.get<double>())) {
            error = std::string(key) + " must contain 3 finite numbers";
            return false;
        }
        v[i] = static_cast<float>(c.get<double>());
    }
    out = Vec3(v[0], v[1], v[2]);
    found = true;
    return true;
}

json vec3Json(const Vec3 &v) { return json::array({v.x, v.y, v.z}); }

const char *typeName(Jolt::JoltConstraintType t) {
    switch (t) {
    case Jolt::JoltConstraintType::Fixed: return "fixed";
    case Jolt::JoltConstraintType::Hinge: return "hinge";
    case Jolt::JoltConstraintType::Slider: return "slider";
    case Jolt::JoltConstraintType::Distance: return "distance";
    }
    return "unknown";
}

const char *modeName(Jolt::JoltMotorMode m) {
    switch (m) {
    case Jolt::JoltMotorMode::Off: return "off";
    case Jolt::JoltMotorMode::Velocity: return "velocity";
    case Jolt::JoltMotorMode::Position: return "position";
    }
    return "unknown";
}

bool parseMode(const std::string &s, Jolt::JoltMotorMode &out) {
    if (s == "off") out = Jolt::JoltMotorMode::Off;
    else if (s == "velocity") out = Jolt::JoltMotorMode::Velocity;
    else if (s == "position") out = Jolt::JoltMotorMode::Position;
    else return false;
    return true;
}

struct Live {
    RigidBodySystem *system = nullptr;
    Jolt::JoltWorld *world = nullptr;
};

// need_world=false: persistent joint definitions only need the system (they are
// rebuilt at the start of the next step). Everything that touches live bodies
// needs the initialised Jolt world and says so instead of returning empty data.
bool acquire(bool need_world, Live &live, std::string &error) {
    if (!g_ctx) {
        error = "rtapi is not bound to a UIContext";
        return false;
    }
    live.system = g_ctx->scene.rigid_body_system.get();
    if (!live.system) {
        error = kNotRunning;
        return false;
    }
    live.world = live.system->sharedWorld();
    if (need_world && (!live.world || !live.world->isInitialized())) {
        error = kNotRunning;
        return false;
    }
    return true;
}

bool addConstraint(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"id", "type", "body_a", "body_b", "anchor", "anchor_b", "axis", "limits",
                        "min_distance", "max_distance", "motor_max_force"}, error))
        return false;
    RigidConstraintSpec spec;
    std::string type;
    if (!stringField(cfg, "id", spec.id, error, true) ||
        !stringField(cfg, "type", type, error, true) ||
        !stringField(cfg, "body_a", spec.body_a, error, true) ||
        !stringField(cfg, "body_b", spec.body_b, error))
        return false;
    if (type == "fixed") spec.type = Jolt::JoltConstraintType::Fixed;
    else if (type == "hinge") spec.type = Jolt::JoltConstraintType::Hinge;
    else if (type == "slider") spec.type = Jolt::JoltConstraintType::Slider;
    else if (type == "distance") spec.type = Jolt::JoltConstraintType::Distance;
    else {
        error = "type must be fixed|hinge|slider|distance";
        return false;
    }
    bool found = false;
    if (!vec3Field(cfg, "anchor", spec.anchor, found, error, true) ||
        !vec3Field(cfg, "anchor_b", spec.anchor_b, found, error) ||
        !vec3Field(cfg, "axis", spec.axis, found, error))
        return false;
    if (found && spec.axis.length() < 1e-6f) {
        error = "axis must be non-zero";
        return false;
    }
    if (cfg.contains("limits")) {
        const json &lim = cfg["limits"];
        if (!lim.is_object()) {
            error = "limits must be an object {min,max}";
            return false;
        }
        if (!onlyKeys(lim, {"min", "max"}, error) ||
            !numberField(lim, "min", spec.limit_min, error, true) ||
            !numberField(lim, "max", spec.limit_max, error, true))
            return false;
        if (spec.limit_min > spec.limit_max) {
            error = "limits.min must be <= limits.max";
            return false;
        }
        spec.limits_enabled = true;
    }
    if (!numberField(cfg, "min_distance", spec.min_distance, error) ||
        !numberField(cfg, "max_distance", spec.max_distance, error) ||
        !numberField(cfg, "motor_max_force", spec.motor_max_force, error))
        return false;
    if (spec.motor_max_force < 0.0f) {
        error = "motor_max_force must be >= 0";
        return false;
    }
    Live live;
    if (!acquire(false, live, error)) return false;
    if (!live.system->addConstraint(spec, error)) return false;
    out = json{{"id", spec.id}, {"type", typeName(spec.type)}};
    return true;
}

bool removeConstraint(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"id"}, error)) return false;
    std::string id;
    if (!stringField(cfg, "id", id, error, true)) return false;
    Live live;
    if (!acquire(false, live, error)) return false;
    if (!live.system->removeConstraint(id)) {
        error = "constraint not found: " + id;
        return false;
    }
    out = json{{"id", id}, {"removed", true}};
    return true;
}

bool setMotor(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"id", "mode", "target"}, error)) return false;
    std::string id, mode_name;
    float target = 0.0f;
    if (!stringField(cfg, "id", id, error, true) ||
        !stringField(cfg, "mode", mode_name, error, true) ||
        !numberField(cfg, "target", target, error))
        return false;
    Jolt::JoltMotorMode mode{};
    if (!parseMode(mode_name, mode)) {
        error = "mode must be off|velocity|position";
        return false;
    }
    Live live;
    if (!acquire(false, live, error)) return false;
    if (!live.system->setConstraintMotor(id, mode, target, error)) {
        if (error.empty()) error = "set_constraint_motor failed: " + id;
        return false;
    }
    out = json{{"id", id}, {"mode", modeName(mode)}, {"target", target}};
    return true;
}

bool listConstraints(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {}, error)) return false;
    Live live;
    if (!acquire(false, live, error)) return false;
    json rows = json::array();
    for (const RigidConstraintSpec &s : live.system->constraints()) {
        json row = {{"id", s.id}, {"type", typeName(s.type)}, {"body_a", s.body_a},
                    {"body_b", s.body_b}, {"anchor", vec3Json(s.anchor)},
                    {"anchor_b", vec3Json(s.anchor_b)}, {"axis", vec3Json(s.axis)},
                    {"min_distance", s.min_distance}, {"max_distance", s.max_distance},
                    {"motor_max_force", s.motor_max_force},
                    {"motor_mode", modeName(s.motor_mode)}, {"motor_target", s.motor_target}};
        if (s.limits_enabled) row["limits"] = {{"min", s.limit_min}, {"max", s.limit_max}};
        float value = 0.0f;
        const bool live_now = live.system->constraintValue(s.id, value);
        row["live"] = live_now;
        if (live_now) row["value"] = value;
        rows.push_back(std::move(row));
    }
    out = json{{"count", rows.size()}, {"constraints", std::move(rows)},
               {"world_running", live.world && live.world->isInitialized()}};
    return true;
}

bool applyImpulse(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"object", "impulse"}, error)) return false;
    std::string object;
    Vec3 impulse;
    bool found = false;
    if (!stringField(cfg, "object", object, error, true) ||
        !vec3Field(cfg, "impulse", impulse, found, error, true))
        return false;
    if (std::fabs(impulse.x) > 1e5f || std::fabs(impulse.y) > 1e5f || std::fabs(impulse.z) > 1e5f) {
        error = "impulse components must be within +-1e5";
        return false;
    }
    Vec3 at(0.0f);
    bool has_at = false;
    if (!vec3Field(cfg, "at", at, has_at, error, false))  // optional world point (spin)
        return false;
    Live live;
    if (!acquire(true, live, error)) return false;
    // Same code path as the Rules v2 `physics.impulse` action.
    if (!Game::SimBridge::applyPhysicsImpulse(g_ctx->scene, object, impulse, error,
                                              has_at ? &at : nullptr))
        return false;
    out = json{{"object", object}, {"impulse", vec3Json(impulse)}};
    if (has_at) out["at"] = vec3Json(at);
    return true;
}

bool setVelocity(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"object", "linear", "angular"}, error)) return false;
    std::string object;
    Vec3 linear, angular;
    bool has_linear = false, has_angular = false;
    if (!stringField(cfg, "object", object, error, true) ||
        !vec3Field(cfg, "linear", linear, has_linear, error) ||
        !vec3Field(cfg, "angular", angular, has_angular, error))
        return false;
    if (!has_linear && !has_angular) {
        error = "set_velocity needs linear and/or angular";
        return false;
    }
    Live live;
    if (!acquire(true, live, error)) return false;
    Jolt::JoltBodyHandle handle = Jolt::kInvalidBody;
    if (!live.system->findBodyHandle(object, handle)) {
        error = "rigid_body_not_found: " + object;
        return false;
    }
    if (has_linear) live.world->setBodyLinearVelocity(handle, linear);
    if (has_angular) live.world->setBodyAngularVelocity(handle, angular);
    live.world->activateBody(handle);
    out = json{{"object", object},
               {"linear", vec3Json(live.world->getBodyLinearVelocity(handle))},
               {"angular", vec3Json(live.world->getBodyAngularVelocity(handle))}};
    return true;
}

bool raycast(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"origin", "direction", "max_distance"}, error)) return false;
    Vec3 origin, direction;
    bool found = false;
    float max_distance = 1000.0f;
    if (!vec3Field(cfg, "origin", origin, found, error, true) ||
        !vec3Field(cfg, "direction", direction, found, error, true) ||
        !numberField(cfg, "max_distance", max_distance, error))
        return false;
    if (direction.length() < 1e-6f) {
        error = "direction must be non-zero";
        return false;
    }
    if (max_distance <= 0.0f) {
        error = "max_distance must be > 0";
        return false;
    }
    Live live;
    if (!acquire(true, live, error)) return false;
    Jolt::RaycastHit hit;
    if (!live.world->raycast(origin, direction, max_distance, hit)) {
        out = json{{"hit", false}};
        return true;
    }
    out = json{{"hit", true},
               {"object", live.system->sourceNameForHandle(hit.body)},
               {"point", vec3Json(hit.point)},
               {"normal", vec3Json(hit.normal)},
               {"distance", hit.distance}};
    return true;
}

bool overlapSphere(const json &cfg, json &out, std::string &error) {
    if (!onlyKeys(cfg, {"center", "radius", "include_sensors"}, error)) return false;
    Vec3 center;
    bool found = false;
    float radius = 0.0f;
    if (!vec3Field(cfg, "center", center, found, error, true) ||
        !numberField(cfg, "radius", radius, error, true))
        return false;
    if (radius <= 0.0f) {
        error = "radius must be > 0";
        return false;
    }
    bool include_sensors = false;
    if (cfg.contains("include_sensors")) {
        if (!cfg["include_sensors"].is_boolean()) {
            error = "include_sensors must be a boolean";
            return false;
        }
        include_sensors = cfg["include_sensors"].get<bool>();
    }
    Live live;
    if (!acquire(true, live, error)) return false;
    std::vector<Jolt::JoltBodyHandle> handles;
    live.world->overlapSphere(center, radius, handles, include_sensors);
    json names = json::array();
    int untracked = 0;
    for (const auto h : handles) {
        const std::string name = live.system->sourceNameForHandle(h);
        if (name.empty()) ++untracked;
        else names.push_back(name);
    }
    out = json{{"objects", std::move(names)}, {"untracked_bodies", untracked}};
    return true;
}

// Buoyancy and drag of one body in simulated fluid and Water V4 (ocean, lake,
// river current). Off by default, so without this a scripted body always sinks.
bool fluidCoupling(const json &cfg, bool write, json &out, std::string &error) {
    if (write) {
        if (!onlyKeys(cfg, {"object", "enabled", "fluid_density", "buoyancy_scale", "drag", "quadratic_drag",
                            "angular_drag", "max_coupling_speed"}, error))
            return false;
    } else if (!onlyKeys(cfg, {"object"}, error)) {
        return false;
    }
    std::string object;
    if (!stringField(cfg, "object", object, error, true)) return false;
    if (!g_ctx) {
        error = "rtapi is not bound to a UIContext";
        return false;
    }
    SceneData &scene = g_ctx->scene;
    const auto it = std::find_if(scene.rigid_bodies.begin(), scene.rigid_bodies.end(),
                                 [&](const RigidBodyObject &b) { return b.source_name == object; });
    if (it == scene.rigid_bodies.end()) {
        error = "rigid_body_not_found: " + object;
        return false;
    }
    RigidBodyObject &rb = *it;
    if (write) {
        bool enabled = rb.fluid_coupling_enabled;
        if (cfg.contains("enabled")) {
            if (!cfg["enabled"].is_boolean()) {
                error = "enabled must be a boolean";
                return false;
            }
            enabled = cfg["enabled"].get<bool>();
        }
        struct Field {
            const char *key;
            float value, low, high; // the panel's ranges
        } fields[] = {{"fluid_density", rb.getFluidDensity(), 0.1f, 20000.0f},
                      {"buoyancy_scale", rb.getBuoyancyScale(), 0.0f, 10.0f},
                      {"drag", rb.getFluidDrag(), 0.0f, 100.0f},
                      {"quadratic_drag", rb.getFluidQuadraticDrag(), 0.0f, 100.0f},
                      {"angular_drag", rb.getFluidAngularDrag(), 0.0f, 100.0f},
                      {"max_coupling_speed", rb.getFluidMaxCouplingSpeed(), 0.0f, 50.0f}};
        for (Field &f : fields) {
            if (!numberField(cfg, f.key, f.value, error)) return false;
            if (f.value < f.low || f.value > f.high) {
                error = std::string(f.key) + " is out of range";
                return false;
            }
        }
        rb.fluid_coupling_enabled = enabled;
        rb.setFluidDensity(fields[0].value);
        rb.setBuoyancyScale(fields[1].value);
        rb.setFluidDrag(fields[2].value);
        rb.setFluidQuadraticDrag(fields[3].value);
        rb.setFluidAngularDrag(fields[4].value);
        rb.setFluidMaxCouplingSpeed(fields[5].value);
        // Same consequence as an edit in the physics panel.
        if (scene.rigid_body_system) {
            scene.rigid_body_system->resetRuntime(true);
            scene.rigid_body_system->setBodies(&scene.rigid_bodies);
        }
        scene.invalidateRigidBodySimulationCache();
    }
    out = json{{"object", object}, {"enabled", rb.fluid_coupling_enabled},
               {"fluid_density", rb.getFluidDensity()}, {"buoyancy_scale", rb.getBuoyancyScale()},
               {"drag", rb.getFluidDrag()}, {"quadratic_drag", rb.getFluidQuadraticDrag()},
               {"angular_drag", rb.getFluidAngularDrag()},
               {"max_coupling_speed", rb.getFluidMaxCouplingSpeed()}};
    // Of the last step the body was coupled in; coupled=false = never stepped.
    out["last_step"] = {{"coupled", rb.dbg_coupled}, {"submerged_points", rb.dbg_submerged_pts},
                        {"sample_points", rb.dbg_sample_count}, {"body_density", rb.dbg_body_density},
                        {"buoyancy_accel_y", rb.dbg_buoy_accel_y}, {"drag_accel_y", rb.dbg_drag_accel_y},
                        {"velocity_y", rb.dbg_vel_y}};
    return true;
}

} // namespace

Result physicsRuntimeCommand(const std::string &operation, const json &config, json &output) {
    if (renderJobActive() && operation != "list_constraints" && operation != "raycast" &&
        operation != "overlap_sphere" && operation != "get_fluid_coupling")
        return Result::fail("scene is locked by the final render job");
    std::string error;
    bool ok = false;
    try {
        if (operation == "add_constraint") ok = addConstraint(config, output, error);
        else if (operation == "remove_constraint") ok = removeConstraint(config, output, error);
        else if (operation == "set_constraint_motor") ok = setMotor(config, output, error);
        else if (operation == "list_constraints") ok = listConstraints(config, output, error);
        else if (operation == "apply_impulse") ok = applyImpulse(config, output, error);
        else if (operation == "set_velocity") ok = setVelocity(config, output, error);
        else if (operation == "raycast") ok = raycast(config, output, error);
        else if (operation == "overlap_sphere") ok = overlapSphere(config, output, error);
        else if (operation == "get_fluid_coupling") ok = fluidCoupling(config, false, output, error);
        else if (operation == "set_fluid_coupling") ok = fluidCoupling(config, true, output, error);
        else return Result::fail("unknown physics runtime operation: " + operation);
    } catch (const std::exception &exception) {
        return Result::fail(std::string("invalid_physics_request: ") + exception.what());
    }
    return ok ? Result::success() : Result::fail(error.empty() ? "physics request failed" : error);
}

} // namespace rtapi
