#include "RtIpcPhysicsRuntime.h"
#include "Api/RtApiPhysicsRuntime.h"
#include "Api/RtApiResult.h"

using json = nlohmann::json;

bool dispatchPhysicsRuntimeIpc(const std::string &method, const json &params,
                               const RtIpcPaintWetEnqueue &enqueue, json &output) {
    // The whole parameter object is the operation config; rtapi validates every key and
    // rejects unknown ones. The contains() probes in each branch only declare the accepted
    // keys so scripts/gen_ipc_descriptors.py can publish them (they never throw).
    const auto run = [&](const char *name) {
        const std::string operation = name;
        const json config = params.is_null() ? json::object() : params;
        output = enqueue([operation, config](UIContext &) {
            json result;
            const auto status = rtapi::physicsRuntimeCommand(operation, config, result);
            return status.ok ? result : json{{"__error", status.error}};
        });
        return true;
    };
    if (method == "physics.add_constraint") {
        (void)params.contains("id");
        (void)params.contains("type");
        (void)params.contains("body_a");
        (void)params.contains("body_b");
        (void)params.contains("anchor");
        (void)params.contains("anchor_b");
        (void)params.contains("axis");
        (void)params.contains("limits");
        (void)params.contains("min_distance");
        (void)params.contains("max_distance");
        (void)params.contains("motor_max_force");
        return run("add_constraint");
    }
    if (method == "physics.remove_constraint") {
        (void)params.contains("id");
        return run("remove_constraint");
    }
    if (method == "physics.set_constraint_motor") {
        (void)params.contains("id");
        (void)params.contains("mode");
        (void)params.contains("target");
        return run("set_constraint_motor");
    }
    if (method == "physics.list_constraints") {
        return run("list_constraints");
    }
    if (method == "physics.apply_impulse") {
        (void)params.contains("object");
        (void)params.contains("impulse");
        (void)params.contains("at");
        return run("apply_impulse");
    }
    if (method == "physics.set_velocity") {
        (void)params.contains("object");
        (void)params.contains("linear");
        (void)params.contains("angular");
        return run("set_velocity");
    }
    if (method == "physics.raycast") {
        (void)params.contains("origin");
        (void)params.contains("direction");
        (void)params.contains("max_distance");
        return run("raycast");
    }
    if (method == "physics.overlap_sphere") {
        (void)params.contains("center");
        (void)params.contains("radius");
        (void)params.contains("include_sensors");
        return run("overlap_sphere");
    }
    if (method == "physics.get_fluid_coupling") {
        (void)params.contains("object");
        return run("get_fluid_coupling");
    }
    if (method == "physics.set_fluid_coupling") {
        (void)params.contains("object");
        (void)params.contains("enabled");
        (void)params.contains("fluid_density");
        (void)params.contains("buoyancy_scale");
        (void)params.contains("drag");
        (void)params.contains("quadratic_drag");
        (void)params.contains("angular_drag");
        (void)params.contains("max_coupling_speed");
        return run("set_fluid_coupling");
    }
    return false;
}
