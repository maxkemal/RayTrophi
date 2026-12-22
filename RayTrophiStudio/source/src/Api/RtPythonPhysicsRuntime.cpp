#include "RtPythonPhysicsRuntime.h"

#include "Api/RtApiPhysicsRuntime.h"
#include "RtPyCommon.h"

#include <string>

namespace py = pybind11;

namespace {
nlohmann::json fromKwargs(const py::kwargs& kwargs) {
    return nlohmann::json::parse(
        py::cast<std::string>(py::module_::import("json").attr("dumps")(py::dict(kwargs))));
}

py::object run(const char* operation, const py::kwargs& kwargs) {
    nlohmann::json output;
    requireResult(rtapi::physicsRuntimeCommand(operation, fromKwargs(kwargs), output));
    return py::module_::import("json").attr("loads")(output.dump());
}
} // namespace

namespace rtpy {
void registerPhysicsRuntimeBindings(py::module_& physics) {
    physics.def("add_constraint", [](const py::kwargs& kwargs) { return run("add_constraint", kwargs); },
                "Create a joint (fixed|hinge|slider|distance) between two rigid bodies by name. Keyword args mirror the physics.add_constraint IPC method; unknown keys raise.");
    physics.def("remove_constraint", [](const py::kwargs& kwargs) { return run("remove_constraint", kwargs); },
                "Remove a joint by id.");
    physics.def("set_constraint_motor", [](const py::kwargs& kwargs) { return run("set_constraint_motor", kwargs); },
                "Set a hinge/slider motor: id, mode=off|velocity|position, target.");
    physics.def("list_constraints", [](const py::kwargs& kwargs) { return run("list_constraints", kwargs); },
                "List joint definitions with live flag and current value.");
    physics.def("apply_impulse", [](const py::kwargs& kwargs) { return run("apply_impulse", kwargs); },
                "Add a velocity impulse to a rigid body (same path as the physics.impulse rule action): object, impulse=[x,y,z].");
    physics.def("set_velocity", [](const py::kwargs& kwargs) { return run("set_velocity", kwargs); },
                "Set linear and/or angular velocity of a rigid body: object, linear, angular.");
    physics.def("get_fluid_coupling", [](const py::kwargs& kwargs) { return run("get_fluid_coupling", kwargs); },
                "Buoyancy and drag settings of a rigid body in fluid and Water V4, and what the last step measured: object.");
    physics.def("set_fluid_coupling", [](const py::kwargs& kwargs) { return run("set_fluid_coupling", kwargs); },
                "Make a rigid body float: object, enabled, fluid_density, buoyancy_scale, drag, quadratic_drag, angular_drag, max_coupling_speed.");
    physics.def("raycast", [](const py::kwargs& kwargs) { return run("raycast", kwargs); },
                "Ray against physics colliders (use scene.raycast for visual meshes): origin, direction, max_distance.");
    physics.def("overlap_sphere", [](const py::kwargs& kwargs) { return run("overlap_sphere", kwargs); },
                "Names of physics bodies overlapping a sphere: center, radius, include_sensors.");
}
} // namespace rtpy
