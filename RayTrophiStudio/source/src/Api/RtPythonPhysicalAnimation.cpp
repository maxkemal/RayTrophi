#include "RtPythonPhysicalAnimation.h"

#include "Api/RtApiPhysicalAnimation.h"
#include "RtPyCommon.h"

#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

nlohmann::json fromPython(const py::object& value) {
    const auto text = py::cast<std::string>(
        py::module_::import("json").attr("dumps")(value));
    return nlohmann::json::parse(text);
}

py::object toPython(const nlohmann::json& value) {
    return py::module_::import("json").attr("loads")(value.dump());
}

py::object run(const char* operation, const py::dict& params) {
    nlohmann::json output;
    requireResult(rtapi::physicalAnimationCommand(operation, fromPython(params), output));
    return toPython(output);
}

py::object runFace(const char* operation, const py::dict& params) {
    nlohmann::json output;
    requireResult(rtapi::faceMotionCommand(operation, fromPython(params), output));
    return toPython(output);
}

} // namespace

namespace rtpy {

void registerPhysicalAnimationBindings(py::module_& anim) {
    py::module_ physical = anim.def_submodule(
        "physical", "Physics-driven animation pose and impact controls");
    physical.def("secondary", [](const py::dict& params) {
        return run("secondary", params);
    }, py::arg("params"));
    physical.def("configure", [](const py::dict& params) {
        return run("configure", params);
    }, py::arg("params") = py::dict());
    physical.def("impact", [](const py::dict& params) {
        return run("impact", params);
    }, py::arg("params") = py::dict());
    physical.def("status", [](const py::dict& params) {
        return run("status", params);
    }, py::arg("params") = py::dict());
    physical.def("reset", [](const py::dict& params) {
        return run("reset", params);
    }, py::arg("params") = py::dict());
}

void registerFaceMotionBindings(py::module_& rig) {
    auto face = rig.def_submodule("face", "Character face and expression controls");
    face.def("get", [](const py::dict& params) {
        return runFace("get", params);
    }, py::arg("params"));
    face.def("set", [](const py::dict& params) {
        return runFace("set", params);
    }, py::arg("params"));
}

} // namespace rtpy
