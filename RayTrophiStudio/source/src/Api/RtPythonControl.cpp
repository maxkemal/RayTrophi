#include "Api/RtApiAnimation.h"
#include "json.hpp"
#include <pybind11/pybind11.h>
#include <string>

namespace py = pybind11;

void registerControlPython(py::module_& m) {
    auto ctrl = m.def_submodule("control", "Unified character and vehicle control rig");
    auto jsonMod = py::module_::import("json");

    ctrl.def("list", [jsonMod](const std::string& character) {
        std::string body;
        const auto r = rtapi::listRigControlRig(character, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("character"));

    ctrl.def("get", [jsonMod](const std::string& character, const std::string& control) {
        std::string body;
        const auto r = rtapi::getRigControl(character, control, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("character"), py::arg("control"));

    ctrl.def("set", [jsonMod](const std::string& character,
                              const std::string& control,
                              const py::object& value) {
        const std::string valueJson = jsonMod.attr("dumps")(value).cast<std::string>();
        std::string body;
        const auto r = rtapi::setRigControl(character, control, valueJson, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("character"), py::arg("control"), py::arg("value"));

    ctrl.def("select", [jsonMod](const std::string& character,
                                 const std::string& control,
                                 bool add) {
        std::string body;
        const auto r = rtapi::selectRigControl(character, control, add, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("character"), py::arg("control"), py::arg("add") = false);

    ctrl.def("reset", [jsonMod](const std::string& character, const std::string& control) {
        std::string body;
        const auto r = rtapi::resetRigControl(character, control, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("character"), py::arg("control"));

    ctrl.def("mirror", [jsonMod](const std::string& character, const std::string& control) {
        std::string body;
        const auto r = rtapi::mirrorRigControl(character, control, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("character"), py::arg("control"));
}
