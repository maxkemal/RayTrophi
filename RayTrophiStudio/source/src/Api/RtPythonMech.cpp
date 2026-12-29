#ifndef RT_PLAYER
#include "RtPythonMech.h"

#include "Api/RtApiMech.h"

#include <stdexcept>

namespace py = pybind11;

void registerMechPython(py::module_ &module) {
    auto mech = module.def_submodule("mech", "Mechanical rigs and kinematic parts");
    auto call = [](const char *operation, const std::string &name, const py::dict &fields) {
        if (name.empty()) {
            throw std::invalid_argument("name must be a non-empty string");
        }
        nlohmann::json params = nlohmann::json::object();
        params["name"] = name;
        const auto text = py::module_::import("json").attr("dumps")(fields).cast<std::string>();
        const auto extra = nlohmann::json::parse(text);
        for (const auto &[key, value] : extra.items()) {
            params[key] = value;
        }
        nlohmann::json output;
        const auto result = rtapi::mechCommand(operation, params, output);
        if (!result.ok) {
            throw std::runtime_error(result.error);
        }
        return py::module_::import("json").attr("loads")(output.dump());
    };
    mech.def(
        "create",
        [call](const std::string &name, const py::dict &definition) {
            py::dict fields;
            fields[py::str("definition")] = definition;
            return call("create", name, fields);
        },
        py::arg("name"), py::arg("definition"));
    mech.def(
        "get", [call](const std::string &name) { return call("get", name, py::dict{}); },
        py::arg("name"));
    mech.def(
        "set_part",
        [call](const std::string &name, const py::dict &part) {
            py::dict fields;
            fields[py::str("part")] = part;
            return call("set_part", name, fields);
        },
        py::arg("name"), py::arg("part"));
    mech.def(
        "set_channel",
        [call](const std::string &name, const std::string &channel, double value) {
            py::dict fields;
            fields[py::str("channel")] = channel;
            fields[py::str("value")] = value;
            return call("set_channel", name, fields);
        },
        py::arg("name"), py::arg("channel"), py::arg("value"));
    for (const auto *operation : {"get_channels", "state"}) {
        mech.def(
            operation,
            [call, operation](const std::string &name) {
                return call(operation, name, py::dict{});
            },
            py::arg("name"));
    }
    mech.def(
        "remove", [call](const std::string &name) { return call("remove", name, py::dict{}); },
        py::arg("name"));
    mech.def(
        "load",
        [call](const std::string &name, const std::string &path) {
            py::dict fields;
            fields[py::str("path")] = path;
            return call("load", name, fields);
        },
        py::arg("name"), py::arg("path"));
    mech.def(
        "save",
        [call](const std::string &name, const std::string &path) {
            py::dict fields;
            fields[py::str("path")] = path;
            return call("save", name, fields);
        },
        py::arg("name"), py::arg("path"));
    mech.def(
        "set_mode",
        [call](const std::string &name, const std::string &mode) {
            py::dict fields;
            fields[py::str("mode")] = mode;
            return call("set_mode", name, fields);
        },
        py::arg("name"), py::arg("mode"));
    mech.def(
        "set_driver",
        [call](const std::string &name, bool enabled) {
            py::dict fields;
            fields[py::str("enabled")] = enabled;
            return call("set_driver", name, fields);
        },
        py::arg("name"), py::arg("enabled") = true);
    mech.def(
        "reset",
        [call](const std::string &name, const py::object &position, const py::object &yaw) {
            py::dict fields;
            if (!position.is_none()) {
                fields[py::str("position")] = position;
            }
            if (!yaw.is_none()) {
                fields[py::str("yaw")] = yaw;
            }
            return call("reset", name, fields);
        },
        py::arg("name"), py::arg("position") = py::none(), py::arg("yaw") = py::none());
    mech.def("get_chase_camera", []() {
        nlohmann::json output;
        const auto result = rtapi::mechCommand("get_chase_camera", nlohmann::json::object(), output);
        if (!result.ok) {
            throw std::runtime_error(result.error);
        }
        return py::module_::import("json").attr("loads")(output.dump());
    });
    mech.def(
        "set_chase_camera",
        [](const py::kwargs &kwargs) {
            const auto text = py::module_::import("json").attr("dumps")(kwargs).cast<std::string>();
            const auto params = nlohmann::json::parse(text);
            nlohmann::json output;
            const auto result = rtapi::mechCommand("set_chase_camera", params, output);
            if (!result.ok) {
                throw std::runtime_error(result.error);
            }
            return py::module_::import("json").attr("loads")(output.dump());
        });
}
#endif
