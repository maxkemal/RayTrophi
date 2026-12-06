#include "RtPythonBodyPose.h"
#include "Api/RtApiBodyPose.h"
#include "RtPyCommon.h"

namespace py = pybind11;

namespace rtpy {
void registerBodyPoseBindings(py::module_ &module) {
    auto input = module.def_submodule("input", "Transient room-space body input");
    input.def(
        "set_body_poses",
        [](const py::object &t, const py::list &persons) {
            const auto codec = py::module_::import("json");
            py::dict packet;
            packet["t"] = t;
            packet["persons"] = persons;
            const auto text = py::cast<std::string>(codec.attr("dumps")(packet));
            requireResult(rtapi::setBodyPoses(nlohmann::json::parse(text)));
        },
        py::arg("t"), py::arg("persons"));
    input.def("body_poses", [] {
        nlohmann::json value;
        requireResult(rtapi::getBodyPoses(value));
        return py::module_::import("json").attr("loads")(value.dump());
    });
    input.def("clear_body_poses", [] { requireResult(rtapi::clearBodyPoses()); });
    input.def("body_proxies", [] {
        nlohmann::json value;
        requireResult(rtapi::getBodyProxies(value));
        return py::module_::import("json").attr("loads")(value.dump());
    });
    input.def(
        "body_proxy_config",
        [](const py::dict &config) {
            const auto codec = py::module_::import("json");
            const auto text = py::cast<std::string>(codec.attr("dumps")(config));
            nlohmann::json value;
            requireResult(rtapi::setBodyProxyConfig(nlohmann::json::parse(text), value));
            return codec.attr("loads")(value.dump());
        },
        py::arg("config") = py::dict());

    auto perception =
        module.def_submodule("perception", "Multi-camera perception stream and representation state");
    perception.def("status", [] {
        nlohmann::json value;
        requireResult(rtapi::getPerceptionStatus(value));
        return py::module_::import("json").attr("loads")(value.dump());
    });
    perception.def(
        "set_streams",
        [](const py::dict &config) {
            const auto codec = py::module_::import("json");
            const auto text = py::cast<std::string>(codec.attr("dumps")(config));
            nlohmann::json value;
            requireResult(rtapi::setPerceptionStreams(nlohmann::json::parse(text), value));
            return codec.attr("loads")(value.dump());
        },
        py::arg("config") = py::dict());
}
} // namespace rtpy
