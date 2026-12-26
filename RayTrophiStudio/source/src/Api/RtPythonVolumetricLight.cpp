#ifndef RT_PLAYER
#include "RtPythonVolumetricLight.h"
#include "Api/RtApiVolumetricLight.h"
#include <stdexcept>
namespace py = pybind11;
namespace rtpy {
void registerVolumetricLightBindings(py::module_& volume) {
    volume.def("get", []() {
        nlohmann::json out;
        auto r = rtapi::worldLightVolumeGet(out);
        if (!r.ok) throw std::runtime_error(r.error);
        return py::module_::import("json").attr("loads")(out.dump());
    });
    volume.def("set", [](py::kwargs fields) {
        auto json = py::module_::import("json");
        auto text = json.attr("dumps")(fields, py::arg("allow_nan") = false);
        nlohmann::json out;
        auto r = rtapi::worldLightVolumeSet(nlohmann::json::parse(text.cast<std::string>()), out);
        if (!r.ok) throw std::runtime_error(r.error);
        return json.attr("loads")(out.dump());
    });
}
} // namespace rtpy
#endif
