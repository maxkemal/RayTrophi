#ifndef RT_PLAYER
#include "RtPythonWorldNight.h"
#include "Api/RtApiWorldNight.h"
#include <stdexcept>
namespace py = pybind11;
namespace rtpy {
void registerWorldNightBindings(py::module_& night) {
    night.def("get", []() {
        nlohmann::json out;
        auto r = rtapi::worldNightGet(out);
        if (!r.ok) throw std::runtime_error(r.error);
        return py::module_::import("json").attr("loads")(out.dump());
    });
    night.def("set", [](py::kwargs fields) {
        auto json = py::module_::import("json");
        auto text = json.attr("dumps")(fields, py::arg("allow_nan") = false);
        nlohmann::json out;
        auto r = rtapi::worldNightSet(nlohmann::json::parse(text.cast<std::string>()), out);
        if (!r.ok) throw std::runtime_error(r.error);
        return json.attr("loads")(out.dump());
    });
}
} // namespace rtpy
#endif
