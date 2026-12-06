#include "RtSimProbe.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace rtpy {
void registerSimProbeBindings(pybind11::module_& sim) {
    namespace py = pybind11;
    sim.def("probe", [](const std::vector<double>& position, double radius, const std::string& probe) {
        if (position.size() != 3) throw std::runtime_error("position must hold three numbers");
        nlohmann::json request = {{"position", position}, {"radius", radius}, {"probe", probe}};
        nlohmann::json out; std::string error;
        if (!rtapi::simProbe(request, out, error)) throw std::runtime_error(error);
        return pybind11::module_::import("json").attr("loads")(out.dump());
    }, py::arg("position"), py::arg("radius") = 0.5, py::arg("probe") = "py");
}
} // namespace rtpy
