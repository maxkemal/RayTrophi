// Studio-only Python transport. Shared services and IPC live in the original module.
#include "RtRayGpuTimingBindings.h"
#include "Api/RayGpuTimingApi.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

using nlohmann::json;
namespace py = pybind11;

void bindRayGpuTimingPython(pybind11::module_& render) {
    namespace py = pybind11;
    render.def("set_rt_sampling", [](py::object samples) {
        std::optional<int> requested;
        if (!samples.is_none()) {
            if (!py::isinstance<py::int_>(samples) || py::isinstance<py::bool_>(samples)) {
                throw py::value_error("samples_per_frame must be 1, 2 or None");
            }
            requested = samples.cast<int>();
        }
        const auto result = rtapi::setDirectRtSamplesPerFrame(requested);
        if (!result.ok) {
            throw py::value_error(result.error);
        }
    }, py::arg("samples_per_frame"));
    render.def("rt_sampling", [] {
        return py::module_::import("json").attr("loads")(rtapi::directRtSamplingStatus().dump());
    });
    render.def(
        "set_gpu_timing",
        [](bool enabled) {
            const auto result = rtapi::setRayGpuTimingCapture(enabled);
            if (!result.ok) {
                throw std::runtime_error(result.error);
            }
        },
        py::arg("enabled"));
    render.def("gpu_timing_stats", [] {
        return py::module_::import("json").attr("loads")(rtapi::rayGpuTimingCaptureStats().dump());
    });
}
