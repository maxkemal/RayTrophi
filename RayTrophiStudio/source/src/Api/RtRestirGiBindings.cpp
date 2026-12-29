#include "RtRestirGiBindings.h"
#include <pybind11/pybind11.h>

namespace py = pybind11;

void bindRestirGi(py::module_& render) {
    render.def(
        "restir_gi_stats",
        [](bool synchronize) {
            return restirGiDictionary<py::dict>(synchronize);
        },
        py::arg("synchronize") = true,
        "ReSTIR GI settings, last GPU temporal/spatial pass costs, accept rate, "
        "rejected sample count, and VRAM usage.");

    render.def(
        "set_restir_gi",
        [](py::object enabled,
           py::object temporal_m_max,
           py::object spatial_samples,
           py::object visibility_ray) {
            std::optional<bool> en;
            std::optional<int> mMax;
            std::optional<int> spatial;
            std::optional<bool> vis;

            if (!enabled.is_none()) {
                if (!py::isinstance<py::bool_>(enabled)) {
                    throw py::value_error("enabled must be a bool");
                }
                en = enabled.cast<bool>();
            }
            auto readInt = [](const py::object& value, const char* name) {
                if (!py::isinstance<py::int_>(value) || py::isinstance<py::bool_>(value)) {
                    throw py::value_error(std::string(name) + " must be an integer");
                }
                return value.cast<int>();
            };
            if (!temporal_m_max.is_none()) {
                mMax = readInt(temporal_m_max, "temporal_m_max");
            }
            if (!spatial_samples.is_none()) {
                spatial = readInt(spatial_samples, "spatial_samples");
            }
            if (!visibility_ray.is_none()) {
                if (!py::isinstance<py::bool_>(visibility_ray)) {
                    throw py::value_error("visibility_ray must be a bool");
                }
                vis = visibility_ray.cast<bool>();
            }

            const auto result = rtapi::setRestirGi(en, mMax, spatial, vis);
            if (!result.ok) {
                throw py::value_error(result.error);
            }
        },
        py::arg("enabled") = py::none(),
        py::arg("temporal_m_max") = py::none(),
        py::arg("spatial_samples") = py::none(),
        py::arg("visibility_ray") = py::none(),
        "Configure ReSTIR GI (realtime full-RT diffuse indirect reuse). "
        "Defaults to disabled; requires SVGF to be enabled. "
        "temporal_m_max 1..20, spatial_samples 0..3.");
}
