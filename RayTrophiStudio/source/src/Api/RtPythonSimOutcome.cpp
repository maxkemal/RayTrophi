#include "RtSimOutcome.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace rtpy {
void registerSimOutcomeBindings(pybind11::module_& sim) {
    namespace py = pybind11;
    const auto dictionary = [](const nlohmann::json& value) {
        return pybind11::module_::import("json").attr("loads")(value.dump());
    };
    const auto fail = [](const std::string& error) { throw std::runtime_error(error); };

    sim.def(
        "domain_commit_outcome",
        [dictionary, fail](const std::string& domain,
                           py::object object_name,
                           bool replace_existing,
                           bool retire_domain,
                           bool clear_particles,
                           int resolution_multiplier,
                           int smoothing_iterations,
                           bool anisotropy_enabled,
                           int material_id) {
            nlohmann::json request = {
                {"domain", domain},
                {"replace_existing", replace_existing},
                {"retire_domain", retire_domain},
                {"clear_particles", clear_particles},
                {"resolution_multiplier", resolution_multiplier},
                {"smoothing_iterations", smoothing_iterations},
                {"anisotropy_enabled", anisotropy_enabled},
                {"material_id", material_id}
            };
            if (!object_name.is_none()) {
                request["object_name"] = object_name.cast<std::string>();
            }
            nlohmann::json out;
            std::string error;
            if (!rtapi::simDomainCommitOutcome(request, out, error)) fail(error);
            return dictionary(out);
        },
        py::arg("domain"),
        py::arg("object_name") = py::none(),
        py::arg("replace_existing") = true,
        py::arg("retire_domain") = true,
        py::arg("clear_particles") = true,
        py::arg("resolution_multiplier") = 0,
        py::arg("smoothing_iterations") = -1,
        py::arg("anisotropy_enabled") = true,
        py::arg("material_id") = -1);

    sim.def(
        "domain_snapshot",
        [dictionary, fail](const std::string& operation,
                           const std::string& domain,
                           const std::string& path) {
            nlohmann::json out;
            std::string error;
            if (!rtapi::simDomainSnapshot(operation, domain, path, out, error)) fail(error);
            return dictionary(out);
        },
        py::arg("operation"),
        py::arg("domain"),
        py::arg("path"));
}
} // namespace rtpy
