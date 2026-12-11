#include "RtSimRuntime.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace rtpy {
void registerSimRuntimeBindings(pybind11::module_& sim) {
    namespace py = pybind11;
    const auto dictionary = [](const nlohmann::json& value) {
        return pybind11::module_::import("json").attr("loads")(value.dump());
    };
    const auto fail = [](const std::string& error) { throw std::runtime_error(error); };
    sim.def("runtime_status", [dictionary, fail]() {
        nlohmann::json out; std::string error;
        if (!rtapi::simRuntimeStatus(out, error)) fail(error);
        return dictionary(out);
    });
    sim.def("domain_policy", [dictionary, fail](const std::string& domain, py::object policy,
                                                py::object wake_radius_m, py::object sleep_radius_m,
                                                py::object sleep_delay_s, py::object dormant_after_s,
                                                py::object priority, py::object budget_exempt,
                                                py::object max_lifetime_s,
                                                py::object release_on_expire) {
        nlohmann::json request = {{"domain", domain}};
        if (!policy.is_none()) request["policy"] = policy.cast<std::string>();
        if (!wake_radius_m.is_none()) request["wake_radius_m"] = wake_radius_m.cast<double>();
        if (!sleep_radius_m.is_none()) request["sleep_radius_m"] = sleep_radius_m.cast<double>();
        if (!sleep_delay_s.is_none()) request["sleep_delay_s"] = sleep_delay_s.cast<double>();
        if (!dormant_after_s.is_none()) request["dormant_after_s"] = dormant_after_s.cast<double>();
        if (!priority.is_none()) request["priority"] = priority.cast<long long>();
        if (!budget_exempt.is_none()) request["budget_exempt"] = budget_exempt.cast<bool>();
        if (!max_lifetime_s.is_none()) request["max_lifetime_s"] = max_lifetime_s.cast<double>();
        if (!release_on_expire.is_none()) {
            request["release_on_expire"] = release_on_expire.cast<bool>();
        }
        nlohmann::json out; std::string error;
        if (!rtapi::simDomainPolicy(request, out, error)) fail(error);
        return dictionary(out);
    }, py::arg("domain"), py::arg("policy") = py::none(), py::arg("wake_radius_m") = py::none(),
       py::arg("sleep_radius_m") = py::none(), py::arg("sleep_delay_s") = py::none(),
       py::arg("dormant_after_s") = py::none(), py::arg("priority") = py::none(),
       py::arg("budget_exempt") = py::none(), py::arg("max_lifetime_s") = py::none(),
       py::arg("release_on_expire") = py::none());
    sim.def("domain_wake", [dictionary, fail](const std::string& domain) {
        nlohmann::json out; std::string error;
        if (!rtapi::simDomainWake(domain, out, error)) fail(error);
        return dictionary(out);
    }, py::arg("domain"));
    sim.def("domain_sleep", [dictionary, fail](const std::string& domain) {
        nlohmann::json out; std::string error;
        if (!rtapi::simDomainSleep(domain, out, error)) fail(error);
        return dictionary(out);
    }, py::arg("domain"));
}
}
