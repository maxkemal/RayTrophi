#include "RtSimulationTransport.h"
#include <pybind11/stl.h>

namespace rtpy {
void registerSimulationTransportBindings(pybind11::module_& timeline,
                                          pybind11::module_& sim) {
    const auto dictionary = [](const nlohmann::json& value) {
        return pybind11::module_::import("json").attr("loads")(value.dump());
    };
    timeline.def("play", [dictionary]() {
        return dictionary(rtapi::setTimelinePlaying(true));
    });
    timeline.def("pause", [dictionary]() {
        return dictionary(rtapi::setTimelinePlaying(false));
    });
    timeline.def("transport", [dictionary]() {
        return dictionary(rtapi::timelineTransport());
    });
    sim.def("get_mode", [dictionary]() {
        return dictionary(rtapi::timelineTransport());
    });
    sim.def("set_mode", [dictionary](const std::string& mode) {
        return dictionary(rtapi::setSimulationMode(mode));
    }, pybind11::arg("mode"));
    // Live-sim rate policy. No arguments = read; returns {config, status}.
    sim.def("runtime_config", [dictionary](pybind11::object sim_hz,
                                           pybind11::object max_steps_per_tick,
                                           pybind11::object interpolate,
                                           pybind11::object max_active_domains,
                                           pybind11::object sim_budget_ms,
                                           pybind11::object pressure_check_interval,
                                           pybind11::object max_live_substeps,
                                           pybind11::object gpu_resident,
                                           pybind11::object budget_enforce,
                                           pybind11::object max_active_gas_domains,
                                           bool reset_to_tier_defaults) {
        nlohmann::json patch = nlohmann::json::object();
        if (!sim_hz.is_none()) patch["sim_hz"] = sim_hz.cast<double>();
        if (!max_steps_per_tick.is_none()) {
            patch["max_steps_per_tick"] = max_steps_per_tick.cast<long long>();
        }
        if (!interpolate.is_none()) patch["interpolate"] = interpolate.cast<bool>();
        if (!max_active_domains.is_none()) {
            patch["max_active_domains"] = max_active_domains.cast<long long>();
        }
        if (!sim_budget_ms.is_none()) patch["sim_budget_ms"] = sim_budget_ms.cast<double>();
        if (!pressure_check_interval.is_none()) {
            patch["pressure_check_interval"] = pressure_check_interval.cast<long long>();
        }
        if (!max_live_substeps.is_none()) {
            patch["max_live_substeps"] = max_live_substeps.cast<long long>();
        }
        if (!gpu_resident.is_none()) {
            patch["gpu_resident"] = gpu_resident.cast<bool>();
        }
        if (!budget_enforce.is_none()) patch["budget_enforce"] = budget_enforce.cast<bool>();
        if (!max_active_gas_domains.is_none()) {
            patch["max_active_gas_domains"] = max_active_gas_domains.cast<long long>();
        }
        if (reset_to_tier_defaults) patch["reset_to_tier_defaults"] = true;
        return dictionary(rtapi::simRuntimeConfig(patch));
    }, pybind11::arg("sim_hz") = pybind11::none(),
       pybind11::arg("max_steps_per_tick") = pybind11::none(),
       pybind11::arg("interpolate") = pybind11::none(),
       pybind11::arg("max_active_domains") = pybind11::none(),
       pybind11::arg("sim_budget_ms") = pybind11::none(),
       pybind11::arg("pressure_check_interval") = pybind11::none(),
       pybind11::arg("max_live_substeps") = pybind11::none(),
       pybind11::arg("gpu_resident") = pybind11::none(),
       pybind11::arg("budget_enforce") = pybind11::none(),
       pybind11::arg("max_active_gas_domains") = pybind11::none(),
       pybind11::arg("reset_to_tier_defaults") = false,
       "Get or set the live-sim rate policy: fixed step 1/sim_hz (0 = automatic by "
       "quality tier), at most max_steps_per_tick steps per tick (surplus real time "
       "is dropped), render interpolation on/off; domain scheduler limits "
       "max_active_domains / sim_budget_ms / pressure_check_interval / "
       "max_live_substeps / gpu_resident, and the O7 budget enforcement "
       "budget_enforce (bool) / max_active_gas_domains (0 = unlimited) "
       "(0 or -1 = auto/unlimited, reset_to_tier_defaults). "
       "Returns {scheduler, config, status}.");
}
}
