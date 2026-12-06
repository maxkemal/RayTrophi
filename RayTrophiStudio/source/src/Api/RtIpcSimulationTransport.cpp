#include "RtSimulationTransport.h"
#include <exception>

bool dispatchSimulationTransportIpc(const std::string& method, const nlohmann::json& params,
    const RtIpcTemplateEnqueue& enqueue, nlohmann::json& result) {
    if (method != "timeline.play" && method != "timeline.pause" &&
        method != "timeline.transport" && method != "sim.set_mode" &&
        method != "sim.get_mode" && method != "sim.runtime_config") {
        return false;
    }
    if (method == "sim.runtime_config") {
        // No params = read; any of sim_hz / max_steps_per_tick / interpolate = set.
        const nlohmann::json patch = params.is_object() ? params : nlohmann::json::object();
        result = enqueue([patch](UIContext&) {
            try {
                return rtapi::simRuntimeConfig(patch);
            } catch (const std::exception& error) {
                return nlohmann::json{{"__error", error.what()}};
            }
        });
        return true;
    }
    std::string mode;
    if (method == "sim.set_mode") {
        mode = params.at("mode").get<std::string>();
    }
    result = enqueue([method, mode](UIContext&) {
        try {
            if (method == "timeline.play" || method == "timeline.pause") {
                return rtapi::setTimelinePlaying(method == "timeline.play");
            }
            if (method == "sim.set_mode") {
                return rtapi::setSimulationMode(mode);
            }
            if (method == "timeline.transport" || method == "sim.get_mode") {
                return rtapi::timelineTransport();
            }
            return rtapi::timelineTransport();
        } catch (const std::exception& error) {
            return nlohmann::json{{"__error", error.what()}};
        }
    });
    return true;
}
