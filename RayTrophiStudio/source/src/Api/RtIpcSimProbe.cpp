#include "RtSimProbe.h"

using json = nlohmann::json;

bool dispatchSimProbeIpc(const std::string& method, const json& params,
    const RtIpcTemplateEnqueue& enqueue, json& result) {
    if (method == "sim.probe") {
        json request = json::object();
        if (params.contains("position")) request["position"] = params["position"];
        if (params.contains("radius")) request["radius"] = params["radius"];
        if (params.contains("probe")) request["probe"] = params["probe"];
        result = enqueue([request](UIContext&) {
            json out;
            std::string error;
            return rtapi::simProbe(request, out, error) ? out : json{{"__error", error}};
        });
        return true;
    }
    return false;
}
