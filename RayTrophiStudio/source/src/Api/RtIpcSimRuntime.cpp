#include "RtSimRuntime.h"

using json = nlohmann::json;

bool dispatchSimRuntimeIpc(const std::string& method, const json& params,
    const RtIpcTemplateEnqueue& enqueue, json& result) {
    if (method == "sim.runtime_status") {
        result = enqueue([](UIContext&) {
            json out;
            std::string error;
            return rtapi::simRuntimeStatus(out, error) ? out : json{{"__error", error}};
        });
        return true;
    }
    if (method == "sim.domain_policy") {
        json request = json::object();
        if (params.contains("domain")) request["domain"] = params["domain"];
        if (params.contains("policy")) request["policy"] = params["policy"];
        if (params.contains("wake_radius_m")) request["wake_radius_m"] = params["wake_radius_m"];
        if (params.contains("sleep_radius_m")) request["sleep_radius_m"] = params["sleep_radius_m"];
        if (params.contains("sleep_delay_s")) request["sleep_delay_s"] = params["sleep_delay_s"];
        if (params.contains("dormant_after_s")) request["dormant_after_s"] = params["dormant_after_s"];
        if (params.contains("priority")) request["priority"] = params["priority"];
        if (params.contains("budget_exempt")) request["budget_exempt"] = params["budget_exempt"];
        if (params.contains("max_lifetime_s")) request["max_lifetime_s"] = params["max_lifetime_s"];
        if (params.contains("release_on_expire")) request["release_on_expire"] = params["release_on_expire"];
        result = enqueue([request](UIContext&) {
            json out;
            std::string error;
            return rtapi::simDomainPolicy(request, out, error) ? out : json{{"__error", error}};
        });
        return true;
    }
    if (method == "sim.domain_wake" || method == "sim.domain_sleep") {
        const bool wake = method == "sim.domain_wake";
        std::string domain;
        if (params.contains("domain") && params["domain"].is_string())
            domain = params["domain"].get<std::string>();
        result = enqueue([wake, domain](UIContext&) {
            json out;
            std::string error;
            const bool ok = wake ? rtapi::simDomainWake(domain, out, error)
                                 : rtapi::simDomainSleep(domain, out, error);
            return ok ? out : json{{"__error", error}};
        });
        return true;
    }
    return false;
}
