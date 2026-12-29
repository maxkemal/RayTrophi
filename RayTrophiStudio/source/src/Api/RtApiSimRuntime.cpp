#include "Api/SimRuntimeApi.h"

#include "Core/RuntimeSimulationClock.h"
#include "Physics/SimDomainScheduler.h"
#include "RtApiInternal.h"
#include "scene_ui.h"

namespace rtapi {
namespace {
namespace Sched = RayTrophiSim::DomainScheduler;

bool bound(std::string& error) {
    if (!g_ctx) {
        error = "rtapi is not bound to a UIContext";
        return false;
    }
    return true;
}
} // namespace

bool simRuntimeStatus(nlohmann::json& out, std::string& error) {
    if (!bound(error)) return false;
    out = Sched::status(g_ctx->scene);
    const auto& stats = AppRuntime::simulationClock().stats();
    out["driven_seconds"] = stats.driven_seconds;
    out["dropped_seconds_total"] = stats.dropped_seconds_total;
    if (out.contains("global") && out["global"].is_object()) {
        out["global"]["driven_seconds"] = stats.driven_seconds;
        out["global"]["dropped_seconds_total"] = stats.dropped_seconds_total;
    }
    return true;
}

bool simDomainPolicy(const nlohmann::json& params, nlohmann::json& out, std::string& error) {
    if (!bound(error)) return false;
    if (!params.is_object() || !params.contains("domain") || !params["domain"].is_string()) {
        error = "sim.domain_policy requires a string 'domain'";
        return false;
    }
    return Sched::domainPolicy(g_ctx->scene, params["domain"].get<std::string>(), params, out,
                               error);
}

bool simDomainWake(const std::string& domain, nlohmann::json& out, std::string& error) {
    if (!bound(error)) return false;
    if (!Sched::requestWake(g_ctx->scene, domain, error)) return false;
    out = {{"domain", domain}, {"requested", "wake"}};
    return true;
}

bool simDomainSleep(const std::string& domain, nlohmann::json& out, std::string& error) {
    if (!bound(error)) return false;
    if (!Sched::requestSleep(g_ctx->scene, domain, error)) return false;
    out = {{"domain", domain}, {"requested", "sleep"}};
    return true;
}
} // namespace rtapi
