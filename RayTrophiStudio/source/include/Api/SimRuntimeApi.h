#pragma once

// Domain runtime scheduler API (G1a): IPC sim.runtime_status /
// sim.domain_policy / sim.domain_wake / sim.domain_sleep, rt.sim.* Python, and
// the Rules v2 sim.domain_wake / sim.domain_sleep actions share these.
// Every function returns false and fills `error` on a bad request.

#include "json.hpp"
#include <string>

namespace rtapi {
bool simRuntimeStatus(nlohmann::json& out, std::string& error);
// NOTE: sim.runtime_config lives in rtapi::simRuntimeConfig (SimulationTransportApi.h);
// max_active_domains / sim_budget_ms / reset_to_tier_defaults are routed from there
// to DomainScheduler::applyConfig.
// params: domain (required) + optional policy fields; no policy fields = get.
bool simDomainPolicy(const nlohmann::json& params, nlohmann::json& out, std::string& error);
bool simDomainWake(const std::string& domain, nlohmann::json& out, std::string& error);
bool simDomainSleep(const std::string& domain, nlohmann::json& out, std::string& error);
} // namespace rtapi
