#pragma once

// Simulation domain runtime scheduler (G1a).
//
// Engine-core and game-agnostic: it decides, once per sim tick, which grid
// domains step. It never names a game. Games (and anything else) contribute
// FOCUS POINTS through registerFocusProvider(); the active camera is always a
// focus point.
//
// Scope: only a LIVE game runtime (Player, Studio Playtest) is scheduled. The
// Studio editor/timeline path is untouched, and leaving the live runtime
// returns every domain to Active.
//
// Per-domain authored policy lives in SimulationGridDomainDesc
// (runtime_policy, wake/sleep radius, delays, priority). Per-domain live state
// lives in ParticleSimulationSystem::gridDomainRuntimeSlots(); the step loop
// (ParticleSimulation.cpp stepGridDomains) reads it:
//   Asleep  - no step at all; buffers and particles kept; render continues.
//   Dormant - Asleep + the domain's GPU grid buffers released.
// Sleeping time is never caught up with a big step on wake.
//
// Limits: max_active_domains is enforced (priority, then distance).
//
// O7 live budget. sim_budget_ms is ENFORCED while a live runtime runs and
// budget_enforce is on (default on; sim_budget_ms <= 0 means unlimited = off).
// Measured cost per sim step = host wall time of the "simulation.timeline" perf
// section + "simulation.compute_submit" (CPU wall time; GPU kernel timing is NOT
// read because enabling it makes submits synchronous). A short sliding window of
// samples decides: mean above budget puts one more domain to sleep (lowest
// priority, then farthest from the focus, first); mean below 60% of the budget
// for a hold period wakes one back. budget_exempt domains and explicit wake pins
// are never slept; at least one domain stays awake. Per-domain max_lifetime_s
// freezes a domain after that many ACTIVE seconds (optionally releasing its GPU
// buffers); max_active_gas_domains caps simultaneously stepping gas domains.

#include "json.hpp"
#include "Vec3.h"

#include <functional>
#include <string>

struct SceneData;
namespace RayTrophiSim {
struct SimulationGridDomainDesc;
}

namespace RayTrophiSim::DomainScheduler {

// A focus provider writes a world position and returns true while it has one
// (e.g. the game layer's player capsule). Registration is by unique name;
// re-registering replaces.
using FocusProvider = std::function<bool(Vec3& out_position)>;
void registerFocusProvider(const std::string& name, FocusProvider provider);
bool unregisterFocusProvider(const std::string& name);

// True in the Player and while a Studio Playtest runs.
bool isLiveGameRuntime();

// Once per sim tick, before the step. `live` is isLiveGameRuntime() at the
// call site; false puts every previously scheduled domain back to Active.
void tick(SceneData& scene, float dt, bool live);

// ---- Control surface shared by IPC / Python / Rules --------------------------
// All of these return false and fill `error` on a bad request.

// Per domain {system, name, policy, state, wake_reason, distance_to_focus,
// steps, seconds_idle, ...} plus global {tier, max_active_domains,
// sim_budget_ms, active_count, over_limit, over_budget, ...}.
nlohmann::json status(SceneData& scene);

// Effective CG convergence-check stride (iterations per host scalar readback).
int pressureCheckInterval();

// Maximum MPM/DEM substeps allowed per frame during live runtime (0 = unlimited).
// Outside live game runtime, returns 0 unless explicitly overridden.
int maxLiveSubsteps();

// Whether closed-boundary domains may keep particles exclusively on GPU VRAM.
// Defaults to true in live game runtime, false in Studio editor/timeline.
bool gpuResidentEnabled();

// Runtime config. Fields (all optional on set; the reply is always the full
// config): max_active_domains (0 = unlimited), sim_budget_ms (0 = unlimited),
// pressure_check_interval (0 = auto, 1..64 = iterations between checks),
// budget_enforce (bool, default true; effective only when sim_budget_ms > 0),
// max_active_gas_domains (0 = unlimited).
// G1b extends this same pair of functions (sim_hz, max_steps_per_tick): add
// the field to configJson() and applyConfig(), nothing else changes.
nlohmann::json configJson();
bool applyConfig(const nlohmann::json& patch, std::string& error);

// Explicit requests, by domain name. Wake pins any scheduled domain awake until
// sleep is requested; sleep pins any domain asleep until wake (or an
// interaction wake).
bool requestWake(SceneData& scene, const std::string& domain, std::string& error);
bool requestSleep(SceneData& scene, const std::string& domain, std::string& error);
bool requestDormant(SceneData& scene, const std::string& domain, bool force_manual,
                    std::string& error);

// Authored policy of one domain (serialized with the descriptor).
nlohmann::json policyToJson(const SimulationGridDomainDesc& desc);
// Validates then applies the fields present in `patch`; leaves `desc`
// unchanged on failure.
bool applyPolicyJson(SimulationGridDomainDesc& desc, const nlohmann::json& patch,
                     std::string& error);
// get (empty patch) / set one domain's policy by name.
bool domainPolicy(SceneData& scene, const std::string& domain, const nlohmann::json& patch,
                  nlohmann::json& out, std::string& error);

const char* policyName(int policy);
bool parsePolicy(const std::string& name, int& out);

} // namespace RayTrophiSim::DomainScheduler
