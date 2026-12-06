/*
 * Project:       RayTrophi Studio
 * File:          DomainProbe.h
 *
 * Domain probe service: ask the unified simulation domains a small, game-
 * agnostic question about a SPHERE of the world and get back a few aggregated
 * values (liquid occupancy/depth, gas temperature/flame/fuel, hottest surface,
 * melted surfaces). Used by Game::SimBridge (player feet / body) and by the
 * `sim.probe` IPC method; it knows nothing about any game.
 *
 * DATA SOURCES (what each value costs):
 *   liquid      host particle POSITIONS (+ flags / constitutive tag / mass), a
 *               linear scan of ONLY the domains whose box overlaps the sphere.
 *               No velocities, affine, temperature (those may be device-resident).
 *   gas heat    GPU one-workgroup reduction of the probe sphere
 *               (sim_domain_probe.comp), 32 bytes read back through
 *               submitWithReadback/collectReadback -> 1-2 frames of latency.
 *               When the gas field is host-current (CPU backend) the same
 *               reduction runs on the host grid instead.
 *   surfaces    Material State Field host mirror (last readback, lagging).
 *
 * ** STATUS IS PART OF THE VALUE. "measured zero" and "no data" are different
 * facts and every channel carries a status string: "measured", "pending",
 * "no_sources" (nothing in the world simulates this channel inside the
 * sphere: a definite absence, safe to treat as "none") or "no_data:<reason>". A caller
 * that reads a 0 without checking the status is reading a default, not a
 * measurement.
 */
#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <string>
#include <vector>

struct SceneData;

namespace RayTrophiSim {
class SimulationComputeContext;
struct SimulationGridDomainDesc;
struct SimulationGridDomainState;
struct SimulationGridDomainComputeBuffers;
struct MaterialTemperatureScale;

namespace Fluid {

struct DomainProbeResult {
    std::string probe_id;
    Vec3 center = Vec3(0.0f, 0.0f, 0.0f);
    float radius = 0.0f;

    // ---- liquid (host particle positions) ----
    std::string liquid_status = "no_data:not_sampled";
    float liquid_fraction = 0.0f;     // 0..1 occupied share of the sphere (estimate)
    float liquid_depth_m = 0.0f;      // contiguous liquid column ABOVE the centre
    uint32_t liquid_particles = 0;    // liquid parcels inside the sphere
    std::string liquid_domain;        // domain that supplied the largest fraction
    std::string liquid_domain_state;  // active | asleep | dormant | legacy | none

    // ---- gas heat (GPU reduction, lagging) ----
    std::string heat_status = "no_data:not_sampled";
    float temperature_k_max = 0.0f;
    float temperature_k_mean = 0.0f;
    float flame_max = 0.0f;           // interaction/flame field, 0..1+
    float fuel_max = 0.0f;
    float heat_age_s = -1.0f;         // seconds since the reduction ran (-1 = never)
    std::string heat_source;          // gpu_reduction | host_grid | none
    std::string heat_domain;
    std::string heat_domain_state;

    // ---- surfaces (MSF host mirror) ----
    std::string surface_status = "no_data:not_sampled";
    float surface_temperature_k_max = 0.0f;
    std::string surface_object;       // hottest object inside the sphere

    // Domains (unified + legacy fluid objects) whose box overlaps the sphere.
    int domains_overlapping = 0;
};

struct MeltedStructure {
    std::string object;
    float melted_fraction = 0.0f;     // elements with melt >= 0.5
    float mean_melt = 0.0f;
    Vec3 centroid = Vec3(0.0f, 0.0f, 0.0f);
    std::string status;               // measured | no_data:<reason>
};

// Plain JSON form of a result (the same shape in IPC, Python and the bridge).
nlohmann::json toJson(const DomainProbeResult& result);

// Samples (and registers) the probe `id`. The first call for an id only
// returns liquid/surface values; the gas reduction is queued and answers from
// the next step on ("pending"). A probe not sampled for ~2 s is dropped.
DomainProbeResult sampleDomainProbe(SceneData& scene, const std::string& id,
                                    const Vec3& center, float radius);

// Per-object melt state from the MSF host mirror, only for meltable substances.
// `request_readback` asks the MSF for a fresh mirror (a throttled device stall
// that already exists for molten transfer); the answer lags by one readback.
std::vector<MeltedStructure> sampleMeltedStructures(SceneData& scene, bool request_readback);

// Step hook, called by the grid-domain step for every domain that stepped.
// Dispatches/collects the gas reductions of the registered probes.
void domainProbeGasStep(const SimulationGridDomainDesc& desc,
                        const SimulationGridDomainState& state,
                        SimulationComputeContext& compute,
                        SimulationGridDomainComputeBuffers& buffers,
                        const MaterialTemperatureScale& scale);

void domainProbeLiquidStep(const SimulationGridDomainDesc& desc,
                           const SimulationGridDomainState& state,
                           SimulationComputeContext& compute,
                           SimulationGridDomainComputeBuffers& buffers);

} // namespace Fluid
} // namespace RayTrophiSim
