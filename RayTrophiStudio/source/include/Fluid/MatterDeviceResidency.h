#pragma once

#include <cstdint>

namespace FluidSim {
class FluidGrid;
}

namespace RayTrophiSim {
class SimulationComputeContext;
struct SimulationGridDomainDesc;
struct SimulationGridDomainState;
struct SimulationGridDomainComputeBuffers;
}

namespace RayTrophiSim::Fluid {

struct APICSolverParams;

enum class ParticleDataOwner : uint8_t {
    Host = 0,
    Device = 1
};

// Tracks whether the canonical particle kinematics (and MPM sidecars) for a
// grid domain currently live solely on GPU VRAM or have been synced to Host RAM.
struct MatterDeviceResidencyState {
    ParticleDataOwner owner = ParticleDataOwner::Host;
    uint32_t device_particle_count = 0;
    uint64_t device_state_version = 0;
    uint64_t collider_upload_hash = 0;

    bool cached_mixed_models = false;
    bool cached_legacy_granular = false;
    bool cached_all_splat = false;
    bool cached_has_splat = false;
    bool cached_has_surface = false;
    bool cached_has_fluid = false;
    bool cached_has_granular = false;
    bool cached_snow_plasticity = false;

    float cached_max_speed = 0.0f;
    float cached_strain_rate = 0.0f;
    float cached_overburden = 0.0f;
    float cached_softening_min = 1.0f;
    float cached_snow_max_hardening = 1.0f;

    void reset() {
        *this = MatterDeviceResidencyState{};
    }
};

// True when a live simulation step can keep its particle streams exclusively on
// GPU VRAM across frames without per-frame host readback/re-upload.
bool canKeepDomainDeviceResident(const SimulationGridDomainDesc& desc,
                                 const SimulationGridDomainState& state,
                                 const APICSolverParams& params,
                                 bool mixed_models,
                                 bool has_heat_sources);

// Fast hash covering static/kinematic collider fields uploaded per frame so
// unchanging colliders skip the 48*C byte host->GPU upload.
uint64_t computeColliderUploadHash(const FluidSim::FluidGrid& grid);

// Reads canonical device particle kinematics (and MPM sidecars if allocated)
// into `dst_state.particles` without changing GPU residency ownership.
bool readbackDomainParticlesIntoCopy(SimulationGridDomainState& dst_state,
                                     SimulationComputeContext& compute,
                                     const SimulationGridDomainComputeBuffers& primary);

// Downloads canonical device particle kinematics (and MPM sidecars if allocated)
// into `state.particles` and transitions `primary.residency.owner` to Host.
bool downloadDomainParticlesToHost(SimulationGridDomainState& state,
                                   SimulationComputeContext* compute,
                                   SimulationGridDomainComputeBuffers& primary,
                                   SimulationGridDomainComputeBuffers* granular_owner);

} // namespace RayTrophiSim::Fluid
