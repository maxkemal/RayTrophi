#include "Fluid/MatterDeviceResidency.h"

#include "Fluid/FluidGpuParticleUpload.h"
#include "Fluid/GranularFrameReadback.h"
#include "Fluid/MatterGpuModelView.h"
#include "Fluid/MatterGpuRuntime.h"
#include "FluidGrid.h"
#include "ParticleSimulation.h"
#include "Physics/SimDomainScheduler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace RayTrophiSim::Fluid {
namespace {

inline void fnvMixU64(uint64_t& hash, uint64_t value) {
    hash ^= value;
    hash *= 1099511628211ull;
}

inline void fnvMixBytes(uint64_t& hash, const void* data, std::size_t bytes) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    // Strided mix keeps hashing O(C/64) (~0.02 ms at 100^3) while sampling
    // exact byte transitions; static walls match bit-for-bit across frames.
    const std::size_t stride = bytes > 16384u ? 16u : 4u;
    for (std::size_t idx = 0; idx + 4u <= bytes; idx += stride) {
        uint32_t word = 0u;
        std::memcpy(&word, ptr + idx, sizeof(word));
        fnvMixU64(hash, word);
    }
    fnvMixU64(hash, bytes);
}

bool ensureFluidPrevBuffer(SimulationComputeContext& compute,
                           SimulationGridDomainComputeBuffers& buffers,
                           std::size_t particle_count) {
    if (particle_count == 0u) {
        return false;
    }
    const std::size_t required_bytes = particle_count * sizeof(Vec3);
    if (!buffers.fluid_prev_positions.valid() ||
        buffers.fluid_prev_positions.backend != compute.backendType() ||
        compute.getBufferSize(buffers.fluid_prev_positions) < required_bytes) {
        if (buffers.fluid_prev_positions.valid()) {
            compute.destroyBuffer(buffers.fluid_prev_positions);
            buffers.fluid_prev_positions = {};
        }
        ComputeBufferDesc desc;
        desc.debug_name = "FluidParticlePrevPositions";
        desc.size_bytes = std::max<std::size_t>(
            required_bytes, buffers.fluid_particle_capacity * sizeof(Vec3));
        desc.usage = ComputeBufferUsage::Storage | ComputeBufferUsage::ReadWrite;
        buffers.fluid_prev_positions = compute.createBuffer(desc);
        buffers.fluid_prev_count = 0u;
        buffers.fluid_prev_version = 0u;
    }
    return buffers.fluid_prev_positions.valid();
}

} // namespace

bool canKeepDomainDeviceResident(const SimulationGridDomainDesc& desc,
                                 const SimulationGridDomainState& state,
                                 const APICSolverParams& params,
                                 bool mixed_models,
                                 bool has_heat_sources) {
    (void)mixed_models;
    if (!DomainScheduler::gpuResidentEnabled()) {
        return false;
    }
    if (!desc.enabled || !state.valid || state.particles.empty()) {
        return false;
    }
    if (desc.backend != SimulationDomainBackend::GPU_Vulkan) {
        return false;
    }
    // Features that still execute authoritative passes on host particle arrays:
    if (desc.fluid_foam_params.enabled ||
        desc.fluid_visual_samples.enabled ||
        desc.fluid_grain_mesh_near_enabled ||
        desc.fluid_particle_geometry_mode != 0 ||
        params.grain.enabled ||
        params.thermal_liquid_enabled ||
        params.pore_exchange.enabled ||
        params.pore_exchange.wet_response_enabled ||
        params.boundary != APICSolverParams::BoundaryMode::Closed ||
        params.granular_softening_temperature > 0.0f ||
        state.thermal_stats.frozen_particles > 0 ||
        has_heat_sources) {
        return false;
    }
    if (params.solid_substance_tags && !params.solid_substance_tags->empty()) {
        return false;
    }
    return true;
}

uint64_t computeColliderUploadHash(const FluidSim::FluidGrid& grid) {
    uint64_t hash = 14695981039346656037ull;
    fnvMixU64(hash, static_cast<uint64_t>(grid.nx));
    fnvMixU64(hash, static_cast<uint64_t>(grid.ny));
    fnvMixU64(hash, static_cast<uint64_t>(grid.nz));
    uint32_t h_bits = 0u, ox = 0u, oy = 0u, oz = 0u;
    std::memcpy(&h_bits, &grid.voxel_size, sizeof(h_bits));
    std::memcpy(&ox, &grid.origin.x, sizeof(ox));
    std::memcpy(&oy, &grid.origin.y, sizeof(oy));
    std::memcpy(&oz, &grid.origin.z, sizeof(oz));
    fnvMixU64(hash, (static_cast<uint64_t>(h_bits) << 32u) | ox);
    fnvMixU64(hash, (static_cast<uint64_t>(oy) << 32u) | oz);
    if (!grid.solid.empty()) {
        fnvMixBytes(hash, grid.solid.data(), grid.solid.size() * sizeof(grid.solid[0]));
    }
    if (!grid.solid_vel.empty()) {
        fnvMixBytes(hash, grid.solid_vel.data(), grid.solid_vel.size() * sizeof(Vec3));
    }
    if (!grid.solid_phi.empty()) {
        fnvMixBytes(hash, grid.solid_phi.data(), grid.solid_phi.size() * sizeof(float));
    }
    if (!grid.solid_contact_friction.empty()) {
        fnvMixBytes(hash, grid.solid_contact_friction.data(),
                    grid.solid_contact_friction.size() * sizeof(float));
    }
    if (!grid.solid_contact_adhesion.empty()) {
        fnvMixBytes(hash, grid.solid_contact_adhesion.data(),
                    grid.solid_contact_adhesion.size() * sizeof(float));
    }
    return hash;
}

static bool downloadParticlesIntoState(SimulationGridDomainState& state,
                                       SimulationComputeContext& compute,
                                       const SimulationGridDomainComputeBuffers& primary,
                                       const SimulationGridDomainComputeBuffers* granular_owner) {
    const std::size_t count = primary.residency.device_particle_count > 0u
        ? static_cast<std::size_t>(primary.residency.device_particle_count)
        : state.particles.size();
    if (count == 0u) {
        return true;
    }
    if (primary.backend != ComputeBackendType::VulkanCompute ||
        !primary.fluid_positions.valid() || !primary.fluid_velocities.valid() ||
        !primary.fluid_affine.valid() ||
        state.particles.size() != count) {
        return false;
    }

    std::vector<Vec3> staged_pos(count);
    std::vector<Vec3> staged_vel(count);
    std::vector<AffineC> staged_affine(count);
    const bool has_granular_buffers =
        granular_owner && granular_owner->granular.valid() &&
        granular_owner->granular.capacity >= count;
    GranularFrameReadback granular_readback(has_granular_buffers ? count : 0u);

    compute.beginTransferBatch();
    bool ok = compute.downloadBuffer(
        primary.fluid_positions, staged_pos.data(), count * sizeof(Vec3));
    ok = compute.downloadBuffer(
             primary.fluid_velocities, staged_vel.data(), count * sizeof(Vec3)) && ok;
    ok = compute.downloadBuffer(
             primary.fluid_affine, staged_affine.data(), count * sizeof(AffineC)) && ok;
    if (has_granular_buffers) {
        ok = enqueueGranularSidecars(
                 compute, granular_owner->granular, granular_readback, count) && ok;
    }
    ok = compute.endTransferBatch() && ok;
    if (!ok) {
        return false;
    }

    for (std::size_t idx = 0; idx < count; ++idx) {
        const auto& p = staged_pos[idx];
        const auto& v = staged_vel[idx];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
            !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            return false;
        }
    }

    state.particles.position.swap(staged_pos);
    state.particles.velocity.swap(staged_vel);
    state.particles.affine.swap(staged_affine);

    if (has_granular_buffers && granular_readback.canCommit(state.particles, count)) {
        const bool mixed = primary.residency.cached_mixed_models;
        const bool legacy = primary.residency.cached_legacy_granular;
        for (std::size_t idx = 0; idx < count; ++idx) {
            const auto model = idx < state.particles.constitutive_model.size()
                ? static_cast<MatterConstitutiveModel>(state.particles.constitutive_model[idx])
                : MatterConstitutiveModel::Auto;
            const bool is_mpm = !mixed ||
                model == MatterConstitutiveModel::Granular ||
                model == MatterConstitutiveModel::Elastic ||
                (model == MatterConstitutiveModel::Auto && legacy);
            if (is_mpm) {
                granular_readback.commitParticle(state.particles, idx);
            }
        }
    }
    return true;
}

bool readbackDomainParticlesIntoCopy(SimulationGridDomainState& dst_state,
                                     SimulationComputeContext& compute,
                                     const SimulationGridDomainComputeBuffers& primary) {
    if (primary.residency.owner == ParticleDataOwner::Host) {
        return true;
    }
    const SimulationGridDomainComputeBuffers* granular_owner =
        primary.matter_runtime ? &primary.matter_runtime->granular : &primary;
    return downloadParticlesIntoState(dst_state, compute, primary, granular_owner);
}

bool downloadDomainParticlesToHost(SimulationGridDomainState& state,
                                   SimulationComputeContext* compute,
                                   SimulationGridDomainComputeBuffers& primary,
                                   SimulationGridDomainComputeBuffers* granular_owner) {
    if (primary.residency.owner == ParticleDataOwner::Host) {
        return true;
    }
    if (!compute) {
        return false;
    }
    if (!downloadParticlesIntoState(state, *compute, primary, granular_owner)) {
        return false;
    }

    primary.residency.owner = ParticleDataOwner::Host;
    primary.residency.device_state_version = state.version;
    FluidGpuParticleUpload::invalidate(primary);
    return true;
}

} // namespace RayTrophiSim::Fluid

namespace RayTrophiSim {

Fluid::ParticleDataOwner ParticleSimulationSystem::domainParticleOwner(
    std::size_t domain_index) const {
    if (domain_index >= grid_domain_states_.size() ||
        domain_index >= grid_domain_compute_buffers_.size()) {
        return Fluid::ParticleDataOwner::Host;
    }
    const auto& state = grid_domain_states_[domain_index];
    const bool swapped_liquid = simulationDomainHasBothPhases(state) &&
        !state.matter_liquid_active &&
        domain_index < matter_liquid_compute_buffers_.size();
    const auto& buffers = swapped_liquid
        ? matter_liquid_compute_buffers_[domain_index]
        : grid_domain_compute_buffers_[domain_index];
    return buffers.residency.owner;
}

bool ParticleSimulationSystem::isDomainDeviceResident(std::size_t domain_index) const {
    return domainParticleOwner(domain_index) == Fluid::ParticleDataOwner::Device;
}

bool ParticleSimulationSystem::isDomainCachedHasSplat(std::size_t domain_index) const {
    if (domain_index >= grid_domain_states_.size() ||
        domain_index >= grid_domain_compute_buffers_.size()) {
        return false;
    }
    const auto& state = grid_domain_states_[domain_index];
    const bool swapped_liquid = simulationDomainHasBothPhases(state) &&
        !state.matter_liquid_active &&
        domain_index < matter_liquid_compute_buffers_.size();
    const auto& buffers = swapped_liquid
        ? matter_liquid_compute_buffers_[domain_index]
        : grid_domain_compute_buffers_[domain_index];
    return buffers.residency.cached_has_splat;
}

bool ParticleSimulationSystem::isDomainCachedAllSplat(std::size_t domain_index) const {
    if (domain_index >= grid_domain_states_.size() ||
        domain_index >= grid_domain_compute_buffers_.size()) {
        return false;
    }
    const auto& state = grid_domain_states_[domain_index];
    const bool swapped_liquid = simulationDomainHasBothPhases(state) &&
        !state.matter_liquid_active &&
        domain_index < matter_liquid_compute_buffers_.size();
    const auto& buffers = swapped_liquid
        ? matter_liquid_compute_buffers_[domain_index]
        : grid_domain_compute_buffers_[domain_index];
    return buffers.residency.cached_all_splat;
}

bool ParticleSimulationSystem::syncDomainParticlesToHost(
    std::size_t domain_index, SimulationComputeContext* compute) {
    if (domain_index >= grid_domain_states_.size() ||
        domain_index >= grid_domain_compute_buffers_.size()) {
        return true;
    }
    auto& state = grid_domain_states_[domain_index];
    const bool swapped_liquid = simulationDomainHasBothPhases(state) &&
        !state.matter_liquid_active &&
        domain_index < matter_liquid_compute_buffers_.size();
    auto& primary = swapped_liquid
        ? matter_liquid_compute_buffers_[domain_index]
        : grid_domain_compute_buffers_[domain_index];
    if (primary.residency.owner == Fluid::ParticleDataOwner::Host) {
        return true;
    }
    SimulationGridDomainComputeBuffers* granular_owner = nullptr;
    if (primary.matter_runtime && primary.matter_runtime->granular.granular.valid()) {
        granular_owner = &primary.matter_runtime->granular;
    } else if (primary.granular.valid()) {
        granular_owner = &primary;
    }
    return Fluid::downloadDomainParticlesToHost(state, compute, primary, granular_owner);
}

bool ParticleSimulationSystem::syncAllDomainsToHost(SimulationComputeContext* compute) {
    bool all_ok = true;
    for (std::size_t d = 0; d < grid_domain_states_.size(); ++d) {
        all_ok = syncDomainParticlesToHost(d, compute) && all_ok;
    }
    return all_ok;
}

void ParticleSimulationSystem::captureGpuFluidPrevPositions(
    SimulationComputeContext* compute) {
    if (!compute || !compute->supportsDispatch() ||
        compute->backendType() != ComputeBackendType::VulkanCompute) {
        return;
    }
    const std::size_t count_domains = (std::min)(
        grid_domain_states_.size(), grid_domain_compute_buffers_.size());
    for (std::size_t d = 0; d < count_domains; ++d) {
        const auto& state = grid_domain_states_[d];
        if (!state.valid || !simulationDomainHasLiquid(state)) {
            continue;
        }
        const bool swapped_liquid = simulationDomainHasBothPhases(state) &&
            !state.matter_liquid_active &&
            d < matter_liquid_compute_buffers_.size();
        auto& buffers = swapped_liquid
            ? matter_liquid_compute_buffers_[d]
            : grid_domain_compute_buffers_[d];
        if (buffers.backend != ComputeBackendType::VulkanCompute ||
            !buffers.fluid_positions.valid()) {
            continue;
        }
        const std::size_t pcount =
            buffers.residency.owner == Fluid::ParticleDataOwner::Device
                ? static_cast<std::size_t>(buffers.residency.device_particle_count)
                : state.particles.size();
        if (pcount == 0u || buffers.fluid_prev_version == state.version) {
            continue;
        }
        if (!Fluid::ensureFluidPrevBuffer(*compute, buffers, pcount)) {
            continue;
        }
        if (Fluid::copyMatterGpuFloat(*compute, buffers.fluid_positions,
                buffers.fluid_prev_positions, static_cast<uint32_t>(pcount * 3u))) {
            buffers.fluid_prev_count = static_cast<uint32_t>(pcount);
            buffers.fluid_prev_version = state.version;
        }
    }
}

} // namespace RayTrophiSim
