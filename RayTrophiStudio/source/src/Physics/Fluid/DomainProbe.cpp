#include "Fluid/DomainProbe.h"

#include "Fluid/FluidObject.h"
#include "Fluid/FluidParticles.h"
#include "Fluid/MatterPhaseGrid.h"
#include "MaterialStateField.h"
#include "ParticleSimulation.h"
#include "SimulationCompute.h"
#include "SimulationDomainLanes.h"
#include "scene_data.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>

namespace RayTrophiSim::Fluid {
namespace {

using Clock = std::chrono::steady_clock;
using Field = SimulationGridDomainComputeBuffers::GridField;

constexpr int kMaxProbeSlots = 16;           // (probe, gas domain) pairs on the device
constexpr int kMaxRegionCells = 96;          // box edge cap of one reduction
constexpr double kProbeExpirySeconds = 2.0;  // an unsampled probe stops costing GPU time
constexpr double kDispatchIntervalSeconds = 0.1;

struct GasSlot {
    bool have = false;
    float tmax = 0.0f, tmean = 0.0f, fmax = 0.0f, umax = 0.0f;
    Clock::time_point at{};
    std::string source = "none";
    std::string domain;
    std::string failure;        // last reason a reduction could not be taken
    uint64_t ticket = 0;
    SimulationComputeContext* ticket_context = nullptr;
    Clock::time_point last_dispatch{};
    int out_slot = -1;
};

struct LiquidScan {
    uint32_t count = 0;
    float fraction = 0.0f;
    float depth = 0.0f;
};

struct LiquidSlot {
    bool have = false;
    LiquidScan scan;
    Clock::time_point at{};
    std::string domain;
    std::string failure;
    uint64_t ticket = 0;
    SimulationComputeContext* ticket_context = nullptr;
    Clock::time_point last_dispatch{};
    int out_slot = -1;
};

struct ProbeEntry {
    Vec3 center = Vec3(0.0f, 0.0f, 0.0f);
    float radius = 0.0f;
    Clock::time_point touched{};
    std::map<const void*, GasSlot> gas;       // keyed by the domain STATE address
    std::map<const void*, LiquidSlot> liquid; // keyed by the domain STATE address
};

struct Service {
    std::map<std::string, ProbeEntry> probes;
    ComputeBufferHandle scratch;
    SimulationComputeContext* scratch_context = nullptr;
    bool slot_used[kMaxProbeSlots] = {};
    ComputeBufferHandle liquid_scratch;
    SimulationComputeContext* liquid_scratch_context = nullptr;
    bool liquid_slot_used[kMaxProbeSlots] = {};
};

Service& service() {
    static Service s;
    return s;
}

double secondsSince(const Clock::time_point& t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

bool sphereOverlapsBox(const Vec3& c, float r, const Vec3& lo, const Vec3& hi) {
    const float x = std::clamp(c.x, lo.x, hi.x) - c.x;
    const float y = std::clamp(c.y, lo.y, hi.y) - c.y;
    const float z = std::clamp(c.z, lo.z, hi.z) - c.z;
    return x * x + y * y + z * z <= r * r;
}

void releaseSlot(Service& s, GasSlot& slot) {
    if (slot.out_slot >= 0 && slot.out_slot < kMaxProbeSlots) s.slot_used[slot.out_slot] = false;
    slot.out_slot = -1;
}

void releaseLiquidSlot(Service& s, LiquidSlot& slot) {
    if (slot.out_slot >= 0 && slot.out_slot < kMaxProbeSlots) {
        s.liquid_slot_used[slot.out_slot] = false;
    }
    slot.out_slot = -1;
}

bool ensureLiquidScratch(Service& s, SimulationComputeContext& compute) {
    if (s.liquid_scratch.valid() && s.liquid_scratch_context == &compute) return true;
    if (s.liquid_scratch.valid() && s.liquid_scratch_context) {
        s.liquid_scratch_context->destroyBuffer(s.liquid_scratch);
    }
    s.liquid_scratch = {};
    for (bool& used : s.liquid_slot_used) used = false;
    ComputeBufferDesc desc;
    desc.debug_name = "DomainProbeLiquidScratch";
    desc.size_bytes = static_cast<std::size_t>(kMaxProbeSlots) * 4u * sizeof(uint32_t);
    desc.usage = ComputeBufferUsage::Storage | ComputeBufferUsage::ReadWrite |
                 ComputeBufferUsage::Download;
    s.liquid_scratch = compute.createBuffer(desc);
    s.liquid_scratch_context = &compute;
    return s.liquid_scratch.valid();
}

void finishLiquidReduction(LiquidSlot& slot, const uint32_t out[4],
                           float center_y, float radius, float voxel,
                           int per_cell, float domain_top_y) {
    const float spacing = std::max(1.0e-3f, std::cbrt(voxel * voxel * voxel / std::max(1, per_cell)));
    const float r = std::max(radius, 1.5f * spacing);
    const float sphere = (4.0f / 3.0f) * 3.14159265f * r * r * r;
    slot.scan.count = out[0];
    slot.scan.fraction = std::min(1.0f, static_cast<float>(out[0]) * spacing * spacing * spacing / sphere);
    const uint64_t mask = uint64_t(out[1]) | (uint64_t(out[2]) << 32u);
    const float y_base = center_y - r;
    const int slices = std::clamp(
        static_cast<int>(std::ceil((std::max(domain_top_y, center_y) - y_base) / spacing)) + 1,
        2, 64);
    const int start = std::clamp(static_cast<int>(r / spacing), 0, slices - 1);
    int top = -1, gap = 0;
    for (int j = start; j < slices; ++j) {
        if ((mask & (uint64_t{1} << j)) != 0u) {
            top = j;
            gap = 0;
        } else if (++gap > 1) {
            break;
        }
    }
    slot.scan.depth = top < 0 ? 0.0f : std::max(0.0f, static_cast<float>(top + 1) * spacing - r);
    slot.have = true;
    slot.failure.clear();
    slot.at = Clock::now();
}

bool ensureScratch(Service& s, SimulationComputeContext& compute) {
    if (s.scratch.valid() && s.scratch_context == &compute) return true;
    if (s.scratch.valid() && s.scratch_context) s.scratch_context->destroyBuffer(s.scratch);
    s.scratch = {};
    for (bool& used : s.slot_used) used = false;
    ComputeBufferDesc desc;
    desc.debug_name = "DomainProbeScratch";
    desc.size_bytes = static_cast<std::size_t>(kMaxProbeSlots) * 8u * sizeof(float);
    desc.usage = ComputeBufferUsage::Storage | ComputeBufferUsage::ReadWrite |
                 ComputeBufferUsage::Download;
    s.scratch = compute.createBuffer(desc);
    s.scratch_context = &compute;
    return s.scratch.valid();
}

// Folds the 8 reduced floats into the slot. Anything that is not a clean
// measurement leaves `failure` set and `have` untouched: a bad reading must not
// overwrite a good one, and it must not become a number either.
void finishReduction(GasSlot& slot, const float* out, const MaterialTemperatureScale& scale) {
    const float cells = out[4];
    if (!(cells > 0.5f)) { slot.failure = "sphere_hit_no_cells"; return; }
    if (out[6] > 0.5f) { slot.failure = "non_finite_cells"; return; }
    if (!std::isfinite(out[0]) || !std::isfinite(out[1]) || !std::isfinite(out[2])) {
        slot.failure = "non_finite_reduction";
        return;
    }
    slot.tmax = scale.toKelvin(out[0]);
    slot.tmean = scale.toKelvin(out[1] / cells);
    slot.fmax = out[2];
    slot.umax = out[3];
    slot.have = true;
    slot.failure.clear();
    slot.at = Clock::now();
}

// Same reduction on a host-current grid (CPU backend or a mirrored field).
void reduceHost(GasSlot& slot, const FluidSim::FluidGrid& grid, const Vec3& center, float radius,
                const int box[6], const MaterialTemperatureScale& scale) {
    const float inv = 1.0f / grid.voxel_size;
    const Vec3 c = (center - grid.origin) * inv;
    const float reach = radius * inv + 0.5f;
    const std::size_t cells = static_cast<std::size_t>(grid.nx) * grid.ny * grid.nz;
    const bool has_flame = grid.interaction.size() == cells;
    const bool has_fuel = grid.fuel.size() == cells;
    float out[8] = {-3.0e38f, 0, 0, 0, 0, 0, 0, 0};
    for (int z = box[2]; z < box[2] + box[5]; ++z)
        for (int y = box[1]; y < box[1] + box[4]; ++y)
            for (int x = box[0]; x < box[0] + box[3]; ++x) {
                const float dx = x + 0.5f - c.x, dy = y + 0.5f - c.y, dz = z + 0.5f - c.z;
                if (dx * dx + dy * dy + dz * dz > reach * reach) continue;
                const std::size_t i = grid.cellIndex(x, y, z);
                const float t = grid.temperature[i];
                const float fl = has_flame ? grid.interaction[i] : 0.0f;
                const float fu = has_fuel ? grid.fuel[i] : 0.0f;
                if (!std::isfinite(t) || !std::isfinite(fl) || !std::isfinite(fu)) { out[6] += 1; continue; }
                out[0] = std::max(out[0], t); out[1] += t; out[2] = std::max(out[2], fl);
                out[3] = std::max(out[3], fu); out[4] += 1; out[5] += fl;
            }
    finishReduction(slot, out, scale);
    if (slot.have) slot.source = "host_grid";
}

const char* stateName(DomainRuntimeState s) {
    switch (s) {
        case DomainRuntimeState::Active: return "active";
        case DomainRuntimeState::Asleep: return "asleep";
        case DomainRuntimeState::Dormant: return "dormant";
    }
    return "active";
}

bool isLiquidParcel(const FluidParticles& p, std::size_t i) {
    if (i < p.flags.size() && (p.flags[i] & kParticleFlagFrozen) != 0u) return false;  // ice is not water
    if (i < p.mass_fraction.size() && p.mass_fraction[i] < 0.05f) return false;        // burned away
    if (i < p.constitutive_model.size()) {
        const auto m = static_cast<MatterConstitutiveModel>(p.constitutive_model[i]);
        if (m != MatterConstitutiveModel::Fluid && m != MatterConstitutiveModel::Auto) return false;
    }
    return true;
}

// Linear scan of ONE domain's host positions, limited to the probe sphere /
// the column above it. Positions only: no velocity, affine or temperature.
LiquidScan scanLiquid(const FluidParticles& p, const Vec3& center, float radius, float voxel,
                      int per_cell, float domain_top_y) {
    LiquidScan out;
    const float spacing = std::max(1.0e-3f, std::cbrt(voxel * voxel * voxel / std::max(1, per_cell)));
    const float r = std::max(radius, 1.5f * spacing);   // below ~1.5 particles the estimate is noise
    const float y_base = center.y - r;
    const int slices = std::clamp(
        static_cast<int>(std::ceil((std::max(domain_top_y, center.y) - y_base) / spacing)) + 1, 2, 4096);
    std::vector<uint32_t> hist(static_cast<std::size_t>(slices), 0u);
    const float r2 = r * r;
    for (std::size_t i = 0; i < p.position.size(); ++i) {
        const Vec3& q = p.position[i];
        const float dx = q.x - center.x, dz = q.z - center.z;
        if (dx * dx + dz * dz > r2) continue;
        const float dy = q.y - y_base;
        if (dy < 0.0f) continue;
        if (!isLiquidParcel(p, i)) continue;
        const int k = static_cast<int>(dy / spacing);
        if (k < slices) ++hist[static_cast<std::size_t>(k)];
        const float cy = q.y - center.y;
        if (dx * dx + cy * cy + dz * dz <= r2) ++out.count;
    }
    const float sphere = (4.0f / 3.0f) * 3.14159265f * r * r * r;
    out.fraction = std::min(1.0f, static_cast<float>(out.count) * spacing * spacing * spacing / sphere);
    // Contiguous column above the centre (one empty slice of tolerance, so a
    // splash droplet over the air does not count as depth).
    const int start = std::clamp(static_cast<int>(r / spacing), 0, slices - 1);
    int top = -1, gap = 0;
    for (int j = start; j < slices; ++j) {
        if (hist[static_cast<std::size_t>(j)] > 0u) { top = j; gap = 0; }
        else if (++gap > 1) break;
    }
    out.depth = top < 0 ? 0.0f : std::max(0.0f, static_cast<float>(top + 1) * spacing - r);
    return out;
}

} // namespace

void domainProbeGasStep(const SimulationGridDomainDesc& desc, const SimulationGridDomainState& state,
                        SimulationComputeContext& compute, SimulationGridDomainComputeBuffers& buffers,
                        const MaterialTemperatureScale& scale) {
    Service& s = service();
    if (s.probes.empty()) return;
    for (auto it = s.probes.begin(); it != s.probes.end();) {
        if (secondsSince(it->second.touched) > kProbeExpirySeconds) {
            for (auto& kv : it->second.gas) releaseSlot(s, kv.second);
            for (auto& kv : it->second.liquid) releaseLiquidSlot(s, kv.second);
            it = s.probes.erase(it);
        } else {
            ++it;
        }
    }
    if (s.probes.empty() || !state.valid || !simulationDomainHasGas(desc)) return;
    const auto& grid = gasGrid(state);
    if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0 || !(grid.voxel_size > 0.0f)) return;
    const std::size_t cells = static_cast<std::size_t>(grid.nx) * grid.ny * grid.nz;
    const Vec3 lo = grid.origin;
    const Vec3 hi = lo + Vec3(static_cast<float>(grid.nx), static_cast<float>(grid.ny),
                              static_cast<float>(grid.nz)) * grid.voxel_size;

    for (auto& [id, probe] : s.probes) {
        if (!sphereOverlapsBox(probe.center, probe.radius, lo, hi)) continue;
        GasSlot& slot = probe.gas[&state];
        slot.domain = desc.name;
        if (slot.ticket != 0) {
            if (slot.ticket_context != &compute) {   // the context was replaced: the ticket is gone
                slot.ticket = 0;
            } else {
                float out[8] = {};
                if (!compute.collectReadback(slot.ticket, out, sizeof(out), false)) continue;  // still running
                slot.ticket = 0;
                finishReduction(slot, out, scale);
                if (slot.have) slot.source = "gpu_reduction";
            }
        }
        if (secondsSince(slot.last_dispatch) < kDispatchIntervalSeconds) continue;
        slot.last_dispatch = Clock::now();

        // Region box (cells), clamped, capped to kMaxRegionCells per axis.
        const float inv = 1.0f / grid.voxel_size;
        const Vec3 c = (probe.center - grid.origin) * inv;
        const float rc = probe.radius * inv;
        int box[6];
        const int dims[3] = {grid.nx, grid.ny, grid.nz};
        const float cc[3] = {c.x, c.y, c.z};
        for (int a = 0; a < 3; ++a) {
            int lo_c = std::max(0, static_cast<int>(std::floor(cc[a] - rc - 1.0f)));
            int hi_c = std::min(dims[a] - 1, static_cast<int>(std::ceil(cc[a] + rc + 1.0f)));
            if (hi_c - lo_c + 1 > kMaxRegionCells) {   // keep the centre, cut the far side
                lo_c = std::clamp(static_cast<int>(cc[a]) - kMaxRegionCells / 2, 0, dims[a] - 1);
                hi_c = std::min(dims[a] - 1, lo_c + kMaxRegionCells - 1);
            }
            box[a] = lo_c;
            box[3 + a] = hi_c - lo_c + 1;
        }
        if (box[3] <= 0 || box[4] <= 0 || box[5] <= 0) { slot.failure = "empty_region"; continue; }

        const bool device_ok = compute.supportsDispatch() && buffers.temperature.valid() &&
                               buffers.deviceHasCurrent(Field::Temperature) &&
                               compute.getBufferSize(buffers.temperature) >= cells * sizeof(float);
        if (!device_ok) {
            if (buffers.hostHasCurrent(Field::Temperature) && grid.temperature.size() == cells) {
                reduceHost(slot, grid, probe.center, probe.radius, box, scale);
            } else {
                slot.failure = "gas_field_not_resident_and_host_stale";
            }
            continue;
        }
        if (!ensureScratch(s, compute)) { slot.failure = "scratch_buffer_failed"; continue; }
        if (slot.out_slot < 0) {
            for (int k = 0; k < kMaxProbeSlots; ++k)
                if (!s.slot_used[k]) { s.slot_used[k] = true; slot.out_slot = k; break; }
            if (slot.out_slot < 0) { slot.failure = "probe_slots_exhausted"; continue; }
        }
        const bool flame_ok = buffers.interaction.valid() && buffers.deviceHasCurrent(Field::Interaction) &&
                              compute.getBufferSize(buffers.interaction) >= cells * sizeof(float);
        const bool fuel_ok = buffers.fuel.valid() && buffers.deviceHasCurrent(Field::Fuel) &&
                             compute.getBufferSize(buffers.fuel) >= cells * sizeof(float);
        struct Push {
            uint32_t nx, ny, nz, x0, y0, z0, bx, by, bz, flags, out_base;
            float cx, cy, cz, rc;
        } pc{static_cast<uint32_t>(grid.nx), static_cast<uint32_t>(grid.ny), static_cast<uint32_t>(grid.nz),
             static_cast<uint32_t>(box[0]), static_cast<uint32_t>(box[1]), static_cast<uint32_t>(box[2]),
             static_cast<uint32_t>(box[3]), static_cast<uint32_t>(box[4]), static_cast<uint32_t>(box[5]),
             (flame_ok ? 1u : 0u) | (fuel_ok ? 2u : 0u), static_cast<uint32_t>(slot.out_slot) * 8u,
             c.x, c.y, c.z, rc};
        static_assert(sizeof(Push) == 60, "must match sim_domain_probe.comp / the kernel registry row");
        ComputeBufferHandle bindings[4] = {buffers.temperature, flame_ok ? buffers.interaction : buffers.temperature,
                                           fuel_ok ? buffers.fuel : buffers.temperature, s.scratch};
        ComputeDispatch cmd;
        cmd.kernel = "sim_domain_probe";
        cmd.buffers = bindings;
        cmd.buffer_count = 4;
        cmd.constants = &pc;
        cmd.constants_size = sizeof(pc);
        cmd.groups = {1, 1, 1};
        if (!compute.dispatch(cmd)) { slot.failure = "dispatch_failed"; continue; }
        const std::size_t src = static_cast<std::size_t>(slot.out_slot) * 8u * sizeof(float);
        const uint64_t ticket = compute.submitWithReadback(s.scratch, 8u * sizeof(float), src);
        if (ticket != 0) {
            slot.ticket = ticket;
            slot.ticket_context = &compute;
        } else {   // backend without delayed readback: one small synchronous read
            compute.synchronize();
            float out[8] = {};
            if (compute.downloadBuffer(s.scratch, out, sizeof(out), src)) {
                finishReduction(slot, out, scale);
                if (slot.have) slot.source = "gpu_reduction";
            } else {
                slot.failure = "readback_failed";
            }
        }
    }
}

void domainProbeLiquidStep(const SimulationGridDomainDesc& desc, const SimulationGridDomainState& state,
                           SimulationComputeContext& compute, SimulationGridDomainComputeBuffers& buffers) {
    Service& s = service();
    if (s.probes.empty() || !state.valid || !simulationDomainHasLiquid(desc)) return;
    if (!compute.supportsDispatch() || compute.backendType() != ComputeBackendType::VulkanCompute ||
        !buffers.fluid_positions.valid()) {
        return;
    }
    const std::size_t pcount =
        buffers.residency.owner == ParticleDataOwner::Device
            ? static_cast<std::size_t>(buffers.residency.device_particle_count)
            : state.particles.size();
    if (pcount == 0u || compute.getBufferSize(buffers.fluid_positions) < pcount * sizeof(Vec3)) {
        return;
    }
    const float voxel = std::max(1.0e-4f, state.voxel_size > 0.0f ? state.voxel_size : desc.voxel_size);
    const int per_cell = std::max(1, desc.fluid_seed_particles_per_cell);
    const float spacing = std::max(1.0e-3f, std::cbrt(voxel * voxel * voxel / per_cell));

    for (auto& [id, probe] : s.probes) {
        if (!sphereOverlapsBox(probe.center, probe.radius, desc.bounds_min, desc.bounds_max)) continue;
        LiquidSlot& slot = probe.liquid[&state];
        slot.domain = desc.name;
        if (slot.ticket != 0) {
            if (slot.ticket_context != &compute) {
                slot.ticket = 0;
            } else {
                uint32_t out[4] = {};
                if (compute.collectReadback(slot.ticket, out, sizeof(out), false)) {
                    slot.ticket = 0;
                    finishLiquidReduction(slot, out, probe.center.y, probe.radius,
                                          voxel, per_cell, desc.bounds_max.y);
                } else {
                    continue;
                }
            }
        }
        if (secondsSince(slot.last_dispatch) < kDispatchIntervalSeconds) continue;
        slot.last_dispatch = Clock::now();
        if (!ensureLiquidScratch(s, compute)) {
            slot.failure = "liquid_scratch_failed";
            continue;
        }
        if (slot.out_slot < 0) {
            for (int k = 0; k < kMaxProbeSlots; ++k) {
                if (!s.liquid_slot_used[k]) {
                    s.liquid_slot_used[k] = true;
                    slot.out_slot = k;
                    break;
                }
            }
            if (slot.out_slot < 0) {
                slot.failure = "liquid_probe_slots_exhausted";
                continue;
            }
        }
        const float r = std::max(probe.radius, 1.5f * spacing);
        struct Push {
            float cx, cy, cz, r, r2, spacing;
            uint32_t particle_count, out_base;
        } pc{probe.center.x, probe.center.y, probe.center.z, r, r * r, spacing,
             static_cast<uint32_t>(std::min<std::size_t>(pcount, std::numeric_limits<uint32_t>::max())),
             static_cast<uint32_t>(slot.out_slot) * 4u};
        static_assert(sizeof(Push) == 32, "must match sim_domain_probe_particles.comp / registry row");
        ComputeBufferHandle bindings[2] = {buffers.fluid_positions, s.liquid_scratch};
        ComputeDispatch cmd;
        cmd.kernel = "sim_domain_probe_particles";
        cmd.buffers = bindings;
        cmd.buffer_count = 2;
        cmd.constants = &pc;
        cmd.constants_size = sizeof(pc);
        cmd.groups = {1u, 1u, 1u};
        if (!compute.dispatch(cmd)) {
            slot.failure = "dispatch_failed";
            continue;
        }
        const std::size_t src = static_cast<std::size_t>(slot.out_slot) * 4u * sizeof(uint32_t);
        const uint64_t ticket = compute.submitWithReadback(s.liquid_scratch, sizeof(uint32_t) * 4u, src);
        if (ticket != 0) {
            slot.ticket = ticket;
            slot.ticket_context = &compute;
        } else {
            compute.synchronize();
            uint32_t out[4] = {};
            if (compute.downloadBuffer(s.liquid_scratch, out, sizeof(out), src)) {
                finishLiquidReduction(slot, out, probe.center.y, probe.radius,
                                      voxel, per_cell, desc.bounds_max.y);
            } else {
                slot.failure = "readback_failed";
            }
        }
    }
}

nlohmann::json toJson(const DomainProbeResult& r) {
    return {{"probe", r.probe_id},
            {"center", {r.center.x, r.center.y, r.center.z}},
            {"radius", r.radius},
            {"domains_overlapping", r.domains_overlapping},
            {"liquid",
             {{"status", r.liquid_status},
              {"fraction", r.liquid_fraction},
              {"depth_m", r.liquid_depth_m},
              {"particles", r.liquid_particles},
              {"domain", r.liquid_domain},
              {"domain_state", r.liquid_domain_state}}},
            {"heat",
             {{"status", r.heat_status},
              {"temperature_k_max", r.temperature_k_max},
              {"temperature_k_mean", r.temperature_k_mean},
              {"flame_max", r.flame_max},
              {"fuel_max", r.fuel_max},
              {"age_s", r.heat_age_s},
              {"source", r.heat_source},
              {"domain", r.heat_domain},
              {"domain_state", r.heat_domain_state}}},
            {"surface",
             {{"status", r.surface_status},
              {"temperature_k_max", r.surface_temperature_k_max},
              {"object", r.surface_object}}}};
}

DomainProbeResult sampleDomainProbe(SceneData& scene, const std::string& id, const Vec3& center,
                                    float radius) {
    DomainProbeResult r;
    r.probe_id = id;
    r.center = center;
    r.radius = radius = std::max(radius, 0.05f);
    Service& s = service();
    ProbeEntry& entry = s.probes[id];
    entry.center = center;
    entry.radius = radius;
    entry.touched = Clock::now();

    int liquid_domains = 0, liquid_measured = 0, gas_domains = 0;
    std::string liquid_why, heat_why;
    uint32_t best_count = 0;
    bool heat_pending = false;
    float best_tmax = -1.0e30f;

    for (auto& sys : scene.particle_systems) {
        if (!sys.runtime || !sys.enabled) continue;
        auto& rt = *sys.runtime;
        const auto& descs = rt.gridDomains();
        const auto& states = rt.gridDomainStates();
        const auto& slots = rt.gridDomainRuntimeSlots();
        for (std::size_t i = 0; i < descs.size() && i < states.size(); ++i) {
            const auto& desc = descs[i];
            const auto& st = states[i];
            if (!desc.enabled || !sphereOverlapsBox(center, radius, desc.bounds_min, desc.bounds_max)) continue;
            ++r.domains_overlapping;
            const DomainRuntimeState rs = i < slots.size() ? slots[i].state : DomainRuntimeState::Active;
            if (simulationDomainHasLiquid(desc)) {
                ++liquid_domains;
                if (!st.valid) {
                    liquid_why = "domain_not_built";
                } else if (rs == DomainRuntimeState::Dormant && st.particles.empty()) {
                    liquid_why = "domain_dormant_no_particles";   // released: absence of data, not of liquid
                } else {
                    auto lit = entry.liquid.find(&st);
                    const bool device_resident = rt.isDomainDeviceResident(i);
                    const bool have_gpu_liquid = (lit != entry.liquid.end() && lit->second.have);
                    if (device_resident && !have_gpu_liquid && st.particles.empty()) {
                        liquid_why = "pending_gpu_probe";
                    } else {
                        ++liquid_measured;
                        const LiquidScan scan = (device_resident && have_gpu_liquid)
                            ? lit->second.scan
                            : scanLiquid(st.particles, center, radius, st.voxel_size,
                                         desc.fluid_seed_particles_per_cell, desc.bounds_max.y);
                        r.liquid_particles += scan.count;
                        r.liquid_fraction = std::min(1.0f, r.liquid_fraction + scan.fraction);
                        r.liquid_depth_m = std::max(r.liquid_depth_m, scan.depth);
                        if (scan.count > best_count || r.liquid_domain.empty()) {
                            best_count = scan.count;
                            r.liquid_domain = desc.name;
                            r.liquid_domain_state = stateName(rs);
                        }
                    }
                }
            }
            if (simulationDomainHasGas(desc)) {
                ++gas_domains;
                auto it = entry.gas.find(&st);
                if (it != entry.gas.end() && it->second.have) {
                    const GasSlot& g = it->second;
                    r.flame_max = std::max(r.flame_max, g.fmax);
                    r.fuel_max = std::max(r.fuel_max, g.umax);
                    if (g.tmax > best_tmax) {
                        best_tmax = g.tmax;
                        r.temperature_k_max = g.tmax;
                        r.temperature_k_mean = g.tmean;
                        r.heat_age_s = static_cast<float>(secondsSince(g.at));
                        r.heat_source = g.source;
                        r.heat_domain = desc.name;
                        r.heat_domain_state = stateName(rs);
                    }
                } else if (rs == DomainRuntimeState::Dormant) {
                    heat_why = "domain_dormant";
                } else if (it != entry.gas.end() && !it->second.failure.empty()) {
                    heat_why = it->second.failure;
                } else if (rs == DomainRuntimeState::Asleep) {
                    heat_why = "asleep_never_measured";
                } else if (!st.gas_stats.stepped) {
                    heat_why = "gas_never_stepped";   // idle gas: no reduction is ever dispatched
                } else {
                    heat_pending = true;
                }
            }
        }
    }
    // Legacy fluid objects: still a live feature (add/remove from the UI and
    // rt.fluid), probed by their particles exactly like a unified domain.
    for (const auto& fo : scene.fluid_objects) {
        if (!fo.enabled || !sphereOverlapsBox(center, radius, fo.domain_min, fo.domain_max)) continue;
        ++r.domains_overlapping;
        ++liquid_domains;
        ++liquid_measured;
        const LiquidScan scan = scanLiquid(fo.particles, center, radius, fo.voxel_size,
                                           fo.seed_particles_per_cell, fo.domain_max.y);
        r.liquid_particles += scan.count;
        r.liquid_fraction = std::min(1.0f, r.liquid_fraction + scan.fraction);
        r.liquid_depth_m = std::max(r.liquid_depth_m, scan.depth);
        if (scan.count > best_count || r.liquid_domain.empty()) {
            best_count = scan.count;
            r.liquid_domain = fo.name;
            r.liquid_domain_state = "legacy";
        }
    }

    if (liquid_domains == 0) r.liquid_status = "no_sources";
    else if (liquid_measured > 0) r.liquid_status = "measured";
    else r.liquid_status = "no_data:" + (liquid_why.empty() ? std::string("unknown") : liquid_why);
    if (r.liquid_status != "measured") { r.liquid_fraction = 0; r.liquid_depth_m = 0; r.liquid_particles = 0; }

    if (gas_domains == 0) r.heat_status = "no_sources";
    else if (best_tmax > -1.0e29f) r.heat_status = "measured";
    else if (!heat_why.empty() && !heat_pending) r.heat_status = "no_data:" + heat_why;
    else r.heat_status = "pending";

    // Hottest MSF surface element inside the sphere (host mirror, lagging).
    int fields_seen = 0, fields_measured = 0;
    float best_surface = -1.0e30f;
    for (auto& sys : scene.particle_systems) {
        if (!sys.runtime || !sys.enabled) continue;
        const MaterialTemperatureScale scale = sys.runtime->materialTemperatureScale();
        for (const auto& [key, f] : sys.runtime->materialStateFields()) {
            ++fields_seen;
            const std::size_t n = f.elementCount();
            if (n == 0 || f.state.size() != n * MaterialStateField::kStateStride ||
                !(f.mask_revision > 0 || f.host_state_fresh)) continue;
            ++fields_measured;
            for (std::size_t e = 0; e < n; ++e) {
                const float* c = &f.centers[e * 4];
                const float dx = c[0] - center.x, dy = c[1] - center.y, dz = c[2] - center.z;
                if (dx * dx + dy * dy + dz * dz > radius * radius) continue;
                const float t = f.state[e * MaterialStateField::kStateStride];
                if (std::isfinite(t) && t > best_surface) {
                    best_surface = t;
                    r.surface_object = key;
                    r.surface_temperature_k_max = scale.toKelvin(t);
                }
            }
        }
    }
    if (fields_seen == 0) r.surface_status = "no_sources";
    else if (fields_measured == 0) r.surface_status = "no_data:msf_not_read_back";
    else if (best_surface > -1.0e29f) r.surface_status = "measured";
    else r.surface_status = "no_sources";   // measured fields, none inside the sphere
    return r;
}

std::vector<MeltedStructure> sampleMeltedStructures(SceneData& scene, bool request_readback) {
    std::vector<MeltedStructure> out;
    for (auto& sys : scene.particle_systems) {
        if (!sys.runtime || !sys.enabled) continue;
        bool wants_readback = false;
        for (const auto& [key, f] : sys.runtime->materialStateFields()) {
            const SubstanceProfile* profile = tryFindSubstance(f.substance_name);
            if (!profile || !profile->meltable) continue;   // a wooden crate does not "melt"
            wants_readback = true;
            MeltedStructure m;
            m.object = key;
            const std::size_t n = f.elementCount();
            if (n == 0 || f.state.size() != n * MaterialStateField::kStateStride ||
                !(f.mask_revision > 0 || f.host_state_fresh)) {
                m.status = "no_data:msf_not_read_back";
                out.push_back(std::move(m));
                continue;
            }
            std::size_t molten = 0;
            double sum = 0.0;
            Vec3 centroid(0.0f, 0.0f, 0.0f);
            for (std::size_t e = 0; e < n; ++e) {
                const float melt = f.state[e * MaterialStateField::kStateStride + 5];
                if (!std::isfinite(melt)) continue;
                sum += melt;
                if (melt >= 0.5f) {
                    ++molten;
                    centroid = centroid + Vec3(f.centers[e * 4], f.centers[e * 4 + 1], f.centers[e * 4 + 2]);
                }
            }
            m.status = "measured";
            m.melted_fraction = static_cast<float>(molten) / static_cast<float>(n);
            m.mean_melt = static_cast<float>(sum / static_cast<double>(n));
            if (molten > 0) m.centroid = centroid * (1.0f / static_cast<float>(molten));
            out.push_back(std::move(m));
        }
        if (wants_readback && request_readback) sys.runtime->requestMaterialStateFieldReadback();
    }
    return out;
}

} // namespace RayTrophiSim::Fluid
