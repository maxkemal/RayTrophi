#include "Fluid/MatterGrain.h"
#include "Fluid/DemContactTimeBounds.h"
#include "Fluid/DemBondGpu.h"
#include "Fluid/MatterGrainAudioTelemetry.h"
#include "Fluid/MatterGrainMpmContact.h"
#include "Fluid/MatterCommonClock.h"
#include "Fluid/MatterGrainColliderBvh.h"
#include "Fluid/MatterGrainObjectBvh.h"
#include "Fluid/MatterGrainStages.h"
#include "Fluid/MatterParticleIdentity.h"
#include "Fluid/FluidPhysicalMass.h"
#include "Fluid/FluidThermalLiquid.h"
#include "ParticleSimulation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <utility>

namespace RayTrophiSim::Fluid {
namespace {

// One block per grain, updated in place: budget slots x {key, tangential
// spring xyz, rolling spring xyz}. Was two banks of 32 B slots (1536 B), whose
// gather on every reorder needed the second bank; the host now keeps each
// grain on its block instead.
std::size_t historyBytesPerGrain(uint32_t contacts) {
    return std::size_t(contacts) * 7 * sizeof(uint32_t);
}
// Grain -> block map entry bit: the block's old records are ignored this frame
// (a newborn grain, or every grain after a history reset).
constexpr uint32_t kFreshHistoryBlock = 0x80000000u;
// 0 overflow bits, 1 revision, 2 max contacts, 3-6 contact counts, 7-11 cost
// counters, 12-14 neighbour-list rebuild flags (substep % 3), 15 list builds,
// 16 sleepers, 17-26 contact probe, 27 probe gate, 28-43 sleep probe,
// 44 sleep counter overflow (counts are invalid if set), 45 compact sleep,
// 46 active grain count, 47 largest per-grain damping rate (float bits).
constexpr std::size_t kDiagnosticWords = 48;
// Per grain {count, kMatterGrainListCapacity neighbour indices}.
std::size_t listBytesPerGrain(uint32_t capacity) {
    return (std::size_t(capacity) + 1) * sizeof(uint32_t);
}

bool finite(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// Buckets: load factor <= 1/4 grain so hash collisions rarely stack two
// occupied cells past kMatterGrainBucketCapacity.
uint32_t bucketsFor(std::size_t capacity) {
    uint32_t buckets = 1;
    while (buckets < capacity * 4) {
        buckets *= 2;
    }
    return buckets;
}

// Vulkan only guarantees 65535 groups per axis. The kernels fold a 2-D grid
// back into one index (sim_matter_grain.glsl main), so the thread count is
// unbounded by it; a 1-D dispatch used to cap the step at ~1M grains.
constexpr uint32_t kMaxGrainGroupsX = 65535;
constexpr uint32_t kGrainGroupWidth = 256;

void setLinearGroups(ComputeDispatch& command, std::size_t threads) {
    const auto groups = static_cast<uint32_t>((threads + kGrainGroupWidth - 1) / kGrainGroupWidth);
    command.groups.groups_x = std::clamp(groups, 1u, kMaxGrainGroupsX);
    command.groups.groups_y = (groups + command.groups.groups_x - 1) / command.groups.groups_x;
}

// The one ceiling left is 32-bit index width in the shader, a correctness
// limit: the widest index is bucket_slots (tables * buckets * 32 slots), and
// 2^24 grains give 2^26 buckets. Memory runs out first in practice;
// the domain budget and the device storage-buffer limit report that below.
constexpr std::size_t kMaxGrains = std::size_t{1} << 24;
static_assert(std::size_t{kMatterGrainBucketTables} * (4 * kMaxGrains) *
              kMatterGrainBucketCapacity <= 0xffffffffull,
              "grain bucket_slots index exceeds 32 bits");

std::size_t bucketBytes(uint32_t buckets) {
    return std::size_t{kMatterGrainBucketTables} * buckets *
        (1 + kMatterGrainBucketCapacity) * sizeof(uint32_t);
}

// Bytes the particle-side buffers occupy at `capacity` grains.
std::size_t particleBytes(std::size_t capacity, bool audio_enabled,
    uint32_t list_capacity, uint32_t contact_capacity) {
    return bucketBytes(bucketsFor(capacity)) +
        (3 * capacity + 8) * sizeof(float) +       // mass, radius, real radius, ids
        18 * capacity * sizeof(float) +            // bank 0 (pos/vel/affine)
        10 * capacity * sizeof(float) +            // scratch bank + active indices
        12 * capacity * sizeof(float) +            // liquid coupling
        capacity * historyBytesPerGrain(contact_capacity) +
        capacity * listBytesPerGrain(list_capacity) +            // Verlet neighbour list
        3 * capacity * sizeof(float) +             // list build positions
        8 * capacity * sizeof(uint32_t) +          // map + owner/mask/rest/skipped time
        (kDiagnosticWords + (audio_enabled ? kGrainAudioWords * capacity : 0)) * sizeof(uint32_t);
}

std::size_t colliderBytes(std::size_t triangles) {
    triangles = std::max(triangles, std::size_t{1});
    // End positions, then vertex velocities of moving colliders.
    return triangles * 6 * sizeof(Vec3) + triangles * 2 * sizeof(MatterGrainBvhNode) +
        triangles * sizeof(uint32_t);
}

ComputeBufferHandle makeBuffer(SimulationComputeContext& compute, const char* name,
                               std::size_t bytes) {
    ComputeBufferDesc desc;
    desc.debug_name = name;
    desc.size_bytes = bytes;
    desc.usage = ComputeBufferUsage::Storage | ComputeBufferUsage::ReadWrite |
        ComputeBufferUsage::Upload | ComputeBufferUsage::Download;
    return compute.createBuffer(desc);
}

void destroy(SimulationComputeContext& compute, std::initializer_list<ComputeBufferHandle*> handles) {
    for (auto* h : handles) {
        if (h->valid()) {
            compute.destroyBuffer(*h);
        }
        *h = {};
    }
}

bool particleBuffersValid(const MatterGrainGpuRuntime& r) {
    return r.positions.valid() && r.velocities.valid() && r.affines.valid() &&
        r.coupling.valid() && r.bucket_counts.valid() && r.bucket_slots.valid() && r.mass.valid() && r.ids.valid() &&
        r.scratch.valid() && r.history.valid() && r.history_blocks.valid() &&
        r.diagnostics.valid() && r.neighbour_list.valid() && r.build_positions.valid();
}

bool colliderBuffersValid(const MatterGrainGpuRuntime& r) {
    return r.triangles.valid() && r.collider_nodes.valid() && r.collider_patches.valid();
}

// Geometric growth: a streaming emitter adds grains every frame, and every
// reallocation drops contact history (no device copy in the compute API).
std::size_t grownCapacity(std::size_t current, std::size_t count) {
    // Headroom never pushes the buffers past the dispatch cap (count is
    // already checked against it).
    return std::max(count, std::min(std::max(current + current / 2, std::size_t{256}),
                                    kMaxGrains));
}

bool ensureParticles(SimulationComputeContext& compute, MatterGrainGpuRuntime& runtime,
                     std::size_t capacity, bool audio_enabled, uint32_t list_capacity,
                     uint32_t contact_capacity, std::string& error) {
    MatterGrainGpuRuntime candidate;
    candidate.buckets = bucketsFor(capacity);
    candidate.positions = makeBuffer(compute, "grain_positions", capacity * sizeof(Vec3));
    candidate.velocities = makeBuffer(compute, "grain_velocities", capacity * sizeof(Vec3));
    candidate.affines = makeBuffer(compute, "grain_affines", capacity * sizeof(AffineC));
    candidate.coupling = makeBuffer(compute, "grain_liquid_coupling",
        capacity * 12 * sizeof(float));
    candidate.bucket_counts = makeBuffer(compute, "grain_bucket_counts",
        std::size_t{kMatterGrainBucketTables} * candidate.buckets * sizeof(uint32_t));
    candidate.bucket_slots = makeBuffer(compute, "grain_bucket_slots",
        std::size_t{kMatterGrainBucketTables} * candidate.buckets * kMatterGrainBucketCapacity *
        sizeof(uint32_t));
    candidate.mass = makeBuffer(compute, "grain_mass_radius", (2 * capacity + 8) * sizeof(float));
    candidate.ids = makeBuffer(compute, "grain_ids", capacity * sizeof(uint32_t));
    candidate.scratch = makeBuffer(compute, "grain_scratch_state", 10 * capacity * sizeof(float));
    candidate.history = makeBuffer(compute, "grain_contact_history",
        capacity * historyBytesPerGrain(contact_capacity));
    candidate.history_blocks = makeBuffer(compute, "grain_history_blocks",
        8 * capacity * sizeof(uint32_t));
    candidate.diagnostics = makeBuffer(compute, "grain_diagnostics",
        (kDiagnosticWords + (audio_enabled ? kGrainAudioWords * capacity : 0)) * sizeof(uint32_t));
    candidate.neighbour_list = makeBuffer(compute, "grain_neighbour_list",
        capacity * listBytesPerGrain(list_capacity));
    candidate.build_positions = makeBuffer(compute, "grain_list_build_positions",
        capacity * sizeof(Vec3));
    if (!particleBuffersValid(candidate)) {
        destroy(compute, {&candidate.positions, &candidate.velocities, &candidate.affines,
            &candidate.coupling, &candidate.bucket_counts, &candidate.bucket_slots, &candidate.mass, &candidate.ids,
            &candidate.scratch, &candidate.history, &candidate.history_blocks,
            &candidate.diagnostics, &candidate.neighbour_list, &candidate.build_positions});
        error = "grain GPU allocation failed";
        return false;
    }
    destroy(compute, {&runtime.positions, &runtime.velocities, &runtime.affines,
        &runtime.coupling, &runtime.bucket_counts, &runtime.bucket_slots, &runtime.mass,
        &runtime.ids, &runtime.scratch, &runtime.history, &runtime.history_blocks,
        &runtime.diagnostics, &runtime.neighbour_list, &runtime.build_positions});
    runtime.positions = candidate.positions;
    runtime.velocities = candidate.velocities;
    runtime.affines = candidate.affines;
    runtime.coupling = candidate.coupling;
    runtime.bucket_counts = candidate.bucket_counts;
    runtime.bucket_slots = candidate.bucket_slots;
    runtime.mass = candidate.mass;
    runtime.ids = candidate.ids;
    runtime.scratch = candidate.scratch;
    runtime.history = candidate.history;
    runtime.history_blocks = candidate.history_blocks;
    runtime.diagnostics = candidate.diagnostics;
    runtime.audio_telemetry_enabled = audio_enabled;
    runtime.neighbour_list = candidate.neighbour_list;
    runtime.build_positions = candidate.build_positions;
    runtime.buckets = candidate.buckets;
    runtime.capacity = capacity;
    runtime.neighbour_list_capacity = list_capacity;
    runtime.contact_history_capacity = contact_capacity;
    runtime.history_fresh = true;
    runtime.coupling_zero = false;
    return true;
}

bool ensureCollider(SimulationComputeContext& compute, MatterGrainGpuRuntime& runtime,
                    std::size_t triangles, std::string& error) {
    triangles = std::max(triangles, std::size_t{1});
    MatterGrainGpuRuntime candidate;
    candidate.triangles = makeBuffer(compute, "grain_flat_triangles", triangles * 6 * sizeof(Vec3));
    candidate.collider_nodes = makeBuffer(compute, "grain_collider_nodes",
        triangles * 2 * sizeof(MatterGrainBvhNode));
    candidate.collider_patches = makeBuffer(compute, "grain_collider_patches",
        triangles * sizeof(uint32_t));
    if (!colliderBuffersValid(candidate)) {
        destroy(compute, {&candidate.triangles, &candidate.collider_nodes,
            &candidate.collider_patches});
        error = "grain GPU allocation failed";
        return false;
    }
    destroy(compute, {&runtime.triangles, &runtime.collider_nodes, &runtime.collider_patches});
    runtime.triangles = candidate.triangles;
    runtime.collider_nodes = candidate.collider_nodes;
    runtime.collider_patches = candidate.collider_patches;
    runtime.triangle_capacity = triangles;
    runtime.collider_uploaded = false;
    return true;
}

} // namespace

void invalidateMatterGrainAfterReset(MatterGrainGpuRuntime& runtime) {
    runtime.last_sleeping_grains = 0;
    runtime.cfl_contact_hint = static_cast<uint32_t>(kMatterGrainContactBudget);
    runtime.cfl_damping_rate_hint = 0.0;
    runtime.last_cfl = {};
    runtime.history_fresh = true;
    runtime.coupling_zero = false;
    runtime.sleep_context_valid = false;
    runtime.published_ids.clear();
    runtime.history_block.clear();
    runtime.published_positions.clear();
    runtime.published_velocities.clear();
    runtime.published_affines.clear();
    runtime.published_masses.clear();
    runtime.collider_previous_vertices.clear();
    runtime.collider_previous_time = -1.0;
    runtime.collider_uploaded = false;
    runtime.collider_static_tree.reset();
    runtime.collider_objects.reset();
}

void releaseMatterGrainGpu(SimulationComputeContext& compute, MatterGrainGpuRuntime& r) {
    for (auto handle : r.bond_buffers) {
        if (handle.valid()) {
            compute.destroyBuffer(handle);
        }
    }
    destroy(compute, {&r.positions, &r.velocities, &r.affines, &r.coupling,
        &r.bucket_counts, &r.bucket_slots, &r.mass, &r.ids, &r.scratch, &r.history,
        &r.history_blocks, &r.diagnostics, &r.triangles, &r.collider_nodes,
        &r.collider_patches, &r.collider_instances, &r.neighbour_list, &r.build_positions});
    r = {};
}

bool stepMatterGrainGpu(FluidParticles& p, const Vec3& low, const Vec3& high,
    const MatterGrainParams& params, float dt, const Vec3& gravity,
    std::size_t budget_bytes, SimulationComputeContext& compute,
    MatterGrainGpuRuntime& runtime, const std::vector<SurfaceMeshTriangle>& triangles,
    const std::vector<MatterGrainCouplingInput>* coupling,
    std::vector<MatterGrainCouplingOutput>* drag_out,
    MatterGrainStepReport& report, std::string& error, const MatterGrainMotion* motion,
    MatterGrainMpmContact* mpm_contact, const MatterGrainCommonDriver* common_driver) {
    error.clear();
    runtime.last_contact_probe = {};
    report.collider_objects = 0;
    report.collider_blas_builds = 0;
    report.collider_raw_objects = 0;
    report.collider_refit_dispatches = 0;
    report.collider_upload_bytes = 0;
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) {
        return std::chrono::duration<float, std::milli>(Clock::now() - t).count();
    };
    const auto prepare_start = Clock::now();
    const auto count = p.size();
    auto checked = params;
    if (!patchMatterGrainParams(matterGrainParamsToJson(params), checked, error)) {
        return false;
    }
    if (count > kMaxGrains) {
        // Its own message: the shared one below never said which bound was hit,
        // and a held step with a valid-looking scene read as a frozen solver.
        error = "dry grain step holds at " + std::to_string(count) + " grains: the GPU "
            "kernels index at most " + std::to_string(kMaxGrains) + " (32-bit bucket "
            "slots). Lower Max Particles on the domain or emit fewer grains.";
        return false;
    }
    if (!count || triangles.size() > kMatterGrainMaxColliderFaces ||
        !std::isfinite(dt) || dt <= 0.0f || !finite(gravity) || !finite(low) || !finite(high) ||
        compute.backendType() != ComputeBackendType::VulkanCompute ||
        !compute.supportsDispatch() ||
        p.rest_mass_kg.size() != count || p.mass_fraction.size() != count ||
        p.pore_water_mass_kg.size() != count || p.affine.size() != count ||
        p.velocity.size() != count || p.constitutive_model.size() != count ||
        p.particle_id.size() != count || (coupling && coupling->size() != count) ||
        (motion && !motion->external_acceleration.empty() &&
         motion->external_acceleration.size() != count) ||
        (motion && !motion->triangle_velocity.empty() &&
         motion->triangle_velocity.size() != 3 * triangles.size())) {
        error = "dry grain requires Vulkan compute, at least 1 grain and consistent "
            "per-grain/per-face arrays";
        return false;
    }
    const uint32_t list_capacity = std::max(runtime.requested_list_capacity,
        matterGrainMaximumRadius(params) > params.radius_m ? 128u : kMatterGrainListCapacity);
    const uint32_t contact_capacity = std::max(runtime.requested_contact_capacity,
        matterGrainMaximumRadius(params) > params.radius_m ? 64u :
            static_cast<uint32_t>(kMatterGrainContactBudget));
    if (count * uint64_t(contact_capacity) * 7 > UINT32_MAX ||
        count * (uint64_t(list_capacity) + 1) > UINT32_MAX) {
        error = "grain neighbour list layout exceeds shader index width; reduce grain count "
            "or the physical size ratio";
        return false;
    }
    std::vector<float> masses(2 * count + 8);
    const auto wall = motion ? motion->domain_wall : DomainWallContact{};
    if (!validateDomainWallContact(wall, error)) {
        return false;
    }
    masses[2 * count + 4] = wall.friction;
    masses[2 * count + 5] = matterGrainDampingRatio(wall.restitution);
    masses[2 * count + 6] = wall.closed ? 1.0f : 0.0f;
    masses[2 * count + 7] = wall.adhesion_pa;
    masses[2 * count + 3] = static_cast<float>(contact_capacity);
    masses[2 * count + 2] = static_cast<float>(list_capacity);
    masses[2 * count] = params.represented_grain_radius_m;
    masses[2 * count + 1] = matterGrainMaximumRadius(params);
    const float maximum_radius = matterGrainMaximumRadius(params);
    std::vector<uint32_t> ids(count);
    float minimum_mass = std::numeric_limits<float>::max();
    double maximum_contact_rate = 0.0;
    float maximum_speed = 0.0f;
    if (mpm_contact) {
        maximum_speed = mpm_contact->maximumSpeed();
    }
    // Wet grains carry their held water (B6): it moves with the grain.
    double minimum_bridge_volume = std::numeric_limits<double>::infinity();
    double minimum_radius = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < count; ++i) {
        masses[count + i] = matterGrainRadius(params, p, i);
        minimum_radius = std::min(minimum_radius, double(masses[count + i]));
        const float water = p.pore_water_mass_kg[i];
        masses[i] = p.rest_mass_kg[i] * p.mass_fraction[i] + (params.wet_grains ? water : 0.0f);
        if (water > 0.0f) {
            // Smallest bridge: this grain against a dry one, (V + 0) / 12
            // (sim_matter_grain.glsl bridge()).
            minimum_bridge_volume = std::min(minimum_bridge_volume, double(water) / 1000.0 / 12.0);
        }
        if (p.constitutive_model[i] != static_cast<uint8_t>(MatterConstitutiveModel::Granular) ||
            isFrozenParticle(p, i) || !std::isfinite(water) || water < 0.0f ||
            (!params.wet_grains && water != 0.0f) ||
            !std::isfinite(masses[i]) || masses[i] < 1e-6f ||
            !finite(p.position[i]) || !finite(p.velocity[i]) ||
            !finite(p.affine[i].col0) || !finite(p.affine[i].col1) ||
            !finite(p.affine[i].col2)) {
            error = "dry grain candidate accepts explicit mobile dry granular carriers only";
            return false;
        }
        // History keys: 31-bit stable identity; the top bit marks supports.
        ids[i] = static_cast<uint32_t>(p.particle_id[i] & 0x7fffffffull);
        minimum_mass = std::min(minimum_mass, masses[i]);
        maximum_contact_rate = std::max(maximum_contact_rate, matterGrainContactRateBound(
            masses[count + i], maximum_radius, masses[i],
            double(params.stiffness_n_m) / params.radius_m));
        maximum_speed = std::max(maximum_speed, p.velocity[i].length());
    }
    // The shader forms no bridge below a fraction of the smaller grain's
    // volume, so no bridge is smaller than that floor at the smallest grain.
    if (std::isfinite(minimum_bridge_volume) && std::isfinite(minimum_radius)) {
        minimum_bridge_volume = std::max(minimum_bridge_volume,
            double(kMatterGrainBridgeMinVolumeFraction) * 4.18879020478639 *
                minimum_radius * minimum_radius * minimum_radius);
    }
    DemBondGpuFrame bonds(compute, runtime);
    if (!bonds.prepare(p, params, error)) {
        return false;
    }
    // Liquid coupling rows: {lump velocity, beta}, {buoyancy accel, lump mass},
    // {drag impulse accumulator}. Zero rows are an exact no-op in the shader,
    // and the shader writes a row only when it is coupled (beta and lump mass
    // > 0), so zeros already on the device stay zero: a dry frame after a dry
    // frame skips building and uploading 48 B per grain (62 MB at 1.3M). The
    // shared-clock path lets the GPU liquid coupling write the rows itself.
    const bool zero_rows = !params.wet_grains && !coupling && !common_driver &&
        !(motion && !motion->external_acceleration.empty());
    const bool grow_particles = !particleBuffersValid(runtime) || runtime.capacity < count ||
        runtime.neighbour_list_capacity != list_capacity ||
        runtime.contact_history_capacity != contact_capacity;
    // Zeros cover only the last published prefix, never a replacement buffer.
    const bool rows_resident = zero_rows && runtime.coupling_zero && !grow_particles &&
        !runtime.history_fresh && count <= runtime.published_ids.size();
    std::vector<float> coupling_rows(rows_resident ? 0 : count * 12, 0.0f);
    if (params.wet_grains) {
        // Bridge water volume rides in the free fourth component of row 2.
        for (std::size_t i = 0; i < count; ++i) {
            coupling_rows[12 * i + 11] = p.pore_water_mass_kg[i] / 1000.0f;
        }
    }
    if (coupling) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto& in = (*coupling)[i];
            if (!finite(in.lump_velocity) || !finite(in.buoyancy_acceleration) ||
                !std::isfinite(in.drag_coefficient) || in.drag_coefficient < 0.0f ||
                !std::isfinite(in.lump_mass_kg) || in.lump_mass_kg < 0.0f) {
                error = "grain liquid coupling input is not finite";
                return false;
            }
            float* row = &coupling_rows[12 * i];
            row[0] = in.lump_velocity.x;
            row[1] = in.lump_velocity.y;
            row[2] = in.lump_velocity.z;
            row[3] = in.lump_mass_kg > 0.0f ? in.drag_coefficient : 0.0f;
            row[4] = in.buoyancy_acceleration.x;
            row[5] = in.buoyancy_acceleration.y;
            row[6] = in.buoyancy_acceleration.z;
            row[7] = in.lump_mass_kg;
            maximum_speed = std::max(maximum_speed, in.lump_velocity.length());
        }
    }
    // Force fields ride in the acceleration row next to buoyancy (lift.xyz in
    // the shader): a constant acceleration over the frame, like gravity.
    if (motion && !motion->external_acceleration.empty()) {
        for (std::size_t i = 0; i < count; ++i) {
            const Vec3& a = motion->external_acceleration[i];
            if (!finite(a)) {
                error = "grain force-field acceleration is not finite";
                return false;
            }
            coupling_rows[12 * i + 4] += a.x;
            coupling_rows[12 * i + 5] += a.y;
            coupling_rows[12 * i + 6] += a.z;
            maximum_speed = std::max(maximum_speed, a.length() * dt);
        }
    }
    // A moving collider face approaches at its own speed: the travel bound
    // keeps it under 10% of a radius per substep relative to the grains too.
    const std::vector<Vec3>* triangle_velocity =
        motion && !motion->triangle_velocity.empty() ? &motion->triangle_velocity : nullptr;
    float collider_speed_max = 0.0f;
    if (triangle_velocity) {
        for (const auto& v : *triangle_velocity) {
            maximum_speed = std::max(maximum_speed, v.length());
            collider_speed_max = std::max(collider_speed_max, v.length());
        }
    }
    // Substep size. Every grain owns at most kMatterGrainContactBudget contact
    // springs (grain, wall and mesh patch); exceeding it refuses publication,
    // so the bounds below hold for any state that is published.
    //  stability: Gershgorin bound of the coupled spring-dashpot system,
    //             omega_max^2 <= 2 * Z * k_eff / m (pair sum, equal masses),
    //             aggregate damping rate Z*(2cn + 7cs)/m (7 = tangential
    //             1/m + r^2/I for both grains; cn = 2 zeta sqrt(k m), the
    //             largest per-contact normal damping, a wall contact);
    //             half the damped symplectic-Euler limit. Reported as
    //             "damping" when the dashpots shorten it (aggregate zeta > .1).
    //  accuracy:  `contact_resolution` substeps per binary collision,
    //             t_c = pi * sqrt(m_pair / k), m_pair = m/2.
    //  travel:    no grain moves more than 10% of its radius per substep
    //             (the liquid lump speed counts: drag can carry a grain there).
    // Liquid drag is integrated implicitly and adds no bound.
    // The tangential spring acts through 1/m + r^2/I = 3.5/m, hence 3.5 kt.
    // The rolling spring 2.25 mu_r^2 k R^2 on I = 0.4 m r^2 is stiffest
    // against a wall (R = r): 5.625 mu_r^2 k / m, hence 2.81 mu_r^2 k.
    // Contacts per grain the Gershgorin bound assumes. The normal dashpot is
    // proportional to the contact springs, so the aggregate damping ratio
    // grows with sqrt(contacts): assuming all 24 history slots full made the
    // normal dashpot set the substep (712 at 1.3M grains where 3 contacts were
    // measured). Equal spheres touch at most 12 neighbours (kissing number),
    // the suite's densest piles measured 8-10, so the bound uses last frame's
    // maximum + 4, never below 12. A standalone frame that measures more is
    // re-run below at the full budget; that re-run starts without contact
    // history, which the +4 margin keeps rare.
    // Coupled to the MPM/common clock the frame cannot be re-run (the other
    // owners have already advanced), and it used to assume all 24 slots for
    // that reason: 4-6x the 1-6 contacts measured in the 4-source scene
    // (2026-10-27), which set most of its 322 substeps. It now uses the same
    // measured hint; a frame that measures more is published, flagged
    // (cfl_contacts_exceeded) and sizes the next frame. The bound is half the
    // damped symplectic-Euler limit, so one frame past the assumption stays
    // inside the true limit for up to 2x the assumed contacts.
    // The grain step always receives the MPM contact object; only an ACTIVE
    // one (MPM parcels in reach) advances state a re-run would apply twice.
    const bool can_rerun = !(mpm_contact && mpm_contact->active()) && !common_driver;
    const uint32_t cfl_contacts = std::clamp(runtime.cfl_contact_hint, 12u, contact_capacity);
    const double budget = cfl_contacts;
    const double m = minimum_mass;
    // For every body i, all incident k_ij / m_i are bounded by this measured
    // maximum. Gershgorin then gives omega^2 <= 2 * contacts * max(k_ij/m_i).
    // The equivalent k,m below retain the existing accuracy/damping algebra,
    // without pairing the smallest grain mass with the largest stone's k.
    const double contact_k = maximum_contact_rate * m;
    const double mu_r = params.rolling_friction;
    // Wet: liquid bridge stiffness at contact, |dF/dS| = F0 * 2.1 sqrt(R/V),
    // F0 = 2 pi gamma cos(theta) R x scale (stiffest for the smallest bridge,
    // which the shader floors at kMatterGrainBridgeMinVolumeFraction).
    // Coarse graining keeps the bulk cohesive stress: a simulated grain of
    // radius R stands for (R/r)^2 real bridges of 2 pi gamma r each, so
    // scale = R/r (2026-10-21). The earlier (R/r)^2 kept the per-grain Bond
    // number instead, which makes the bulk R/r times too cohesive (a wet
    // 25 mm grain standing for 0.25 mm sand: walls 100x too tall).
    const float cohesion_scale = params.represented_grain_radius_m > 0.0f
        ? maximum_radius / params.represented_grain_radius_m : 1.0f;
    const double capillary = params.wet_grains ? 2.0 * 3.14159265358979 *
        params.surface_tension_n_m * std::cos(params.contact_angle_deg * 0.017453292519943295) *
        cohesion_scale : 0.0;
    const double bridge_stiffness = std::isfinite(minimum_bridge_volume)
        ? capillary * maximum_radius * 2.1 * std::sqrt(maximum_radius / minimum_bridge_volume)
        : 0.0;
    const double rolling_factor = maximum_radius > params.radius_m ? 5.625 : 2.8125;
    const double zeta = matterGrainDampingRatio(params.restitution);
    const double travel_dt = .1 * params.radius_m /
        std::max(double(maximum_speed) + double(gravity.length()) * dt, 1e-8);
    // The three bounds for contact springs scaled by `scale` (the bridge is
    // a capillary force law, not a spring the step can soften).
    using Bounds = DemContactTimeBounds;
    const DemContactTimeInput contact_time{
        m, contact_k, params.tangential_stiffness_ratio, mu_r, rolling_factor,
        bridge_stiffness, zeta, budget, double(params.contact_resolution)
    };
    DemContactTimeInput contact_time_measured = contact_time;
    contact_time_measured.measured_damping_rate_s = runtime.cfl_damping_rate_hint;
    const auto bounds_at = [&, contact_time = contact_time_measured](double scale) {
        return demExplicitContactTimeBounds(contact_time, scale);
    };
    const auto substeps_for = [&](double step) { return std::ceil(dt / step - 1e-9); };
    // The ping-pong must end in the bank 0 buffers: an even count, at most
    // the authored ceiling rounded down to even.
    const double max_steps = double(std::max(2, params.max_substeps - (params.max_substeps & 1)));
    Bounds bounds = bounds_at(1.0);
    const double requested = substeps_for(
        std::min({bounds.accuracy, bounds.stability, travel_dt}));
    auto& cfl = runtime.last_cfl;
    cfl = {};
    cfl.measured = true;
    cfl.minimum_mass_kg = m;
    cfl.contact_stiffness_n_m = contact_k;
    cfl.bridge_stiffness_n_m = bridge_stiffness;
    cfl.minimum_bridge_volume_m3 = std::isfinite(minimum_bridge_volume) ? minimum_bridge_volume : 0.0;
    cfl.travel_dt_s = travel_dt;
    cfl.contacts_assumed = cfl_contacts;
    cfl.measured_damping_rate_s = runtime.cfl_damping_rate_hint;
    cfl.requested_substeps = requested;
    cfl.max_substeps = static_cast<uint32_t>(params.max_substeps);
    // Over the ceiling: soften the contact springs until the STABILITY bound
    // fits, instead of holding the step. Industrial DEM does exactly this by
    // hand (Young's modulus lowered 100-1000x; bulk flow is insensitive to it,
    // the step grows as sqrt). Accuracy (collision resolution) and travel
    // (10% of a radius per substep) are accuracy bounds, not stability ones:
    // past the ceiling they are capped and reported, never held.
    // The scale is quantised to quarter octaves so a frame-to-frame wobble in
    // the lightest grain does not change the force law (and wake sleepers)
    // every frame. Below 1e-3 the overlaps would no longer be contacts.
    constexpr double kMinimumStiffnessScale = 1.0e-3;
    double scale = 1.0;
    if (!std::isfinite(requested) || substeps_for(bounds.stability) > max_steps) {
        const auto fits = [&](double s) { return substeps_for(bounds_at(s).stability) <= max_steps; };
        if (!fits(kMinimumStiffnessScale)) {
            const Bounds soft = bounds_at(kMinimumStiffnessScale);
            char text[400];
            std::snprintf(text, sizeof(text),
                "grain %s bound needs %.0f substeps per frame > max_substeps %d even with the "
                "contact springs softened %.0fx: the %s stiffness (%.0f N/m) sets it at radius "
                "%.4f m. %s",
                soft.stability_name, substeps_for(soft.stability), params.max_substeps,
                1.0 / kMinimumStiffnessScale, soft.source, soft.k_effective, params.radius_m,
                std::strcmp(soft.source, "bridge") == 0
                    ? "Liquid bridges on the wettest-but-smallest grains set it; raise the "
                      "substep limit."
                    : "Raise the substep limit.");
            error = text;
            cfl.effective_stiffness_n_m = soft.k_effective;
            cfl.effective_source = soft.source;
            cfl.aggregate_damping_ratio = soft.aggregate_zeta;
            cfl.accuracy_dt_s = soft.accuracy;
            cfl.stability_dt_s = soft.stability;
            cfl.stiffness_scale = float(kMinimumStiffnessScale);
            return false;
        }
        double low = kMinimumStiffnessScale, high = 1.0;  // fits(low), !fits(high)
        for (int i = 0; i < 40; ++i) {
            const double mid = std::sqrt(low * high);
            (fits(mid) ? low : high) = mid;
        }
        scale = std::max(kMinimumStiffnessScale,
            std::exp2(std::floor(4.0 * std::log2(low)) / 4.0));
        bounds = bounds_at(scale);
    }
    const std::array<std::pair<double, const char*>, 3> limits{{
        {bounds.accuracy, "accuracy"}, {bounds.stability, bounds.stability_name},
        {travel_dt, "travel"}}};
    const auto& limiting = *std::min_element(limits.begin(), limits.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });
    double needed = substeps_for(limiting.first);
    cfl.capped = needed > max_steps;
    needed = std::min(needed, max_steps);
    auto substeps = static_cast<uint32_t>(std::max(2.0, needed));
    substeps += substeps & 1u;
    bool bond_limited = false;
    double bond_stability_dt = bounds.stability;
    if (bonds.constrains_motion) {
        const double coupled_dt = 1.0 / std::hypot(1.0 / bonds.maximum_dt,
                                                   1.0 / bounds.stability);
        const double required = std::ceil(double(dt) / coupled_dt);
        bond_stability_dt = coupled_dt;
        cfl.requested_substeps = std::max(cfl.requested_substeps, required);
        if (!std::isfinite(required) || required > max_steps) {
            error = "DEM bonds: raise max_substeps; fracture stiffness is never softened";
            return false;
        }
        auto bond_steps = static_cast<uint32_t>(std::max(2.0, required));
        bond_steps += bond_steps & 1u;
        bond_limited = bond_steps > substeps;
        substeps = std::max(substeps, bond_steps);
    }
    std::string limiting_name = limiting.second;
    if (scale < 1.0) limiting_name += " (stiffness adapted)";
    if (cfl.capped) limiting_name += " (capped)";
    if (bond_limited) {
        limiting_name = "bond stability";
    }
    const double kt = params.tangential_stiffness_ratio * contact_k * scale;
    cfl.effective_stiffness_n_m = bounds.k_effective;
    cfl.effective_source = bond_limited ? "bonds + contact" : bounds.source;
    cfl.aggregate_damping_ratio = bounds.aggregate_zeta;
    cfl.accuracy_dt_s = bounds.accuracy;
    cfl.stability_dt_s = bond_stability_dt;
    cfl.stiffness_scale = static_cast<float>(scale);
    cfl.substeps = substeps;

    const bool grow_collider = !colliderBuffersValid(runtime) ||
        runtime.triangle_capacity < std::max(triangles.size(), std::size_t{1});
    const auto largest_particle_buffer = [list_capacity, contact_capacity](std::size_t grains) {
        return std::max({grains * historyBytesPerGrain(contact_capacity),
            grains * listBytesPerGrain(list_capacity),
            std::size_t{kMatterGrainBucketTables} * bucketsFor(grains) *
                kMatterGrainBucketCapacity * sizeof(uint32_t)});
    };
    std::size_t capacity = runtime.capacity < count || !particleBuffersValid(runtime)
        ? grownCapacity(runtime.capacity, count) : runtime.capacity;
    // Growth headroom must not be what breaks the device limit: 1.09M grains
    // fit a 2 GiB storage buffer, the 1.5x headroom on top of 1M did not, and
    // the step was held with room to spare. Trim toward count; count itself
    // is still checked below and reports the limit when it truly is hit.
    const std::size_t storage_limit = compute.caps().max_storage_buffer_bytes;
    while (grow_particles && storage_limit && capacity > count &&
           largest_particle_buffer(capacity) > storage_limit) {
        capacity = std::max(count, capacity - std::max<std::size_t>(capacity / 16, 1));
    }
    const std::size_t triangle_capacity = grow_collider
        ? std::max(triangles.size(), std::size_t{1}) : runtime.triangle_capacity;
    std::size_t working = particleBytes(capacity, params.audio_telemetry_enabled,
        list_capacity, contact_capacity) +
        colliderBytes(triangle_capacity) + bonds.working_bytes;
    if (grow_particles || grow_collider) {
        // Existing scratch remains allocated during transactional replacement.
        working += (grow_particles && runtime.capacity
            ? particleBytes(runtime.capacity, runtime.audio_telemetry_enabled,
                runtime.neighbour_list_capacity, runtime.contact_history_capacity) : 0) +
            (grow_collider && runtime.triangle_capacity
                ? colliderBytes(runtime.triangle_capacity) : 0);
    }
    const bool resize_audio = !grow_particles &&
        runtime.audio_telemetry_enabled != params.audio_telemetry_enabled;
    const auto diagnostic_words = kDiagnosticWords +
        (params.audio_telemetry_enabled ? kGrainAudioWords * capacity : 0);
    if (resize_audio) {
        // Include old+new diagnostic buffers in the transactional peak budget.
        working += (kDiagnosticWords + (runtime.audio_telemetry_enabled
            ? kGrainAudioWords * runtime.capacity : 0)) * sizeof(uint32_t);
    }
    const auto largest_buffer = std::max({largest_particle_buffer(capacity),
        diagnostic_words * sizeof(uint32_t),
        triangle_capacity * 2 * sizeof(MatterGrainBvhNode),
        triangle_capacity * 6 * sizeof(Vec3)});
    // Say which limit and by how much: the two used to share one message, and
    // a domain budget read as a device limit sends the user to the wrong fix.
    if (budget_bytes && working > budget_bytes) {
        char text[360];
        std::snprintf(text, sizeof(text),
            "grain buffers for %zu grains need %zu MiB%s; the domain resource budget leaves %zu MiB "
            "after the liquid lane. Raise Resource Budget (MiB) on the domain (or turn Enforce off), "
            "or emit fewer grains.",
            count, working / (1024 * 1024),
            (grow_particles || grow_collider) ? " while growing (old + new buffers)" : "",
            budget_bytes / (1024 * 1024));
        error = text;
        return false;
    }
    if (compute.caps().max_storage_buffer_bytes &&
        largest_buffer > compute.caps().max_storage_buffer_bytes) {
        error = "grain buffer of " + std::to_string(largest_buffer / (1024 * 1024)) +
            " MiB for " + std::to_string(count) + " grains exceeds the device storage-buffer "
            "limit of " + std::to_string(compute.caps().max_storage_buffer_bytes / (1024 * 1024)) +
            " MiB (contact history is " + std::to_string(historyBytesPerGrain(contact_capacity)) +
            " B per grain in one buffer)";
        return false;
    }
    // Optional storage for the object path. Preserve the flat solver when the
    // extra allocation would exceed the device limit or the domain budget.
    const auto instance_bytes = grainInstanceBytes(triangles.size(), motion);
    const bool use_objects = instance_bytes && (!storage_limit || instance_bytes <= storage_limit)
        && (!budget_bytes || instance_bytes <= budget_bytes - working);
    if (use_objects) {
        working += instance_bytes;
        report.collider_objects = static_cast<uint32_t>(motion->collider_starts.size());
    }
    auto fingerprint = matterGrainColliderFingerprint(triangles, triangle_velocity);
    if (use_objects) {
        for (auto start : motion->collider_starts) {
            fingerprint = (fingerprint ^ start) * 1099511628211ull;
        }
        for (const auto& key : motion->collider_keys) {
            for (unsigned char ch : key) {
                fingerprint = (fingerprint ^ ch) * 1099511628211ull;
            }
            fingerprint *= 1099511628211ull;
        }
    }
    if (triangle_velocity) {
        // Swept bounds also depend on dt when positions and speeds are unchanged.
        uint32_t bits = 0;
        std::memcpy(&bits, &dt, sizeof(bits));
        fingerprint = (fingerprint ^ bits) * 1099511628211ull;
    }
    const bool refresh_collider = grow_collider || !runtime.collider_uploaded ||
        use_objects != static_cast<bool>(runtime.collider_objects) ||
        runtime.collider_fingerprint != fingerprint;
    MatterGrainColliderUpdate update;
    const bool same_layout = !grow_collider && runtime.collider_uploaded &&
        runtime.collider_velocity_offset == 9ull * triangles.size();
    if (refresh_collider && !use_objects &&
        !prepareMatterGrainColliders(triangles, triangle_velocity, dt,
            same_layout ? runtime.collider_static_tree : nullptr, update, error)) {
        return false;
    }
    if (runtime.collider_instances.valid() &&
        (!use_objects || runtime.collider_instance_bytes != instance_bytes)) {
        destroy(compute, {&runtime.collider_instances});
        runtime.collider_instance_bytes = 0;
        runtime.collider_uploaded = false;
    }
    if ((grow_particles && !ensureParticles(compute, runtime, capacity,
            params.audio_telemetry_enabled, list_capacity, contact_capacity, error)) ||
        (grow_collider && !ensureCollider(compute, runtime, triangle_capacity, error))) {
        return false;
    }
    if (resize_audio) {
        auto diagnostics = makeBuffer(compute, "grain_diagnostics",
                                      diagnostic_words * sizeof(uint32_t));
        if (!diagnostics.valid()) {
            error = "grain audio diagnostics allocation failed";
            return false;
        }
        compute.destroyBuffer(runtime.diagnostics);
        runtime.diagnostics = diagnostics;
        runtime.audio_telemetry_enabled = params.audio_telemetry_enabled;
    }
    std::vector<uint32_t> diagnostics(kDiagnosticWords +
        (params.audio_telemetry_enabled ? kGrainAudioWords * count : 0), 0u);
    const std::size_t diagnostic_bytes = diagnostics.size() * sizeof(uint32_t);
    report.audio_telemetry_enabled = params.audio_telemetry_enabled;
    report.diagnostics_readback_bytes = diagnostic_bytes;
    report.audio_readback_bytes = params.audio_telemetry_enabled
        ? kGrainAudioWords * count * sizeof(uint32_t) : 0;
    std::size_t collider_bytes = 0;
    if (refresh_collider && use_objects) {
        if (!runtime.collider_instances.valid()) {
            runtime.collider_instances = makeBuffer(compute, "grain_instances", instance_bytes);
            if (!runtime.collider_instances.valid()) {
                error = "DEM object geometry allocation failed";
                return false;
            }
            runtime.collider_instance_bytes = instance_bytes;
            runtime.collider_uploaded = false;
        }
        const float tolerance = std::min(1e-5f, static_cast<float>(minimum_radius * .0005));
        if (!updateGrainObjects(compute, runtime, triangles, *motion, dt, tolerance,
                report, error)) {
            return false;
        }
        collider_bytes = report.collider_upload_bytes;
        runtime.collider_fingerprint = fingerprint;
    } else if (refresh_collider) {
        runtime.collider_uploaded = false;
        runtime.collider_objects.reset();
        runtime.collider_static_tree.reset();
        const auto& collider = update.data;
        const std::size_t first_face = update.partial ? update.fixed->tree.source_faces.size() : 0;
        const std::size_t first_node = update.partial ? update.root.second : 0;
        const auto upload = [&](ComputeBufferHandle handle, const auto& values,
                                std::size_t offset) {
            const auto bytes = values.size() * sizeof(values[0]);
            collider_bytes += bytes;
            return !bytes || compute.uploadBuffer(handle, values.data(), bytes,
                offset * sizeof(values[0]));
        };
        // The static prefix in BOTH streams stays resident, including zero speeds.
        if ((update.partial && !compute.uploadBuffer(runtime.collider_nodes,
                &update.root, sizeof(update.root))) ||
            !upload(runtime.triangles, collider.vertices, 3 * first_face) ||
            !upload(runtime.triangles, collider.velocities, 3 * (triangles.size() + first_face)) ||
            !upload(runtime.collider_nodes, collider.nodes, first_node) ||
            !upload(runtime.collider_patches, collider.surface_patches, first_face)) {
            error = "grain flat BVH upload failed";
            return false;
        }
        if (update.partial) {
            collider_bytes += sizeof(update.root);
        }
        runtime.collider_static_tree = std::move(update.fixed);
        runtime.collider_velocity_offset = collider.velocities.empty()
            ? 0u : static_cast<uint32_t>(9 * triangles.size());
        runtime.collider_node_count = static_cast<uint32_t>(first_node + collider.nodes.size());
        runtime.collider_closed_faces = collider.closed_faces;
        runtime.collider_fingerprint = fingerprint;
        runtime.collider_uploaded = true;
    }
    struct alignas(16) Constants {
        uint32_t count, buckets, twisting_friction_bits, collider_nodes;
        float low[4];
        float high[4];
        float contact[4];
        float rolling[4];
        uint32_t substep, history_blocks, tangential_stiffness_bits, last_substep;
        float wet[4];  // hash cell size, capillary prefactor, rupture cap, velocity offset bits
        float sleep[4];  // recovery speed cap, sleep speed, wake-all bits, sleep time
    } constants{};
    // 128 B: the push-constant size every Vulkan device guarantees.
    static_assert(sizeof(Constants) == 128);
    static_assert(offsetof(Constants, rolling) == offsetof(Constants, low) +
                  12u * sizeof(uint32_t), "sleep context requires contiguous force vec4s");
    constants.count = static_cast<uint32_t>(count);
    constants.buckets = runtime.buckets;
    constants.collider_nodes = runtime.collider_node_count;
    std::memcpy(&constants.twisting_friction_bits, &params.twisting_friction, sizeof(float));
    const float tangential_stiffness = static_cast<float>(kt);
    std::memcpy(&constants.tangential_stiffness_bits, &tangential_stiffness, sizeof(float));
    for (int axis = 0; axis < 3; ++axis) {
        constants.low[axis] = axis == 0 ? low.x : axis == 1 ? low.y : low.z;
        constants.high[axis] = axis == 0 ? high.x : axis == 1 ? high.y : high.z;
    }
    constants.low[3] = params.radius_m;
    // Softened this frame when the stability bound did not fit (cfl.stiffness_scale).
    constants.high[3] = static_cast<float>(params.stiffness_n_m * scale);
    constants.contact[0] = dt / substeps;
    // Damping ratio; the shader scales it per contact by sqrt(k m_eff).
    constants.contact[1] = matterGrainDampingRatio(params.restitution);
    constants.contact[2] = params.sliding_damping_n_s_m;
    constants.contact[3] = params.friction;
    constants.rolling[0] = params.rolling_friction;
    constants.rolling[1] = gravity.x;
    constants.rolling[2] = gravity.y;
    constants.rolling[3] = gravity.z;
    // Map the incoming order onto the published one by identity. A moved
    // survivor means a foreign state (reset/scrub/restore/edit): drop all
    // history. Otherwise every survivor keeps its history block.
    std::string reset_reason = runtime.history_fresh
        ? (runtime.published_ids.empty() ? "first_step" : "allocation") : "";
    // A matching publication already has the correct history map in both
    // places. Check exact positions too: a host edit must still reset springs.
    const bool same_grains = !runtime.history_fresh &&
        runtime.history_block.size() == count && runtime.published_ids == p.particle_id &&
        runtime.published_positions.size() == count &&
        std::memcmp(runtime.published_positions.data(), p.position.data(),
            count * sizeof(Vec3)) == 0;
    std::vector<uint32_t> previous_index;
    bool remap = false;
    if (!same_grains && !runtime.history_fresh) {
        // A grain that kept its index needs no lookup; the index is built
        // only once one did not (cell re-sort, births, removals).
        MatterParticleIdIndex published;
        bool indexed = false;
        previous_index.assign(count, 0xffffffffu);
        for (std::size_t i = 0; i < count; ++i) {
            uint32_t found = i < runtime.published_ids.size() &&
                runtime.published_ids[i] == p.particle_id[i]
                ? static_cast<uint32_t>(i) : MatterParticleIdIndex::kMissing;
            if (found == MatterParticleIdIndex::kMissing) {
                if (!indexed) {
                    // Published ids are an identity set: the step refused otherwise.
                    published.build(runtime.published_ids);
                    indexed = true;
                }
                found = published.find(p.particle_id[i]);
            }
            if (found == MatterParticleIdIndex::kMissing) {
                continue;  // birth: starts without springs
            }
            const Vec3& was = runtime.published_positions[found];
            if (std::memcmp(&was, &p.position[i], sizeof(Vec3)) != 0) {
                runtime.history_fresh = true;
                reset_reason = "host_state_changed";
                break;
            }
            previous_index[i] = found;
            remap = remap || found != i;
        }
        remap = remap && !runtime.history_fresh;
    }
    // Grain -> history block. A reset puts grain i on block i; a newborn takes
    // a block no survivor holds (count <= capacity blocks, so one is free).
    // Either way the block starts FRESH: its old records belong to someone else.
    std::vector<uint32_t> blocks(same_grains ? 0 : count);
    bool blocks_changed = !same_grains;
    std::size_t survivors = same_grains ? count : 0;
    if (runtime.history_fresh) {
        for (std::size_t i = 0; i < count; ++i) {
            blocks[i] = static_cast<uint32_t>(i) | kFreshHistoryBlock;
        }
    } else if (!same_grains) {
        std::vector<uint8_t> held(runtime.capacity, 0);
        bool births = false;
        for (std::size_t i = 0; i < count; ++i) {
            if (previous_index[i] != 0xffffffffu) {
                blocks[i] = runtime.history_block[previous_index[i]];
                held[blocks[i]] = 1;
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            survivors += previous_index[i] != 0xffffffffu ? 1 : 0;
        }
        std::size_t next_free = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (previous_index[i] == 0xffffffffu) {
                while (held[next_free]) {
                    ++next_free;
                }
                held[next_free] = 1;
                blocks[i] = static_cast<uint32_t>(next_free) | kFreshHistoryBlock;
                births = true;
            }
        }
        // Same grains in the same order: the device map is already this one.
        blocks_changed = remap || births || count != runtime.history_block.size();
    }
    // With stable indexing a host kick or material edit invalidates only its
    // own buffer. A new layout always replaces every indexed state array.
    const bool velocity_resident = same_grains && runtime.published_velocities.size() == count &&
        std::memcmp(runtime.published_velocities.data(), p.velocity.data(),
            count * sizeof(Vec3)) == 0;
    const bool affine_resident = same_grains && runtime.published_affines.size() == count &&
        std::memcmp(runtime.published_affines.data(), p.affine.data(),
            count * sizeof(AffineC)) == 0;
    const bool mass_resident = same_grains && runtime.published_masses == masses;
    const bool resident = velocity_resident && affine_resident && mass_resident;
    // Keep the hash on the minimum-radius scale. The list builder expands
    // its cell search for each grain using the saved maximum radius.
    const float rupture_cap = params.wet_grains ? .5f * maximum_radius : 0.0f;
    // For fixed size this is the original Verlet cutoff. For mixed sizes,
    // pair cutoffs grow separately; the minimum-radius skin remains shared.
    constants.wet[0] = 2.0f * params.radius_m + rupture_cap +
        kMatterGrainListSkinRadii * params.radius_m;
    constants.wet[1] = static_cast<float>(capillary / cohesion_scale);
    constants.wet[2] = rupture_cap;
    // Float slot carrying the uint offset of the collider vertex velocities.
    std::memcpy(&constants.wet[3], &runtime.collider_velocity_offset, sizeof(uint32_t));
    // Owner/mask/rest-time/skipped-time words follow the grain -> block map.
    constants.history_blocks = static_cast<uint32_t>(runtime.capacity);
    // Sleeping grains (docs/dev/DEM_UYUYAN_TANELER.md). Off whenever something
    // can push a still grain that the step would not see: a moving collider
    // face, MPM contact impulses written between steps, the shared clock. A
    // removed grain may have been something's support: everyone wakes.
    // Adhesive tensile contacts need live force evaluation; compressive-only
    // sleeping support forecasts must not freeze a grain glued to a ceiling.
    const bool sleep_on = !bonds.constrains_motion && wall.adhesion_pa == 0.0f &&
        params.sleep && params.sleep_speed_m_s > 0.0f &&
        runtime.collider_velocity_offset == 0 && !common_driver &&
        !(mpm_contact && mpm_contact->active());
    // Numerical recovery budget for overconstrained contacts, scaled to the
    // scene's fall/rebound speeds. This is a stabilization policy, not a
    // physical upper bound on particle speed. The shader limits the complete
    // normal reaction; friction uses that limited normal load as well.
    {
        const double height = std::max(0.0, double(high.y) - double(low.y));
        const double fall = std::sqrt(2.0 * double(gravity.length()) * height);
        const double rebound = (1.0 + std::clamp(double(std::max(params.restitution, wall.restitution)), 0.0, 1.0)) *
            double(collider_speed_max);
        // Keep overlap recovery active in static, zero-gravity scenes too.
        const double recovery = double(maximum_radius) / double(dt);
        constants.sleep[0] = static_cast<float>(std::max({fall, rebound, recovery}));
        report.separation_speed_cap_m_s = constants.sleep[0];
    }
    constants.sleep[1] = sleep_on ? params.sleep_speed_m_s : 0.0f;
    constants.sleep[3] = params.sleep_time_s;
    // O(1) per domain: exactly compare the force law, domain
    // and sleep settings. Changing any of these invalidates a frozen balance.
    // low/high/contact/rolling are four contiguous vec4 in the push ABI.
    std::array<uint32_t, 28> sleep_context{};
    std::memcpy(sleep_context.data(), constants.low, 16u * sizeof(uint32_t));
    // An adaptive CFL step changes neither the support nor the force law.
    // Rest and skipped-history clocks both integrate the actual dt in seconds.
    sleep_context[8] = 0u;
    std::memcpy(sleep_context.data() + 16, constants.wet, 3u * sizeof(uint32_t));
    sleep_context[19] = constants.twisting_friction_bits;
    sleep_context[20] = constants.tangential_stiffness_bits;
    std::memcpy(sleep_context.data() + 21, constants.sleep, 2u * sizeof(uint32_t));
    std::memcpy(sleep_context.data() + 23, &constants.sleep[3], sizeof(uint32_t));
    std::memcpy(sleep_context.data() + 24, masses.data() + 2 * count + 4,
        4u * sizeof(uint32_t));
    const bool context_changed = !runtime.sleep_context_valid ||
        runtime.sleep_context != sleep_context ||
        runtime.sleep_collider_fingerprint != runtime.collider_fingerprint;
    const bool support_removed = !runtime.history_fresh &&
        survivors < runtime.published_ids.size();
    const uint32_t wake_all = context_changed || support_removed ? 1u : 0u;
    std::memcpy(&constants.sleep[2], &wake_all, sizeof(uint32_t));
    constants.last_substep = substeps - 1;
    const bool history_reset = runtime.history_fresh;
    const bool compact_sleep = params.compact_sleep_work && sleep_on &&
        wake_all == 0u && !history_reset &&
        static_cast<uint64_t>(runtime.last_sleeping_grains) * 4u >= count;
    diagnostics[45] = compact_sleep ? 1u : 0u;
    report.compact_sleep_work = compact_sleep;
    std::size_t upload_bytes = diagnostic_bytes + coupling_rows.size() * sizeof(float);
    // Unknown until this upload lands; set again below when it does.
    runtime.coupling_zero = false;
    const auto upload_start = Clock::now();
    compute.beginTransferBatch();
    // Reset the Verlet and swept-mesh caches even when bank 0 stays resident.
    diagnostics[12] = 1u;
    diagnostics[27] = params.contact_probe_enabled ? 1u : 0u;
    bool uploaded = compute.uploadBuffer(runtime.diagnostics, diagnostics.data(), diagnostic_bytes);
    if (!resident) {
        const auto upload_state = [&](ComputeBufferHandle buffer, const auto& values) {
            const auto bytes = values.size() * sizeof(values[0]);
            uploaded = compute.uploadBuffer(buffer, values.data(), bytes) && uploaded;
            upload_bytes += bytes;
        };
        if (!same_grains) {
            upload_state(runtime.ids, ids);
            upload_state(runtime.positions, p.position);
        }
        if (!mass_resident) {
            upload_state(runtime.mass, masses);
        }
        if (!velocity_resident) {
            upload_state(runtime.velocities, p.velocity);
        }
        if (!affine_resident) {
            upload_state(runtime.affines, p.affine);
        }
    }
    if (!rows_resident) {
        uploaded = compute.uploadBuffer(runtime.coupling, coupling_rows.data(),
            coupling_rows.size() * sizeof(float)) && uploaded;
    }
    if (blocks_changed) {
        uploaded = compute.uploadBuffer(runtime.history_blocks, blocks.data(),
            count * sizeof(uint32_t)) && uploaded;
        upload_bytes += count * sizeof(uint32_t);
    }
    uploaded = compute.endTransferBatch() && uploaded;
    if (!uploaded) {
        runtime.history_fresh = true;
        error = "grain state/mass/identity/coupling/history-map upload failed";
        return false;
    }
    runtime.coupling_zero = zero_rows;
    report.upload_ms = ms_since(upload_start);
    // Until this frame publishes, the device history may not match the host.
    runtime.history_fresh = true;
    const ComputeBufferHandle handles[] = {runtime.positions, runtime.velocities,
        runtime.affines, runtime.mass, runtime.ids, runtime.bucket_counts, runtime.bucket_slots,
        runtime.scratch, runtime.history, runtime.history_blocks, runtime.diagnostics,
        runtime.triangles, runtime.collider_nodes, runtime.collider_patches, runtime.coupling,
        runtime.neighbour_list, runtime.build_positions};
    constexpr std::size_t kGrainBindings = sizeof(handles) / sizeof(handles[0]);
    static_assert(kGrainBindings == 17);
    report.host_prepare_ms = ms_since(prepare_start);
    const auto gpu_start = Clock::now();
    // Only the plain DEM step owns every final spin here. Bonds can kick
    // after integration and compact sleep can skip the last writer.
    constexpr uint32_t spin_export_bit = 0x80000000u;
    const bool export_spin = !compact_sleep && !bonds.active && !common_driver &&
        !coupling && !params.wet_grains && !(mpm_contact && mpm_contact->active());
    int dispatched = 0;
    const auto dispatch_stage = [&](const char* kernel, uint32_t substep) {
        const bool integration = std::strcmp(kernel, "sim_matter_grain_step") == 0;
        if (integration && !bonds.before(runtime, substep, constants.contact[0], error)) {
            return false;
        }
        if (mpm_contact && std::strcmp(kernel, "sim_matter_grain_step") == 0 &&
            !mpm_contact->step(runtime, substep, error)) {
            return false;
        }
        ComputeDispatch command;
        command.kernel = kernel;
        command.buffers = handles;
        command.buffer_count = kGrainBindings;
        constants.substep = substep;
        constants.buckets = runtime.buckets;
        if (export_spin && integration && substep == constants.last_substep) {
            constants.buckets |= spin_export_bit;
        }
        command.constants = &constants;
        command.constants_size = sizeof(constants);
        // List clear: the bucket table. Hash, list build, step: one
        // invocation per grain.
        uint32_t threads = constants.count;
        if (std::strcmp(kernel, "sim_matter_grain_list_clear") == 0) {
            threads = kMatterGrainBucketTables * runtime.buckets;
        }
        setLinearGroups(command, threads);
        if (!compute.dispatch(command)) {
            error = std::string("grain stage failed: ") + kernel;
            return false;
        }
        ++dispatched;
        if (integration && !bonds.after(runtime, substep, constants.contact[0], error)) {
            return false;
        }
        if (integration) {
            dispatched += bonds.extraDispatchesPerStep();
        }
        return true;
    };
    const uint32_t planned_grain_substeps = substeps;
    if (common_driver) {
        report.working_set_bytes = working;
        if (!common_driver->run(substeps,
                [&](uint32_t index, uint32_t total, float step_dt, std::string&) {
                    substeps = total;
                    constants.contact[0] = step_dt;
                    constants.last_substep = total - 1;
                    return dispatchMatterGrainSubstep(index, dispatch_stage, compact_sleep);
                }, error)) {
            return false;
        }
        report.common_clock = true;
    } else if (!dispatchMatterGrainStages(substeps, dispatch_stage, compact_sleep)) {
        return false;
    }
    // Only the three device-owned arrays come back; the rest of the grain
    // state is untouched, so it is not copied (a full FluidParticles copy per
    // frame was most of the publication cost).
    std::vector<Vec3> new_position(count), new_velocity(count);
    std::vector<AffineC> new_affine(count);
    std::vector<Vec3> spin(export_spin ? count : 0);
    std::size_t angular_bytes = count * (export_spin ? sizeof(Vec3) : sizeof(AffineC));
    // Vulkan records the compute-to-transfer barrier before the first copy.
    // End the batch once to wait for both integration and the host mirror.
    // download_ms now includes outstanding compute, inside gpu_wait_ms.
    const auto download_start = Clock::now();
    compute.beginTransferBatch();
    bool ok = compute.downloadBuffer(runtime.positions, new_position.data(),
        count * sizeof(Vec3));
    ok = compute.downloadBuffer(runtime.velocities, new_velocity.data(),
        count * sizeof(Vec3)) && ok;
    if (export_spin) {
        ok = compute.downloadBuffer(runtime.bucket_slots, spin.data(), angular_bytes) && ok;
    } else {
        ok = compute.downloadBuffer(runtime.affines, new_affine.data(), angular_bytes) && ok;
    }
    ok = compute.downloadBuffer(runtime.diagnostics, diagnostics.data(), diagnostic_bytes) && ok;
    if (coupling && drag_out) {
        ok = compute.downloadBuffer(runtime.coupling, coupling_rows.data(),
            coupling_rows.size() * sizeof(float)) && ok;
    }
    ok = compute.endTransferBatch() && ok;
    const bool spin_ready = export_spin && (diagnostics[1] & spin_export_bit) != 0u;
    if (spin_ready) {
        diagnostics[1] &= ~spin_export_bit;
    } else if (ok && export_spin && diagnostics[1] == kMatterGrainShaderRevision) {
        // Older compatible shader: never interpret hash indices as spin.
        angular_bytes += count * sizeof(AffineC);
        compute.beginTransferBatch();
        ok = compute.downloadBuffer(runtime.affines, new_affine.data(), count * sizeof(AffineC));
        ok = compute.endTransferBatch() && ok;
    }
    const bool readback_ok = ok;
    report.gpu_wait_ms = ms_since(gpu_start);
    report.download_ms = ms_since(download_start);
    if (!readback_ok) {
        error = "grain GPU state/diagnostics readback failed";
        return false;
    }
    const auto publish_start = Clock::now();
    for (std::size_t i = 0; i < count && ok; ++i) {
        if (spin_ready) {
            // Reproduce store() exactly, including the sign of zero.
            const auto& w = spin[i];
            auto& a = new_affine[i];
            a.col0.y = w.z;
            a.col0.z = -w.y;
            a.col1.x = -w.z;
            a.col1.z = w.x;
            a.col2.x = w.y;
            a.col2.y = -w.x;
        }
        ok = finite(new_position[i]) && finite(new_velocity[i]) &&
            finite(new_affine[i].col0) && finite(new_affine[i].col1) &&
            finite(new_affine[i].col2);
    }
    if (readback_ok && diagnostics[1] != kMatterGrainShaderRevision) {
        error = "grain step shader revision mismatch; rebuild simulation shaders";
        return false;
    }
    const auto overflow = diagnostics[0];
    if (readback_ok && params.contact_probe_enabled && (overflow & 16u) == 0u) {
        auto& probe = runtime.last_contact_probe;
        probe.measured = true;
        probe.output_finite = ok;
        probe.overflow_bits = overflow;
        probe.first_bucket_overflow_substep = static_cast<int>(diagnostics[17]) - 1;
        probe.overflow_grain_index = diagnostics[18];
        probe.overflow_bucket_population = diagnostics[19];
        probe.overflow_cell_population = diagnostics[20];
        probe.peak_bucket_population = diagnostics[21];
        const auto read_float = [&](std::size_t word) {
            float value = 0.0f;
            std::memcpy(&value, &diagnostics[word], sizeof(value));
            return value;
        };
        probe.max_grain_overlap_fraction = read_float(22);
        probe.max_collider_overlap_fraction = read_float(23);
        probe.max_speed_m_s = read_float(24);
        probe.max_acceleration_m_s2 = read_float(25);
        probe.max_collider_contacts = diagnostics[26];
        std::copy_n(diagnostics.begin() + 28, probe.sleep_counters.size(),
            probe.sleep_counters.begin());
        probe.sleep_counter_overflow = diagnostics[44] != 0u;
        probe.sleep_probe_grains = static_cast<uint32_t>(count);
        report.contact_probe = probe;
    }
    if (overflow & 16u) {
        error = "grain sleep/audio metadata layout mismatch; use matching C++ and shaders";
        return false;
    }
    if (overflow & (32u | 64u | 128u | 256u | 512u)) {
        if ((overflow & 32u) != 0u) {
            error = "grain collider closest-point produced invalid state";
        } else if ((overflow & 512u) != 0u) {
            error = "grain collider contact normal produced invalid state";
        } else if ((overflow & 128u) != 0u) {
            error = "grain contact force/torque produced nonfinite state";
        } else if ((overflow & 256u) != 0u) {
            error = "grain integration produced nonfinite state";
        } else {
            error = "grain substep received nonfinite position/velocity/spin";
        }
        return false;
    }
    // The failed dispatch has not published host positions or reaction impulses.
    // Only the standalone DEM lane can replay safely: shared MPM/liquid clocks
    // have already advanced external owners and must refuse instead.
    if (ok && overflow == 8u && can_rerun && list_capacity < count) {
        runtime.requested_list_capacity = static_cast<uint32_t>(
            std::min<std::size_t>(count, std::size_t(list_capacity) * 2));
        const bool rerun = stepMatterGrainGpu(p, low, high, params, dt, gravity, budget_bytes,
            compute, runtime, triangles, coupling, drag_out, report, error, motion,
            mpm_contact, common_driver);
        ++report.neighbour_list_retries;
        return rerun;
    }
    if (ok && (overflow & 1u) != 0u && (overflow & ~9u) == 0u &&
        can_rerun && contact_capacity < 128u) {
        runtime.requested_contact_capacity = std::min(128u, contact_capacity * 2u);
        if ((overflow & 8u) != 0u) {
            runtime.requested_list_capacity = static_cast<uint32_t>(
                std::min<std::size_t>(count, std::size_t(list_capacity) * 2));
        }
        const bool rerun = stepMatterGrainGpu(p, low, high, params, dt, gravity, budget_bytes,
            compute, runtime, triangles, coupling, drag_out, report, error, motion,
            mpm_contact, common_driver);
        ++report.contact_history_retries;
        return rerun;
    }
    if (!ok || overflow) {
        error = (overflow & 4u) ? "grain neighbour bucket overflow (more than " +
                std::to_string(kMatterGrainBucketCapacity) + " grains hashed to one bucket); "
                "reduce packing or the physical size ratio" :
            (overflow & 2u) ? "grain collider BVH traversal stack exceeded (64)" :
            (overflow & 8u) ? "grain neighbour list full at the allocated capacity; "
                "reduce packing or the physical size ratio" :
            overflow ? "grain contacts exceed the allocated history capacity; "
                "reduce emitter packing, size ratio or stiffness overlap" :
            "grain publication rejected nonfinite position/velocity/affine state";
        return false;
    }
    if (!can_rerun && diagnostics[2] > cfl_contacts) {
        // Published anyway: the other owners have advanced (see cfl_contacts).
        report.cfl_contacts_exceeded = true;
    } else if (diagnostics[2] > cfl_contacts) {
        // More contacts than the bound assumed: those grains may have stepped
        // past their stability limit. Nothing is published; the host state is
        // untouched and history_fresh is already set, so the re-run uploads it
        // again using the measured maximum plus a margin, bounded by storage.
        runtime.cfl_contact_hint = std::min(contact_capacity, diagnostics[2] + 4u);
        const bool rerun = stepMatterGrainGpu(p, low, high, params, dt, gravity, budget_bytes,
            compute, runtime, triangles, coupling, drag_out, report, error, motion,
            mpm_contact, common_driver);
        report.cfl_budget_retry = true;
        if (rerun) {
            report.history_reset_reason = "cfl_contact_budget_retry";
        }
        return rerun;
    }
    if (coupling && drag_out) {
        drag_out->assign(count, {});
        for (std::size_t i = 0; i < count; ++i) {
            const float* row = &coupling_rows[12 * i + 8];
            (*drag_out)[i].drag_impulse = Vec3(row[0], row[1], row[2]);
            if (!finite((*drag_out)[i].drag_impulse)) {
                error = "grain liquid drag impulse is not finite";
                return false;
            }
        }
    }
    if (params.audio_telemetry_enabled) {
        reduceGrainAudioTelemetry(diagnostics, kDiagnosticWords, dt, report);
    } else {
        report.contact_damping_measured = false;
        report.friction_measured = false;
        report.rolling_measured = false;
        report.contact_damping_energy_j = 0;
        report.friction_energy_j = 0;
        report.rolling_energy_j = 0;
    }
    if (!bonds.readback(error) || !bonds.publish(p, error)) {
        return false;
    }
    p.position = std::move(new_position);
    p.velocity = std::move(new_velocity);
    p.affine = std::move(new_affine);
    p.advanceMaterialCoordinates();
    runtime.history_fresh = false;
    if (!same_grains) {
        runtime.published_ids = p.particle_id;
        runtime.history_block.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            runtime.history_block[i] = blocks[i] & ~kFreshHistoryBlock;
        }
    }
    runtime.published_positions = p.position;
    runtime.published_velocities = p.velocity;
    runtime.published_affines = p.affine;
    runtime.published_masses = std::move(masses);
    runtime.sleep_context = sleep_context;
    runtime.sleep_collider_fingerprint = runtime.collider_fingerprint;
    runtime.sleep_context_valid = true;
    report.substeps = static_cast<int>(substeps);
    report.closed_collider_faces = runtime.collider_closed_faces;
    report.dispatches = dispatched + report.collider_refit_dispatches;
    report.substep_dt = dt / substeps;
    // Shared clock: the DEM substeps are a multiple of the continuum ones.
    // Only when one DEM substep per continuum substep was more than the DEM
    // asked for did the continuum set the DEM step.
    report.limit = report.common_clock && report.dem_substeps_per_continuum <= 1 &&
        substeps > planned_grain_substeps ? "common CFL/travel" : limiting_name;
    runtime.last_cfl.substeps = substeps;
    report.cfl = runtime.last_cfl;
    report.max_contacts = diagnostics[2];
    report.cfl_contacts = cfl_contacts;
    report.cfl_stiffness_mass_rate_s2 = maximum_contact_rate;
    report.cfl_budget_retry = false;
    runtime.cfl_contact_hint = std::clamp(diagnostics[2] + 4u, 12u,
        contact_capacity);
    {
        float measured_rate = 0.0f;
        std::memcpy(&measured_rate, &diagnostics[47], sizeof(measured_rate));
        runtime.cfl_damping_rate_hint = std::isfinite(measured_rate) && measured_rate > 0.0f
            ? double(measured_rate) / std::sqrt(std::max(1e-6, double(runtime.last_cfl.stiffness_scale)))
            : 0.0;
    }
    report.sticking_contacts = diagnostics[3];
    report.contacts = diagnostics[4];
    report.liquid_bridges = diagnostics[5];
    report.collider_manifold_truncated = diagnostics[6];
    report.neighbour_candidates = diagnostics[7];
    report.grain_pairs = diagnostics[8];
    report.history_probes = diagnostics[9];
    report.contactless_grains = diagnostics[10];
    report.collider_nodes_visited = diagnostics[11];
    report.list_rebuilds = diagnostics[15];
    report.neighbour_list_capacity = list_capacity;
    report.contact_history_capacity = contact_capacity;
    report.sleeping_grains = diagnostics[16];
    runtime.last_sleeping_grains = diagnostics[16];
    report.history_reset = history_reset;
    report.history_reset_reason = reset_reason;
    report.history_remapped = remap;  // grain -> block map re-uploaded, no history copy
    report.state_resident = resident;
    report.collider_upload_bytes = collider_bytes;
    report.upload_bytes = upload_bytes + bonds.upload_bytes + collider_bytes;
    report.download_bytes = bonds.download_bytes + angular_bytes +
        count * 2 * sizeof(Vec3) + diagnostic_bytes +
        (coupling && drag_out ? coupling_rows.size() * sizeof(float) : 0);
    report.transfer_batches = 2 + (refresh_collider ? 1 : 0) + (bonds.active ? 2 : 0);
    if (export_spin && !spin_ready) {
        ++report.transfer_batches;
    }
    report.grains = count;
    report.working_set_bytes = working;
    report.host_publish_ms = ms_since(publish_start);
    return true;
}

} // namespace RayTrophiSim::Fluid
