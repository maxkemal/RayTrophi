#pragma once
/*
* RtApiParticle.h - rtapi facade, particle systems.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"
#include "Fluid/MixedGpuStageStats.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Particle systems (Faz 5.6b, implemented in RtApiParticle.cpp). Emitters,
// solver settings and live statistics for the discrete particle runtime.
//
// ⚠️ Particle COLLIDERS and grid domains are NOT here: they hang off the same
// ParticleSimulationSystem and are already scripted as `simulation collider` /
// fluid domain (RtApiFluid.cpp). Adding a second spelling of them would mean
// two facades mutating one runtime.
//
// Emitters are addressed by INDEX or by name; the index is the position in the
// runtime's emitter list and shifts when an earlier emitter is removed, exactly
// like the panel's list. Names are not uniqued by the runtime, so a name lookup
// returns the first match.
//
// Same one-write-function shape as force fields: read with getParticleEmitter(),
// modify, write back with updateParticleEmitter(); the bindings expose it as a
// kwargs/JSON patch. Not undoable (the panel edits the runtime directly).
//
// ★`burst_count` is one-shot but must NOT be zeroed to "consume" it — the
// runtime tracks that separately so the burst survives serialization and
// replays on rewind. A script that clears burst_count kills the effect on disk.
//
// ★★ Particle roadmap Phase 1: every per-system call takes a trailing
// ParticleSystemRef. Before it, all of them resolved to the ACTIVE system,
// which is the particle panel's selection focus -- so a script could only ever
// address the system created last, and what it edited depended on what a human
// had clicked. An empty ref keeps that default; an explicit ref never falls
// back to the active system, it fails.
//
// Emitters can also be addressed by their stable uid as "uid:<n>" (the uid is
// the saved timeline identity, see ParticleEmitterInfo::uid). Unlike the
// index it survives removal of an earlier emitter and a save/load round trip.
// ---------------------------------------------------------------------------
struct ParticleSystemRef {
    int id = -1;                  // ParticleSystemObject::id (stable); wins when >= 0
    std::string index_or_name;    // panel index or name, used when id < 0
    bool isDefault() const { return id < 0 && index_or_name.empty(); }
};

struct ParticleEmitterInfo {
    int index = -1;
    uint64_t uid = 0;        // stable, saved; address as "uid:<n>". Read-only.
    uint32_t system_id = 0;  // system the emitter was read from. Read-only.
    std::string name = "Particle Emitter";
    std::string source_mode = "point";  // point | object_origin | force_field_origin
    std::string spawn_mode = "center";  // center | object_aabb_surface | mesh_surface
    std::string source_name;            // object / force field the emitter binds to
    bool enabled = true;

    Vec3 point = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 local_offset;
    Vec3 direction = Vec3(0.0f, 1.0f, 0.0f);
    float surface_offset = 0.02f;

    float rate_per_second = 32.0f;
    int burst_count = 0;                // one-shot; see the note above
    float speed = 2.0f;
    float spread = 0.35f;
    float lifetime_seconds = 4.0f;
    float mass = 1.0f;

    // Look over life = the system's appearance profile with this id (see
    // ParticleAppearanceInfo). 0 on add creates a default profile for the
    // emitter; any other value must name a profile of the same system.
    uint32_t appearance_profile_id = 0;
    float size_jitter = 0.0f;           // +/- fraction applied to the profile size
    float angular_velocity = 0.0f;
    float angular_jitter = 0.0f;
    unsigned int seed = 1;

    // Object binding. When set, `point`/`local_offset`/`direction` are
    // parent-LOCAL and the emitter rides the object's full transform —
    // including motion produced by rigid-body physics.
    std::string parent_object;
    std::string velocity_space = "local"; // local|world
    float inherit_velocity = 1.0f;

    // Per-emitter particle -> gas deposit. Off by default, in which case the
    // system-wide rates apply. Fuel is what lets a flying particle IGNITE the
    // gas it passes through.
    bool  override_grid_deposit = false;
    float grid_density_deposit = 0.0f;
    float grid_temperature_deposit = 0.0f;
    float grid_fuel_deposit = 0.0f;
};

// Solver settings are per particle SYSTEM, not per emitter.
struct ParticlePhysicsInfo {
    std::string mode = "spark";        // spark | granular | fluid | gas
    std::string quality = "realtime";  // realtime | preview | offline
    // auto | gpu_required | cpu. gpu_required does not fall back: the step is
    // refused and particle.stats reports step_blocked + gpu_status.
    std::string execution_policy = "auto";
    float particle_radius = 0.04f;
    bool self_collision_enabled = false;
    int solver_iterations = 1;
    int max_neighbors_per_particle = 32;
    float viscosity = 0.0f;
    float cohesion = 0.0f;
    float pressure_stiffness = 0.0f;
    float rest_density = 1000.0f;
    float buoyancy = 0.0f;
    float gravity_scale = 1.0f;
    float vorticity = 0.0f;
    // Particle -> gas grid deposit, per second and per particle. This is what
    // makes debris CARRY fire and smoke instead of being a decorative overlay;
    // fuel deposit additionally needs the domain's Fuel channel + fire enabled.
    float grid_density_deposit = 0.0f;
    float grid_temperature_deposit = 0.0f;
    float grid_fuel_deposit = 0.0f;
    bool grid_deposit_fade_with_age = true;
    // Faz 2: drag relaxes toward the climate wind. Read-only report of what
    // that wind is right now (zero when not inheriting).
    bool inherit_atmosphere = true;
    Vec3 effective_air_wind = Vec3(0, 0, 0);
};

// Counts are read live from the runtime, so they are correct the instant an
// emitter is added. The timings are per-step measurements and stay zero until
// the simulation has actually stepped.
struct ParticleStatsInfo {
    uint32_t system_id = 0;   // which system these numbers describe
    int alive_count = 0;
    int capacity = 0;
    int emitter_count = 0;
    int collider_count = 0;
    int domain_count = 0;
    float total_ms = 0.0f;
    float emit_ms = 0.0f;
    float integrate_ms = 0.0f;
    float self_collision_ms = 0.0f;
    float grid_domain_ms = 0.0f;

    // ── Execution / transfer telemetry (particle roadmap Phase 0 / 1.5 B) ──
    // A system is either device resident for the whole step or runs the CPU
    // reference; the Phase 0 "partial GPU" force stage is gone, and the old
    // gpu_force_* / forces_on_gpu / force_* / mirror_* names went with it.
    std::string execution_policy = "auto";   // auto | gpu_required | cpu
    std::string compute_backend = "none";
    // Why the step ran where it did. "gpu_resident" is the only value meaning
    // the device ran it. Values: not_attempted, cpu_policy, no_compute_context,
    // backend_not_vulkan, no_dispatch_support, host_consumer_colliders,
    // host_consumer_self_collision, host_consumer_grid_domains,
    // buffers_not_ready, dispatch_failed, gpu_required_blocked, gpu_resident
    std::string gpu_status = "not_attempted";
    bool device_resident = false;
    bool step_blocked = false;
    std::string emit_backend = "cpu";             // spawn decisions stay on the CPU
    std::string forces_backend = "cpu";
    std::string integrate_backend = "cpu";        // lifetime + integration
    std::string scene_collision_backend = "off";  // off | cpu
    std::string self_collision_backend = "off";   // off | cpu
    float gpu_step_ms = 0.0f;   // host wall time of the resident step incl. transfers
    // Where position/velocity are authoritative: host | equal | device.
    std::string residency = "host";
    int resident_capacity = 0;      // device slots (power of two)
    uint32_t slot_records = 0;      // spawn/kill slot writes sent this step
    // Transfers of the resident step (the CPU path makes none). A healthy
    // resident step uploads slot records only and downloads nothing unless a
    // consumer asked for host state (then the download rides the step).
    uint64_t step_upload_bytes = 0;
    uint64_t step_download_bytes = 0;
    uint32_t step_dispatch_calls = 0;
    uint32_t step_synchronize_calls = 0;
    double step_upload_call_ms = 0.0;
    double step_download_call_ms = 0.0;
    double step_synchronize_ms = 0.0;
    // Host snapshots of device kinematics, CUMULATIVE since the runtime was
    // created: diff two reads. sync_count = a consumer paid its own
    // synchronisation; mirrored_steps = the download rode a step's fence.
    uint64_t snapshot_sync_count = 0;
    uint64_t snapshot_mirrored_steps = 0;
    uint64_t snapshot_download_bytes = 0;
    std::string snapshot_last_reason = "none";
    // A resident step only knows NaN/Inf when its state came home; otherwise
    // nonfinite_measured is false and the count means nothing.
    uint32_t nonfinite_particles = 0;
    bool nonfinite_measured = false;

    // Particle -> gas deposit, last step, counted per particle. Panel-only
    // until 2026-09-25, so "my particles do not feed the gas" could not be
    // measured from a script. Read in order:
    //   landed             reached at least one gas domain OF THIS SYSTEM
    //   dropped_no_domain  had a non-zero rate but was inside none of this
    //                      system's gas domains (a domain owned by another
    //                      particle system does not count -- deposit is
    //                      per-system)
    //   dropped_no_channel reached a domain with no Fuel channel
    // All three stay 0 when the deposit rates are 0: nothing was attempted.
    uint32_t grid_deposit_landed = 0;
    uint32_t grid_deposit_dropped_no_domain = 0;
    uint32_t grid_deposit_dropped_no_channel = 0;
};

// Bounded read of live particle state for CPU/GPU comparison and baselines.
// On a device-resident system this is an explicit host snapshot, counted in
// particle.stats snapshot_* (reason "state_sample").
struct ParticleStateSample {
    int alive_count = 0;
    int capacity = 0;
    int returned = 0;
    std::vector<int> indices;
    std::vector<Vec3> positions;
    std::vector<Vec3> velocities;
    std::vector<float> ages;
    // Aggregates over ALL alive particles, not only the returned slice, so a
    // whole-population comparison needs no full dump.
    Vec3 centroid = Vec3(0.0f);
    Vec3 mean_velocity = Vec3(0.0f);
    Vec3 bounds_min = Vec3(0.0f);
    Vec3 bounds_max = Vec3(0.0f);
    int nonfinite = 0;
};

struct FluidStepStats {
    RayTrophiSim::Fluid::MixedGpuStageStats mixed_stages;
    bool measured = false;
    uint64_t normalize_window_cells = 0;
    uint64_t full_grid_cells = 0;
    bool normalize_window_used = false;
    uint64_t pressure_window_cells = 0;
    bool pressure_window_used = false;
    bool transfer_sparse_used = false;
    bool flip_sparse_used = false;
    uint64_t transfer_sparse_active_tiles = 0;
    uint64_t transfer_sparse_allocated_tiles = 0;
    uint64_t transfer_sparse_resident_bytes = 0;
    std::string transfer_sparse_status;
    // Compact pages were the canonical device MAC velocity: no dense velocity
    // or FLIP bank existed (docs/dev/MATTER_SPARSE_S1_SIVI_GPU.md). Blocked: a
    // compact P2G failed, the lane runs dense until sparse is toggled.
    bool transfer_sparse_canonical = false;
    bool transfer_sparse_blocked = false;
    bool pressure_sparse_used = false;
    uint64_t pressure_sparse_active_tiles = 0;
    uint64_t pressure_sparse_allocated_tiles = 0;
    uint64_t pressure_sparse_resident_bytes = 0;
    bool viscosity_sparse_used = false;
    uint64_t viscosity_sparse_active_tiles = 0;
    uint64_t viscosity_sparse_allocated_tiles = 0;
    uint64_t viscosity_sparse_resident_bytes = 0;
    int viscosity_pcg_iterations = 0;
    float viscosity_pcg_relative_residual = 0.0f;
    int viscosity_pcg_unconverged = 0;
    bool occupancy_on_gpu = false;
    int resolution[3] = {0, 0, 0};
    std::size_t particle_count = 0;
    std::string gpu_status;
    bool p2g_on_gpu = false;
    bool pressure_on_gpu = false;
    bool g2p_on_gpu = false;
    bool density_on_gpu = false;
    bool collider_query_gpu = false;
    float collider_query_ms = 0.0f;
    std::string collider_query_error;
    // Parcels solid recovery teleported out of collider cells this frame, and
    // MPM parcels the true-surface push put back onto a collider instead.
    std::size_t recovered_solid_particles = 0;
    std::size_t mpm_surface_pushed_particles = 0;
    // MPM parcels resting this frame (gpu_status matter_asleep = the step slept).
    std::size_t mpm_resting_particles = 0;
    float total_ms = 0.0f;
    float p2g_ms = 0.0f;
    float pressure_ms = 0.0f;
    float g2p_ms = 0.0f;
    float advect_ms = 0.0f;
    float density_ms = 0.0f;
    uint64_t upload_bytes = 0;
    uint64_t download_bytes = 0;
    uint32_t upload_calls = 0;
    uint32_t download_calls = 0;
    uint32_t dispatch_calls = 0;
    uint32_t batch_end_calls = 0;
    uint32_t synchronize_calls = 0;
    uint32_t fence_waits = 0;
    double upload_call_ms = 0.0;
    double download_call_ms = 0.0;
    double dispatch_call_ms = 0.0;
    double batch_end_ms = 0.0;
    double synchronize_ms = 0.0;
};
Result getFluidStepStats(const std::string& domain_id_or_name, FluidStepStats& out);

// ★★★ THE GAS STEP'S STAGE BREAKDOWN, which existed only in the panel.
//
// The panel has printed these rows for a long time; a script could read the
// step TOTAL and nothing else. So "which stage got slower" was a question only
// a human with the panel open could answer, and every optimisation A/B in this
// area was run by pasting a screenshot. That is the panel-only failure this
// repo's first rule exists for, and it bit during the 2026-09-20 transfer-cost
// investigation.
//
// ★ All times are HOST WALL TIME measured around the call, so a GPU row
// includes whatever submit/fence the host waited on. That is the cost the frame
// actually pays; it is NOT isolated kernel time, and reading it as such will
// make a transfer-bound stage look compute-bound.
struct GasStepStats {
    bool  measured = false;      // ★ false = no step ran, NOT "zero milliseconds"
    int   resolution[3] = {0, 0, 0};
    std::size_t cell_count = 0;
    std::size_t active_density_cells = 0;
    std::size_t grid_memory_bytes = 0;

    // Occupancy at BLOCK granularity (the majorant grid's 8^3 blocks), which is
    // the number that decides what sparse dispatch can actually save. It is
    // always LESS flattering than active_density_cells: one live cell keeps its
    // whole block alive. Compare the two before converting any kernel.
    // -1 = not measured (no GPU path). 0 means the grid really is empty.
    int active_blocks = -1;
    int total_blocks = 0;

    float total_ms = 0.0f;
    float voxelize_ms = 0.0f;
    float inventory_advection_ms = 0.0f;
    std::string inventory_transport = "idle";
    uint64_t inventory_grid_upload_bytes = 0;
    uint64_t inventory_grid_download_bytes = 0;
    uint64_t inventory_snapshot_download_bytes = 0;
    uint64_t inventory_query_download_bytes = 0;
    bool inventory_step_held = false;
    std::string inventory_error;
    float analysis_ms = 0.0f;

    // Device stages, in execution order.
    float gpu_collider_source_ms = 0.0f;
    float gpu_msf_ms = 0.0f;
    float gpu_surface_exchange_ms = 0.0f;
    float gpu_source_upload_ms = 0.0f;
    float gpu_velocity_advect_ms = 0.0f;
    float gpu_scalar_advect_ms = 0.0f;
    float gpu_combustion_ms = 0.0f;
    float gpu_body_forces_ms = 0.0f;
    float gpu_dissipation_ms = 0.0f;
    float gpu_pressure_ms = 0.0f;
    float gpu_publish_ms = 0.0f;
    float gpu_majorant_ms = 0.0f;
    float gpu_host_sync_ms = 0.0f;
    float gpu_surface_dust_ms = 0.0f;
    float gpu_scalar_dissipate_ms = 0.0f;

    // Host operator chain that still had to run.
    float cpu_total_ms = 0.0f;
    float cpu_advect_velocity_ms = 0.0f;
    float cpu_advect_scalar_ms = 0.0f;
    float cpu_boundary_ms = 0.0f;
    float cpu_combustion_ms = 0.0f;
    float cpu_surface_dust_ms = 0.0f;
    float cpu_buoyancy_ms = 0.0f;
    float cpu_force_fields_ms = 0.0f;
    float cpu_vorticity_ms = 0.0f;
    float cpu_turbulence_ms = 0.0f;
    float cpu_dissipation_ms = 0.0f;
    float cpu_pressure_ms = 0.0f;

    // Field state, so a timing regression can be told apart from a heavier sim.
    float max_density = 0.0f;
    float max_temperature = 0.0f;
    float max_speed = 0.0f;
    float cfl = 0.0f;            // > 1: the semi-Lagrangian trace smears detail
    std::size_t burning_cells = 0;
    // The combustion pass (FG1). measured=false: fire off or no step. The air
    // temperature, not the field's virtual temperature, gates ignition, and
    // the oxygen left by the cell's vapour throttles the burn.
    bool combustion_measured = false;
    uint64_t combustion_burning_cells = 0;
    uint64_t combustion_inerted_cells = 0;       // oxygen below a full burn
    uint64_t combustion_steam_masked_cells = 0;  // hot only through steam's Tv
    float combustion_min_oxygen_fraction = -1.0f;  // -1: no hot fuel cell
    double combustion_burned_fuel = 0.0;           // fuel units this step
    std::size_t solid_cells = 0;
    std::size_t liquid_boundary_cells = 0;
    Vec3 liquid_boundary_mean_velocity;
};
Result getGasStepStats(const std::string& domain_id_or_name, GasStepStats& out);

// An unresolvable explicit `system` makes listParticleEmitters return empty;
// use the Result-returning form below when that must be told apart from "no
// emitters".
std::vector<ParticleEmitterInfo> listParticleEmitters(const ParticleSystemRef& system = {});
Result listParticleEmitters(const ParticleSystemRef& system, std::vector<ParticleEmitterInfo>& out);
Result getParticleEmitter(const std::string& index_or_name, ParticleEmitterInfo& out,
                          const ParticleSystemRef& system = {});
Result addParticleEmitter(const ParticleEmitterInfo& info, ParticleEmitterInfo& out,
                          const ParticleSystemRef& system = {});
Result removeParticleEmitter(const std::string& index_or_name,
                             const ParticleSystemRef& system = {});
Result updateParticleEmitter(const std::string& index_or_name, const ParticleEmitterInfo& info,
                             const ParticleSystemRef& system = {});
Result clearParticleEmitters(const ParticleSystemRef& system = {});

// Particle SYSTEMS, not particles.
struct ParticleSystemInfo {
    int index = -1;
    uint32_t id = 0;
    std::string name;
    bool active = false;          // panel selection focus; NOT a simulation gate
    bool enabled = true;
    bool visible = true;
    bool emitter_only = true;
    bool render_in_raytrace = false;
    int domain_count = 0;
    int flow_source_count = 0;
    int emitter_count = 0;
    int collider_count = 0;
    int appearance_profile_count = 0;
};
Result listParticleSystems(std::vector<ParticleSystemInfo>& out);
Result getParticleSystem(const ParticleSystemRef& system, ParticleSystemInfo& out);
Result addParticleSystem(const std::string& name, ParticleSystemInfo& out);
Result setParticleSystemEmitterOnly(const std::string& index_or_name,
                                    bool emitter_only);
// Writes name and visible from `info`; every other field is read-only here
// (emitter_only / render_in_raytrace live in the render settings; the
// billboard blend moved to appearance profiles in Phase 1.5). `enabled` is reported but not written: the runtime simulates
// only while enabled AND visible, the panel edits only `visible`, and a second
// switch with the same effect that only a script can flip would be a field the
// panel cannot show honestly. A duplicate name is refused: names are how
// scripts and the panel tell systems apart.
Result updateParticleSystem(const ParticleSystemRef& system, const ParticleSystemInfo& info);
// Removes ONE system with its emitters, colliders, domains and render state.
Result removeParticleSystem(const ParticleSystemRef& system);
// Moves the panel's selection focus. A value, so it crosses IPC (CLAUDE.md
// rule 1: the editor's state is scriptable, its draw calls are not).
Result setActiveParticleSystem(const ParticleSystemRef& system);
Result clearParticleSystems();

// Appearance profiles (particle roadmap Phase 1.5). A profile is the look of a
// particle over its life — colour ramp, opacity / size / emission curves over
// normalized age (0 = birth, 1 = death), piecewise linear — plus the billboard
// blend. Emitters reference one by `appearance_profile_id`; several emitters
// may share one. Every renderer reads the same baked 64-sample LUT.
struct ParticleCurveKeyInfo {
    float t = 0.0f;
    float value = 0.0f;
};
struct ParticleColorStopInfo {
    float t = 0.0f;
    Vec3 color = Vec3(1.0f, 1.0f, 1.0f);
};
struct ParticleAppearanceInfo {
    uint32_t id = 0;          // per system; read-only (0 on add = issue a new one)
    uint32_t system_id = 0;   // read-only
    std::string name = "Appearance";
    std::string blend = "additive";                // additive | alpha
    std::vector<ParticleColorStopInfo> color_ramp;  // colour >= 0 (HDR allowed)
    std::vector<ParticleCurveKeyInfo> opacity_curve;   // 0..1
    std::vector<ParticleCurveKeyInfo> size_curve;      // billboard width, metres
    std::vector<ParticleCurveKeyInfo> emission_curve;  // colour multiplier, >= 0
    std::vector<uint64_t> used_by_emitter_uids;        // read-only
};
Result listParticleAppearances(const ParticleSystemRef& system,
                               std::vector<ParticleAppearanceInfo>& out);
Result getParticleAppearance(uint32_t profile_id, ParticleAppearanceInfo& out,
                             const ParticleSystemRef& system = {});
Result addParticleAppearance(const ParticleAppearanceInfo& info, ParticleAppearanceInfo& out,
                             const ParticleSystemRef& system = {});
// Replaces every authored field of the profile (read-modify-write, like
// updateParticleEmitter). Validation happens before anything is written.
Result updateParticleAppearance(uint32_t profile_id, const ParticleAppearanceInfo& info,
                                const ParticleSystemRef& system = {});
// Refused while an emitter still references the profile.
Result removeParticleAppearance(uint32_t profile_id, const ParticleSystemRef& system = {});

// How a system's particles are drawn in the real render paths. Was panel-only
// until Phase 1, so no script could build a visible debris effect.
struct ParticleRenderMeshSourceInfo {
    std::string node_name;
    float weight = 1.0f;
    bool resolved = false;   // read-only: the node exists in the scene right now
};
struct ParticleRenderInfo {
    bool emitter_only = true;          // carrier-only: no billboards, no RT instances
    bool render_in_raytrace = true;
    std::string shape = "sphere";      // sphere | cube | tetra | quad | scene_meshes
    float size_multiplier = 1.0f;
    int sphere_subdivisions = 1;       // 0..3
    bool emissive = true;
    bool inherit_color_from_emitter = true;
    Vec3 base_color = Vec3(1.0f, 0.6f, 0.2f);
    float emission_strength = 6.0f;
    float roughness = 0.6f;
    // Only used when shape == scene_meshes. Writing refuses a node that does
    // not exist; reading reports a since-deleted node with resolved = false
    // instead of hiding it.
    std::vector<ParticleRenderMeshSourceInfo> mesh_sources;
};
Result getParticleRender(const ParticleSystemRef& system, ParticleRenderInfo& out);
Result updateParticleRender(const ParticleSystemRef& system, const ParticleRenderInfo& info);

// Create one of the authored production presets (the same recipes the particle
// panel's preset list installs), additively: existing systems are untouched.
//
// ★★★ This exists because a preset that can only be created by clicking is a
// preset nobody can CALIBRATE. Every nuclear/explosion recipe is twenty coupled
// numbers whose only honest test is "run it and measure the cloud", and that
// loop cannot close while its first step is a human pressing a button. See
// measureGasPlume below for the other half.
//
// `preset` is the lowercase slug: campfire | explosion | smoke | ground_burst |
// fireball | flamethrower | burning_fuel_spill | ignited_fuel_jet |
// nuclear.
Result addParticleSystemPreset(const std::string& preset, ParticleSystemInfo& out);

// Measured extent of a gas domain's live field — the instrument that makes a
// plume recipe testable without a human looking at it.
//
// ★★★ `measured` is NOT decoration. Every extent below reads 0 both when the
// domain is genuinely empty and when the field could not be sampled (no live
// runtime, GPU-resident data not read back, domain never stepped). Without this
// flag a script watching a cloud rise would read "height 0" and conclude the
// detonation failed — a plausible, completely wrong observation. Callers MUST
// check it before acting on any number here.
struct GasPlumeMeasurement {
    bool measured = false;
    // Cells whose density exceeds `threshold`, and the fraction of the domain
    // they occupy. A cloud that fills the box has outgrown its domain.
    uint64_t active_cells = 0;
    uint64_t total_cells = 0;
    float fill_fraction = 0.0f;
    // World-space AABB of those cells. Empty (min > max) when active_cells == 0.
    Vec3 bounds_min;
    Vec3 bounds_max;
    // Density-weighted centroid, and the plume's top as a HEIGHT ABOVE THE
    // DOMAIN FLOOR — the quantity stratification is authored against, so a test
    // can assert the cap landed where the recipe said it would.
    Vec3 centroid;
    float top_above_floor = 0.0f;
    float centroid_above_floor = 0.0f;
    // Widest horizontal extent, and the height at which it occurs. For a
    // mushroom these separate the cap from the stem: a plume whose widest slice
    // sits at its own top has NOT capped, it is still a rising column.
    float max_width = 0.0f;
    float max_width_height = 0.0f;
    // Peak and mean temperature over the active cells, in the solver's
    // normalized heat units. `peak_temperature` is what fire_max_temperature
    // clamps; `mean_temperature` is roughly the anomaly stratification balances.
    float peak_temperature = 0.0f;
    float mean_temperature = 0.0f;
    // ★ Whether the top of the plume is touching the domain lid. When true the
    // cap's shape is the BOX talking, not the stratification, and every other
    // number here is describing a clipped cloud.
    bool touching_ceiling = false;
    float threshold = 0.01f;
    // ── Projection pressure, reported so a CONDENSATION model can be decided
    //    on data instead of on assumption. ★ These are the incompressible
    //    projection's Lagrange multiplier, NOT pascals: there is no absolute
    //    pressure in this solver. What they are good for is the SHAPE of the
    //    field — whether the expansion front is followed by a region of
    //    genuinely lower pressure (a rarefaction), which is the thing a
    //    condensation disc would key off.
    //    `pressure_measured` is false when the channel is off or unsized; the
    //    values then read 0, which is not the same as "no pressure".
    bool  pressure_measured = false;
    float pressure_min = 0.0f;
    float pressure_max = 0.0f;
    float pressure_min_height = 0.0f;   // above the domain floor
};
Result measureGasPlume(const std::string& domain_id_or_name,
                       float density_threshold,
                       GasPlumeMeasurement& out);

// Distribution of a live gas field over cells above `threshold`, and the same
// cells pushed through the authored emission chain. Check the *_measured flags:
// a channel that was not computed reads 0, which is not a measured zero.
struct GasFieldPercentiles {
    float minimum = 0.0f, p1 = 0.0f, p5 = 0.0f, p25 = 0.0f, p50 = 0.0f;
    float p75 = 0.0f, p95 = 0.0f, p99 = 0.0f, maximum = 0.0f, mean = 0.0f;
};
struct GasFieldStats {
    bool measured = false;
    float threshold = 0.01f;
    uint64_t active_cells = 0;
    GasFieldPercentiles density;
    std::vector<uint64_t> density_histogram;
    bool flame_measured = false;
    uint64_t burning_cells = 0;                 // active cells with flame above 1e-3
    GasFieldPercentiles flame;                  // over those cells only
    bool temperature_measured = false;
    GasFieldPercentiles temperature_kelvin;
    std::vector<uint64_t> temperature_histogram;
    // Independent emission with a color ramp only: the chain has no other form
    // here. Excludes the flame field, which only live dense gas publishes.
    bool emission_measured = false;
    GasFieldPercentiles ramp_coordinate;
    std::vector<uint64_t> ramp_histogram;
    GasFieldPercentiles emission_luminance;     // before the radiance limit
    GasFieldPercentiles voxel_optical_depth;    // peak RGB, after soot burnout
    uint64_t emitting_cells = 0;
    uint64_t limited_cells = 0;                 // above the limiter's knee
};
Result measureGasFields(const std::string& domain, float density_threshold, int bins,
                        GasFieldStats& out);

// Fits the material's temperature range, and optionally its gamma, to the
// current field. Writes the material once; it does not follow later frames.
struct GasTemperatureFitRequest {
    float low_percentile = 1.0f;
    float high_percentile = 99.5f;
    float floor_kelvin = 800.0f;      // gas below this cannot glow
    float median_target = 0.5f;       // ramp coordinate the median lands on
    bool fit_gamma = true;
};
struct GasTemperatureFit {
    bool fitted = false;
    float temperature_min = 0.0f;
    float temperature_max = 0.0f;
    float temperature_gamma = 1.0f;
    float median_before_gamma = 0.0f;
    uint64_t cells = 0;
};
Result fitGasTemperatureRange(const std::string& domain, const GasTemperatureFitRequest& request,
                              GasTemperatureFit& out);

Result getParticlePhysics(ParticlePhysicsInfo& out, const ParticleSystemRef& system = {});
Result updateParticlePhysics(const ParticlePhysicsInfo& info,
                             const ParticleSystemRef& system = {});
Result getParticleStats(ParticleStatsInfo& out, const ParticleSystemRef& system = {});
// Alive particles in slot order, starting at the `offset`-th alive particle,
// every `stride`-th one, at most `max_count` (clamped to 4096).
Result getParticleStateSample(int max_count, int offset, int stride,
                              ParticleStateSample& out,
                              const ParticleSystemRef& system = {});

// Direct particle authoring / control. spawnParticle bypasses the emitters and
// injects one particle; stepParticleSimulation advances only the particle
// system (fluid/gas domains have their own step), and clearParticles drops the
// live particles while keeping emitters and settings.
Result spawnParticle(Vec3 position, Vec3 velocity, float lifetime_seconds, float mass,
                     float size, int& out_index, const ParticleSystemRef& system = {});
Result clearParticles(const ParticleSystemRef& system = {});
Result stepParticleSimulation(float dt = 0.0166667f, const ParticleSystemRef& system = {});

} // namespace rtapi
