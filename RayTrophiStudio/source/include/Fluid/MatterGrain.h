#pragma once

#include "Fluid/DomainWallContact.h"

#include "../SimulationCompute.h"
#include "../Vec3.h"
#include "MatterConstitutive.h"
#include "FluidParticles.h"
#include <json.hpp>
#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace RayTrophiSim {
struct SimulationGridDomainDesc;
struct SimulationGridDomainState;
struct SimulationGridDomainComputeBuffers;
struct ParticleColliderDesc;
struct SurfaceMeshTriangle;
struct SubstanceProfile;
struct SimulationFlowSourceDesc;
class ParticleSimulationSystem;
namespace Fluid {
class FluidParticles;
class MatterGrainMpmContact;
struct APICSolverParams;
struct MatterGrainCommonDriver;
struct MatterGrainStaticTree;
struct MatterGrainObjectCache;

// Opt-in dry DEM candidate. Physical radius is independent of render detail.
struct MatterGrainParams {
    // Opt-in GPU contact/overflow investigation; no change to the force law.
    bool contact_probe_enabled = false;
    // Group active/audit grains into a compact GPU work list on settled piles.
    bool compact_sleep_work = true;
    // Transient solver gate derived from AudioService's saved opt-in policy.
    // Not a material property; never implicitly enabled by a sound binding.
    bool audio_telemetry_enabled = false;
    // `enabled` and the material below (restitution, friction, rolling and
    // twisting friction, tangential ratio, packing, wet grains, water capacity,
    // absorption, drying, surface tension, contact angle, real radius) are
    // DERIVED every step from the domain's DEM substance (matterGrainOwnership,
    // applyMatterGrainSubstance). Authored here: radius, stiffness scale,
    // numerics, coupling and sleep (docs/dev/MADDE_UI_TEK_OTORITE.md).
    bool enabled = false;
    float radius_m = 0.025f;
    // Zero max preserves legacy fixed size. Otherwise radius_m is the minimum.
    float radius_max_m = 0.0f;
    std::string size_distribution = "uniform";
    int size_seed = 1337;
    float large_grain_fraction = 0.1f; // number fraction in the bimodal mixture

    // Contact stiffness follows the radius (k ~ r keeps the impact overlap
    // fraction): stiffness_n_m = stiffness_scale * kMatterGrainStiffnessPerRadius
    // * radius_m, recomputed whenever either changes. Scale 1 = 2e4 N/m at 25 mm.
    float stiffness_scale = 1.0f;
    float stiffness_n_m = 20000.0f;
    // Coefficient of restitution of a normal impact, 0.01..1 (a measurable
    // material property; sand ~.5, glass beads ~.9). The step derives the
    // damping ratio zeta = -ln e / sqrt(pi^2 + ln^2 e) and gives every
    // contact c = 2 zeta sqrt(k m_eff) with its own effective mass, so a
    // grain-grain and a grain-wall impact rebound alike. Replaces the old
    // per-domain normal damping in N s/m (loaded scenes are converted).
    float restitution = 0.5f;
    float sliding_damping_n_s_m = 4.0f;
    float friction = 0.5f;
    float rolling_friction = 0.02f;
    float twisting_friction = 0.0f;
    // Cundall-Strack tangential spring as a fraction of normal stiffness.
    // 2/7 matches the tangential and normal contact periods of a solid
    // sphere; 0 is the old kinetic-only (viscous Coulomb) sliding.
    float tangential_stiffness_ratio = 2.0f / 7.0f;
    // Substeps per binary collision duration (accuracy, not stability).
    int contact_resolution = 24;
    // Grain mass = substance bulk density / packing_fraction * sphere volume,
    // so a packed bed of grains reproduces the substance's bulk density.
    float packing_fraction = 0.6f;
    // Two-way liquid coupling when fluid carriers share the domain: implicit
    // pairwise drag (Di Felice voidage law) + Archimedes buoyancy, with the
    // equal and opposite impulse returned to the liquid parcels. Off = grains
    // and liquid pass through each other (A/B and diagnosis only).
    bool fluid_coupling = true;
    // Drag viscosity is the liquid's own: substance liquid_kinematic_viscosity
    // x liquid_density of the parcels around each grain (no second field).
    // B5: the liquid's projection sees the grains' volume (pore-fraction face
    // weights, grain velocity on the closed part) and grains take the
    // solver's pressure gradient instead of hydrostatic buoyancy. Needs
    // fluid_coupling. Off = B3 behaviour (pile is drag-only to the liquid).
    bool volume_exclusion = true;
    // B6 wet grains. Water a grain holds lives in the canonical
    // pore_water_mass_kg sidecar (one owner, the ledger counts it once) and
    // is absorbed from liquid parcels in the grain's cells, momentum-exact.
    // Wet grains pull on each other through pendular liquid bridges.
    bool wet_grains = false;
    float water_capacity_fraction = 0.05f;  // of the sphere volume
    float absorption_rate_per_s = 4.0f;     // of the free capacity, when submerged
    float drying_rate_per_s = 0.0f;         // of the held water; leaves the domain
    float surface_tension_n_m = 0.072f;
    float contact_angle_deg = 20.0f;
    // Real grain radius one simulated grain stands for (0 = radius_m). A
    // coarse grain keeps the real Bond number: bridge force x (radius_m / it)^2.
    float represented_grain_radius_m = 0.0f;
    int max_substeps = 512;
    // Sleeping grains (docs/dev/DEM_UYUYAN_TANELER.md): a grain slower than
    // sleep_speed_m_s (translation, and spin x radius) for sleep_time_s stops
    // computing contacts between periodic audits. Sleep also requires balanced
    // residual force/torque; contact/bridge disturbances wake connected grains.
    // Absolute units: the threshold is a property of the motion, not of the
    // solver settings. Never with moving colliders, MPM contact, the shared
    // clock, liquid coupling or a force field on the grain.
    bool sleep = true;
    float sleep_speed_m_s = 0.002f;
    float sleep_time_s = 0.2f;
};

// Radius is a deterministic function of stable carrier identity and saved,
// birth-locked domain settings. Reordering/cache replay never resamples it.
uint64_t matterGrainSizeSignature(const MatterGrainParams& params);
float matterGrainMaximumRadius(const MatterGrainParams& params);
// Upper bound on one body's incident normal stiffness / its own inertial mass.
// Pair stiffness uses 2*ri*rj/(ri+rj); a wall uses ri. No mixed fictitious body.
double matterGrainContactRateBound(double radius, double maximum_radius,
    double inertial_mass, double stiffness_per_radius);
float matterGrainRadius(const MatterGrainParams& params, uint64_t identity);
float matterGrainRadius(const MatterGrainParams& params,
    const FluidParticles& particles, std::size_t index);
MatterGrainParams matterGrainParticleParams(const MatterGrainParams& params,
    const FluidParticles& particles, std::size_t index);

// Host CFL and GLSL history slots share this budget (sim_matter_grain.glsl).
inline constexpr int kMatterGrainContactBudget = 24;
// 17: 2-D dispatch index, 18: cost counters, 19: Verlet neighbour list,
// 20: single-bank in-place contact history in host-assigned blocks,
// 21: sleeping grains (rest counter per block, 128 B push constants),
// 22: sleep audits/force balance, bridge wake and atomic rest-word commit.
// 27: optional audio diagnostics tail; header-only buffers are valid when opted out.
// 28: per-identity physical radii in the mass-buffer tail, variable-size pair contacts.
// 29: runtime-sized Verlet lists; mixed sizes start wider and dry overflows retry.
// 30: runtime-sized contact history with four mask words and matching CFL bounds.
// 31: neighbour hash buckets hold 32 grains (contact-born dense seed).
// 32: no liquid bridge below kMatterGrainBridgeMinVolumeFraction.
// 39: closed collider shells are one-sided (patch bits 30/31, see below).
// 40: bound the aggregate normal contact impulse using sleep.x.
// 41: shared domain-wall surface in the four extra mass-buffer metadata words.
// 42: domain adhesion in metadata word 7; tensile wall contact and wake policy.
inline constexpr uint32_t kMatterGrainShaderRevision = 43;
// Smallest pendular bridge, as a fraction of the smaller grain's volume
// (BRIDGE_MIN_VOLUME_FRACTION in sim_matter_grain.glsl; the host CFL uses the
// same floor). Less water than this is an adsorbed film, not a bridge:
// capillary cohesion of wet sand sets in near 0.1 % liquid by volume, which
// over ~6 bridges per grain is ~1e-4 of a grain per bridge. A volume fraction
// is scale-free, so it holds for coarse-grained grains as well. Without it the
// bridge stiffness F0 2.1 sqrt(R/V) grew without bound as V -> 0: the first
// milligrams of water on a newly wetted grain set the substep of the whole
// shared clock (322 -> 554 substeps per frame, 2026-10-27).
inline constexpr float kMatterGrainBridgeMinVolumeFraction = 1.0e-4f;

// What set this frame's grain substep (stepMatterGrainGpu). Written before the
// step decides, so a held frame reports it too (the runtime keeps a copy that
// survives the held step's stats reset).
struct MatterGrainCflTerms {
    bool measured = false;
    double minimum_mass_kg = 0.0;          // lightest grain (with its pore water)
    double contact_stiffness_n_m = 0.0;    // k at the lightest grain, before scaling
    double bridge_stiffness_n_m = 0.0;     // 0 = dry frame
    double minimum_bridge_volume_m3 = 0.0; // smallest bridge the step can form; 0 = dry
    double effective_stiffness_n_m = 0.0;  // max of the four below, after scaling
    std::string effective_source;          // contact | tangential | rolling | bridge
    double aggregate_damping_ratio = 0.0;
    // Device-measured damping rate the bound used (stiffness scale 1); 0 = the
    // collinear full-budget assumption.
    double measured_damping_rate_s = 0.0;
    double accuracy_dt_s = 0.0;
    double stability_dt_s = 0.0;
    double travel_dt_s = 0.0;
    uint32_t contacts_assumed = 0;
    // Substeps the unscaled force law asked for, and what ran.
    double requested_substeps = 0.0;
    uint32_t substeps = 0;
    uint32_t max_substeps = 0;
    // < 1: the contact springs were softened this frame so the stability
    // bound fits max_substeps (instead of holding the step).
    float stiffness_scale = 1.0f;
    // accuracy / travel asked for more than max_substeps and were capped.
    bool capped = false;
};
// Neighbour hash: one table of fixed-capacity buckets, filled only when the
// neighbour lists are rebuilt (docs/dev/DEM_VERLET_LISTESI.md).
// ★ 32, not 16: the hash cell is 2r + rupture cap + skin = 3r when wet, and
// a contact-born dense seed (packing 0.65, lattice step 1.474r) puts up to
// ~14 centres in one cell at the worst alignment -- legitimate occupancy.
// With 16 a single hash collision overflowed and held the step mid-air
// (50k damp Sand grains, 2026-10-23). Index width: 2^26 buckets x 32 =
// 2^31 slots, still 32-bit (static_assert in MatterGrainGpu.cpp).
inline constexpr uint32_t kMatterGrainBucketCapacity = 32;
inline constexpr uint32_t kMatterGrainBucketTables = 1;
// Per-grain Verlet list: neighbours within 2r + bridge rupture cap + skin,
// rebuilt once any grain has moved skin/2 since the last build. More
// neighbours than the capacity refuse publication (diagnostics bit 8).
inline constexpr uint32_t kMatterGrainListCapacity = 32;
inline constexpr float kMatterGrainListSkinRadii = 0.5f;
// Grains are re-sorted by cell only when the population changed or more than
// this fraction of neighbours in the array are out of cell order. Each re-sort
// re-uploads the whole state (88 MB at 1.3M grains); a settled pile keeps its
// order and stays resident on the device.
inline constexpr float kMatterGrainResortDisorder = 0.02f;
// Collider faces: index width only, not a tuning budget. Contact history keys
// carry the surface patch id (a face index) in 30 bits (PATCH_KEY in
// sim_matter_grain.glsl). Device memory (storage-buffer limit) binds first and
// reports itself; there is no face decimation, so the mesh is used as given.
inline constexpr std::size_t kMatterGrainMaxColliderFaces = std::size_t{1} << 30;
// Bits above the patch id in the patch buffer (PATCH_CLOSED / PATCH_INWARD in
// sim_matter_grain.glsl). Closed: the face bounds a solid shell, so a grain
// whose centre is behind it is pushed OUT with depth r + d. Inward: the
// shell's winding points in; the shader flips the face normal.
inline constexpr uint32_t kMatterGrainPatchClosed = 1u << 30;
inline constexpr uint32_t kMatterGrainPatchInward = 1u << 31;

inline constexpr float kMatterGrainStiffnessPerRadius = 8.0e5f;  // N/m per m of radius
bool patchMatterGrainParams(const nlohmann::json& patch, MatterGrainParams& params,
                           std::string& error);
// Copies the DEM substance's grain material (and the liquid's surface tension)
// into the domain's grain solver params; `wet` is the derived wet_grains.
void applyMatterGrainSubstance(MatterGrainParams& params, const SubstanceProfile& grain,
                               const SubstanceProfile* liquid, bool wet);
nlohmann::json matterGrainParamsToJson(const MatterGrainParams& params);
// `dropped_keys` (optional) lists saved grain-material keys that the substance
// owns now; the loader logs them.
MatterGrainParams matterGrainParamsFromJson(const nlohmann::json& json,
                                            std::string* dropped_keys = nullptr);
// Why the grain solver cannot run on this domain as configured; empty = ready.
// The single rule: validation, the domain panel's locks and
// fluid.matter_models grain_readiness all read it. `code` is stable
// (not_matter, backend, boundary, pore_exchange, wet_response,
// thermal_liquid, solid_phase); `message` names the fix.
// Damping ratio of a restitution coefficient (spring-dashpot contact).
float matterGrainDampingRatio(float restitution);

struct MatterGrainBlocker {
    std::string code;
    std::string message;
};
std::vector<MatterGrainBlocker> matterGrainBlockers(const SimulationGridDomainDesc& domain);
bool validateMatterGrainDomain(const SimulationGridDomainDesc& domain,
                              const MatterGrainParams& params, std::string& error);
// Birth mass of one physical grain; the emitter is the only writer.
float matterGrainRestMassKg(const MatterGrainParams& params, uint32_t substance_tag,
                            const SubstanceProfile* domain_substance,
                            MatterConstitutiveModel model, bool legacy_granular);
// Water one grain can hold, kg: water_capacity_fraction of its sphere volume.
float matterGrainWaterCapacityKg(const MatterGrainParams& params);
// Gives a just-emitted grain its birth water, capacity and water energy.
// birth_saturation: the flow source's grain_birth_saturation (0..1 of capacity).
void initMatterGrainBirthWater(FluidParticles& particles, std::size_t index, float birth_saturation,
                               const MatterGrainParams& params);
// Fills missing (<= 0) rest masses of granular carriers with the grain mass.
std::size_t ensureMatterGrainRestMasses(FluidParticles& particles,
                                        const MatterGrainParams& params,
                                        const SubstanceProfile* domain_substance,
                                        bool legacy_granular);

struct MatterGrainContactProbe {
    bool measured = false;
    bool output_finite = false;
    uint32_t overflow_bits = 0;
    // Zero-based; -1 means no bucket overflow in this attempt.
    int first_bucket_overflow_substep = -1;
    uint32_t overflow_grain_index = 0;
    uint32_t overflow_bucket_population = 0;
    uint32_t overflow_cell_population = 0;
    uint32_t peak_bucket_population = 0;
    // Maxima over completed substeps BEFORE the first bucket overflow.
    // Grain overlap is divided by the pair's sum of radii; collider by radius.
    float max_grain_overlap_fraction = 0.0f;
    float max_collider_overlap_fraction = 0.0f;
    float max_speed_m_s = 0.0f;
    float max_acceleration_m_s2 = 0.0f;
    uint32_t max_collider_contacts = 0;
    // Frame events followed by non-exclusive final-substep sleep prerequisites.
    std::array<uint32_t, 16> sleep_counters{};
    bool sleep_counter_overflow = false;
    uint32_t sleep_probe_grains = 0;
};

struct MatterGrainStepReport {
    MatterGrainContactProbe contact_probe;
    bool compact_sleep_work = false;
    // Vulkan normal-contact dashpot work over the complete committed frame.
    bool contact_damping_measured = false;
    double contact_damping_energy_j = 0.0;
    double contact_damping_duration_seconds = 0.0;
    Vec3 contact_damping_position = Vec3(0);
    bool friction_measured = false;
    double friction_energy_j = 0.0;
    Vec3 friction_position = Vec3(0);
    bool rolling_measured = false;
    double rolling_energy_j = 0.0;
    Vec3 rolling_position = Vec3(0);
    int substeps = 0;
    int dispatches = 0;
    float substep_dt = 0.0f;
    std::string limit; // accuracy | stability | damping | travel
    uint32_t max_contacts = 0;
    // Contacts per grain the stability bound assumed this frame, and whether
    // the frame was re-run at the full budget because more were measured
    // (the re-run starts without contact history).
    uint32_t cfl_contacts = 0;
    double cfl_stiffness_mass_rate_s2 = 0.0;
    bool cfl_budget_retry = false;
    // A frame that cannot be re-run (shared clock, active MPM contact)
    // measured more contacts than the bound assumed. The next frame's bound
    // uses the measurement; this frame stepped on the smaller assumption.
    bool cfl_contacts_exceeded = false;
    MatterGrainCflTerms cfl;
    // Shared clock: continuum substeps and DEM substeps run inside each.
    uint32_t common_continuum_substeps = 0;
    uint32_t dem_substeps_per_continuum = 0;
    // Cost counters of the last substep, summed over grains: neighbour-list
    // entries read, grain-grain contacts found, contact-history slots read,
    // grains with no contact at all, collider BVH nodes visited.
    uint64_t neighbour_candidates = 0;
    uint64_t grain_pairs = 0;
    uint64_t history_probes = 0;
    uint64_t contactless_grains = 0;
    uint64_t collider_nodes_visited = 0;
    // Neighbour-list builds in this frame (one is forced at the frame start).
    uint32_t list_rebuilds = 0;
    uint32_t neighbour_list_capacity = kMatterGrainListCapacity;
    uint32_t neighbour_list_retries = 0;
    uint32_t contact_history_capacity = kMatterGrainContactBudget;
    uint32_t contact_history_retries = 0;
    uint32_t sticking_contacts = 0;
    uint32_t contacts = 0;
    bool history_reset = false;
    // allocation | host_state_changed | first_step | "" (history carried over)
    std::string history_reset_reason;
    bool history_remapped = false;  // order changed; grain -> history block map re-uploaded
    // B4 / H1-C7 transfer accounting for this step (grain path only).
    bool state_resident = false;    // bank 0 reused, no state upload
    std::size_t upload_bytes = 0;
    std::size_t download_bytes = 0;
    int transfer_batches = 0;       // host<->device synchronisation points
    // Host wall time of one grain step by stage (ms): owner split + cell
    // order + subset copies, upload preparation (identity remap, residency
    // compare, uploads), dispatch + download (includes waiting for the GPU),
    // validation and publication copies, merge back into the domain.
    float host_order_ms = 0.0f;
    float host_prepare_ms = 0.0f;
    float gpu_wait_ms = 0.0f;
    float host_publish_ms = 0.0f;
    float host_merge_ms = 0.0f;
    // Liquid-field binning, drag/pressure preparation, reaction and water
    // exchange around the grain step (host, every coupled frame).
    float host_coupling_ms = 0.0f;
    // Collider gather + vertex velocities + force-field evaluation.
    float host_motion_ms = 0.0f;
    // Inside prepare / gpu_wait: the state upload batch and the readback batch.
    float upload_ms = 0.0f;
    float download_ms = 0.0f;
    // The whole grain-domain step (all of the above plus the liquid lane): a
    // frame's wall time minus this is spent outside the matter step.
    float host_step_ms = 0.0f;
    // Fraction of adjacent grains out of (cell, identity) order this frame, and
    // whether they were re-sorted (a re-sort forces the full state upload).
    float cell_order_disorder = 0.0f;
    bool cell_resorted = false;
    // Grains held asleep on the last substep (contacts audited, no integration).
    uint32_t sleeping_grains = 0;
    // Moving colliders and force fields seen by this step.
    std::size_t collider_faces = 0;
    uint32_t collider_objects = 0;
    uint32_t collider_blas_builds = 0;
    uint32_t collider_raw_objects = 0;
    uint32_t collider_refit_dispatches = 0;
    std::size_t collider_upload_bytes = 0;
    std::size_t ice_faces = 0;        // of collider_faces: held (frozen) liquid
    std::size_t closed_collider_faces = 0;  // of collider_faces: on a closed shell (one-sided)
    double pore_heat_mixed_j = 0.0;   // heat absorbed water brought into grains
    float collider_speed_max = 0.0f;       // fastest collider vertex, m/s
    float separation_speed_cap_m_s = 0.0f; // GPU normal-contact recovery speed budget
    float field_acceleration_max = 0.0f;   // largest force-field acceleration on a grain, m/s^2
    // Grain-substeps whose collider contacts exceeded 8 features / 4 supports;
    // the deepest were kept (a dense tessellated curve, not an error).
    uint32_t collider_manifold_truncated = 0;
    // Liquid parcel speed entering the frame (m/s): the liquid lane's CFL
    // substeps follow the maximum, so a few outliers far above the 99th
    // percentile multiply the pressure solves of the whole frame.
    float liquid_speed_max = 0.0f;
    float liquid_speed_p99 = 0.0f;
    int liquid_substeps = 0;
    std::size_t working_set_bytes = 0;
    // Published transfer costs, not estimates of audio engine voice memory.
    bool audio_telemetry_enabled = false;
    std::size_t audio_readback_bytes = 0;
    std::size_t diagnostics_readback_bytes = 0;
    // Separate fluid and continuum MPM owners beside the DEM grains.
    std::size_t grains = 0;
    std::size_t liquid_parcels = 0;
    std::size_t mpm_parcels = 0;
    uint64_t mpm_contact_events = 0;
    uint32_t mpm_contact_max_neighbours = 0;
    double mpm_contact_momentum_residual = 0.0;
    double mpm_contact_impulse = 0.0;
    bool common_clock = false;
    bool liquid_reaction_on_gpu = false;
    bool liquid_support_dynamic = false;
    bool coupling_enabled = false;
    std::size_t coupled_grains = 0;
    Vec3 drag_impulse;        // sum over grains of the liquid's drag, N*s
    Vec3 buoyancy_impulse;    // sum over grains, N*s
    Vec3 liquid_reaction;     // impulse returned to the liquid parcels, N*s
    double momentum_residual = 0.0;  // |grain gain + liquid gain|, N*s
    double unmatched_impulse = 0.0;  // reaction with no liquid mass to take it
    float max_drag_coefficient = 0.0f;
    float max_submerged_fraction = 0.0f;
    // Gas drag (exchangeMatterGrainGasDrag): the domain's own gas lane.
    std::size_t gas_coupled_grains = 0;
    Vec3 gas_drag_impulse;            // sum over grains, N*s
    Vec3 gas_reaction;                // impulse returned to the gas faces, N*s
    double gas_momentum_residual = 0.0;  // |grain gain + gas gain|, N*s
    std::size_t gas_limited_cells = 0;   // cells held at the mixture equilibrium
    float gas_max_relative_speed = 0.0f; // |u_gas - v_grain|, m/s
    // B5 volume exclusion
    bool volume_exclusion = false;
    bool pressure_force = false;      // false: hydrostatic buoyancy was used
    std::size_t porous_cells = 0;
    float max_solid_fraction = 0.0f;
    Vec3 pressure_impulse;            // sum over grains, N*s
    // B6 wet grains
    bool wet_grains = false;
    std::size_t wet_grain_count = 0;
    uint32_t liquid_bridges = 0;      // active bridges, last substep
    double grain_water_kg = 0.0;      // after this step
    double absorbed_kg = 0.0;         // liquid -> grains this step
    double evaporated_kg = 0.0;       // grains -> outside this step
    double water_balance_error_kg = 0.0;  // (liquid + grain water) change - (-evaporated)
    float max_grain_saturation = 0.0f;
};

// Per-grain liquid coupling, one frame. Inputs are frozen for the frame
// (staggered with the liquid step); the shader integrates a private liquid
// lump of mass `lump_mass_kg` with each grain so the drag pair is implicit
// and momentum-exact. Outputs come back with the grain publication.
struct MatterGrainCouplingInput {
    Vec3 lump_velocity;          // liquid velocity at the grain, m/s
    float drag_coefficient = 0;  // beta, kg/s (0 = uncoupled)
    Vec3 buoyancy_acceleration;  // m/s^2, opposite to gravity
    float lump_mass_kg = 0;      // liquid mass that answers this grain's drag
};
struct MatterGrainCouplingOutput {
    Vec3 drag_impulse;           // impulse the liquid gave this grain, N*s
};

struct MatterGrainGpuRuntime {
    std::array<ComputeBufferHandle, 5> bond_buffers{};
    MatterGrainContactProbe last_contact_probe;
    uint32_t last_sleeping_grains = 0;
    ComputeBufferHandle positions;
    ComputeBufferHandle velocities;
    ComputeBufferHandle affines;
    ComputeBufferHandle coupling;
    ComputeBufferHandle bucket_counts;
    ComputeBufferHandle bucket_slots;
    ComputeBufferHandle mass;
    ComputeBufferHandle ids;
    ComputeBufferHandle scratch;
    ComputeBufferHandle history;
    // Grain -> history block map, then {owner id, occupied-slot mask} per block.
    ComputeBufferHandle history_blocks;
    ComputeBufferHandle diagnostics;
    bool audio_telemetry_enabled = false;
    ComputeBufferHandle triangles;
    ComputeBufferHandle collider_nodes;
    ComputeBufferHandle collider_patches;
    // Verlet list: per grain {count, kMatterGrainListCapacity indices}, and
    // the positions the list was built from.
    ComputeBufferHandle neighbour_list;
    ComputeBufferHandle build_positions;
    uint64_t collider_fingerprint = 0;
    uint32_t collider_node_count = 0;
    std::size_t collider_closed_faces = 0;  // of the uploaded BVH (one-sided shells)
    // Float offset of the vertex velocities in `triangles` (0 = static).
    uint32_t collider_velocity_offset = 0;
    bool collider_uploaded = false;
    std::shared_ptr<const MatterGrainStaticTree> collider_static_tree;
    std::shared_ptr<MatterGrainObjectCache> collider_objects;
    ComputeBufferHandle collider_instances;
    std::size_t collider_instance_bytes = 0;
    // Contacts per grain the CFL assumes next frame: last frame's measured
    // maximum + 4, clamped to [12, kMatterGrainContactBudget]. A frame that
    // measures more is re-run at the full budget (stepMatterGrainGpu).
    uint32_t cfl_contact_hint = static_cast<uint32_t>(kMatterGrainContactBudget);
    // Largest per-grain normal damping rate the last published frame measured,
    // divided by sqrt(its stiffness scale), 1/s. 0 = none yet.
    double cfl_damping_rate_hint = 0.0;
    // Last frame's substep terms, also when that frame was held.
    MatterGrainCflTerms last_cfl;
    bool history_fresh = true;
    // The device liquid-coupling rows are known to be all zero (a dry frame's
    // upload landed and nothing coupled has written them since).
    bool coupling_zero = false;
    // Exact bits of the last published sleep/force law and substep duration.
    // An edit or collider change invalidates equilibrium, without changing the
    // contact history or allocating another per-grain bank.
    std::array<uint32_t, 28> sleep_context{};
    uint64_t sleep_collider_fingerprint = 0;
    bool sleep_context_valid = false;
    // Device contact history is valid only for the grain state it was
    // published with. Reset, timeline scrub, cache restore or a script edit
    // present a different state (ids restart at 1 after a reset, so identity
    // alone matches the wrong grains): any surviving grain whose position is
    // not bit-identical to the published one drops all history. A new ORDER
    // of the same grains (cell sort, births, removals) keeps it: every grain
    // keeps its history block and only the grain -> block map is uploaded (B8).
    std::vector<uint64_t> published_ids;
    // Block of each published grain (no FRESH bit), parallel to published_ids.
    std::vector<uint32_t> history_block;
    std::vector<Vec3> published_positions;
    // B4: the rest of the published state, to skip re-uploading it.
    std::vector<Vec3> published_velocities;
    std::vector<AffineC> published_affines;
    std::vector<float> published_masses;
    uint32_t neighbour_list_capacity = kMatterGrainListCapacity;
    uint32_t requested_list_capacity = kMatterGrainListCapacity;
    uint32_t contact_history_capacity = kMatterGrainContactBudget;
    uint32_t requested_contact_capacity = kMatterGrainContactBudget;
    std::size_t capacity = 0;
    std::size_t triangle_capacity = 0;
    uint32_t buckets = 0;
    // Moving colliders: each collider's flat vertices at the previous frame,
    // keyed by collider, so a vertex velocity is (now - then) / dt for rigid,
    // rotating and skinned colliders alike. Valid only for the next step in
    // time (scrub/reset drop it: a jump is not a velocity).
    std::map<std::string, std::vector<Vec3>> collider_previous_vertices;
    double collider_previous_time = -1.0;
};

// Per-frame motion inputs of one grain step (optional, empty = none).
struct MatterGrainMotion {
    DomainWallContact domain_wall;
    // One velocity per triangle vertex, same order as the triangles (m/s).
    // The shader places each triangle at end - v * (frame time left), so the
    // collider sweeps through the substeps instead of jumping per frame.
    std::vector<Vec3> triangle_velocity;
    // Nonempty face ranges, ordered as the flat triangles.
    std::vector<uint32_t> collider_starts;
    std::vector<std::string> collider_keys;
    // Force-field acceleration per grain (m/s^2), held over the frame.
    std::vector<Vec3> external_acceleration;
};

nlohmann::json matterGrainDiagnostics(const FluidParticles& particles,
                                     const MatterGrainParams& params,
                                     const MatterGrainStepReport* report = nullptr,
                                     const APICSolverParams* owner_params = nullptr);
// Free-standing pile shape from grain centres: radial rings of one diameter
// around the horizontal centroid, ring surface = highest grain top above the
// lowest grain bottom. The repose angle is the least-squares slope of the
// rings whose surface lies between 20% and 80% of the peak (cap and toe
// excluded). Wall-confined or multi-pile layouts are not a repose measurement.
nlohmann::json matterGrainPileProfile(const std::vector<Vec3>& centres, float radius);
// Domain panel: grain material (Matter tab), solver and coupling (Solvers
// tab, with the readiness line) and the last step's report (Measure tab).
// `ownership` is matterGrainOwnership() for this domain (MatterSubstanceState.h).
struct MatterGrainOwnership;
void drawMatterGrainMaterial(const SimulationGridDomainDesc& domain,
                             const MatterGrainOwnership& ownership);
void drawMatterGrainSolver(const SimulationGridDomainDesc& domain,
                           const SimulationGridDomainState* state,
                           const MatterGrainOwnership& ownership);
// Flow source panel: which solver this source's granular substance gets in
// its target domain (DEM grains, or MPM and why). Nothing for other substances.
void drawMatterGrainSourceLine(const ParticleSimulationSystem& system,
                               SimulationFlowSourceDesc& source);
void drawMatterGrainReport(const SimulationGridDomainDesc& domain,
                           const SimulationGridDomainState* state);

// Clears identity/contact/CFL state after explicit reset, retaining device allocations.
void invalidateMatterGrainAfterReset(MatterGrainGpuRuntime& runtime);
void releaseMatterGrainGpu(SimulationComputeContext& compute, MatterGrainGpuRuntime& runtime);

// Steps `grains` -- the grain-owned carriers of one domain, in a stable
// (identity-sorted) order -- inside the closed box [low, high]. The grain
// runtime owns its own device copy of the grain state; liquid parcels of the
// same domain never enter these buffers. Contact history is keyed by index
// and stable identity, so a stable order keeps static friction across frames.
// `coupling` (optional, one entry per grain) adds the liquid drag/buoyancy;
// `drag_out` then receives the impulse each grain took from the liquid.
// All transport remains on device between contact substeps; the grain state
// is published to the host once at frame end.
bool stepMatterGrainGpu(FluidParticles& grains, const Vec3& low, const Vec3& high,
    const MatterGrainParams& params, float dt, const Vec3& gravity,
    std::size_t budget_bytes, SimulationComputeContext& compute,
    MatterGrainGpuRuntime& runtime, const std::vector<SurfaceMeshTriangle>& triangles,
    const std::vector<MatterGrainCouplingInput>* coupling,
    std::vector<MatterGrainCouplingOutput>* drag_out,
    MatterGrainStepReport& report, std::string& error,
    const MatterGrainMotion* motion = nullptr,
    MatterGrainMpmContact* mpm_contact = nullptr,
    const MatterGrainCommonDriver* common_driver = nullptr);

} // namespace Fluid
} // namespace RayTrophiSim
