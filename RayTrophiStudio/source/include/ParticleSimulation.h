#pragma once
#include "SimulationDomainLanes.h"
#include "Fluid/MatterFogStreams.h"
#include "Fluid/SourceSplatGeometry.h"
#include "Fluid/MatterAudioTelemetry.h"
#include "Fluid/MatterSeedSources.h"
#include "Fluid/DomainVisualSettings.h"

#include "Matrix4x4.h"
#include "FluidGrid.h"
#include "Fluid/FluidParticles.h"
#include "Fluid/FluidParticleLabels.h"
#include "Fluid/FluidViewResolver.h"
#include "Fluid/APICFluidSolver.h"
#include "Fluid/FluidLevelSet.h"
#include "Fluid/FluidThermalLiquid.h"
#include "Fluid/GasInventoryGpu.h"
#include "Fluid/GasSourceProvenance.h"
#include "Fluid/WhitewaterRuntime.h"
#include "Fluid/FluidFoam.h"
#include "Fluid/FluidRenderMode.h"
#include "Fluid/FluidRenderProxy.h"
#include "Fluid/GranularGpuState.h"
#include "Fluid/MatterDeviceResidency.h"
#include "Fluid/SubstanceTag.h"
#include "Fluid/MeshVolumeTest.h"
#include "Fluid/MatterConstitutive.h"
#include "Fluid/MatterGpuModelView.h"
#include "Fluid/MatterPhaseSettings.h"
#include "Fluid/SparsePressureGpu.h"
#include "Fluid/SparseViscosityGpu.h"
#include "Fluid/SparseMacTransferGpu.h"
#include "GridFluidSolver.h"   // GridFluid::GasSolverStats (gas step telemetry)
#include "VolumeShader.h"
#include "SimulationWorld.h"
#include "SimulationCompute.h"
#include "Fluid/ColliderGpuQuery.h"
#include "MatterExchangeLedger.h"

#include <memory>
#include <atomic>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <SurfaceMeshCache.h>
#include "ColliderMeshBVH.h"
#include "MaterialStateField.h"
#include "ParticleAppearanceProfile.h"
#include "KinematicColliderSource.h"
#include "KinematicColliderVoxelizer.h"

namespace RayTrophiSim {

enum class ParticleEmitterSourceMode {
    Point,
    ObjectOrigin,
    ForceFieldOrigin
};

enum class ParticleColliderSourceMode {
    PlaneY,
    ObjectAABB,
    ObjectOBB,
    Sphere,
    Capsule,
    ObjectMeshSDF,
    ObjectConvexDecomp,
    ObjectMeshBVH
};

enum class ParticleEmitterSpawnMode {
    Center,
    ObjectAABBSurface,
    MeshSurface
};

enum class ParticlePhysicsMode {
    Spark,
    Granular,
    Fluid,
    Gas
};

enum class ParticleQualityMode {
    Realtime,
    Preview,
    Offline
};

// Which backend a particle step is allowed to run on (PARTICLE_SYSTEM_GPU_ROADMAP
// §7.1). Auto runs a system device-resident when it is eligible and falls back
// to CPU otherwise, and the fallback is REPORTED (ParticleSimulationStats::
// gpu_status), never silent. GPURequired refuses to advance instead of falling back, so a test
// that asks for the GPU cannot pass on the CPU path by accident. CPU runs the
// reference implementation even when a GPU is available -- that is the
// baseline every GPU stage is compared against.
enum class ParticleExecutionPolicy {
    Auto,
    GPURequired,
    CPU
};

// What a particle does when a collider (or the system's ground plane) stops it.
// Bounce keeps the restitution/friction response; Die removes the particle at
// the contact (a paint droplet becomes paint). Same on the CPU reference and on
// the device-resident path (sim_particle_collide.comp).
enum class ParticleCollisionResponse : uint8_t {
    Bounce = 0,
    Die = 1
};

// One contact, recorded when ParticlePhysicsSettings::record_collision_events is
// on. Shared byte for byte with sim_particle_collide.comp (std430, 48 bytes).
// collider: index into the system's collider list, kCollisionPlaneCollider for
// the system ground plane.
struct ParticleCollisionEvent {
    float position[3] = {0.0f, 0.0f, 0.0f};  // contact point (resolved position)
    uint32_t collider = 0;
    float normal[3] = {0.0f, 1.0f, 0.0f};    // surface normal, world space
    uint32_t profile = 0;                    // appearance profile id (colour source)
    float speed = 0.0f;                      // |v| before the response, m/s
    float age_fraction = 0.0f;               // age / lifetime (appearance LUT row position)
    uint32_t particle = 0;                   // slot index
    uint32_t flags = 0;                      // bit 0: particle died at this contact
};
static_assert(sizeof(ParticleCollisionEvent) == 48, "ParticleCollisionEvent is shared with sim_particle_collide.comp");
inline constexpr uint32_t kCollisionPlaneCollider = 0xFFFFFFFEu;

// Events are kept until a consumer takes them (readCollisionEvents with consume).
struct ParticleCollisionEventReadout {
    uint32_t pending = 0;     // events held (<= capacity)
    uint64_t overflow = 0;    // contacts dropped because the buffer was full
    uint32_t capacity = 0;
    bool device = false;      // read from the device buffer (resident path)
    std::vector<ParticleCollisionEvent> events;  // first min(pending, max) events
};

// An on-device consumer of the contact events (GPU wet paint,
// PLAYER_GAME_PAINT_ROOM.md step 3) binds these instead of downloading them.
// It resets the counter itself after reading (that is the consume).
struct ParticleDeviceEventView {
    ComputeBufferHandle events;   // ParticleCollisionEvent[capacity]
    ComputeBufferHandle counter;  // {count, overflow}
    uint32_t capacity = 0;
};

// Matter is the live domain identity. Legacy values retain their serialized
// numbers solely for migration; lane switches select the actual solvers.
enum class SimulationDomainType {
    LegacyGas = 0,
    LegacyFluid = 1,
    Matter = 2
};

enum class SimulationDomainBackend {
    CPU_Dense     = 0,
    // GPU_Compute: the explicit CUDA choice (panel: "GPU (CUDA - Alternative)"),
    // a secondary NVIDIA-only path; falls back to Vulkan when CUDA is missing.
    GPU_Compute   = 1,
    CPU_SparseVDB = 2,
    // GPU_Vulkan: the recommended GPU path (parity with CUDA in speed and
    // accuracy, cross-vendor) and what new domains default to
    // (defaultSimulationDomainBackend).
    GPU_Vulkan    = 3,
    // Legacy alias kept so old project files load correctly.
    GPU_CUDA      = GPU_Compute,
};

// Backend a newly created domain starts on, resolved from what this machine can
// actually run: Vulkan compute first, CUDA only when Vulkan compute is missing,
// CPU when neither answers. Vulkan leads on purpose — see the definition. The step
// loop falls back to CPU on its own anyway, so handing this out is safe even on a
// machine with no compute device. Defined out-of-line because it reads the runtime
// capability globals.
SimulationDomainBackend defaultSimulationDomainBackend();

enum class SimulationGridDomainSourceMode {
    ManualBox,
    ObjectBounds,
    Adaptive
};

enum class SimulationGridDomainBoundaryMode {
    Open,
    Closed,
    Periodic
};

// User-facing production intent. Custom preserves manual tuning; the other
// profiles provide predictable safety/cost defaults without hiding the actual
// resolution and memory budget from advanced users.
enum class SimulationDomainQualityProfile : uint32_t {
    Interactive = 0,
    Preview = 1,
    Final = 2,
    Cinema = 3,   // Cinema-grade: RAM limit lifted, disk bake mandatory, grid up to 2048
    Custom = 4
};

enum class SimulationFlowSourceMode {
    Point,
    ObjectBounds,
    MeshSurface
};

// How a parented emission source (flow source OR particle emitter) interprets
// its authored direction/velocity vector.
//   Local — the vector lives in the parent's frame and rotates with it, so a
//           nozzle keeps spraying out of its own muzzle as the prop turns.
//   World — the vector stays a world direction regardless of parent rotation
//           (matches the behaviour of an unparented source).
// Ignored entirely when the source has no parent.
enum class SimulationEmissionVelocitySpace : uint32_t {
    Local = 0,
    World = 1
};

enum class SimulationGridDomainChannelFlags : uint32_t {
    Density = 1u << 0u,
    Temperature = 1u << 1u,
    Velocity = 1u << 2u,
    Fuel = 1u << 3u,
    Pressure = 1u << 4u
};

inline uint32_t defaultGridDomainChannels() {
    return static_cast<uint32_t>(SimulationGridDomainChannelFlags::Density) |
           static_cast<uint32_t>(SimulationGridDomainChannelFlags::Temperature) |
           static_cast<uint32_t>(SimulationGridDomainChannelFlags::Velocity) |
           static_cast<uint32_t>(SimulationGridDomainChannelFlags::Pressure);
}

// How the APIC liquid is initialised when "Seed Fluid" runs.
//   SeedBox   — fill the user-positioned fluid_seed_min/max AABB (legacy; good
//               for a localized blob you then drop / emit from).
//   FillLevel — pre-fill the whole domain footprint from the floor up to
//               fluid_fill_level (fraction of domain height) as a resting tank.
//               Skips the long emission/settling transient for standing-water
//               setups ("dolu kap"); colliders then carve waves on top.
enum class FluidSeedMode : uint32_t {
    SeedBox = 0,
    FillLevel = 1,
    // Fill the INTERIOR of a scene mesh (fluid_seed_mesh_object): a sand castle
    // is a hidden castle mesh seeded with sand. Same inside rule as the collider
    // SDF cook (Fluid/MeshVolumeTest.h).
    MeshVolume = 2
};

// Resting-tank fill region (single source of truth for the seeder, the viewport
// gizmo and the UI readout). Fills the full XZ footprint (inset by wall_margin)
// from the floor up to fill_level of the domain height, then caps the height to
// whatever `budget` particles afford at `ppc` (COMPLETE horizontal layers). ppc
// is a stability constant (> 1 for real internal pressure), so an under-budget
// fill loses HEIGHT, never density — the level just becomes what the budget
// supports. Returns the effective fill fraction actually seeded (0..fill_level).
inline float computeFluidFillSeedAABB(const Vec3& bounds_min,
                                      const Vec3& bounds_max,
                                      float voxel_size,
                                      float fill_level,
                                      float wall_margin,
                                      int ppc,
                                      std::size_t budget,
                                      Vec3& out_lo,
                                      Vec3& out_hi) {
    const float lvl = std::clamp(fill_level, 0.0f, 1.0f);
    const float m   = std::max(0.0f, wall_margin);
    const float height = std::max(0.0f, bounds_max.y - bounds_min.y);
    out_lo = Vec3(bounds_min.x + m, bounds_min.y, bounds_min.z + m);
    out_hi = Vec3(bounds_max.x - m, bounds_min.y + height * lvl, bounds_max.z - m);
    if (voxel_size <= 0.0f || ppc <= 0 || height <= 0.0f) return lvl;

    // Footprint = cells in one floor-level XZ layer.
    const float fx = std::max(0.0f, out_hi.x - out_lo.x);
    const float fz = std::max(0.0f, out_hi.z - out_lo.z);
    const std::size_t nx = static_cast<std::size_t>(std::floor(fx / voxel_size));
    const std::size_t nz = static_cast<std::size_t>(std::floor(fz / voxel_size));
    const std::size_t footprint = nx * nz;
    if (footprint == 0) return 0.0f;

    const std::size_t affordable_layers =
        (budget / static_cast<std::size_t>(ppc)) / footprint;
    const float budget_max_y =
        bounds_min.y + static_cast<float>(affordable_layers) * voxel_size;
    if (budget_max_y < out_hi.y) out_hi.y = budget_max_y;  // budget caps the level

    return (out_hi.y - bounds_min.y) / height;  // effective fill fraction
}

struct ParticlePhysicsSettings {
    // ★★ ATMOSPHERE (Faz 2). On: drag (linear_drag + viscosity) pulls the
    //   velocity toward the climate's wind instead of toward rest:
    //   v = W + (v + a*dt - W) * drag_factor. With no drag the air cannot
    //   push, which is the physics, not an omission. Default ON: a calm world
    //   makes this the old formula exactly.
    bool inherit_atmosphere = true;
    ParticlePhysicsMode mode = ParticlePhysicsMode::Spark;
    ParticleQualityMode quality = ParticleQualityMode::Realtime;
    ParticleExecutionPolicy execution_policy = ParticleExecutionPolicy::Auto;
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

    // ── Particle → gas grid coupling ─────────────────────────────────────────
    // Discrete particles deposit into every Gas domain they fly through, so
    // scattering debris CARRIES fire and smoke instead of being a decorative
    // overlay on top of an unrelated volume. Rates are per SECOND (scaled by dt,
    // so the look no longer changes with framerate) and per particle.
    //   density     → smoke trail
    //   temperature → the ember glows and lifts the gas around it
    //   fuel        → the ember can IGNITE gas it passes through; this is what
    //                 makes an explosion's debris spread flame outward
    // Fuel deposit needs the domain's Fuel channel + fire_enabled to do anything.
    float grid_density_deposit = 0.0f;
    float grid_temperature_deposit = 0.0f;
    float grid_fuel_deposit = 0.0f;
    // Scale deposit by remaining life (full at birth → 0 at death). A cooling
    // ember should stop igniting things long before it disappears.
    bool grid_deposit_fade_with_age = true;

    // Contact behaviour (Boyama Odasi step 2). Bounce = previous behaviour.
    ParticleCollisionResponse collision_response = ParticleCollisionResponse::Bounce;
    // Record one ParticleCollisionEvent per contact until a consumer takes them.
    bool record_collision_events = false;
    uint32_t collision_event_capacity = 65536u;
};

// How many turbulence octaves this grid can actually CARRY.
//
// ★★★ THE FINEST OCTAVES WERE BEING INJECTED BELOW THE VOXEL SIZE. The curl
// noise's per-octave velocity amplitude is `scale * (lacunarity*persistence)^o`
// — the curl itself contributes a factor of the frequency — so with the shipped
// lacunarity 2 and persistence 0.56 that factor is 1.12^o and the amplitude
// RISES with octave. MEASURED 2026-09-20 on the nuclear preset: octave 4 had the
// largest amplitude of the five and a wavelength of 0.245 m against a 0.1375 m
// voxel, i.e. 1.8 cells per wave. Below ~2 cells a wave cannot be advected at
// all, it just re-seeds the same cells every step, and the result is grid-scale
// speckle that vorticity confinement then organises into lumps.
//
// ★ Four cells per wavelength, not two: Nyquist is the point where a wave stops
// existing, not the point where semi-Lagrangian advection still carries it.
//
// ★★ This CLAMPS rather than warns, so it must stay visible: the effective
// count is reported back through GasDomainSettings, because a dial that reads 5
// while 3 are running is the same class of lie as a panel reporting a value the
// core never received.
inline int effectiveTurbulenceOctaves(int requested, float scale,
                                      float lacunarity, float voxel_size) {
    if (requested <= 1) return (std::max)(requested, 0);
    const float h = (std::max)(voxel_size, 1.0e-6f);
    const float s = (std::max)(scale, 1.0e-4f);
    const float lac = (std::max)(lacunarity, 1.0001f);
    // Finest allowed frequency: wavelength >= 4 cells  =>  f <= 2*pi / (4h).
    const float f_max = 6.28318530718f / (4.0f * h);
    if (s >= f_max) return 1;                       // even the base is too fine
    const float ratio = f_max / s;                  // lacunarity^(o-1) <= ratio
    const int allowed =
        1 + static_cast<int>(std::floor(std::log(ratio) / std::log(lac)));
    return (std::max)(1, (std::min)(requested, allowed));
}

// Authored live-runtime (game) policy of a grid domain. Read by the domain
// scheduler (Physics/SimDomainScheduler.h) only while a game runtime is live
// (Player, Studio Playtest); the timeline/editor path ignores it.
enum class DomainRuntimePolicy : int {
    AlwaysActive = 0, // steps every tick (the pre-scheduler behaviour)
    Proximity = 1,    // wakes/sleeps by distance to the nearest focus point
    Manual = 2        // only explicit wake/sleep requests and interaction wakes
};

// Non-serialized live state of one domain (see GridDomainRuntimeSlot).
enum class DomainRuntimeState : uint8_t {
    Active = 0,  // steps every tick
    Asleep = 1,  // no step; buffers and particles kept; render continues
    Dormant = 2  // Asleep + this domain's GPU grid buffers released
};

struct SimulationGridDomainDesc {
    std::string name = "Physics Domain";
    // ---- Live runtime policy (serialized; scheduler-only, see above) -------
    DomainRuntimePolicy runtime_policy = DomainRuntimePolicy::AlwaysActive;
    float wake_radius_m = 20.0f;   // wake when the AABB is within this of a focus
    float sleep_radius_m = 30.0f;  // sleep once farther than this (> wake radius)
    float sleep_delay_s = 3.0f;    // seconds beyond sleep_radius_m before Asleep
    float dormant_after_s = 0.0f;  // Asleep this long -> Dormant (0 = never)
    int runtime_priority = 0;      // higher keeps its slot under max_active_domains
    // Live budget enforcement (SimDomainScheduler, O7). Serialized with the policy.
    bool budget_exempt = false;    // never slept by sim_budget_ms / max_active_gas_domains
    float max_lifetime_s = 0.0f;   // seconds Active before the result freezes (0 = unlimited)
    bool release_on_expire = false;// expired domain also gives its GPU buffers back
    // Gas/Liquid are lane presets; legacy enum values are accepted only on load.
    SimulationDomainType type = SimulationDomainType::Matter;
    bool gas_lane_enabled = true;
    bool liquid_lane_enabled = true;
    SimulationDomainBackend backend = SimulationDomainBackend::CPU_Dense;
    SimulationGridDomainSourceMode source_mode = SimulationGridDomainSourceMode::ManualBox;
    // Gas creation presets explicitly select Open; Matter starts as a container.
    SimulationGridDomainBoundaryMode boundary_mode = SimulationGridDomainBoundaryMode::Closed;
    std::string source_name;
    bool enabled = true;
    bool preserve_voxel_size_on_resize = true;
    bool use_sparse_tiles = true;
    bool render_to_nanovdb = true;
    Vec3 bounds_min = Vec3(-2.5f, 0.0f, -2.5f);
    Vec3 bounds_max = Vec3(2.5f, 5.0f, 2.5f);
    int resolution_x = 64;
    int resolution_y = 64;
    int resolution_z = 64;
    int max_auto_resolution = 128;
    SimulationDomainQualityProfile quality_profile = SimulationDomainQualityProfile::Preview;
    // Hard combined working-set budget for this domain. The solver clamps grid
    // dimensions before allocation; this is an execution guard, not just a UI
    // estimate. Zero disables the guard for deliberate expert/offline runs.
    // 4 GiB (2026-11-11, was 1 GiB): a 1M-parcel snow domain measures ~0.6 GB
    // of VRAM; 1 GiB held mid-size cinematic domains for no device reason.
    uint32_t resource_budget_mb = 4096;
    bool enforce_resource_budget = true;
    // Cinema-grade volumetric disk cache. Directory auto-derived from project
    // path as <project>.volcache (same pattern as fluid's <project>.simcache).
    // When true the solver writes baked grid frames to disk instead of holding
    // the full working set in RAM — enables grid resolutions beyond what system
    // memory can sustain (512+). Set automatically by the Cinema profile.
    float voxel_size = 0.1f;
    float padding = 0.0f;
    Fluid::MatterPhaseSettings gas_phase_grid;
    Fluid::MatterPhaseSettings liquid_phase_grid;
    bool adaptive_lock_floor = true;
    float adaptive_floor_y = 0.0f;
    uint32_t channels = defaultGridDomainChannels();
    // ── Fluid (APIC liquid) parameters. Only consumed when type == Fluid.
    //    Live alongside gas params so the same domain instance can be retyped
    //    later without losing settings. Defaults mirror the old FluidObject.
    Fluid::APICSolverParams fluid_params;
    Vec3 fluid_seed_min = Vec3(-0.5f, 1.0f, -0.5f);
    Vec3 fluid_seed_max = Vec3(0.5f, 1.5f, 0.5f);
    // Runtime provenance: restored/authored boxes survive the first grid sync.
    bool fluid_seed_box_initialized = false;
    int  fluid_seed_particles_per_cell = 8;
    // Water a SEEDED grain already holds, as a fraction (0..1) of its
    // substance's grain_water_capacity_fraction -- the seed twin of a flow
    // source's grain_birth_saturation. Until 2026-10-23 a seed was always dry,
    // so a damp, packed sand block could not be authored at all: it had to be
    // poured, and any edit that let it stand (removing a mold) rewound the
    // sim to frame 0. Positive also turns the domain's grains wet
    // (matterGrainOwnership). DEM grains only; MPM parcels ignore it.
    float fluid_seed_grain_saturation = 0.0f;
    // Mesh Volume seed: the scene object whose interior is filled. Authored by
    // name, like every other object reference here; the mesh is resolved at
    // seed time, so moving the object before seeding moves the fill.
    std::string fluid_seed_mesh_object;
    std::size_t fluid_max_particles = 100000;
    bool fluid_replace_on_seed = true;
    bool fluid_pending_seed = false;
    std::vector<Fluid::MatterSeedSource> matter_seed_sources;
    bool matter_seed_sources_enabled = false;
    bool matter_seed_auto_capacity = true;
    bool matter_seed_memory_guard = true;
    uint64_t matter_seed_selected_source = 0; // Transient viewport authoring selection.
    uint64_t matter_seed_sources_applied_hash = 0;
    // Authored initial-state intent, kept separate from fluid_pending_seed
    // (a one-tick runtime command). Once a replace seed is requested, timeline
    // rewind/cache invalidation must reproduce it; continuous-flow domains leave
    // this false and therefore restart empty.
    bool fluid_reseed_on_reset = false;
    // Optional APIC-liquid -> gas combustion coupling. The liquid remains an
    // incompressible particle/SDF solve; only its GPU free-surface band becomes
    // a thermally responsive fuel source for overlapping Gas domains.
    bool  fluid_flammable = false;
    bool  fluid_auto_ignite = false;
    float fluid_ignition_temperature = 0.8f;
    float fluid_evaporation_rate = 0.35f;
    float fluid_surface_fuel_capacity = 4.0f;
    float fluid_combustion_heat_release = 2.0f;
    float fluid_combustion_smoke_yield = 0.45f;
    float fluid_surface_cooling = 0.35f;
    // Seed strategy. SeedBox (default) keeps old projects' behaviour. FillLevel
    // ignores fluid_seed_min/max and instead fills the domain footprint from the
    // floor up to fluid_fill_level of the domain height, optionally inset from
    // the side walls by fluid_fill_wall_margin (world units).
    FluidSeedMode fluid_seed_mode = FluidSeedMode::SeedBox;
    float fluid_fill_level = 0.5f;        // 0..1 fraction of domain height
    float fluid_fill_wall_margin = 0.0f;  // world-unit inset from the side walls
    // Seed settle (2026-10-19): a seed is placed on a voxel sub-lattice that
    // knows nothing of grain radius or contact load, so it starts with
    // overlaps, gaps and an unloaded bed, and the first frames slump and
    // splash. When fluid_seed_settle is on, the domain is relaxed to rest
    // before t = 0 (ParticleSimulationSystem::settleGridDomains): its own
    // steps run without advancing time, sources, heat or gas, and every
    // velocity and spin is zeroed after each step, until the 95th percentile
    // of per-step displacement is below fluid_settle_displacement_m (m per
    // step), stops falling (the solver's own floor) or the step limit ends it.
    // fluid_pending_settle asks for the same pass on the current particles
    // (fluid.settle), e.g. a bed poured by sources.
    bool  fluid_seed_settle = true;
    bool  fluid_pending_settle = false;
    int   fluid_settle_max_steps = 240;
    float fluid_settle_displacement_m = 0.0002f;
    // Translation anchors: previous frame's domain min/max corners. We use
    // BOTH so we can distinguish translation (both corners shift by the
    // same delta → seed follows) from resize (only one corner moves → seed
    // stays put). Sentinel x < -9999 means "uninitialized — adopt this
    // frame's bounds, no shift this tick; also drop a sensible default
    // seed AABB inside the domain".
    Vec3 fluid_seed_anchor_min = Vec3(-1.0e10f, 0.0f, 0.0f);
    Vec3 fluid_seed_anchor_max = Vec3(0.0f, 0.0f, 0.0f);
    // Combustion (opt-in). Requires the Fuel + Temperature channels and a fuel-
    // injecting flow source. See GridFluid::SolverParams for the model.
    bool fire_enabled = false;
    float ignition_temperature = 0.3f;
    float burn_rate = 1.5f;
    float heat_release = 2.0f;
    float smoke_generation = 0.6f;
    float flame_dissipation = 3.0f;
    float fire_max_temperature = 10.0f;
    // ── Combustion -> STRUCTURE (deflagration overpressure) ──────────────────
    // ★ The missing link of the whole destruction chain. Burning already
    // weakened the material and lowered its fracture threshold, but the ONLY
    // producer of a structural impulse was rt.gas.pressure_pulse — so in the
    // app, fire could never actually knock anything down. This closes it.
    bool  structural_coupling_enabled = false;
    // ★ CALIBRATION, NOT PHYSICS, and named so on purpose.
    //
    // This solver's fuel and temperature are normalized units, so there is no
    // honest constant that converts its burn rate into kilopascals. Deriving a
    // "real" pressure from unitless fuel would produce a number that looks
    // physical and answers to nothing. This is the single knob mapping solver
    // intensity onto the kPa the structural bridge consumes: raise it until a
    // fire of the size you author breaks what it ought to break.
    float structural_pressure_scale = 400.0f;  // kPa per unit mean burn rate
    // Below this mean burn rate a fire is a fire, not a blast. Stops a steady
    // candle-sized flame from emitting an endless drizzle of blast events.
    float structural_min_intensity = 0.05f;
    // Seconds between events from one domain, and also the duration each event
    // claims — so the impulse it delivers (p x A x dt) covers exactly the
    // interval it stands for instead of counting the same load twice.
    float structural_event_interval = 0.25f;
    // Gas motion belongs to the domain, not to the discrete-particle physics
    // preset. Hybrid effects (spark particles + fire grid) otherwise inherit
    // Spark's zero buoyancy and move only through combustion expansion.
    // ── Thermal boundary override (Phase 4) ──────────────────────────────────
    // A domain overrides the WORLD's ambient conditions inside its own box. Off
    // by default, so a domain that says nothing simply inherits the world and no
    // existing scene changes.
    //
    // ★ There is deliberately no per-domain `kelvin_per_unit`. That is the
    // normalized<->Kelvin calibration, and the char mask quantizes surface
    // temperature in absolute Kelvin — if two domains disagreed, the same object
    // would report a different temperature and glow differently depending on
    // which box it stood in. Ambient and oxygen are boundary conditions; the
    // unit mapping is not one. See WorldThermalState in MaterialStateField.h.
    bool  thermal_override_enabled = false;
    float thermal_ambient_kelvin = 293.0f;
    float thermal_oxygen = 1.0f;   // 0..1, throttles pyrolysis inside this box
    float gas_buoyancy_heat = 1.0f;
    float gas_buoyancy_density = 0.08f;
    // Stable stratification of this domain's atmosphere, in heat units per
    // world unit of height ABOVE THE DOMAIN FLOOR. 0 = uniform ambient (the old
    // behaviour; every existing project deserializes unchanged).
    //
    // ★ This is what gives a rising plume a ceiling of its own. Without it the
    // column climbs until the domain lid stops it, which means the shape of a
    // mushroom cap is set by the BOX, not by the physics — it changes when you
    // resize the domain and looks identical to a correctly settled cloud.
    // With it, the cap sits at h* = anomaly / gas_ambient_stratification, a
    // number the author chooses and a script can measure.
    float gas_ambient_stratification = 0.0f;
    // ★★ ATMOSPHERE (Faz 2). On: the stratification is DERIVED from the world
    //   climate's lapse rate (gasEffectiveStratification below) and the
    //   authored gas_ambient_stratification is ignored. Default OFF, and it
    //   must stay a choice: the derived value is PHYSICAL and tiny (~1e-5 per
    //   metre for the ISA), three to four orders below the artistic values the
    //   presets use (0.05 .. 0.25), so switching it on removes the plume's
    //   ceiling at any domain scale. That is what a real atmosphere does over
    //   100 m; it is not what a mushroom-cap preset wants.
    bool  gas_inherit_atmosphere = false;

    // ***** PRESSURE SOLVER SWEEPS, AND THE REASON THIS IS NOT A CONSTANT ANY
    // MORE.
    //
    // It was hard-coded to 40 in stepGridDomains, which made the single most
    // expensive stage of the gas step (45 ms, ~29% of it) impossible to
    // measure: without varying the count there is no slope and no intercept, so
    // "is projection bandwidth-bound or is it still paying for transfers" could
    // only be argued, not answered.
    //
    // ** THIS IS A CONVERGENCE DIAL, NOT A QUALITY DIAL. Red-black SOR
    // propagates information one cell per sweep, so 40 sweeps cross a fifth of
    // a 200-cell-tall domain. Lowering it does not make the smoke coarser, it
    // makes the velocity field less divergence-free - which looks like gas
    // leaking through walls and losing its swirl, not like a softer image.
    int gas_pressure_iterations = 40;
    float gas_vorticity = 0.35f;
    // ── Per-domain field loss rates (per second; factor = exp(-rate*dt)) ─────
    //
    // ★★★ THE VALUES THESE REPLACE WERE GLOBAL AND INVISIBLE. Density,
    // temperature and fuel loss lived only in ParticleSimulation's `base_params`
    // -- density_dissipation was 0.5/s for every NON-Gas physics mode, a rate
    // chosen for the thin smoke a spark carries. Every hybrid effect (discrete
    // particles + a fire grid) runs in Spark mode and inherited it, so a
    // ten-second shot lost exp(-5) of its cloud: MEASURED 2026-09-20, a nuclear
    // plume went from 311k active cells to 8.9k and peak heat 9.8 -> 0.04 while
    // every authored parameter was correct.
    //
    // ★ It does not fade, it FALLS OFF A CLIFF: an exponential takes the whole
    // cloud under the visibility threshold at nearly the same instant, so the
    // symptom reads as "the top cooled and vanished" rather than as a loss rate.
    //
    // ★★ And the panel has a `flame_dissipation` dial, which is the first knob
    // anyone reaches for and the wrong one -- it decays the flame interaction
    // field, not the smoke or the heat.
    //
    // Off by default, and the defaults below MIRROR the old globals, so both an
    // existing project and a freshly ticked checkbox behave exactly as before.
    // ★ A separate flag rather than a sentinel value: 0.0 is a legal, useful
    // rate (no loss at all), so it cannot also mean "inherit".
    // ── Surface dust: wind lifts ground, instead of an author placing it ────
    //
    // ★★★ This is what makes a blast's ground skirt PHYSICAL. The alternative,
    // and what the nuclear preset shipped with first, is a flow source at the
    // origin: it produces a ring whose radius the author typed, which does not
    // follow the shock, does not follow terrain, and is identical on frame 1
    // and frame 100 regardless of what the blast actually did.
    //
    // With this, the shock's own wind scours whatever surface it crosses and
    // the ring EXPANDS with the front. It is not blast-specific either: a
    // landing thruster, a passing vehicle or a door blown in all raise dust
    // from the same rule.
    bool  gas_surface_dust_enabled = false;
    // Horizontal wind speed, in m/s, a surface must see before it gives up any
    // material at all. ★ Below it, NOTHING moves — that is why still air over a
    // dusty floor is clear air and not a permanent haze.
    float gas_surface_dust_threshold = 6.0f;
    float gas_surface_dust_emission = 0.25f;
    // ***** THE DIAL THAT DECIDES WHETHER THE BASE SURGE RISES.
    //
    // GridFluidSolver has carried surface_dust_temperature since the surface
    // dust rule landed, defaulted to 0.0 with the comment "lofted ground is
    // COLD" - and it was never wired to the domain desc, the panel or IPC, so
    // there was no way to set it from anywhere. It has been exactly 0 on every
    // scene this feature has ever run on.
    //
    // MEASURED 2026-09-21: the lifted dust spreads wall to wall (widest slice
    // 22.1 m) at a height of 0.09 m and never billows. That is CORRECT physics
    // for cold dust - a dense suspension is a ground-hugging density current -
    // but a real base surge also gets heated by the ground it scours, and the
    // heated fraction is what climbs. With this at 0 that fraction does not
    // exist, so the surge can only ever be a flat sheet.
    //
    // * Keep it SMALL. This is warmed ground, not fire: a value near the
    // afterwind's 0.9 makes the whole skirt lift off and read as a second
    // mushroom instead of a surge.
    float gas_surface_dust_temperature = 0.0f;
    float gas_surface_dust_max_density = 2.0f;
    // Total density one ground column can EVER release. ★ This is what makes
    // the skirt a travelling ring instead of a carpet: a shock scours the ground
    // it crosses and moves on. 0 = unlimited, i.e. every column keeps producing
    // behind the front and the ring fills itself in.
    float gas_surface_dust_supply = 3.0f;
    bool  gas_dissipation_override = false;
    float gas_density_dissipation = 0.5f;
    float gas_temperature_dissipation = 0.5f;
    float gas_fuel_dissipation = 0.25f;
    // Advection scheme. Plain semi-Lagrangian is first-order and smears smoke
    // into mush within a few dozen frames; MacCormack adds a limited
    // second-order correction (one extra pass) and is what keeps wisps and
    // flame fronts readable. Defaults to MacCormack for new domains — the
    // deserializer keeps whatever an older project stored.
    bool gas_maccormack_advection = true;
    // Thermal expansion: gas dilation driven by (temperature - ambient). Gives
    // fire its rolling billow and turns a sudden fuel ignition into a real
    // explosion blast. 0 = incompressible smoke (default; old projects unchanged).
    float fire_expansion = 0.0f;
    // Procedural curl-noise turbulence (Gas domains, dense CPU/GPU path). Adds
    // divergence-free FBM swirl modulated by local activity. 0 strength = off.
    // Not applied on the CPU_SparseVDB backend (which also skips vorticity).
    float turbulence_strength = 0.0f;
    float turbulence_scale = 1.2f;
    int   turbulence_octaves = 3;
    float turbulence_lacunarity = 2.0f;
    // See SolverParams::turbulence_persistence: with the frequency factor the
    // curl brings, this times `turbulence_lacunarity` is what decides whether
    // the spectrum decays. 0.5 at lacunarity 2 is FLAT, not decaying.
    // ★ Changing this default is safe for existing projects — every serializer
    // writes the field explicitly, so only a newly created domain reads it.
    float turbulence_persistence = 0.4f;
    float turbulence_speed = 0.5f;
    // Per-domain volume render shader (host material data; created lazily by the
    // render bridge / UI). Travels with the domain for serialization and is
    // bound to the domain's live VDB volume. Not used by the solver.
    std::shared_ptr<VolumeShader> shader;
    // Liquid FOG view's medium, on its own volume (FluidViewResolver). Separate
    // from `shader`, which a liquid's surface volume uses: both views can be
    // drawn at once, and one shader tuned for an isosurface walk renders fog
    // wrong and vice versa. Created lazily by the fog volume sync; edited in
    // the fog volume's panel.
    std::shared_ptr<VolumeShader> fluid_fog_shader;
    Fluid::MatterFogAppearances matter_fog_streams;
    // Which preset recipe the shader above was built from ("fire" | "smoke"),
    // empty when it was never chosen explicitly.
    //
    // ★★★ WITHOUT THIS THE READ-BACK LIED. getGasShaderSettings reported the
    // preset from `fire_enabled`, which is a COMBUSTION setting the shader path
    // never writes — so setting the shader preset to "fire" installed the fire
    // recipe and still read back as "smoke". Measured 2026-08-17: a silent
    // no-op through the app's own rt.gas.set_shader.
    //
    // ★★ And `fire_enabled` deliberately stays out of it: it turns COMBUSTION
    // on. Deriving it from a look change would make choosing a shader preset
    // silently start burning the gas — same name, different job.
    std::string shader_preset;

    // ── Fluid render mode (consumed when type == Fluid). ─────────────────────
    // ★ The default used to be `Volume`, justified as "so projects load
    // unchanged". That justification was false and the default was the bug:
    // every serializer writes this field explicitly (SceneSerializer.cpp,
    // ProjectManager.cpp), so a LOADED project never depends on the default —
    // only a NEWLY CREATED domain does, and Volume is a DEAD configuration for
    // a liquid (see the normalisation in scene_data.h: no SDF is built, nothing
    // renders, nothing reports a failure).
    //
    // It also broke the panel silently: the combo offers only Particles and
    // SurfaceSDF, so a Volume domain DISPLAYED "Smooth Glassy Surface" while
    // the parameter blocks below stayed gated on the real enum — the section
    // opened with a mode selected and no settings under it. Reported as
    // "Liquid Visualization does not open", and it cleared up as soon as
    // anything ran the sim, because that is where the value gets normalised.
    //
    // The consumer-side normalisation stays: it still repairs old .rtp files
    // that literally saved Volume. This just stops manufacturing new ones.
    Fluid::FluidRenderMode fluid_render_mode = Fluid::FluidRenderMode::SurfaceSDF;
    // VolumeFog only: Gaussian sigma, in simulation voxels, applied to the
    // splatted density before it is raymarched (Fluid::spreadFogDensity).
    // The raw splat reaches 8 cells per particle and draws spray as dots;
    // 0 draws it raw. Render-side only -- the solver's grid is not touched.
    float fluid_fog_spread_voxels = 1.5f;
    // VolumeFog only: world-space fBm erosion of the spread density
    // (Fluid::erodeFogDensity). Cuts thin regions into clumps while a cell at
    // full rest packing (density 1) keeps its value. Applied to the grid before
    // upload, so every backend draws the same field. strength 0 = off; size is
    // the largest noise feature in WORLD units (scene metres), independent of
    // voxel size and domain extent. World-anchored: clumps do not travel with
    // moving material.
    float fluid_fog_erosion_strength = 0.0f;
    float fluid_fog_erosion_size = 0.2f;
    int   fluid_fog_erosion_detail = 3;
    int   fluid_fog_erosion_seed = 0;
    // > 0: surface-band erosion for dense bodies, band thickness in WORLD units
    // (Fluid::erodeFogDensity). 0 keeps the thin-fog remap above.
    float fluid_fog_erosion_depth = 0.0f;
    // VolumeFog only: the fog is splatted on a grid this many times finer than
    // the solver grid (1..4), so its edges and clumps are not limited to the
    // simulation cell. Render-side only; memory and upload grow with its cube.
    int   fluid_fog_resolution_multiplier = 1;

    // Particle representation config for explicit spheres. Mirrors
    // ParticleSystemObject.
    Vec3  fluid_particle_color = Vec3(0.40f, 0.65f, 0.95f);
    float fluid_particle_radius_factor = 0.45f;
    float fluid_particle_size_multiplier = 1.0f;
    // Render-only particle refinement. Solver particle count and mass are
    // unchanged; Vulkan raster/RT derive virtual children on demand. Granular
    // domains default to one visible sphere per physical MPM carrier.
    int   fluid_particle_visual_children = 8;
    Fluid::DomainVisualSettings fluid_visual_samples;
    float fluid_particle_visual_size_variation = 0.22f;
    bool  fluid_granular_physical_carriers = true;
    uint64_t fluid_particle_visual_budget =
        Fluid::kFluidRenderProxyDefaultVisualSphereBudget;
    // Icosphere subdivision 0..3 = 20/80/320/1280 triangles per splat. Default
    // 0: a dense splat pool reads as a surface long before facets show, and
    // each level multiplies raster triangles and RT BLAS memory by four.
    int   fluid_particle_subdivisions = 0;
    // Geometry instanced at each splat. 0 = built-in icosphere; 1 = triangles
    // belonging to the named scene node, recentered and normalized once;
    // 2 = icosphere as triangles on RT (mode 0 is the procedural sphere cloud there).
    int   fluid_particle_geometry_mode = 0;
    std::string fluid_particle_geometry_source;
    // Near-camera grain meshes (Fluid/GrainMeshNear.h). With procedural
    // spheres, DEM/MPM/fluid splats closer to the camera than the distance use
    // a generated rock/Voronoi library or flat scene exemplars. While enabled,
    // the primary view uses one shape per carrier; solver physics is unchanged.
    bool  fluid_grain_mesh_near_enabled = false;
    bool fluid_grain_mesh_near_source_materials = false;
    std::string fluid_grain_mesh_near_shape = "scene";
    std::vector<std::string> fluid_grain_mesh_near_sources;
    float fluid_grain_mesh_near_distance = 2.0f;      // metres from the camera
    uint32_t fluid_grain_mesh_near_budget = 200000u;  // mesh instances, nearest-agnostic
    bool  fluid_particle_emissive = false;
    float fluid_particle_emission = 0.0f;
    // Optional: explicit MaterialManager material id for splats. -1 preserves
    // the selected scene object's per-face materials; a built-in sphere reuses
    // the first existing scene material. Drawing fluid particles never creates
    // hidden per-domain materials as a side effect.
    int   fluid_particle_material_id = -1;

    // SurfaceSDF-mode params (level-set narrow-band SDF + density-proxy band).
    Fluid::LevelSetParams fluid_level_set_params;
    float fluid_surface_band_voxels = 0.5f;
    // Whitewater (spray/foam/bubbles) generation — Ihmsen 2012. Off by default.
    Fluid::FoamParams fluid_foam_params;
    // Volume render mode for whitewater: white scattering NanoVDB shader.
    // Lazily created; editable in the foam UI like the liquid volume shader.
    std::shared_ptr<VolumeShader> foam_shader;
    // Index of refraction for the isosurface dielectric boundary. 1.33 = water,
    // 1.5 = glass, 1.0 = no bending. The absorption colour / coefficient that
    // tint the light by depth come from the domain's VolumeShader (NanoVDB
    // Render panel) so the whole "water material" is authored in one place.
    float fluid_surface_ior = 1.33f;
    // Surface roughness 0..1. 0 = mirror-smooth (still/glassy water), higher =
    // choppy / frosted (GGX normal perturbation on the dielectric boundary).
    float fluid_surface_roughness = 0.0f;
    // Whitewater/foam strength 0..1. Whitens high-curvature surface regions
    // (wave crests, breaking edges, splash) via the SDF Laplacian. 0 = off.
    float fluid_surface_foam = 0.0f;
    // Explicit MaterialManager material id shading the SDF isosurface. -1 keeps
    // the built-in Fresnel + Beer-Lambert dielectric (water/glass), which is all
    // this surface could ever be before. When set, the isosurface runs the SAME
    // Principled lobe selection a triangle does — clearcoat, metal, transmission,
    // SSS — so molten glass, lava, mud and chocolate are ordinary material work
    // instead of shader special cases.
    // Deliberately NOT shared with fluid_particle_material_id: splat spheres and
    // the reconstructed surface are two different looks, and silently rewriting
    // one when the other is edited is the kind of surprise this codebase has
    // paid for before.
    int   fluid_surface_material_id = -1;

    // ── Per-substance materials ─────────────────────────────────────────────
    // Overrides `fluid_surface_material_id` for the liquid tagged with a given
    // substance name. Liquid whose substance is not listed here (including all
    // untagged liquid) falls back to the domain material above, so adding this
    // table to an existing domain changes nothing until an entry is made.
    //
    // ★★★ KEYED BY SUBSTANCE NAME, NOT BY EMITTER. At a surface point where two
    // streams have met there is no "which emitter", but there IS a mixture of
    // substances — so this is the only key the shading question can actually be
    // answered with. Two emitters pouring the same substance are one body here.
    //
    // ★★ A material_id of -1 is MEANINGFUL and not "unset": it selects the
    // built-in dielectric (water/glass) for that substance specifically. That is
    // what lets one substance be a full Principled BSDF while another stays the
    // plain refractive liquid, in the same domain and the same isosurface.
    //
    // ★ Bounded on purpose (see kMaxFluidSubstanceMaterials): the composition
    // field carries the two dominant substances per cell, and an unbounded table
    // would imply a per-cell search whose cost is invisible until a scene has
    // dozens of substances.
    struct SubstanceMaterial {
        std::string substance;
        int material_id = -1;
        Fluid::SubstanceRepresentation representation =
            Fluid::SubstanceRepresentation::Inherit;

        // ── PHYSICS, not shading ────────────────────────────────────────────
        // Kinematic viscosity in m^2/s for THIS substance. Negative means
        // "inherit the domain's fluid_params.kinematic_viscosity", matching the
        // -1 convention material_id already uses in this struct.
        //
        // ★ ABSOLUTE UNITS, deliberately not a multiplier of the domain value.
        // A scale factor would make a substance's thickness depend on whatever
        // the domain happened to be set to, so the same chocolate would flow
        // differently in two scenes and neither number would be wrong.
        //
        // ★★ Consumed on the GRID (see buildSubstanceViscosityField): the
        // viscous solve diffuses MAC faces, so a per-particle number has to be
        // gathered into a cell field before it can mean anything. Handing a
        // per-particle value to a grid-wide stage does not crash — it looks
        // like "a bit too runny" and gets buried in a calibration pass.
        float kinematic_viscosity = -1.0f;

        // How readily this substance blends with a DIFFERENT substance where
        // the two meet. 1 = fully miscible (milk into chocolate: a wide, soft
        // gradient). 0 = immiscible (oil in water: a front one ramp wide).
        //
        // ★★★ THIS ACTS ON THE FIELD, NOT ON THE SHADER. Sharpness is a
        // property of the mixture, so the composition producer narrows the
        // transition and every consumer — surface shading today, interfacial
        // tension later — sees the same boundary. A shader-side switch would
        // make the picture disagree with the simulation, which is what the
        // retired `fluid_blend_substance_materials` domain flag did.
        //
        // ★ The PAIR takes the MINIMUM of the two: a substance that refuses to
        // mix refuses on its own, without needing the other to agree.
        float miscibility = 1.0f;

        // State of matter. Solid parcels are rasterized into the grid's solid
        // mask each step, so the liquid flows around them and (with no-slip)
        // clings to them.
        //
        // ★★★ AN AXIS OF ITS OWN, not a second name for `representation`
        // above. Representation is how the parcel is DRAWN; this is what it
        // IS. Reading the render routing as the phase would make a scene's
        // FLOW change the moment somebody switched a display mode.
        //
        // ★ Solid here means "obstacle with mass and velocity", not a rigid
        // body: parcels have no cohesion, so a pile spreads. See
        // Fluid::SubstancePhase for why that boundary is deliberate.
        Fluid::SubstancePhase phase = Fluid::SubstancePhase::Liquid;
    };
    std::vector<SubstanceMaterial> fluid_substance_materials;
    std::map<std::string, Fluid::SourceSplatGeometry> fluid_substance_splat_geometry;

    // Where parcels of each STATE label are drawn (FluidViewResolver). Indexed
    // by Fluid::ParticleLabel. Follow = the substance's view; the default is the
    // design table (spray -> follow, foam/bubble -> splat, mist -> fog). Per label, never
    // per domain: the substance still decides where its body goes.
    Fluid::LabelRoutes fluid_label_routes = Fluid::defaultLabelRoutes();
    Fluid::MatterPhaseOutput fluid_phase_output;

    // ── Solid-phase coupling (domain-wide) ──────────────────────────────────
    // Master switch for the whole solid-phase path: with this off, a substance
    // still REMEMBERS it is solid but no cell is stamped and the solve behaves
    // exactly as it did before phases existed.
    //
    // ★★★ AN OFF SWITCH IS PART OF THE FEATURE, not a nicety. A per-substance
    // phase can only be turned off substance by substance, and the moment a
    // solid misbehaves the user needs ONE control that proves whether it is the
    // cause — without editing (and losing) the authoring they just did. A
    // feature you cannot switch off is a feature you cannot bisect.
    bool fluid_solid_phase_enabled = true;
    // How full of solid parcels a cell must be before it blocks flow, as a
    // fraction of the seed density (particles_per_cell). 0.25 = a quarter.
    //
    // ★★ THE ONE CALIBRATION DIAL of the solid phase, and it is exposed rather
    // than hidden because its two failure modes point in opposite directions
    // and neither announces itself: too low and a stray parcel dams a channel
    // with a full voxel of wall; too high and a thin chunk blocks nothing at
    // all while the panel still says "Solid". The domain's stats line reports
    // parcels and blocked cells separately so this dial can be set by reading,
    // not by guessing.
    float fluid_solid_phase_fill = 0.25f;

    // ── Procedural POROSITY (fermented dough, aerated batter, pumice, foam) ──
    // Amplitude of a 3D noise field SUBTRACTED from the density before the
    // isosurface test, so a pore is a real hole in the level set rather than an
    // alpha cutout. That distinction is the whole point: the surface normal is
    // the field gradient, so the pore RIMS get correct normals, refraction and
    // self-shadowing for free. An alpha cutout gives holes with no rim at all.
    //
    // 0 = off (exactly the surface as before). Sensible range 0..0.4; past ~0.5
    // the field is eaten away faster than the band can close and the body
    // disintegrates rather than becoming porous.
    //
    // ★ These live on the DOMAIN, not on the surface material. The ISO threshold
    // is evaluated in TWO places — the shading march AND
    // nearestSurfaceSDFCrossing, the arbiter that decides where gas hands over
    // to liquid — and if those two disagree by so much as a term, gas is clipped
    // against a surface the shader never draws, with nothing reporting it.
    //
    // ★★ CORRECTION to what this comment used to claim. It said the arbiter "has
    // no access to this domain's material". That is not true and never was:
    // nearestSurfaceSDFCrossing loads the CANDIDATE's own instance
    // (`volumes.v[candidateIndex]`) and passes THAT into sampleIsoField, so it
    // reads iso_material_index and the materials SSBO just like the shading
    // march — it already reads max_steps / step_size / voxel_size off that same
    // struct. Surface OPACITY is driven from the bound material precisely
    // because of this.
    //
    // What is actually ruled out is a material GRAPH driving the threshold: that
    // means running a per-pixel material VM inside the arbiter, which it has no
    // business doing. Porosity stays here anyway — it is a property of the
    // SUBSTANCE (this dough is aerated), not of the look, and relocating it now
    // would silently re-scope every scene that set it.
    float fluid_surface_pore_amount = 0.0f;
    // Feature size in WORLD units (metres): the diameter of a typical bubble.
    // Absolute rather than voxel-relative so changing the domain resolution
    // re-renders the same dough instead of re-sizing its crumb.
    float fluid_surface_pore_scale = 0.05f;
    // Second octave weight 0..1. 0 = one clean bubble size (aerated batter);
    // higher mixes a finer octave in, which is what separates bread crumb
    // (mixed sizes) from packing foam (uniform).
    float fluid_surface_pore_detail = 0.5f;

    // ── Surface COORDINATE SPACE ─────────────────────────────────────────────
    // Which coordinate the isosurface addresses its patterns in — textures, the
    // resin interior, and the porosity lattice, all three through the one
    // materialAnchor() call in volume_closesthit.rchit.
    //
    //   0 = Material : the parcel's own coordinate. Carried by the liquid, so a
    //                  pour takes its texture with it. Default, and identical to
    //                  world for anything that has not moved (the coordinate is
    //                  seeded with the birth position).
    //   1 = Domain   : the container's local space. Moves with a carried tank
    //                  but the liquid flows THROUGH the pattern. This is the
    //                  right answer for something painted on the vessel.
    //   2 = World    : nailed to the room. The behaviour that shipped before
    //                  material coordinates existed, kept because it is a real
    //                  look (a projected pattern) AND because it is the escape
    //                  hatch from the material coordinate's one real weakness:
    //                  it STRETCHES with the flow, so a violently deformed
    //                  splash eventually maps chaotically.
    //
    // ★ Lives on the DOMAIN for the same reason porosity does, one paragraph
    // up: the anchor is read inside sampleIsoField, so nearestSurfaceSDFCrossing
    // — the gas/liquid handover arbiter, which runs for OTHER volumes — reads it
    // too. Put this on the surface material and the arbiter cannot see it, so
    // gas would be clipped against a differently-anchored surface than the one
    // actually drawn. Nothing reports that; it just makes smoke end in the wrong
    // place near the liquid.
    int   fluid_surface_coord_space = 0;

    // ── NOTE on surface OPACITY, which is deliberately NOT a field here ──────
    // Alpha on the isosurface is driven by the BOUND SURFACE MATERIAL's own
    // opacity / opacity_tex, not by a domain knob. It reaches the field the same
    // way porosity does — subtracted from the density BEFORE the ISO test, so a
    // hole is real geometry whose rim normal falls out of the gradient already
    // being computed, rather than an alpha cutout whose edge carries the parent
    // surface's normal and casts no self-shadow.
    //
    // ★ It can live on the material — unlike porosity — because the constraint
    // written two paragraphs up is NOT what it says. nearestSurfaceSDFCrossing
    // loads the CANDIDATE liquid's own instance (`volumes.v[candidateIndex]`)
    // and passes THAT into sampleIsoField, so it reads that domain's
    // iso_material_index and the materials SSBO exactly as the shading march
    // does. The arbiter was never blind to the surface material; it already
    // reads max_steps / step_size / voxel_size off the same struct.
    //
    // What the constraint really rules out is a material GRAPH driving the
    // threshold: that would mean running a per-pixel material VM inside the
    // arbiter. A plain scalar plus one texture fetch is not that. Porosity stays
    // on the domain regardless — it is a property of the substance, and moving
    // it now would be a silent meaning change for every scene that set it.
    //
    // ★ And this is why the isosurface has no any-hit shader and needs none. The
    // volume procedural hit group binds VK_SHADER_UNUSED_KHR for any-hit, while
    // the AABB BLAS is already built non-opaque — the acceleration structure was
    // never the obstacle. Cutting alpha in an any-hit would have been the cheap
    // answer and the rimless one.

    // ImGui debug overlay (cyan blob per particle on top of everything). Used
    // to preview fluid coverage / debug seeding when the RT route hasn't
    // converged yet. Off by default in the post-Phase-2 flow because the
    // Particles render mode draws RT instanced spheres for the same purpose
    // — the overlay on top would just double-paint.
    bool fluid_debug_overlay = false;
};

// The rest temperature a fluid domain's parcels cool toward and are born at:
// the domain's own ambient when it overrides the world, the world's otherwise.
// One definition for the emitter, the seed, the cooling pass and the API
// readout — two opinions about "room temperature" would make freshly emitted
// liquid cool or warm on its first frame for no reason anyone authored.
// Stratification the gas solver runs with, in normalized heat units per metre
// above the domain floor. The solver has no adiabatic cooling (a parcel keeps
// its temperature), so it works in POTENTIAL temperature, whose environmental
// gradient is  dtheta/dz = g/cp - L  (K/m, L = lapse rate). Stable (> 0) for
// L below the dry adiabat 9.76e-3 K/m; an unstable atmosphere gives 0, because
// the solver's restoring term cannot push a parcel UP. Converted to solver
// units by the world's single Kelvin calibration -- the one place that
// conversion is allowed to live (MaterialTemperatureScale).
inline float gasEffectiveStratification(const SimulationGridDomainDesc& domain,
                                        const WorldThermalState& world) {
    if (!domain.gas_inherit_atmosphere) return domain.gas_ambient_stratification;
    constexpr float kCpAir = 1004.0f;  // J/(kg K)
    const float lapse = atmosphere::ambientSnapshot().climate.lapse_rate_k_per_m;
    const float dtheta_dz = std::max(0.0f, atmosphere::kGravity / kCpAir - lapse);
    return dtheta_dz / std::max(1.0f, world.kelvin_per_unit);
}

inline float fluidDomainAmbientKelvin(const SimulationGridDomainDesc& domain,
                                      const WorldThermalState& world) {
    const float k = domain.thermal_override_enabled ? domain.thermal_ambient_kelvin
                                                    : world.ambientKelvin();
    return std::max(1.0f, k);
}

// Per-step telemetry for one Gas domain — the counterpart of
// Fluid::APICSolverStats, which is what the Fluid panel reports. The gas step
// is a hybrid: individual stages run on the device while the rest of the
// operator chain stays in GridFluid::step on the host, so every stage carries
// BOTH a time and where it ran. Without the flag a 0.00 ms row is ambiguous —
// it can mean "ran on the GPU", "was skipped because the channel is off", or
// "the stage is genuinely free at this resolution".
//
// All times are host wall time. The GPU rows are measured around the dispatch
// call, so they include whatever submit/fence the host waited on — that is the
// cost the frame actually pays, not the isolated kernel time.
struct SimulationGasStats {
    // False until a step ran. An idle domain (no source, no content) is skipped
    // wholesale, and reporting the previous step's numbers as if they were
    // current is how "the gas panel shows work but nothing moves" happens.
    bool  stepped = false;

    float total_ms = 0.0f;      // whole per-domain gas step, host wall time
    float voxelize_ms = 0.0f;   // collider stamp into grid.solid + face weights
    float inventory_advection_ms = 0.0f; // physical kg/J sidecar transport
    std::string inventory_transport = "idle";
    uint64_t inventory_grid_upload_bytes = 0;
    uint64_t inventory_grid_download_bytes = 0;
    uint64_t inventory_snapshot_download_bytes = 0;
    uint64_t inventory_query_download_bytes = 0;
    bool inventory_step_held = false;
    std::string inventory_error;
    float analysis_ms = 0.0f;   // the post-step O(cells) field scan below

    // Device stages, in execution order.
    float gpu_collider_source_ms = 0.0f;   // collider Gas Interaction injection
    float gpu_msf_ms = 0.0f;               // Material State Field thermal gather
    float gpu_surface_exchange_ms = 0.0f;
    float gpu_source_upload_ms = 0.0f;     // host scalar sources -> device
    float gpu_velocity_advect_ms = 0.0f;
    float gpu_scalar_advect_ms = 0.0f;
    float gpu_combustion_ms = 0.0f;
    float gpu_body_forces_ms = 0.0f;       // vel upload + buoyancy/fields/vorticity/turbulence + readback
    float gpu_dissipation_ms = 0.0f;       // velocity loss + clamp
    float gpu_pressure_ms = 0.0f;          // projection
    float gpu_publish_ms = 0.0f;           // final scalar publication for the RT bridge
    float gpu_majorant_ms = 0.0f;          // per-block density max for the RT empty-space skip
    float gpu_surface_dust_ms = 0.0f;      // wind lofting dust off the floor
    float gpu_scalar_dissipate_ms = 0.0f;  // density/temperature/fuel decay

    // ***** THE ONE STRUCTURAL READBACK, AND IT USED TO BE INVISIBLE.
    //
    // gasSyncGridToHost brings every device-only field home before the HOST
    // solver (boundaries + solids) runs in the middle of the device chain. It
    // sat between two marks and was billed to neither: cpu_total_ms did not
    // grow, total_ms silently carried it.
    //
    // ** THIS ROW EXISTS BECAUSE OF WHAT COMES NEXT. Moving boundaries+solids
    // to the GPU is worth exactly this number, so without it that work would be
    // done and then measured with the instrument blind to its own prize.
    float gpu_host_sync_ms = 0.0f;         // readback before GridFluid::step

    // Block-granularity occupancy, from the majorant kernel's compacted list.
    // -1 = not measured (no GPU path, or the readback failed); 0 really means
    // an empty grid. Blocks are kGasMajorantBlock^3, so this is the number the
    // sparse-dispatch work is worth judging by - NOT the active CELL count,
    // which is always the more flattering of the two.
    int active_blocks = -1;
    int total_blocks = 0;

    // Host operator chain that still had to run (stages the device covered are
    // switched off inside it, so its rows are the true CPU residual).
    GridFluid::GasSolverStats cpu;

    // Where each stage ran this step. A false flag with a 0 ms CPU row means the
    // stage did not run at all (channel off / feature disabled).
    bool velocity_advect_on_gpu = false;
    bool scalar_advect_on_gpu = false;
    bool combustion_on_gpu = false;
    bool buoyancy_on_gpu = false;
    bool force_fields_on_gpu = false;
    bool vorticity_on_gpu = false;
    bool turbulence_on_gpu = false;
    bool dissipation_on_gpu = false;
    bool pressure_on_gpu = false;

    // ── Field measurements (post-step scan) ──────────────────────────────────
    std::size_t cell_count = 0;
    std::size_t active_density_cells = 0; // gas density only; never liquid SDF
    std::size_t active_fuel_cells = 0;   // fuel > 1e-4
    std::size_t burning_cells = 0;       // flame/interaction field lit
    // The combustion pass itself (FG1): cells that burned, were throttled by
    // oxygen, or read hot only through steam's virtual temperature.
    GridFluid::CombustionStats combustion;
    std::size_t solid_cells = 0;         // collider-occupied cells
    std::size_t liquid_boundary_cells = 0;
    Vec3 liquid_boundary_mean_velocity;
    float max_density = 0.0f;
    float max_temperature = 0.0f;
    float total_density = 0.0f;          // smoke mass proxy (sum over cells)
    float total_fuel = 0.0f;
    float max_speed = 0.0f;              // max |v| over MAC faces, world units/s
    // max_speed * dt / voxel_size. Above 1 the semi-Lagrangian trace jumps more
    // than a cell per step: detail smears and the projection fights it.
    float cfl = 0.0f;
    // Dense host storage for this domain's channels (grid.* vectors).
    std::size_t grid_memory_bytes = 0;

    // ── Fog water (Fluid::adjustGasSaturation), this step ────────────────────
    // Saturation adjustment between the cell's vapour and its condensate (fog
    // water), latent heat to/from the air; autoconversion of fog water above
    // the domain's onset (and everything above its ceiling) into rain water,
    // which falls and becomes liquid. `saturation_measured` false = it did not
    // run (no inventory, no condensable substance), not "nothing condensed".
    bool   saturation_measured = false;
    std::string condensable_substance;   // whose Tb/L/M saturation used
    double fog_condensed_kg = 0.0;       // vapour -> fog water
    double fog_evaporated_kg = 0.0;      // fog water -> vapour
    double fog_latent_to_air_j = 0.0;    // net latent heat into the air (+ warms)
    double fog_autoconverted_kg = 0.0;   // fog water -> rain water
    // Rain water that became liquid this step: born as parcels where it
    // pooled, plus absorbed by liquid surface parcels it landed on.
    double rained_kg = 0.0;
    double rain_absorbed_kg = 0.0;       // the absorbed part of rained_kg
    std::size_t rain_parcels = 0;
    float  saturation_ms = 0.0f;
};

// What the last seed settle did (settleGridDomains). steps counts relaxation
// steps; first/residual are the 95th percentile of per-carrier displacement
// in the first and the last of them (m per step). plateau: stopped because
// the displacement stopped falling (the solver's floor), not at rest.
// What the last seed did. requested = non-solid cells of the authored region
// (Fill Domain: the TARGET level) x particles per cell; a smaller emitted
// count means the particle budget cut the seed, and since seedBox fills from
// the floor up, the missing parcels are the top layers (top_y says where the
// liquid really ends). Reported and logged, never silent.
struct SimulationSeedStats {
    bool  ran = false;
    bool  truncated = false;
    std::size_t requested = 0;
    std::size_t emitted = 0;
    float top_y = 0.0f;
    float region_top_y = 0.0f;
    // Why a seed emitted nothing it was asked for (Mesh Volume: object
    // missing, or a mesh with no inside on this grid). Empty on success.
    std::string error;
};

struct SimulationSeedSettleStats {
    bool  pending = false;
    bool  ran = false;
    bool  converged = false;
    bool  plateau = false;
    int   steps = 0;
    int   measured_steps = 0;  // steps with at least one matched carrier
    std::size_t particles = 0;
    float first_p95_m = 0.0f;
    float residual_p95_m = 0.0f;
    float ms = 0.0f;
};

// Per-frame displacement of a carrier sample, matched by particle id
// (measureFrameMotion): what the carriers did, not what their velocity says.
struct SimulationMotionProbe {
    std::vector<uint64_t> ids;
    std::vector<Vec3> positions;
    std::vector<Vec3> index_positions;  // same sample, for matching without ids
    std::size_t population = 0;         // particle count when sampled
    std::size_t samples = 0;
    float mean_m = 0.0f;
    float p95_m = 0.0f;
    float max_m = 0.0f;
};

// Live scheduler slot of one grid domain, parallel to gridDomains(). Lives
// beside (not inside) SimulationGridDomainState because the states are cleared
// on every rewind/cache restore and a sleeping domain must stay asleep across
// that. Written by the domain scheduler; the step loop only reads `state` and
// maintains `steps` / `buffers_released`.
struct GridDomainRuntimeSlot {
    DomainRuntimeState state = DomainRuntimeState::Active;
    bool buffers_released = false; // Dormant release already performed
    uint64_t steps = 0;            // steps taken since the slot was created
};

struct SimulationGridDomainState {
    // Mirror of the desc's type so consumers (renderer, timeline cache, UI)
    // can branch on type without holding a desc reference.
    SimulationDomainType type = SimulationDomainType::Matter;
    bool gas_lane_enabled = true;
    bool liquid_lane_enabled = true;
    Vec3 bounds_min = Vec3(-2.5f, 0.0f, -2.5f);
    Vec3 bounds_max = Vec3(2.5f, 5.0f, 2.5f);
    int resolution_x = 0;
    int resolution_y = 0;
    int resolution_z = 0;
    float voxel_size = 0.1f;
    uint32_t channels = 0u;
    bool valid = false;
    uint64_t version = 0;
    double render_physical_time = 0.0;
    bool visual_cache_unavailable = false;
    mutable std::shared_ptr<const Fluid::DomainVisualState> visual_samples;
    // MAC staggered storage. For Gas this is the source of truth (advected
    // density/temperature/fuel). For Fluid this is per-step scratch for the
    // pressure projection; the source of truth is `particles`.
    FluidSim::FluidGrid grid;
    // Matter domains keep gas in `grid` (the renderer and gas solver's existing
    // authority) and APIC scratch in this parallel grid. Both share the same
    // initial layout; phase consumers select their grid through MatterPhaseGrid.
    // Particles remain the liquid authority.
    // Legacy Gas/Fluid domains leave it empty, preserving their storage/layout.
    FluidSim::FluidGrid matter_liquid_grid;
    bool matter_liquid_active = false;
    Vec3 logical_bounds_min;
    Vec3 logical_bounds_max;
    bool logical_bounds_valid = false;
    uint64_t phase_config_hash = 0;
    // Physical gas-phase inventory. The legacy gas density/fuel/temperature
    // channels are dimensionless solver/render tracers; these sidecars carry
    // the kg and J deposited by phase exchange without changing that ABI.
    std::vector<float> gas_phase_mass_kg;
    std::vector<float> gas_phase_energy_j;
    // Condensed water carried by the air (fog/cloud water), kg per gas cell.
    // gas_phase_mass_kg is VAPOUR only; gas_phase_energy_j is the energy of
    // ALL the water in the cell (vapour c*T + L per kg, condensate c*T per kg).
    // Same units as the atmosphere layer: kg/m^3 = kg / cell volume.
    std::vector<float> gas_phase_condensate_kg;
    // Rain water: autoconverted fog water riding the air and falling through
    // it at its terminal speed, kg per cell, and its OWN sensible energy (J) - it
    // is not in gas_phase_energy_j, so the two advect as their own pair. Rain
    // that lands on liquid is absorbed; where it pools to a whole liquid
    // parcel it becomes one.
    std::vector<float> gas_phase_rain_kg;
    std::vector<float> gas_phase_rain_energy_j;
    // Non-condensable gas: fuel vapour and combustion products, kg per cell,
    // carried by the wind like the vapour. Its energy is in gas_phase_energy_j.
    // The saturation adjustment never touches it (it is not the domain's water).
    std::vector<float> gas_phase_foreign_kg;
    Fluid::GasSourceImages gas_source_images;
    std::weak_ptr<Fluid::GasSourceDevice> gas_source_device;
    bool gas_source_device_current = false;
    // Fog or rain water may be present (set by a condensate deposit, refreshed
    // by the saturation pass). Gates the pass on gas domains without a
    // thermal chain.
    bool gas_liquid_water_present = false;
    // Rain landing cells: the surface exchange marks the air cell above each
    // liquid surface parcel with the current stamp; the rain fall stops there
    // and advances the stamp. Transient (per step), not cached.
    std::vector<uint32_t> gas_rain_landing;
    uint32_t gas_rain_stamp = 1;
    // Rain absorbed by liquid surface parcels since the last saturation pass
    // (the surface exchange runs first in the step), reported by that pass.
    double gas_rain_absorbed_pending_kg = 0.0;
    std::weak_ptr<Fluid::GasInventoryDevice> gas_inventory_device;
    uint64_t gas_inventory_revision = 0;
    std::string gas_inventory_error;
    std::map<uint32_t, Fluid::GasPhaseMomentumDeposit> gas_phase_pending_momentum;
    // ★★★ Particles destroyed by COMBUSTION, cumulative for this run.
    //
    // The emitter's capacity gate compares the live particle count against
    // fluid_max_particles, so any removal frees quota and the source refills it.
    // That is right for a fountain draining through an open boundary and wrong
    // for a body that burned: burning DESTROYS material, it does not return
    // budget. Without this the plastic never shrinks — the emitter simply keeps
    // pace with the flame and the object looks static at the ceiling.
    //
    // ★ The distinguishing fact is never "how many particles left" but WHY they
    // left, which is exactly what the old dead-band could not know: it was sized
    // (max_p/100) for reseed trim jitter, a few particles either way, while burn
    // loss is one-directional and unbounded and crosses that band instantly.
    //
    // Reset with the simulation, not per frame — it is a running total.
    std::size_t burned_particles = 0;
    // Emission the Max Particles ceiling withheld, summed over this domain's
    // liquid sources: last step and since the reset (kg). > 0 means the
    // sources are not pouring their authored rate (MatterDomainSources.inl).
    double emission_withheld_kg_step = 0.0;
    double emission_withheld_kg_total = 0.0;
    std::size_t active_density_cells = 0;
    float max_density = 0.0f;
    // Inclusive active-density cell bounds. Empty when max < min. Used by the
    // dense Vulkan RT bridge to ray-march only the occupied sub-domain.
    int active_density_min[3] = {0, 0, 0};
    int active_density_max[3] = {-1, -1, -1};
    // Gas runtime telemetry. The authored domain.backend is only the requested
    // backend; this reports what the most recent solver step actually executed.
    bool gas_gpu_requested = false;
    bool gas_gpu_active = false;
    bool gas_gpu_partial = false;
    std::string gas_compute_status = "Not stepped";
    SimulationGasStats gas_stats;
    // ── Molten-transfer substance guard, incremental ─────────────────────────
    // Mixing two molten substances in one APIC domain is rejected, which used to
    // mean scanning every particle's substance tag on every transfer request —
    // O(alive) per request per frame, and worst on the SUCCESS path where no tag
    // mismatches and the scan runs to the end. Only particles appended since the
    // last accepted scan can carry a new tag, so remember where the last clean
    // scan stopped. Reset (count = 0) whenever the tag changes or the SoA shrinks.
    uint32_t molten_scan_tag = 0u;
    std::size_t molten_scan_count = 0u;
    // Fluid-only runtime state. Empty for Gas domains.
    Fluid::FluidParticles particles;
    Fluid::APICSolverStats fluid_stats;
    Fluid::MatterAudioStats audio_stats;
    Fluid::ParticleLabelStepStats particle_label_stats;
    // Thermal-liquid readout (cooling / freezing / ν(T)). Kept beside
    // fluid_stats rather than inside it: Fluid::step resets its stats on entry,
    // and the thermal chain runs once per FRAME, before the solver.
    Fluid::ThermalLiquidStats thermal_stats;
    SimulationSeedSettleStats settle_stats;
    SimulationSeedStats seed_stats;
    SimulationMotionProbe motion_probe;
    SimulationComputeContext::TransferStats fluid_transfer_stats;
    // Whitewater secondary particles (spray/foam/bubbles). Render-only — never
    // fed back into the pressure solve, so it cannot affect liquid mass.
    Fluid::FoamParticles foam;
    Fluid::FoamStats     foam_stats;
    Vec3 domain_motion_delta = Vec3(0.0f, 0.0f, 0.0f);
};

struct SimulationGridDomainMGLevelBuffers {
    ComputeBufferHandle mask; // >0.5 fluid, 0 air, <-0.5 solid
    ComputeBufferHandle rhs;
    ComputeBufferHandle z;
    ComputeBufferHandle diag;
    int nx = 0;
    int ny = 0;
    int nz = 0;
};

struct SimulationGpuFoamRenderBuffer {
    // Packed float4 spheres: xyz = world-space centre, w = sphere radius.
    // Produced by simulation compute and intended for render-backend interop.
    ComputeBufferHandle spheres;
    std::size_t count = 0;
    std::size_t capacity = 0;
    uint64_t version = 0;
    float radius = 0.0f;

    bool valid() const { return spheres.valid() && count > 0; }
};

// Backend-neutral publication record for Vulkan RT live-volume consumption.
// Addresses are zero until buffers are resident on an address-capable Vulkan
// compute backend. NanoVDB remains the bake/export path.
struct SimulationGasGpuFieldView {
    uint64_t density_address = 0;
    uint64_t temperature_address = 0;
    uint64_t fuel_address = 0;
    uint64_t flame_address = 0;
    // Per-block maximum density (kGasMajorantBlock^3 cells per entry). Lets the
    // RT volume march skip empty blocks; a dense domain has no other
    // empty-space acceleration. Zero when the majorant pass has not run, and
    // the shader must then fall back to marching every step — a stale or
    // missing majorant may never be treated as "empty".
    uint64_t majorant_address = 0;
    // Emitting-block list ([0] = count, [1..] = block indices) for volume
    // emission NEE. Shares the majorant's block layout.
    uint64_t emissive_list_address = 0;
    int emissive_capacity = 0;
    int majorant_dim_x = 0;
    int majorant_dim_y = 0;
    int majorant_dim_z = 0;
    int majorant_block = 0;
    int resolution_x = 0;
    int resolution_y = 0;
    int resolution_z = 0;
    Vec3 origin = Vec3(0.0f);
    float voxel_size = 0.0f;
    uint64_t version = 0;

    bool valid() const {
        return density_address != 0 &&
               resolution_x > 0 && resolution_y > 0 && resolution_z > 0;
    }
};

// Cells per axis in one majorant block. Must match MAJORANT_BLOCK in
// shaders/sim_gas_majorant.comp and the DDA in volume_closesthit.rchit.
inline constexpr int kGasMajorantBlock = 8;
// Emitting blocks the volume march can sample. Bounded because the list is
// walked per scatter sample; overflow keeps the fire lit from a subset
// rather than dropping it.
inline constexpr int kGasEmissiveListCapacity = 4096;

namespace Fluid { struct MatterGpuRuntime; }

struct SimulationGridDomainComputeBuffers {
    Fluid::MatterGpuModelView matter_model;
    std::shared_ptr<Fluid::MatterGpuRuntime> matter_runtime;
    ComputeBufferHandle vel_x;
    ComputeBufferHandle vel_y;
    ComputeBufferHandle vel_z;
    ComputeBufferHandle density;
    ComputeBufferHandle temperature;
    ComputeBufferHandle fuel;
    ComputeBufferHandle interaction;
    ComputeBufferHandle pressure;
    ComputeBufferHandle divergence;

    // === DEVICE UPLOAD LEDGER ==============================================
    // MEASURED 2026-09-20: every gas stage ran upload -> dispatch ->
    // synchronize -> download, SEVEN times per step. On a 130x200x130 domain
    // each grid field is ~13 MB and the panel counted 35 uploads plus 20
    // downloads per step. Consecutive GPU stages were re-uploading exactly what
    // the previous stage had just downloaded.
    //
    // ** THE ROUND TRIPS ARE NOT ALL GRATUITOUS. GridFluid::step runs on the
    // HOST in the middle of the GPU chain (boundaries + solids, 40 ms), so one
    // download/upload pair around it is structural, not waste. What this ledger
    // removes is the repetition BETWEEN consecutive device stages.
    //
    // One bit per field, meaning "the device copy is current". Set after an
    // upload and after a download (both copies then agree), cleared whenever
    // the host writes. Downloads are deliberately left in place: with the host
    // copy always refreshed, a missed invalidation costs a redundant upload
    // instead of a silently stale read.
    //
    // ** THE DEFAULT MUST BE ZERO. A cleared ledger means "upload everything",
    // which is merely slow. The opposite default would claim a freshly
    // allocated buffer already held the field, and the solver would advect
    // uninitialised memory - fast, silent and wrong.
    enum class GridField : uint32_t {
        VelX = 0, VelY, VelZ, Density, Temperature, Fuel, Interaction,
        Pressure, Divergence, Count
    };

    // ***** THREE STATES, NOT TWO - AND THE THIRD IS THE WHOLE POINT.
    //
    // The first version of this ledger held one bit meaning "device == host".
    // That is enough to skip a redundant UPLOAD, and no more: it cannot express
    // "the device holds the only copy", so every stage still had to read its
    // result back before the next one could use it. MEASURED 2026-09-21: those
    // readbacks are what cap the gas step at 4.7-7.3 GB/s while a kernel that
    // never leaves the device (sim_gas_majorant) runs at 125 GB/s on the same
    // GPU in the same step.
    //
    // Two bits per field:
    //
    //   device_current | host_current | meaning
    //   ---------------+--------------+------------------------------------
    //        1         |      1       | copies agree - either side may read
    //        1         |      0       | DEVICE ONLY - host must download first
    //        0         |      1       | host only - device must upload first
    //        0         |      0       | neither is known good (fresh buffers)
    //
    // ** THE DEFAULT MUST BE (0,0) FOR device AND 1 FOR host. A cleared device
    // bit means "upload before use", which is merely slow. The opposite default
    // would claim a freshly allocated buffer already held the field and the
    // solver would advect uninitialised memory - fast, silent and wrong.
    //
    // ** AND THE HOST BIT HAS THE MIRROR TRAP. Clearing it wrongly makes the
    // host download something it did not need (slow). LEAVING IT SET wrongly
    // makes a host stage read a field the device has already moved on from -
    // which is not a crash, it is a field that is one step behind everywhere.
    uint32_t device_current = 0;
    uint32_t host_current = ~0u;

    static uint32_t gridFieldBit(GridField f) {
        return 1u << static_cast<uint32_t>(f);
    }
    bool deviceHasCurrent(GridField f) const {
        return (device_current & gridFieldBit(f)) != 0u;
    }
    bool hostHasCurrent(GridField f) const {
        return (host_current & gridFieldBit(f)) != 0u;
    }
    // Both copies agree: after an upload, or after a readback.
    void markSynced(GridField f) {
        device_current |= gridFieldBit(f);
        host_current |= gridFieldBit(f);
    }
    // Kept as the old name so the readback sites read naturally.
    void markDeviceCurrent(GridField f) { markSynced(f); }
    // The host wrote this field, so the device copy is stale.
    void markHostWrote(GridField f) {
        host_current |= gridFieldBit(f);
        device_current &= ~gridFieldBit(f);
    }
    // ** A KERNEL WROTE THIS FIELD AND NOBODY READ IT BACK. This is the state
    // the one-bit ledger could not hold, and the reason the GPU sub-chain can
    // now run without a readback between its stages.
    void markDeviceWrote(GridField f) {
        device_current |= gridFieldBit(f);
        host_current &= ~gridFieldBit(f);
    }
    // Any host stage that touches the grid, plus reset/resize/cache scrub.
    // Deliberately blunt: a handful of call sites instead of dozens of write
    // points, and over-invalidating costs a transfer while under-invalidating
    // is wrong. The host becomes authoritative for everything.
    void invalidateDeviceCopies() {
        device_current = 0;
        host_current = ~0u;
    }
    // ★ `anyDeviceOnly()` USED TO LIVE HERE AND WAS REMOVED, not left unused.
    // Pressure and divergence are device-only by design now, so it answered
    // "something is stale" unconditionally. A predicate that can only return
    // one value is worse than no predicate: it reads like a test. Ask
    // hostHasCurrent(field) about the field you actually need.

    // Per-block density maximum consumed by the RT volume march. Sized from the
    // block resolution, which is tracked separately from the cell resolution so
    // a domain resize reallocates it instead of publishing a majorant that
    // describes the old grid.
    ComputeBufferHandle gas_majorant;
    int gas_majorant_dim[3] = {0, 0, 0};
    bool gas_majorant_valid = false;
    // Compact list of emitting blocks: [0] = count, [1..] = block indices.
    // Lets the RT volume march sample the fire directly instead of waiting for
    // a random bounce to land in it. Device-resident end to end — the host
    // never reads it, so producing it costs no sync.
    ComputeBufferHandle gas_emissive_list;
    bool gas_emissive_valid = false;
    // Blocks the solver must step. Built by the same kernel as the majorant,
    // read back as a single count. -1 = not measured this step, which is NOT
    // the same as 0 and must not be reported as "the grid is empty".
    ComputeBufferHandle gas_active_blocks;
    // One float per ground column (nx * nz): the dust reservoir the surface
    // source draws down. Tiny next to a field - 68 KB at this resolution -
    // which is why it is round-tripped every step instead of tracked.
    ComputeBufferHandle gas_surface_dust_supply;
    // ── max |v| reduced on the device ────────────────────────────────────────
    //
    // ★★★ THIS ONE FLOAT IS WHAT KEEPS 85 MB AT HOME. max_speed and the CFL
    // number were the last per-step reason the velocity field had to be
    // downloaded; the host scan that produced them looked like a ~10 ms item
    // and was actually the gate on the largest transfer in the step.
    //
    // Stored as the raw uint bit pattern because the kernel reduces with
    // atomicMax on uints (exact for non-negative floats, and uint atomics are
    // core Vulkan where float atomics are an extension).
    ComputeBufferHandle gas_velocity_max_abs;
    // Host mirror, filled by the end-of-step readback. NEGATIVE means NOT
    // MEASURED this step - the host must then fall back to its own scan rather
    // than report 0.0, which would read as "the gas has stopped".
    float gas_velocity_max_abs_host = -1.0f;
    // True only when THIS step actually dispatched the reduction. Separate from
    // the value above because "the kernel ran" and "the result is home" are two
    // different facts, and the readback sits several stages later.
    bool gas_velocity_max_abs_valid = false;
    int gas_active_block_count = -1;
    ComputeBufferHandle scratch_vel_x;
    ComputeBufferHandle scratch_vel_y;
    ComputeBufferHandle scratch_vel_z;
    // MPM grid contact reads the face velocities from this snapshot while it
    // rewrites them (sim_matter_mpm_boundary). Not scratch_vel_*: that is the
    // MPM lane's FLIP baseline.
    ComputeBufferHandle mpm_contact_snapshot_x;
    ComputeBufferHandle mpm_contact_snapshot_y;
    ComputeBufferHandle mpm_contact_snapshot_z;
    ComputeBufferHandle scratch_scalar;
    // MacCormack second-pass targets. The correction kernels read the original
    // field AND the forward-advected field while writing a third, so the result
    // cannot alias either input.
    ComputeBufferHandle scratch_scalar2;
    ComputeBufferHandle scratch2_vel_x;
    ComputeBufferHandle scratch2_vel_y;
    ComputeBufferHandle scratch2_vel_z;
    // Cell-centred kinematic viscosity (m^2/s) for the variable-coefficient
    // viscous solve. Its own allocation rather than a reuse of scratch_scalar2:
    // that one belongs to the gas MacCormack pass, and although a domain is
    // never fluid and gas in the same step, this file has been bitten more than
    // once by state shared on a reasoning that a later reader has to rebuild.
    ComputeBufferHandle substance_viscosity;
    ComputeBufferHandle fluid_positions;
    ComputeBufferHandle fluid_prev_positions;
    ComputeBufferHandle fluid_velocities;
    ComputeBufferHandle fluid_affine;
    // GPU mirror of FluidParticles::mass_fraction. Kept separate so existing
    // APIC kernels retain their buffer ABI while lifecycle support is added.
    ComputeBufferHandle fluid_mass_fraction;
    // Same-frame particle-state classification. Dense radius-sized bins avoid
    // a device prefix scan; any capacity overflow rejects the GPU result and
    // falls back to the exact CPU classifier.
    ComputeBufferHandle label_bin_counts;
    ComputeBufferHandle label_bin_items;
    ComputeBufferHandle label_flags;
    ComputeBufferHandle label_stats;
    std::size_t label_bin_count_capacity = 0;
    std::size_t label_bin_item_capacity = 0;
    std::size_t label_flag_capacity = 0;
    std::size_t label_stat_capacity = 0;
    Fluid::Granular::GpuBuffers granular;
    ComputeBufferHandle foam_positions;
    SimulationGpuFoamRenderBuffer foam_render;
    // Whitewater spawn-potential pass (GPU port of stepFoam's phase 3, which
    // measured 66.5% of the whole CPU foam cost and scales with the FLUID
    // particle count). foam_bin_counts holds one occupancy counter per cell plus
    // a trailing OVERFLOW tally; foam_bin_items is the fixed-capacity bucket grid
    // that replaces the host's serial CSR (no prefix scan, no extra sync).
    ComputeBufferHandle foam_bin_counts;
    ComputeBufferHandle foam_bin_items;
    ComputeBufferHandle foam_expected;
    ComputeBufferHandle foam_eligible;
    std::size_t foam_eligible_capacity = 0;
    int foam_bin_allocated_cells = 0;
    Fluid::WhitewaterBinWindow foam_bin_window;
    int foam_bin_cell_capacity = 0;   // allocated max_per_cell
    int foam_bin_cell_count = 0;      // allocated cell count
    std::size_t foam_expected_capacity = 0;  // particles the expected buffer holds
    // One-frame pipeline: a dispatch is in flight and its result is read at the
    // START of the next step, by which time the GPU has long finished it. Reading
    // it in the same step cost 17.29 ms of pure waiting — the kernel itself is
    // ~1-2 ms of work and the transfer ~0.1 ms.
    bool foam_expected_pending = false;
    std::size_t foam_expected_pending_count = 0;
    // Foam-side classification gather (sim_foam_neigh). Once the criterion moved to
    // the device this became the dominant remaining cost — 11.35 ms of 14.98 ms —
    // and it reuses the bucket grid above, so it only adds a foam-position upload.
    // Dispatched at the END of a step over the final foam array and consumed at the
    // start of the next, which is the only ordering where the indices still line up:
    // nothing mutates foam in between. The generation stamp catches a cache scrub or
    // reset landing in that gap, which a length check alone would miss.
    ComputeBufferHandle foam_neigh;
    std::size_t foam_positions_capacity = 0;
    std::size_t foam_neigh_capacity = 0;
    bool foam_neigh_pending = false;
    std::size_t foam_neigh_pending_count = 0;
    uint64_t foam_neigh_pending_generation = 0;
    // Set by runGpuFoamCriteria once this step's bins are built. The neighbour pass
    // reads those bins, so without a fresh build it must not run at all (stale bins
    // would silently classify against last step's liquid, or a resized grid).
    bool foam_bin_ready_this_step = false;
    // Float buffer (0.0f = air, 1.0f = fluid cell). Rebuilt from particle
    // positions every step before GPU pressure projection.
    ComputeBufferHandle fluid_mask;
    // Compact, frame-constant collider cells for GPU granular occupancy.
    ComputeBufferHandle fluid_mask_solid_indices;
    // APIC Wind surface-drag: one ordered-float height per XZ grid column.
    ComputeBufferHandle fluid_surface_columns;
    // sim_gas_combustion counters (FG1): burning / inerted / steam-masked
    // cells, the lowest oxygen fraction and the burned fuel, 20 bytes read
    // after the stage.
    ComputeBufferHandle gas_combustion_counters;
    // Gas collider coupling (all GPU backends): cell-centred solid occupancy
    // (0=open, 1=solid) plus moving-wall linear velocity components.
    ComputeBufferHandle gas_solid_mask;
    Fluid::GasInventoryGpuBuffers gas_inventory;
    std::shared_ptr<Fluid::GasSourceDevice> gas_source_owner;
    ComputeBufferHandle gas_solid_vel_x;
    ComputeBufferHandle gas_solid_vel_y;
    ComputeBufferHandle gas_solid_vel_z;
    ComputeBufferHandle gas_source_density;
    ComputeBufferHandle gas_source_temperature;
    ComputeBufferHandle gas_source_fuel;
    ComputeBufferHandle gas_source_flame;
    ComputeBufferHandle gas_source_band;
    // Material State Field scatter accumulators, one uint per cell. Fixed-point
    // because GL_EXT_shader_atomic_float is optional and Vulkan is the primary
    // backend — hardware independence outranks the convenience. Cleared by the
    // resolve pass itself, so they need no separate zero-fill dispatch.
    ComputeBufferHandle msf_accum_fuel;
    ComputeBufferHandle msf_accum_density;
    ComputeBufferHandle msf_accum_heat;
    ComputeBufferHandle msf_accum_flame;
    // Signed surface<->air convection heat (sim_msf_gather), normalized
    // temperature change of the cell in 1/kMsfConvectFixedPoint units. Its own
    // buffer because the exchange is two-way and much finer than pyrolysis heat.
    ComputeBufferHandle msf_accum_convect;
    // GPU MGPCG (Layer A: Jacobi-preconditioned CG) scratch. Solves the same
    // free-surface Poisson system as the SOR path; allocated lazily alongside
    // the cell buffers. cg_partials holds per-block double partial sums for the
    // dot-product reductions (downloaded + summed on host for stability).
    ComputeBufferHandle cg_residual;   // r
    ComputeBufferHandle cg_z;          // z = M^-1 r
    ComputeBufferHandle cg_search;     // s (search direction)
    ComputeBufferHandle cg_As;         // As = A*s
    ComputeBufferHandle cg_diag;       // diagonal (in-bounds neighbour count)
    ComputeBufferHandle cg_partials;   // double[] block partial sums
    // Device-resident CG scalars (Vulkan fast path): [0]=sigma [1]=sigma0
    // [2]=sAs [3]=alpha [4]=beta [5]=sigma_new [6]=degenerate flag. Keeping
    // alpha/beta on the GPU collapses the per-dot submit+fence round-trips
    // (the dominant Vulkan MGPCG cost) into one tiny download every K iters.
    ComputeBufferHandle cg_scalars;    // double[7]
    Fluid::SparsePressureGpuStorage sparse_pressure;
    Fluid::SparseViscosityGpuStorage sparse_viscosity;
    Fluid::ViscosityPcgStorage viscosity_pcg;
    Fluid::SparseMacTransferGpuStorage sparse_mac_transfer;
    // Variational solid coupling (GPU Stage 1): MAC-face fractional open weights
    // (uint8_t->float conversion happens on upload) and per-cell solid velocity.
    ComputeBufferHandle var_u_weight;   // float[(nx+1)*ny*nz]
    ComputeBufferHandle var_v_weight;   // float[nx*(ny+1)*nz]
    ComputeBufferHandle var_w_weight;   // float[nx*ny*(nz+1)]
    ComputeBufferHandle var_svx;        // float[nx*ny*nz]
    ComputeBufferHandle var_svy;        // float[nx*ny*nz]
    ComputeBufferHandle var_svz;        // float[nx*ny*nz]
    // Per-cell collider contact surface (grid.solid_contact_*), MPM walls only.
    ComputeBufferHandle var_contact_friction;  // float[nx*ny*nz], Coulomb mu
    ComputeBufferHandle var_contact_adhesion;  // float[nx*ny*nz], Pa
    ComputeBufferHandle var_solid_phi;         // float[nx*ny*nz], grid.solid_phi (m)
    ComputeBufferHandle var_fluid_phi;  // float[nx*ny*nz] (GFM level-set narrow-band)
    // MGPCG Layer B: geometric multigrid V-cycle coarse levels used as the
    // pressure preconditioner on CUDA. Empty or partially invalid => Layer A
    // Jacobi preconditioner remains the fallback.
    std::vector<SimulationGridDomainMGLevelBuffers> mg_levels;
    std::size_t fluid_particle_capacity = 0;
    std::size_t fluid_uploaded_particle_count = 0;
    uint64_t fluid_normalize_window_cells = 0;
    bool fluid_normalize_window_used = false;
    bool fluid_mask_device_valid = false;
    // H1 B5: the variational weights carry the grains' pore fraction and the
    // solid velocity of non-solid cells is the grains' mean velocity; the
    // projection then uses sim_fluid_divergence_porous. Set only for the
    // duration of one grain-domain liquid step.
    bool porous_solid_velocity = false;
    int resolution_x = 0;
    int resolution_y = 0;
    int resolution_z = 0;
    ComputeBackendType backend = ComputeBackendType::CPU;
    // GPU-resident simulation fields flag. When true, GPU compute kernels
    // operate directly between persistent VRAM buffers without host round-trips.
    bool gpu_resident_fields_valid = false;
    uint32_t fluid_prev_count = 0;
    uint64_t fluid_prev_version = 0;
    Fluid::MatterDeviceResidencyState residency;
};

struct SimulationFlowSourceDesc {
    enum class Phase {
        Gas = 0,
        Liquid = 1
    };
    struct Keyframe {
        bool has_enabled = false;
        bool has_position = false;
        bool has_velocity = false;
        bool has_radius = false;
        bool has_density = false;
        bool has_temperature = false;
        bool has_fuel = false;
        bool has_falloff = false;
        bool has_velocity_coupling = false;
        // Liquid emission rate. Keying this is what animates a hose valve —
        // open at one frame, throttled at another — which is the whole point of
        // a keyable flow source on a Fluid domain.
        bool has_flow_rate = false;
        bool enabled = true;
        Vec3 position = Vec3(0.0f);
        Vec3 velocity = Vec3(0.0f);
        float radius = 0.35f;
        float density = 1.0f;
        float temperature = 0.0f;
        float fuel = 0.0f;
        float falloff = 1.0f;
        float velocity_coupling = 8.0f;
        float flow_rate = 1000.0f;
    };
    std::string name = "Flow Source";
    uint64_t timeline_uid = 0;
    SimulationFlowSourceMode source_mode = SimulationFlowSourceMode::Point;
    std::string source_name;
    int domain_index = 0;
    // Selects which phase receives this source when the target is Matter.
    // Legacy single-phase domains ignore it.
    Phase phase = Phase::Gas;
    bool enabled = true;

    // ── Object binding (parenting) ───────────────────────────────────────────
    // Deliberately ORTHOGONAL to source_mode: a Point source and a MeshSurface
    // source can both be parented. When `parent_object` names a scene node the
    // source rides that node's transform every step, so it can be carried by a
    // keyframed prop OR by a Jolt rigid body with no extra authoring — a lit
    // match that is thrown and falls under physics keeps its flame on the tip.
    //
    // ★ Parenting REINTERPRETS `position` and `velocity` as parent-LOCAL rather
    // than adding a second offset field. One field, one meaning, and the
    // existing keyframe channels (Keyframe::position / ::velocity) keep working
    // untouched — a keyed local offset animates the flame along the object.
    // The consequence, which is the whole point: a parented source follows its
    // object instead of staying nailed to the world coordinates it was authored
    // at. The UI converts world -> local once at the moment of parenting so the
    // source does not visibly jump.
    std::string parent_object;
    SimulationEmissionVelocitySpace velocity_space =
        SimulationEmissionVelocitySpace::Local;
    // Fraction of the parent's own velocity added to the emitted medium. Without
    // it a waved match leaves its flame behind and a moving hose pours a
    // vertical wall of liquid instead of an arc. 1 = fully carried.
    float inherit_velocity = 1.0f;

    // Runtime-only motion state — NEVER serialized, reset on rewind. The
    // sentinel x < -9.99e9 means "no previous sample yet" so the first step
    // after load/rewind/enable inherits ZERO instead of a huge bogus velocity
    // measured from the origin.
    Vec3 parent_prev_position = Vec3(-1.0e10f, 0.0f, 0.0f);
    Vec3 parent_velocity = Vec3(0.0f);

    // World space, or parent-local when `parent_object` is set (see above).
    Vec3 position = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 velocity = Vec3(0.0f, 1.0f, 0.0f);
    // Per-second relaxation toward `velocity`. The source is a boundary/inflow
    // target, not a force; additive velocity injection accumulates energy until
    // the gas becomes numerically unstable.
    float velocity_coupling = 8.0f;
    float radius = 0.35f;
    // Gas (target domain type == Gas): per-second injection amounts into the
    // density/temperature/fuel channels.
    float density = 1.0f;
    float temperature = 0.0f;
    float fuel = 0.0f;
    float falloff = 1.0f;
    // Fluid (target domain type == Fluid): continuous particle spawn rate.
    // The spawn volume is taken from source_mode (Point → sphere around
    // position; ObjectBounds → resolved AABB; MeshSurface → sampled points
    // on the source mesh). Initial particle velocity = `velocity` above.
    float fluid_particles_per_second = 1000.0f;
    // Relative share of free live capacity, independent of lifetime emission limit.
    float particle_pool_weight = 1.0f;
    int pool_requested_particles = 0;
    int pool_granted_particles = 0;
    // Emission velocity spread (fluid only). All particles otherwise inherit the
    // single `velocity` above verbatim, so an APIC liquid — which has no surface
    // tension or turbulence to break a laminar stream apart — keeps the emitted
    // mass in perfect formation: it falls as a coherent slab/sheet and only
    // scatters once it slams into a collider. This fraction adds a per-particle
    // random velocity perturbation of magnitude (spread * |velocity|), breaking
    // that symmetry at the source so the stream looks like flowing water rather
    // than a falling plate. 0 = laminar (old behaviour), ~0.1-0.3 = natural.
    float fluid_velocity_spread = 0.15f;
    // MeshSurface mode only: when true the emission velocity is redirected
    // along each spawn point's surface normal (magnitude = |velocity|), so the
    // liquid sprays outward off the geometry like a hose/fountain following the
    // shape. When false every particle uses the single `velocity` vector above.
    bool  fluid_emit_along_normal = false;
    // How a LIQUID source pours (2026-11-09, Fluid/MatterLiquidInflow.h).
    //   Rate:    fluid_particles_per_second parcels into the spawn volume, once
    //            per step. The flux ignores velocity and nozzle size.
    //   Inflow:  a nozzle (Point: disk of `radius` facing `velocity`;
    //            ObjectBounds: the box) kept full and its velocity held, so
    //            the flux is area x |velocity|. MeshSurface is refused.
    //   Outflow: removes the liquid inside the region (Point: sphere of
    //            `radius`; ObjectBounds: the box), recorded as Drainage.
    enum class LiquidEmission : uint8_t { Rate = 0, Inflow = 1, Outflow = 2 };
    LiquidEmission liquid_emission = LiquidEmission::Rate;
    bool fluid_inflow_initialized = false;
    double fluid_inflow_fractional_parcel = 0.0;
    // Runtime reports, reset with the simulation. fluid_flux_m3_s is the
    // liquid volume (parcels x h^3 / ppc) poured last step over dt; the
    // target is area x |v| (Inflow) or the authored rate's volume (Rate).
    double fluid_flux_m3_s = 0.0;
    double fluid_flux_target_m3_s = 0.0;
    // Rate: parcels the over-pack guard dropped since the reset (a nozzle
    // under a cell capped the authored rate with no other sign).
    int fluid_overpack_dropped_total = 0;
    double drained_mass_kg_step = 0.0;
    double drained_mass_kg_total = 0.0;
    std::string liquid_emission_status;
    // ── Substance this source pours (fluid only) ─────────────────────────────
    // Empty = untagged: the liquid takes the domain's single surface material,
    // exactly as before substances existed.
    //
    // ★★★ NAMED, not an index or a material id, and that is the whole design.
    // The look and (later) the physics are looked up FROM the substance, so two
    // sources pouring "MilkChocolate" merge into one indistinguishable body
    // while a third pouring "BitterChocolate" mixes with them. Binding a
    // material to the SOURCE instead would leave the mixed region unanswerable:
    // at a point where two streams have met there is no "which emitter".
    //
    // ★ The name is hashed to a per-particle tag (Fluid::substanceTag) that
    // rides advection, compaction and reseed inheritance — the identity is a
    // property of the material, not of where it was born.
    std::string fluid_substance;
    // The birth model is NOT authored here: emitted parcels take the model of
    // their substance (MatterDomainSources.inl), falling back to the domain's
    // granular switch when the substance has no row.
    // Per-source accumulator for fractional emit counts (kept in the desc so
    // it survives step boundaries; reset on disable).
    // Kelvin the emitted LIQUID is born at (a hot wax pour). Separate from
    // `temperature` above, which is the GAS source's normalised 0..N unit —
    // one field serving both would hand 0.8 "normalised" to a threshold
    // authored as 330 K and silently never freeze. The switch is its own field
    // rather than a sentinel value: off means "the domain ambient", which is a
    // real temperature and not an absence of one.
    bool  fluid_temperature_override = false;
    float fluid_temperature_kelvin = 353.0f;
    // Water a grain this source pours already holds, as a fraction of its
    // substance's grain_water_capacity_fraction (an emitter of damp sand).
    // A state of what is poured, so it lives on the source, not the material.
    Fluid::SourceSplatGeometry splat_geometry;
    float grain_birth_saturation = 0.0f;
    float fluid_emit_accumulator = 0.0f;
    uint64_t fluid_emit_sample_serial = 0;
    // Dynamic emission limits (Houdini/Blender style flow controls)
    bool use_time_limit = false;
    float start_time = 0.0f;
    float end_time = 5.0f;
    // What this source may pour in total, in kilograms (rest mass plus birth
    // pore water). Replaced the particle-count budget (2026-10-27): parcels
    // differ in mass (voxel/PPC for liquid, sphere mass for grains), so a
    // count was not an amount of material. Evaporation, burning or draining
    // never return budget: it counts what was emitted. The last parcel may
    // overshoot by at most its own mass.
    bool use_mass_limit = false;
    float max_emitted_mass_kg = 100.0f;
    // Runtime, reset with the simulation.
    int total_emitted_particles = 0;
    double total_emitted_mass_kg = 0.0;
    // Mass the domain's Max Particles ceiling kept this source from emitting,
    // this step and since the reset. At the ceiling a source no longer pours
    // its authored rate: it refills whatever leaves the domain (evaporates,
    // burns, drains), which is why the withheld mass is reported.
    double withheld_mass_kg_step = 0.0;
    double withheld_mass_kg_total = 0.0;
    std::map<int, Keyframe> keyframes;
};

// Evaluates the independently keyed flow-source channels at a timeline frame.
// Shared by the solver and authoring UI so displayed values match simulation.
SimulationFlowSourceDesc::Keyframe evaluateSimulationFlowSource(
    const SimulationFlowSourceDesc& source, int frame);

// A flow source's authored channels after keyframe evaluation AND object
// parenting have BOTH been applied — i.e. exactly what the solver injects.
// The viewport gizmo and the panel readout resolve through the same function,
// so a parented source is drawn where it actually emits instead of at the local
// offset it was authored with.
struct SimulationFlowSourceFrame {
    SimulationFlowSourceDesc::Keyframe keyed;
    Vec3 position = Vec3(0.0f);   // world space
    Vec3 velocity = Vec3(0.0f);   // world space, inherited motion folded in
    bool parented = false;        // parent was named AND resolved this frame
    // A parent was named but could not be resolved (renamed/deleted object).
    // The solver skips such a source entirely rather than interpreting its
    // parent-local offset as world coordinates — that would drop a flame at
    // roughly the world origin, a ghost with no visible cause.
    bool parent_missing = false;
};

struct ParticleSurfaceSample {
    Vec3 position = Vec3(0.0f);
    Vec3 normal = Vec3(0.0f, 1.0f, 0.0f);
};

// Sentinel emitter index: "no owning emitter" (scripted//API spawns, or an
// emitter that has since been removed). Such particles use the system rates.
inline constexpr uint16_t kNoEmitterIndex = 0xFFFFu;

struct ParticleSpawnDesc {
    uint16_t emitter_index = kNoEmitterIndex;
    Vec3 position = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 velocity = Vec3(0.0f, 0.0f, 0.0f);
    float lifetime_seconds = 5.0f;
    float mass = 1.0f;
    // Appearance over life comes from the system's profile with this id
    // (ParticleAppearanceProfile.h); 0 or an unknown id draws with
    // fallbackParticleAppearance(). size_scale multiplies the profile's size
    // curve (per-particle jitter; with the fallback's unit curve it is the
    // width in metres).
    uint32_t appearance_profile_id = 0;
    float size_scale = 1.0f;
    float rotation = 0.0f;          // initial angle (radians)
    float angular_velocity = 0.0f;  // spin (radians/sec)
};

struct ParticleEmitterDesc {
    // Independently-keyable channels, mirroring SimulationFlowSourceDesc so the
    // two emission families behave the same on the timeline. Before this, a
    // particle emitter could only be switched on and off by hand: there was no
    // way to say "the embers start at the frame the match catches".
    struct Keyframe {
        bool has_enabled = false;
        bool has_rate = false;
        bool has_speed = false;
        bool has_spread = false;
        bool has_point = false;
        bool has_direction = false;
        bool enabled = true;
        float rate_per_second = 32.0f;
        float speed = 2.0f;
        float spread = 0.35f;
        Vec3 point = Vec3(0.0f, 1.0f, 0.0f);
        Vec3 direction = Vec3(0.0f, 1.0f, 0.0f);
    };

    std::string name = "Particle Emitter";
    uint64_t timeline_uid = 0;
    std::map<int, Keyframe> keyframes;

    // ── Object binding (parenting) ───────────────────────────────────────────
    // Same contract as SimulationFlowSourceDesc: `point` and `direction` become
    // parent-LOCAL while parented, and the emitter rides the object's full
    // transform (rotation included) rather than the AABB centre that
    // ParticleEmitterSourceMode::ObjectOrigin resolves. That AABB path cannot
    // put sparks on a match TIP or turn them as the match turns.
    std::string parent_object;
    SimulationEmissionVelocitySpace velocity_space =
        SimulationEmissionVelocitySpace::Local;
    float inherit_velocity = 1.0f;
    // Runtime-only motion state, never serialized. Sentinel x < -9.99e9.
    Vec3 parent_prev_position = Vec3(-1.0e10f, 0.0f, 0.0f);
    Vec3 parent_velocity = Vec3(0.0f);

    ParticleEmitterSourceMode source_mode = ParticleEmitterSourceMode::Point;
    ParticleEmitterSpawnMode spawn_mode = ParticleEmitterSpawnMode::Center;
    std::string source_name;
    Vec3 point = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 local_offset = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 direction = Vec3(0.0f, 1.0f, 0.0f);
    float surface_offset = 0.02f;
    float rate_per_second = 32.0f;
    // One-shot spawn count. Consumed via `burst_consumed` at runtime so the desc
    // itself survives replay and serialization — zeroing this directly made the
    // Explosion preset fire once and then stay dead forever (including on disk).
    int burst_count = 0;
    // Runtime-only: set when the burst has fired, cleared by clear()/rewind so
    // the same explosion replays. Never serialized.
    bool burst_consumed = false;
    float speed = 2.0f;
    float spread = 0.35f;
    float lifetime_seconds = 4.0f;
    float mass = 1.0f;
    // Appearance profile of this system (ParticleAppearanceProfile::id). The
    // runtime never leaves it at 0: addEmitter creates a default profile for an
    // emitter that names none, so every emitter's look is editable.
    uint32_t appearance_profile_id = 0;
    float size_jitter = 0.0f;          // +/- random fraction of size at spawn
    float angular_velocity = 0.0f;     // mean spin (radians/sec)
    float angular_jitter = 0.0f;       // +/- random spin added at spawn
    bool enabled = true;
    float accumulator = 0.0f;
    uint32_t seed = 1;

    // ── Per-emitter particle -> gas deposit override ─────────────────────────
    // The system-wide rates in ParticlePhysicsSettings stay the default. When
    // this is on, particles born from THIS emitter use the rates below instead.
    // That is what lets one system carry both igniting embers (fuel > 0) and
    // inert smoke (fuel = 0) — the match scenario needs exactly that.
    bool  override_grid_deposit = false;
    float grid_density_deposit = 0.0f;
    float grid_temperature_deposit = 0.0f;
    float grid_fuel_deposit = 0.0f;
};

// Keyframe evaluation + object parenting for a particle emitter, resolved
// through one function so the viewport gizmo, the panel and the spawner agree.
struct ParticleEmitterFrame {
    ParticleEmitterDesc::Keyframe keyed;
    Vec3 position = Vec3(0.0f);            // world space
    Vec3 direction = Vec3(0.0f, 1.0f, 0.0f); // world space, normalized-ish
    Vec3 inherited_velocity = Vec3(0.0f);  // parent motion * inherit factor
    bool parented = false;
    bool parent_missing = false;           // named a parent that no longer exists
};

ParticleEmitterDesc::Keyframe evaluateParticleEmitter(
    const ParticleEmitterDesc& emitter, int frame);

struct ParticleColliderDesc {
    std::string name = "Particle Collider";
    ParticleColliderSourceMode source_mode = ParticleColliderSourceMode::PlaneY;
    std::string source_name;
    bool enabled = true;
    // Keep the collider available to MSF/gas authoring while optionally
    // excluding it from APIC liquid solid-mask generation. This is useful for
    // melt-source objects whose newly transferred liquid must leave the source.
    bool fluid_collision_enabled = true;
    float plane_y = 0.0f;
    Vec3 sphere_center = Vec3(0.0f, 1.0f, 0.0f);
    float sphere_radius = 1.0f;
    Vec3 capsule_start = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 capsule_end = Vec3(0.0f, 2.0f, 0.0f);
    float capsule_radius = 0.5f;
    Vec3 bounds_min = Vec3(-1.0f, -1.0f, -1.0f);
    Vec3 bounds_max = Vec3(1.0f, 1.0f, 1.0f);
    float restitution = 0.35f;
    float friction = 0.0f;   // particle systems: tangential speed lost per hit, 0..1
    float thickness = 0.0f;
    // Contact surface stamped per cell for the MPM lane (sim_matter_mpm_boundary):
    // Coulomb mu, and the tensile stress in Pa a body needs to leave the surface.
    float contact_friction = 0.5f;
    float contact_adhesion_pa = 0.0f;
    // Optional gas-surface source. Disabled by default so ordinary particle /
    // fluid colliders remain pure boundaries with zero scalar injection.
    bool gas_interaction_enabled = false;
    float gas_density_rate = 0.0f;
    float gas_temperature_rate = 0.0f;
    float gas_fuel_rate = 0.0f;
    float gas_flame_rate = 0.0f;
    float gas_surface_band_voxels = 1.0f;
    bool gas_ignite_on_contact = false;
    // What this object is made of. Resolves through the built-in substance
    // library; every burning/thermal number is DERIVED from real physical
    // constants in Kelvin. See MaterialStateField.h for the unit decision and
    // why AtmosphereParams.temperature is deliberately not the thermal authority.
    std::string msf_substance = "Wood (Oak)";
    // Per-object deviation from that substance. Defaults are a no-op, so an
    // untouched collider behaves exactly as its substance says.
    SubstanceOverride msf_override;
    // UV-space char mask resolution. Elements ARE the texels of this mask, so
    // this sets both the burn-mark detail and the simulation cost. 0 forces the
    // blocky per-triangle fallback.
    int msf_mask_resolution = 128;
    // Whether this object gets a VISIBLE burn mark at all. Off means the mask is
    // never built: no res*res texture, no per-texel elements, and the object
    // falls back to blocky per-triangle thermal elements. It still heats, burns,
    // releases fuel and can ignite its neighbours — it just does not carry a
    // scorch texture. Worth turning off for anything that only needs to
    // PARTICIPATE in the fire (a collider that blocks flow, an object that will
    // be hidden or destroyed anyway), since the mask is the expensive part.
    bool msf_generate_char_mask = true;
    // Opt-in automatic molten-reservoir -> APIC bridge. Disabled by default:
    // enabling it adds one MSF readback per simulated frame for this workflow.
    bool msf_auto_transfer = false;
    std::string msf_transfer_domain;
    float msf_transfer_rate_kg_s = 0.10f;
    float msf_transfer_min_mass_kg = 0.01f;
    float msf_transfer_particles_per_kg = 2048.0f;
    uint32_t msf_transfer_max_batch_particles = 256u;
    Vec3 msf_transfer_velocity = Vec3(0.0f, -0.1f, 0.0f);
    bool msf_melt_flow_enabled = true;
    float msf_melt_height_loss = 0.85f;
    float msf_melt_spread = 1.50f;
    // Keep a mesh-SDF collider close to the visibly melted surface without
    // cooking a 3D field every render frame. mask_revision is advanced by the
    // thermal readback, so this interval remains idle while simulation is idle.
    // Legacy project/API field. Automatic recooking is intentionally disabled;
    // use the explicit Force Rebuild SDF action.
    bool msf_melt_sdf_refresh = false;
    uint32_t msf_melt_sdf_revision_interval = 4u;
    float msf_melt_sdf_change_threshold = 0.025f;

    // Advanced complex object settings
    int sdf_resolution_mode = 1;       // 0: Low (32^3), 1: Med (64^3), 2: High (128^3)
    float decimation_ratio = 1.0f;     // Decimation ratio
    bool draw_wireframe = true;        // Draw wireframe overlay
    bool draw_slice_preview = false;   // Draw 2D voxel slice preview
    float slice_plane_distance = 0.5f; // Deepness distance (0.0 to 1.0)
    int slice_axis = 1;                // 0: X, 1: Y, 2: Z

    // Cached SDF grid data for simulation lookup
    std::shared_ptr<std::vector<float>> sdf_grid_data;
    Vec3 sdf_origin = Vec3(0.0f);
    Vec3 sdf_extents = Vec3(0.0f);
    // The cooked mesh's own box size (sdf_extents minus the cook's pad). The
    // readers compare it with the live object's size; the pad is no longer a
    // fixed 15 % per axis, so it is stored, never derived from sdf_extents.
    Vec3 sdf_mesh_size = Vec3(0.0f);
    int sdf_nx = 0;
    int sdf_ny = 0;
    int sdf_nz = 0;
    // Where the last cook ran and how long it took (collider.get readout).
    bool sdf_cooked_on_gpu = false;
    float sdf_cook_ms = 0.0f;
    // Runtime-only bake guards. Copies of a collider intentionally share these
    // tokens: an older detached cook may finish, but can never publish over a
    // newer request. The busy flag coalesces automatic melt refreshes.
    std::shared_ptr<std::atomic<uint64_t>> sdf_bake_serial =
        std::make_shared<std::atomic<uint64_t>>(0u);
    std::shared_ptr<std::atomic<bool>> sdf_bake_busy =
        std::make_shared<std::atomic<bool>>(false);

    // Local mesh cache for ConvexDecomp / BVH
    std::shared_ptr<std::vector<SurfaceMeshTriangle>> local_triangles_cache;
    std::shared_ptr<std::vector<Vec3>> octant_min_cache;
    std::shared_ptr<std::vector<Vec3>> octant_max_cache;
    std::shared_ptr<std::vector<bool>> octant_active_cache;
    // Accelerated nearest-triangle queries for ObjectMeshBVH voxelization. Built
    // alongside local_triangles_cache (same version gate) so the per-step solid
    // stamp is O(cells·log tris) instead of the old linear scan over every
    // triangle, and uses the exact same BVH math as the SDF cook (consistency).
    std::shared_ptr<ColliderMeshBVH> mesh_bvh_cache;
    uint64_t last_mesh_cache_version = 0;
};

struct ParticleColliderOBB {
    Vec3 local_bounds_min = Vec3(-1.0f, -1.0f, -1.0f);
    Vec3 local_bounds_max = Vec3(1.0f, 1.0f, 1.0f);
    Matrix4x4 local_to_world = Matrix4x4::identity();
};

struct ParticleSoABuffers {
    std::vector<float> position_x;
    std::vector<float> position_y;
    std::vector<float> position_z;
    std::vector<float> velocity_x;
    std::vector<float> velocity_y;
    std::vector<float> velocity_z;
    std::vector<float> age_seconds;
    std::vector<float> lifetime_seconds;
    std::vector<float> inverse_mass;
    std::vector<uint8_t> alive;
    // Which emitter spawned this particle, so the particle -> gas deposit can be
    // authored PER EMITTER instead of only per system. Without it a system can
    // only say "all my particles ignite" or "none do" — a lit match cannot have
    // igniting embers and non-igniting smoke at once.
    // kNoEmitterIndex (or a stale index after the emitter is removed) falls back
    // to the system-wide rates, so this never becomes a dangling reference.
    std::vector<uint16_t> emitter_index;

    // Appearance. Colour, opacity and size are NOT stored per particle: every
    // consumer evaluates the profile at age / lifetime through
    // ParticleSimulationSystem::sampleAppearance (CPU) or the same baked LUT
    // (raster shader). Only the spawn-time inputs live here.
    std::vector<uint32_t> appearance_profile;  // ParticleAppearanceProfile::id
    std::vector<float> size_scale;             // multiplies the size curve
    std::vector<float> rotation;          // radians
    std::vector<float> angular_velocity;  // radians/sec
};

// ── Device residency (particle roadmap Phase 1.5 Batch B, §7.3) ─────────────
// Where position/velocity are authoritative. Lifecycle streams (alive, age,
// lifetime, profile, size scale, rotation) are ALWAYS host authoritative; see
// ParticleDeviceResidency.cpp.
//   Host   - the device copy is absent or stale; a resident step uploads all
//   Equal  - host and device agree
//   Device - the device is newer; host consumers call syncHostState() first
enum class ParticleKinematicResidency : uint8_t { Host, Equal, Device };
const char* particleKinematicResidencyName(ParticleKinematicResidency residency);

// The simulation's own device streams of a resident system, sized to a power
// of two >= the host capacity (padding slots are dead).
struct ParticleResidentBuffers {
    ComputeBufferHandle position_x;
    ComputeBufferHandle position_y;
    ComputeBufferHandle position_z;
    ComputeBufferHandle velocity_x;
    ComputeBufferHandle velocity_y;
    ComputeBufferHandle velocity_z;
    ComputeBufferHandle age_seconds;
    ComputeBufferHandle lifetime_seconds;
    ComputeBufferHandle alive;               // uint32 per slot
    ComputeBufferHandle appearance_profile;  // uint32 per slot
    ComputeBufferHandle size_scale;
    ComputeBufferHandle slot_records;        // ParticleResidentSlotRecord upload
    std::size_t capacity = 0;
    std::size_t record_capacity = 0;
    // Device collision stage (ParticleDeviceCollision.cpp).
    ComputeBufferHandle colliders;           // ParticleGpuCollider[] (packed per step)
    ComputeBufferHandle collider_sdf;        // concatenated cooked SDF grids
    ComputeBufferHandle collision_events;    // ParticleCollisionEvent[capacity]
    ComputeBufferHandle collision_counter;   // uint32 {count, overflow}
    std::size_t collider_capacity = 0;
    std::size_t sdf_capacity = 0;            // floats
    std::size_t event_capacity = 0;
    uint64_t sdf_signature = 0;              // identity of the uploaded SDF set
};

// One host-decided slot write (spawn or external kill), scattered into every
// device stream by sim_particle_spawn.comp. 48 bytes, std430.
struct ParticleResidentSlotRecord {
    uint32_t slot = 0;
    uint32_t alive = 0;
    uint32_t profile = 0;
    float size_scale = 1.0f;
    float position_lifetime[4] = {};   // xyz, lifetime
    float velocity_age[4] = {};        // xyz, age
};

// What the raster viewport binds to pull a resident system. Only valid on
// `device`; a consumer on another VkDevice must take a host snapshot instead.
struct ParticleResidentDrawBuffers {
    void* device = nullptr;
    void* buffers[8] = {};  // position x/y/z, age, lifetime, alive, profile, size scale
    uint32_t capacity = 0;
    uint64_t state_version = 0;
};

// Device-resident APIC carrier positions exposed to render-only consumers.
// The buffer contains tightly packed Vec3 records and remains owned by the
// simulation compute context. Consumers must compare `device` before binding.
struct FluidResidentPositionBuffer {
    void* device = nullptr;
    void* positions = nullptr;
    void* prev_positions = nullptr;
    uint32_t particle_count = 0;
    uint32_t prev_particle_count = 0;
    uint64_t state_version = 0;
    uint64_t prev_state_version = 0;
};

// Host snapshots of device kinematics, cumulative since the runtime was made.
struct ParticleHostSnapshotStats {
    uint64_t synchronous_count = 0;  // a consumer paid its own synchronisation
    uint64_t mirrored_steps = 0;     // the download rode a resident step's fence
    uint64_t download_bytes = 0;
    const char* last_reason = "none";
};

struct ParticleSimulationStats {
    // ── Particle -> gas deposit telemetry ────────────────────────────────────
    // "I set a fuel deposit rate and no fire appeared" had four indistinguishable
    // causes, all of them a silent zero. These make the break point observable;
    // read them in order, like MaterialStateFieldBridgeStats.
    //   landed             — deposits that reached at least one gas domain
    //   dropped_no_domain  — particles flying where no gas box exists
    //   dropped_no_channel — reached a domain that cannot hold Fuel
    uint32_t grid_deposit_landed = 0;
    uint32_t grid_deposit_dropped_no_domain = 0;
    uint32_t grid_deposit_dropped_no_channel = 0;

    float total_ms = 0.0f;
    float emit_ms = 0.0f;
    float integrate_ms = 0.0f;
    float self_collision_ms = 0.0f;
    float grid_domain_ms = 0.0f;
    std::size_t alive_count = 0;
    std::size_t capacity = 0;
    std::size_t emitter_count = 0;
    std::size_t collider_count = 0;
    std::size_t domain_count = 0;

    // ── Execution / transfer telemetry (roadmap Phase 0 / 1.5 Batch B) ──────
    // A system is either device resident for the whole step or runs the CPU
    // reference; the Phase 0 partial path (GPU forces + velocity readback +
    // CPU integration) is removed, and its gpu_force_* / force_* / mirror_*
    // names went with it.
    //
    // All strings are static literals: stats_ is reset every step and must not
    // allocate.
    ParticleExecutionPolicy execution_policy = ParticleExecutionPolicy::Auto;
    const char* compute_backend = "none";   // SimulationComputeContext::backendName()
    // Why the step ran where it did. "gpu_resident" is the only value meaning
    // the device ran it. Values:
    //   not_attempted, cpu_policy, no_compute_context, backend_not_vulkan,
    //   no_dispatch_support, host_consumer_colliders,
    //   host_consumer_self_collision, host_consumer_grid_domains,
    //   buffers_not_ready, dispatch_failed, gpu_required_blocked, gpu_resident
    const char* gpu_status = "not_attempted";
    bool device_resident = false;
    // GPURequired and the resident step was unavailable, ineligible or failed:
    // the step did NOT integrate. gpu_status says why. Never true under
    // Auto/CPU. The runtime's grid domains still step: the policy governs
    // particle stages only.
    bool step_blocked = false;
    // Host wall time of the resident step, transfers included. Zero on the CPU
    // path (whose work is inside integrate_ms).
    float gpu_step_ms = 0.0f;
    // Spawn/kill slot writes sent to the device this step.
    uint32_t slot_records = 0;
    // Transfers issued by the resident step itself (slot records, dispatches,
    // a mirrored download). Grid domain transfers are NOT here -- they belong
    // to fluid.step_stats / gas.step_stats.
    SimulationComputeContext::TransferStats step_transfer;
    // Particles whose position or velocity was NaN/Inf after this step. On a
    // resident step only known when the state came home (nonfinite_measured).
    uint32_t nonfinite_particles = 0;
    bool nonfinite_measured = false;

    // ── Collisions ──────────────────────────────────────────────────────────
    // CPU path: counted every step. Device path: the stage ran (contact counts
    // live on the device; read them with readCollisionEvents).
    uint32_t collision_hits = 0;
    uint32_t collision_kills = 0;
    bool collision_stage_on_device = false;
    uint32_t gpu_colliders = 0;          // colliders packed for the device stage
};

struct MoltenMassTransferRequest {
    uint64_t sequence = 0;
    std::string object_key;
    std::string preferred_domain;
    float requested_mass = 0.0f;
    float particles_per_kg = 32.0f;
    Vec3 velocity = Vec3(0.0f);
    uint32_t max_batch_particles = 0u;
    bool configure_domain_chemistry = false;
};

struct MoltenMassTransferStats {
    uint64_t queued = 0;
    uint64_t completed = 0;
    uint64_t deferred_no_domain = 0;
    uint64_t deferred_no_capacity = 0;
    // A request that could not be retried and was not fulfilled: the object's
    // field disappeared, nothing on it was molten any more, or the debit failed
    // after particles had already been spawned. These used to `continue` out of
    // the loop leaving no trace at all, so a scripted rt.mass_transfer.queue()
    // could vanish with the stats still reporting a clean run.
    uint64_t dropped = 0;
    // Bumped every time the queue is discarded because the simulation was reset
    // or a cached frame was restored. Non-zero here explains a reservoir that
    // "should have" transferred and did not.
    uint64_t discarded_on_reset = 0;
    float requested_mass = 0.0f;
    float transferred_mass = 0.0f;
    uint64_t spawned_particles = 0;
    std::string last_object;
    std::string last_domain;
    std::string last_substance;
    float last_temperature_kelvin = 0.0f;
    float last_combustible_fraction = 0.0f;
};

// Runtime-only counters that are required to continue a simulation from a
// timeline snapshot. Particle/grid data alone is not sufficient: restoring a
// cached frame while leaving these counters in their rewind state re-arms burst
// emitters and makes the first uncached frame behave like frame zero.
struct ParticleSimulationRuntimeState {
    std::vector<float> emitter_accumulators;
    std::vector<uint8_t> emitter_burst_consumed;
    std::vector<float> flow_emit_accumulators;
    std::vector<uint8_t> flow_inflow_initialized;
    std::vector<double> flow_inflow_fractional_parcels;
    std::vector<uint64_t> flow_emit_sample_serials;
    std::vector<int> flow_total_emitted_particles;
    std::vector<double> flow_total_emitted_mass_kg;
    std::vector<Vec3> previous_collider_centers;
    std::vector<uint8_t> previous_collider_center_valid;
    std::vector<Matrix4x4> previous_collider_transforms;
    std::vector<uint8_t> previous_collider_transform_valid;
    uint32_t emitter_spawn_serial = 1;
};

class ParticleSpawnSequence;

class ParticleSimulationSystem final : public ISimulationSystem {
public:
    const char* name() const override { return "Particles"; }
    SimulationSystemKind kind() const override { return SimulationSystemKind::Particle; }
    int order() const override { return 300; }
    bool enabled() const override;
    void step(const SimulationContext& context) override;
    // Device-resident kinematics come home before the backend that holds
    // them is replaced (SimulationComputeContext::setBackend).
    void onComputeBackendChanging(SimulationComputeContext& compute) override;

    void setEnabled(bool enabled);
    void reserve(std::size_t capacity);
    void clear();
    // Overwrite the live discrete-particle SoA with a captured snapshot (timeline
    // frame cache replay). Restores the alive count and forces a GPU re-upload so a
    // cached-frame scrub/loop-back shows the exact particles that were baked, instead
    // of an empty SoA.
    void restoreSoA(const ParticleSoABuffers& src, std::size_t alive_count);
    ParticleSimulationRuntimeState captureRuntimeState() const;
    void restoreRuntimeState(const ParticleSimulationRuntimeState& state);
    void releaseComputeResources(SimulationComputeContext& compute,
                                 bool preserve_inventory = true);
    std::size_t spawn(const ParticleSpawnDesc& desc);
    bool kill(std::size_t index);

    std::vector<ParticleEmitterDesc>& emitters();
    const std::vector<ParticleEmitterDesc>& emitters() const;
    ParticleEmitterDesc& addEmitter(const ParticleEmitterDesc& desc);
    bool removeEmitter(std::size_t index);
    void clearEmitters();

    // ── Appearance profiles (ParticleAppearanceProfile.h) ────────────────────
    // Profiles are owned here, next to the emitters that reference them, and
    // are only writable through these calls so the baked LUT can never go
    // stale. Ids are per system, monotonic and never reused.
    const std::vector<ParticleAppearanceProfile>& appearanceProfiles() const;
    const ParticleAppearanceProfile* findAppearanceProfile(uint32_t id) const;
    // Baked LUT row of `id`, or the fallback row when the id resolves to nothing.
    const float* appearanceLutRow(uint32_t id) const;
    uint64_t appearanceRevision() const;
    // Adds a copy of `profile`. Its id is honoured when non-zero and unused
    // (project load), otherwise a fresh one is issued. Returns 0 and fills
    // `error` when the profile is invalid.
    uint32_t addAppearanceProfile(const ParticleAppearanceProfile& profile,
                                  std::string* error = nullptr);
    // Replaces the profile with the same id. The id itself cannot change.
    bool updateAppearanceProfile(const ParticleAppearanceProfile& profile,
                                 std::string* error = nullptr);
    // Refuses while an emitter still references the profile: removing it would
    // silently switch that emitter to the fallback look.
    bool removeAppearanceProfile(uint32_t id, std::string* error = nullptr);
    // Built-in spawners (ash debris) own one profile per system, found by name.
    uint32_t findOrAddAppearanceProfile(const ParticleAppearanceProfile& profile);
    // Appearance of particle `index` right now (age / lifetime).
    ParticleAppearanceSample sampleAppearance(std::size_t index) const;
    uint32_t nextAppearanceProfileId() const { return next_appearance_profile_id_; }
    void setNextAppearanceProfileId(uint32_t next);
    void setEmitterSourceResolver(std::function<bool(const ParticleEmitterDesc&, Vec3&, Vec3&)> resolver);
    void setEmitterBoundsResolver(std::function<bool(const ParticleEmitterDesc&, Vec3&, Vec3&)> resolver);
    void setEmitterSurfaceSampler(std::function<bool(const ParticleEmitterDesc&, uint32_t, ParticleSurfaceSample&)> sampler);

    std::vector<ParticleColliderDesc>& colliders();
    const std::vector<ParticleColliderDesc>& colliders() const;
    ParticleColliderDesc& addCollider(const ParticleColliderDesc& desc);
    bool removeCollider(std::size_t index);
    void clearColliders();
    void setColliderBoundsResolver(std::function<bool(const ParticleColliderDesc&, Vec3&, Vec3&)> resolver);
    void setColliderOBBResolver(std::function<bool(const ParticleColliderDesc&, ParticleColliderOBB&)> resolver);
    void setColliderMeshResolver(std::function<bool(const ParticleColliderDesc&, std::vector<SurfaceMeshTriangle>&, uint64_t&)> resolver);
    void setGrainColliderMeshResolver(std::function<bool(const ParticleColliderDesc&,
        std::vector<SurfaceMeshTriangle>&, uint64_t&)> resolver);
    void setKinematicColliderProvider(
        std::function<bool(int,
                           float,
                           bool,
                           std::vector<KinematicProxySample>&,
                           std::string&)> provider);

    // ── Material State Field ─────────────────────────────────────────────────
    // Persistent per-object thermal/pyrolysis surface state — the sole owner of
    // surface burning. Per-collider "Ignite on Contact" is the toggle; there is
    // no separate system-wide enable any more.
    // Stats require a device readback; ask for one only when something is
    // actually going to look at the numbers (stats panel / debug view).
    void requestMaterialStateFieldReadback() { material_state_fields_.requestReadback(); }
    const MaterialStateFieldStats& materialStateFieldStats() const {
        return material_state_fields_.stats();
    }
    void resetMaterialStateFields() {
        // Clearing the fields zeroes the melt reservoirs a queued request was
        // formed against; the request must not survive the thing it targets.
        discardMoltenMassTransferState();
        material_state_fields_.resetState();
    }
    // Clear one object's accumulated burn/heat damage. Keyed by the collider's
    // source_name, the same key the field is stored under.
    bool clearMaterialStateField(const std::string& object_key) {
        return material_state_fields_.clearField(object_key);
    }
    // Read-only view for the render bridge (mask upload). The bridge needs the
    // host mirror, which only exists after a requested readback.
    const std::unordered_map<std::string, MaterialStateField>& materialStateFields() const {
        return material_state_fields_.fields();
    }
    bool hasMaterialStateFields() const { return !material_state_fields_.fields().empty(); }
    uint64_t queueMoltenMassTransfer(const MoltenMassTransferRequest& request);
    const MoltenMassTransferStats& moltenMassTransferStats() const {
        return molten_mass_transfer_stats_;
    }
    // ★★ TIMELINE SAFETY — call on EVERY reset, rewind and cached-frame restore.
    //
    // A pending transfer request is an intent formed against a specific MSF
    // state. Rewinding restores the melt reservoir the request was going to
    // debit, but the request itself survived in the queue, so the very same
    // kilogram was spawned into APIC a second time and debited again from a
    // reservoir that had been rolled back to hold it. The roadmap's
    // "(frame, source, event_id) dedup; a scrub never reproduces a batch" clause
    // had no implementation at all — this is it, in its coarse but sound form:
    // the intent does not outlive the state it was formed against.
    //
    // It also puts the domain descriptors back the way the user authored them;
    // see moltenDomainAuthoredBackup_.
    void discardMoltenMassTransferState();
    // ── MSF frame cache (Phase 4b) ───────────────────────────────────────────
    // Burn/heat damage is per-object runtime state and does NOT live under a
    // domain (Phase 4: an object outside every domain is still simulated), so it
    // is cached alongside the grid states rather than inside them — the same
    // parallel-map shape rigid/soft/particle snapshots already use.
    std::vector<MaterialStateFieldSnapshot> captureMaterialStateFieldsForCache(
        SimulationComputeContext& compute) {
        return material_state_fields_.captureSnapshot(compute);
    }
    void restoreMaterialStateFields(
        const std::vector<MaterialStateFieldSnapshot>& snapshot,
        SimulationComputeContext& compute) {
        // Scrubbing to a cached frame rewinds `melt` and `transferred_mass`. A
        // request queued after that frame would debit the restored reservoir a
        // second time for mass APIC already holds.
        discardMoltenMassTransferState();
        material_state_fields_.restoreSnapshot(snapshot, compute);
    }
    // ── World thermal boundary conditions (Phase 4) ──────────────────────────
    // Ambient temperature, the Kelvin calibration, convection and oxygen. This
    // is what gives an object that is inside NO domain a defined temperature, so
    // a burning log carried out of the smoke box cools toward the room instead of
    // freezing mid-burn.
    WorldThermalState& worldThermal() { return world_thermal_; }
    const WorldThermalState& worldThermal() const { return world_thermal_; }
    // Derived Kelvin <-> normalized mapping. Returned BY VALUE: the authoring
    // values live on WorldThermalState and there must stay exactly one place
    // that can be edited, or the two would drift.
    MaterialTemperatureScale materialTemperatureScale() const {
        return world_thermal_.scale();
    }

    // ── Coupling trace (node layer Faz N4) ───────────────────────────────────
    //
    // ★★★ MEASURED, NOT MIRRORED. The node graph declares which couplings a user
    // wants and in what order, but the order they actually run in is decided
    // here, inside stepGridDomains. Keeping a hand-written copy of that order in
    // the node layer would be a second representation of the same fact, and this
    // repository has paid for parallel representations more than once: the copy
    // drifts, and the symptom is a graph that confidently shows the wrong order.
    //
    // So the solver reports what it RAN. An entry is appended only when a
    // coupling actually did work this step — "configured" and "ran" are
    // different claims, and conflating them is how a dead coupling reads as
    // healthy.
    //
    // ★ No allocation in the step: names are string literals and the vector is
    // cleared (capacity kept) rather than freed.
    struct CouplingTraceEntry {
        const char* name = "";       // stable id, matches the node's coupling key
        const char* producer = "";   // which system wrote
        const char* consumer = "";   // which system read
        std::string source_domain;   // identity, never a handle
        std::string target_domain;
    };
    const std::vector<CouplingTraceEntry>& couplingTrace() const {
        return coupling_trace_;
    }
    const MatterExchangeLedger& matterExchangeLedger() const {
        return matter_exchange_ledger_;
    }
    // Per proxy and domain: cells stamped and the velocity written into
    // solid_vel during the last grid step. steps == 0 means never stepped,
    // which an empty log alone cannot tell apart from "nothing stamped".
    const std::vector<KinematicStampRecord>& kinematicStampLog() const {
        return kinematic_stamp_log_;
    }
    uint64_t kinematicStampSteps() const { return kinematic_stamp_steps_; }

    std::vector<SimulationGridDomainDesc>& gridDomains();
    const std::vector<SimulationGridDomainDesc>& gridDomains() const;
    const std::vector<SimulationGridDomainState>& gridDomainStates() const;
    std::vector<SimulationGridDomainState>& gridDomainStatesMutable() {
        return grid_domain_states_;
    }
    // Live scheduler slots (resized to gridDomains() on access). Asleep and
    // Dormant domains take no step; see Physics/SimDomainScheduler.h.
    std::vector<GridDomainRuntimeSlot>& gridDomainRuntimeSlots();
    const std::vector<GridDomainRuntimeSlot>& gridDomainRuntimeSlots() const {
        return grid_domain_runtime_slots_;
    }
    bool gridDomainRuntimeSkipped(std::size_t index) const {
        return index < grid_domain_runtime_slots_.size() &&
               grid_domain_runtime_slots_[index].state != DomainRuntimeState::Active;
    }
    bool releaseGridDomainBuffers(std::size_t domain_index, SimulationComputeContext* compute);
    nlohmann::json demBondOperation(const std::string& domain, const nlohmann::json& request);
    std::vector<SimulationGridDomainState> captureGridDomainStatesForCache(
        SimulationComputeContext& compute) const;
    SimulationGasGpuFieldView gasGpuFieldView(
        std::size_t domain_index,
        const SimulationComputeContext& compute) const;
    bool fluidResidentPositionBuffer(
        std::size_t domain_index,
        const SimulationComputeContext& compute,
        FluidResidentPositionBuffer& out) const;
    Fluid::ParticleDataOwner domainParticleOwner(std::size_t domain_index) const;
    bool isDomainDeviceResident(std::size_t domain_index) const;
    bool isDomainCachedHasSplat(std::size_t domain_index) const;
    bool isDomainCachedAllSplat(std::size_t domain_index) const;
    bool syncDomainParticlesToHost(std::size_t domain_index, SimulationComputeContext* compute);
    bool syncAllDomainsToHost(SimulationComputeContext* compute);
    void captureGpuFluidPrevPositions(SimulationComputeContext* compute);

    /// Read a GPU-resident gas domain's density and temperature grids back to
    /// the host.
    ///
    /// ★★★ WHY THIS EXISTS: the addresses `gasGpuFieldView` publishes are raw
    /// VkDeviceAddresses, valid ONLY on the device that allocated them. This
    /// process runs two Vulkan devices — the render backend and the dedicated
    /// raster viewport backend — and the second one cannot dereference them.
    /// Measured 2026-09-04: live gas rendered correctly in Rendered and drew
    /// NOTHING in the realtime viewport, with no warning, because a foreign
    /// address simply reads as zero density.
    ///
    /// A host mirror is the crossing point. It is deliberately NOT the OpenVDB →
    /// NanoVDB route: that conversion is what `use_live_dense_gpu` was gated to
    /// avoid, and it is unnecessary here — the consumer samples a plain dense
    /// float grid either way, so a memcpy-shaped readback is the whole job.
    ///
    /// Returns false and leaves the vectors untouched when the domain is not a
    /// GPU-resident gas domain, so a failed read can never be mistaken for an
    /// empty grid. Sized to nx*ny*nz on success.
    bool downloadGasDenseFields(std::size_t domain_index,
                                const SimulationComputeContext& compute,
                                std::vector<float>& density_out,
                                std::vector<float>& temperature_out) const;
    /// Pull a gas domain's pressure field home ON DEMAND.
    ///
    /// ★★★ WHY THIS EXISTS: pressure stopped being downloaded every step. It
    /// has exactly one reader, gas.measure_plume, and that runs when an agent
    /// asks — so paying 28 MB per step to keep it warm meant the solver funded
    /// a question nobody was asking. The ledger is what makes the pull safe: it
    /// knows whether the host copy is current or the device holds the only one.
    ///
    /// Returns false rather than zeros when the field cannot be produced. The
    /// caller MUST propagate that as "not measured": a pressure field of zeros
    /// reads as a perfectly uniform domain, which is a physical claim.
    bool downloadGasPressureField(std::size_t domain_index,
                                  const SimulationComputeContext& compute,
                                  std::vector<float>& pressure_out) const;
    const SimulationGpuFoamRenderBuffer* gridDomainFoamRenderBuffer(std::size_t domain_index) const;
    void setGridDomainStates(std::vector<SimulationGridDomainState> states); // timeline cache restore
    SimulationGridDomainDesc& addGridDomain(const SimulationGridDomainDesc& desc);
    bool removeGridDomain(
        std::size_t index,
        SimulationComputeContext* compute = nullptr);
    void clearGridDomains();
    void resetGridDomainStates();
    /// Author and execute one fluid SeedBox on the authoritative grid-domain
    /// particle state. `persistent` controls whether reset/timeline rewind
    /// recreates it; it is independent of replacing the current live particles.
    // fill_level >= 0 seeds the domain as a resting tank (FillLevel mode,
    // a persistent recipe) up to that fraction of its height; the box is
    // ignored then. Negative = Seed Box.
    bool seedFluidDomainParticles(const std::string& domain_name,
                                  const Vec3& seed_min,
                                  const Vec3& seed_max,
                                  int particles_per_cell,
                                  bool replace,
                                  bool persistent,
                                  float fill_level = -1.0f,
                                  float grain_saturation = -1.0f);
    /// Seed the interior of a scene mesh (FluidSeedMode::MeshVolume). The mesh
    /// is resolved through the mesh-volume resolver at seed time.
    bool seedFluidDomainFromMesh(const std::string& domain_name,
                                 const std::string& object_name,
                                 int particles_per_cell,
                                 bool replace,
                                 bool persistent,
                                 float grain_saturation = -1.0f);
    void setMeshVolumeResolver(
        std::function<std::shared_ptr<const Fluid::MeshVolumeTest>(const std::string&)> resolver) {
        mesh_volume_resolver_ = std::move(resolver);
    }
    nlohmann::json matterSeedPlan(const SimulationGridDomainDesc& domain) const;
    /// Clear the authoritative live particles. With `clear_seed_recipe`, also
    /// disarm reset-time SeedBox/FillLevel reproduction so emitter-only domains
    /// stay emitter-only after a rewind.
    bool clearFluidDomainParticles(const std::string& domain_name,
                                   bool clear_seed_recipe);
    /// Seed settle settings, and with `request` a settle of the current
    /// particles on the next step. Null keeps a setting. False: no such
    /// liquid/matter domain.
    bool configureFluidDomainSettle(const std::string& domain_name,
                                    const bool* on_seed, const int* max_steps,
                                    const float* displacement_m, bool request);
    void setGridDomainBoundsResolver(std::function<bool(const SimulationGridDomainDesc&, Vec3&, Vec3&)> resolver);
    /// Run a sync pass immediately (resize state, apply any pending fluid
    /// seeds, etc.) without waiting for the next sim tick. Needed when the
    /// timeline is stopped so UI actions like "Seed Fluid" apply right away.
    void synchronizeGridDomainsNow();
    bool injectGasPressurePulse(const std::string& domain, const Vec3& center,
                                float radius, float peak_pressure_kpa);

    /// @brief Export a Gas grid domain's live fields to an OpenVDB (.vdb) file.
    /// Writes density / temperature / fuel / flame FloatGrids (channel-aware)
    /// with a world-space linear transform. Returns false for an out-of-range
    /// or non-Gas domain, an invalid state, or on I/O error. Without
    /// OPENVDB_ENABLED a raw binary fallback is written instead.
    bool exportGridDomainToVDB(std::size_t domain_index, const std::string& filepath) const;

    // ★★★★ Move a grid domain AND everything anchored to it.
    //
    // Moving the box alone is what the gizmo and the panel used to do, and the
    // result looked like a stale cache: the domain slid across the viewport, the
    // emitters stayed behind, and the re-simulated smoke reappeared at the OLD
    // place. Nothing was stale -- the sources were simply still emitting where
    // they had always been. Two symptoms, one cause, and the wrong one is the
    // easier story to believe.
    //
    // ★★★ A PARENTED source is NOT carried. It already has an owner
    // (`parent_object`) and follows it; letting the domain move it too would
    // give one position two authorities, and they disagree the moment either
    // one moves. Same reasoning that keeps force fields out of domain scope.
    //
    // ★★ Keyframed positions are translated as well. Moving only the live
    // `position` would look correct until the next timeline evaluation wrote the
    // old keyed value back -- a fix that survives exactly until you press play.
    //
    // Returns the number of flow sources carried (0 is a legitimate answer, not
    // a failure: a domain may own none, or own only parented ones).
    int translateGridDomain(std::size_t domain_index, const Vec3& delta);

    // Carry a domain's anchored sources WITHOUT touching its bounds. The gizmo
    // needs this split because one drag can move and resize at once: it writes
    // the new box itself (from the manipulated matrix) and then asks for the
    // translation part to be carried. Callers that only move should prefer
    // translateGridDomain, which does both and cannot forget the second half.
    int carryGridDomainAnchors(std::size_t domain_index, const Vec3& delta);

    std::vector<SimulationFlowSourceDesc>& flowSources();
    const std::vector<SimulationFlowSourceDesc>& flowSources() const;
    SimulationFlowSourceDesc& addFlowSource(const SimulationFlowSourceDesc& desc);
    bool removeFlowSource(std::size_t index);
    void clearFlowSources();
    void setFlowSourceBoundsResolver(std::function<bool(const SimulationFlowSourceDesc&, Vec3&, Vec3&)> resolver);
    void setFlowSourceSurfaceSampler(std::function<bool(const SimulationFlowSourceDesc&, uint32_t, ParticleSurfaceSample&)> sampler);
    /// Node-name -> current world matrix, used to parent a flow source to an
    /// object. Kept separate from the bounds resolver on purpose: parenting
    /// wants the object's TRANSFORM (which physics writes back into), not a
    /// box derived from its geometry.
    void setFlowSourceTransformResolver(std::function<bool(const std::string&, Matrix4x4&)> resolver);
    /// Keyframe evaluation + parenting for a particle emitter. Const, like
    /// resolveFlowSourceFrame — safe to call from UI as often as needed.
    ParticleEmitterFrame resolveParticleEmitterFrame(
        const ParticleEmitterDesc& emitter, int frame) const;
    void advanceEmitterMotion(float dt, int frame);
    /// Keyframe evaluation + object parenting in one place. Const: it never
    /// touches the per-source motion state, so UI/gizmo callers can resolve a
    /// source as often as they like without perturbing inherited velocity.
    SimulationFlowSourceFrame resolveFlowSourceFrame(
        const SimulationFlowSourceDesc& source, int frame) const;
    /// Samples every parented source's world position for this step so
    /// inherited velocity can be differenced. Must run before the injection
    /// filters — see the definition.
    void advanceFlowSourceMotion(float dt, int frame);

    std::size_t capacity() const;
    std::size_t aliveCount() const;
    // HOST copy. On a device-resident system position/velocity may be stale
    // here: a consumer that reads them calls syncHostState(reason) first.
    const ParticleSoABuffers& buffers() const;
    const ParticleSimulationStats& stats() const;
    // Contacts recorded since the last consume (record_collision_events). Reads
    // the device buffer on the resident path (a small synchronous download:
    // a measurement / consumer call, never part of the step).
    bool readCollisionEvents(uint32_t max_events, bool consume,
                             ParticleCollisionEventReadout& out);
    // Device event buffers on `compute`, for a consumer on the same context
    // (no download). False when this system is not recording there.
    bool deviceCollisionEventView(const SimulationComputeContext& compute,
                                  ParticleDeviceEventView& out) const;
    // Hands over (and clears) the CPU reference's contacts; returns the count.
    std::size_t takeHostCollisionEvents(std::vector<ParticleCollisionEvent>& out);

    // ── Device residency (particle roadmap Phase 1.5 Batch B) ───────────────
    // Brings device-authoritative position/velocity home: an explicit,
    // counted snapshot (hostSnapshotStats, particle.stats snapshot_*). A no-op
    // when the host is current. Asking marks demand, so a consumer that asks
    // every frame makes the following steps mirror inside their own
    // submission instead of paying a separate synchronisation.
    bool syncHostState(const char* reason);
    ParticleKinematicResidency kinematicResidency() const;
    std::size_t residentCapacity() const;
    const ParticleHostSnapshotStats& hostSnapshotStats() const;
    // True when the raster viewport can pull this system straight from the
    // simulation buffers (resident, Vulkan). The caller still has to compare
    // out.device with its own VkDevice.
    bool residentDrawBuffers(ParticleResidentDrawBuffers& out) const;

    void setGravity(const Vec3& gravity);
    void setLinearDrag(float drag);
    void setCollisionPlane(float y, bool enabled, float restitution = 0.35f);
    Vec3 gravity() const;
    float linearDrag() const;
    bool collisionPlaneEnabled() const;
    float collisionPlaneY() const;
    float collisionRestitution() const;
    ParticlePhysicsSettings& physicsSettings();
    const ParticlePhysicsSettings& physicsSettings() const;
    void applyPhysicsModePreset(ParticlePhysicsMode mode);
    void applyQualityModePreset(ParticleQualityMode quality);

private:
    struct NeighborGridEntry {
        uint64_t key = 0;
        int x = 0;
        int y = 0;
        int z = 0;
        std::size_t index = 0;
    };

    struct ResolvedCollider {
        ParticleColliderDesc desc;
        ParticleColliderOBB obb;
        bool has_obb = false;
        uint32_t source_index = 0;   // index in colliders_ (event "collider" field)
    };
    // The collider that moved a particle in applyColliders: the last one that
    // changed its position or velocity, with the push-out normal.
    struct ColliderHit {
        bool hit = false;
        uint32_t collider = 0;
        Vec3 normal = Vec3(0.0f, 1.0f, 0.0f);
    };

    void resizeStorage(std::size_t capacity);
    // Gives an emitter with no (or an unresolvable) profile id a profile of its
    // own carrying the old default look.
    void ensureEmitterAppearanceProfile(ParticleEmitterDesc& emitter);
    friend class ParticleSpawnSequence;
    std::size_t spawnFrom(const ParticleSpawnDesc& desc, std::size_t first_slot);
    std::size_t findDeadSlot(std::size_t first_slot) const;
    bool hasActiveEmitters() const;
    bool hasActiveGridSimulation() const;
    void emitFromEmitters(const SimulationContext& context);
    void refreshResolvedColliders(float particle_radius);
    void applyColliders(Vec3& position, Vec3& velocity, const Vec3* previous_position = nullptr,
                        ColliderHit* hit = nullptr) const;
    // CPU-path contact bookkeeping: response (Die) and event recording.
    void recordCollisionHit(std::size_t index, const Vec3& position, const Vec3& velocity_before,
                            const ColliderHit& hit);
    void synchronizeGridDomains();
    void stepGridDomains(const SimulationContext& context);
    void settleGridDomains(const SimulationContext& context);
    void injectFlowSourcesIntoGridDomains(float dt,
                                          float time_seconds,
                                          int frame,
                                          SimulationComputeContext* compute);
    void buildNeighborGrid(float cell_size);
    void solveSelfCollisions(float dt);
    // Device residency (ParticleDeviceResidency.cpp).
    const char* residentIneligibility() const;
    bool stepDeviceResident(const SimulationContext& context, float drag_factor,
                            const Vec3& air_wind);
    void advanceHostLifecycle(float dt);
    void noteResidentSlotWrite(std::size_t index);
    void resetResidency();
    bool residentBuffersValidFor(const SimulationComputeContext& compute) const;
    bool ensureResidentBuffers(SimulationComputeContext& compute);
    bool uploadResidentFullState(SimulationComputeContext& compute);
    bool downloadResidentKinematics(SimulationComputeContext& compute, const char* reason,
                                    bool in_step);
    // Device collision stage (ParticleDeviceCollision.cpp).
    const char* deviceColliderIneligibility() const;
    bool deviceCollisionStageNeeded() const;
    bool stepDeviceCollisions(SimulationComputeContext& compute, float dt);
    bool readDeviceCollisionEvents(SimulationComputeContext& compute, uint32_t max_events,
                                   bool consume, ParticleCollisionEventReadout& out);
    // Collision buffers outlive a stream capacity growth (pending events stay).
    void releaseDeviceCollisionBuffers(SimulationComputeContext& compute);
    void releaseResidentBuffers(SimulationComputeContext& compute);
    void forgetResidentBuffers();
    // Surface-water vapour (MaterialStateFieldSystem::stepSurfaceWater) into the
    // gas inventory it rises in, with one ledger row per destination.
    void routeSurfaceWaterVapour(
        const std::vector<MaterialStateFieldSystem::VapourRelease>& released);
    void ensureComputeBuffer(SimulationComputeContext& compute,
                             ComputeBufferHandle& handle,
                             const char* name,
                             std::size_t size_bytes,
                             ComputeBufferUsage usage);
    bool ensureGridDomainComputeBuffers(SimulationComputeContext& compute,
                                        SimulationGridDomainComputeBuffers& buffers,
                                        const FluidSim::FluidGrid& grid);
    void releaseGridDomainComputeBuffers(SimulationComputeContext& compute,
                                         SimulationGridDomainComputeBuffers& buffers);
    void processMoltenMassTransfers(SimulationComputeContext& compute);
    void queueAutomaticMoltenMassTransfers(float dt);

    // GPU MGPCG (Layer A) correctness self-test. Builds a synthetic free-surface
    // pressure problem on a small grid, solves it with the GPU Jacobi-PCG path,
    // and reports the GPU residual ‖b-Ap‖/‖b‖ plus the gap to a reference CPU CG
    // (same matrix-free operator). Isolated — touches no live simulation state.
    // Invoked once when the RAYTROPHI_MGPCG_SELFTEST env var is set.
    bool validateGpuFluidMGPCG(SimulationComputeContext* compute);

    ParticleSoABuffers buffers_;
    ParticleResidentBuffers resident_buffers_;
    // CPU-path collision events, kept until consumed (same contract as the device buffer).
    std::vector<ParticleCollisionEvent> host_collision_events_;
    uint64_t host_collision_overflow_ = 0;
    std::vector<uint8_t> collider_gpu_scratch_;
    ParticleKinematicResidency residency_ = ParticleKinematicResidency::Host;
    // The context the resident buffers live in; set by the resident step.
    SimulationComputeContext* resident_compute_ = nullptr;
    // Slots written on the host since the last resident step (spawn / kill).
    std::vector<uint32_t> resident_pending_slots_;
    std::vector<ParticleResidentSlotRecord> resident_records_;
    std::vector<uint8_t> resident_slot_mask_;
    std::vector<float> resident_f32_scratch_;
    std::vector<uint32_t> resident_u32_scratch_;
    std::vector<float> resident_download_[6];
    ParticleHostSnapshotStats host_snapshot_stats_;
    uint64_t resident_step_serial_ = 0;
    uint64_t host_demand_serial_ = 0;
    std::vector<NeighborGridEntry> neighbor_grid_;
    std::vector<ParticleEmitterDesc> emitters_;
    std::vector<ParticleAppearanceProfile> appearance_profiles_;
    std::vector<std::vector<float>> appearance_luts_;  // parallel to the profiles
    uint64_t appearance_revision_ = 0;
    uint32_t next_appearance_profile_id_ = 1;
    std::vector<ParticleColliderDesc> colliders_;
    std::vector<ResolvedCollider> resolved_colliders_;
    // Moving-collider momentum transfer (grid-domain fluid). Per-collider linear
    // velocity = (resolved centre this step - last step) / dt, recomputed once
    // per stepGridDomains and stamped into FluidGrid::solid_vel by voxelization.
    std::vector<Vec3>    collider_velocities_;
    std::vector<Vec3>    collider_angular_velocities_;
    std::vector<Vec3>    prev_collider_centers_;
    std::vector<uint8_t> prev_collider_center_valid_;
    std::vector<Matrix4x4> prev_collider_transforms_;
    std::vector<uint8_t> prev_collider_transform_valid_;
    // Re-seat a restored cache frame onto the domain's CURRENT authored place.
    //
    // ★★★★★ A cached frame carries `bounds_min/max` and `grid.origin`, but that
    // is NOT information -- it is a stale duplicate of the authored descriptor,
    // which is the only authority for where a domain is. Restoring it verbatim
    // is what made a moved domain snap back to where it was baked: the box, the
    // volume and the smoke all jumped to the old spot while the pickable
    // descriptor sat at the new one. So the cache's copy is overwritten by the
    // live one and everything world-space inside the frame is shifted to match.
    //
    // ★★★ This is why a MOVE no longer has to throw the bake away. Gas fields
    // are stored per CELL (index space) and are invariant under translation;
    // only four things in a frame are world-space, and all four are shifted
    // here. Called from setGridDomainStates -- the one choke point BOTH the RAM
    // cache and the on-disk bake restore through, so neither path can miss it.
    //
    // ★★ The guard is a PURE-TRANSLATION test (same extent, same voxel size),
    // not a distance test: a resize really does invalidate the bake, and that
    // case is left to the config-signature drop exactly as before.
    //
    // ★ Known limit, deliberately not gated: a translated bake is physically
    // exact only if the domain's contents never interacted with anything
    // world-anchored (collider, force field, terrain, another domain). If they
    // did, the replay is the OLD interaction carried to a new place -- it will
    // look plausible rather than wrong, so it is recorded here rather than
    // discovered later.
    void rebaseRestoredGridDomainStates();

    std::vector<SimulationGridDomainDesc> grid_domains_;
    std::vector<SimulationGridDomainState> grid_domain_states_;
    std::vector<GridDomainRuntimeSlot> grid_domain_runtime_slots_;
    // A Matter domain owns two independent solver states. Keep their device
    // allocations independent too: reusing the gas buffers for APIC let the
    // liquid kernels overwrite the gas device fields. This separation is also
    // the prerequisite for independent phase layouts and active regions.
    std::vector<SimulationGridDomainComputeBuffers> grid_domain_compute_buffers_;
    std::vector<SimulationGridDomainComputeBuffers>
        matter_liquid_compute_buffers_;
    std::vector<SimulationFlowSourceDesc> flow_sources_;
    std::function<bool(const ParticleEmitterDesc&, Vec3&, Vec3&)> emitter_source_resolver_;
    std::function<bool(const ParticleEmitterDesc&, Vec3&, Vec3&)> emitter_bounds_resolver_;
    std::function<bool(const ParticleEmitterDesc&, uint32_t, ParticleSurfaceSample&)> emitter_surface_sampler_;
    std::function<bool(const ParticleColliderDesc&, Vec3&, Vec3&)> collider_bounds_resolver_;
    std::function<bool(const ParticleColliderDesc&, ParticleColliderOBB&)> collider_obb_resolver_;
    std::function<bool(const ParticleColliderDesc&, std::vector<SurfaceMeshTriangle>&, uint64_t&)> collider_mesh_resolver_;
    std::function<bool(const ParticleColliderDesc&, std::vector<SurfaceMeshTriangle>&,
        uint64_t&)> grain_collider_mesh_resolver_;
    std::function<bool(int,
                       float,
                       bool,
                       std::vector<KinematicProxySample>&,
                       std::string&)> kinematic_collider_provider_;
    bool kinematic_collider_discontinuity_ = true;
    std::vector<KinematicStampRecord> kinematic_stamp_log_;
    std::vector<uint32_t> kinematic_stamp_counts_;
    // GPU distance queries for mesh_bvh shells (P3) and SDF cooks (P2); one
    // BVH per collider mesh revision stays resident.
    Fluid::ColliderGpuQuery collider_gpu_query_;
    double last_collider_query_ms_ = 0.0;
    bool last_collider_query_gpu_ = false;
    std::string last_collider_query_error_;
    uint64_t kinematic_stamp_steps_ = 0;
    // Couplings that RAN during the last stepGridDomains, in execution order.
    // Cleared at the top of every step; see couplingTrace().
    std::vector<CouplingTraceEntry> coupling_trace_;
    MatterExchangeLedger matter_exchange_ledger_;
    uint64_t matter_exchange_step_ = 0;
    // True while settleGridDomains re-runs stepGridDomains: time, sources,
    // heat, gas, foam, audio and MSF stand still; only the settling
    // domains' solvers move.
    bool settling_ = false;
    void noteCoupling(const char* name, const char* producer, const char* consumer,
                      std::string source_domain, std::string target_domain) {
        coupling_trace_.push_back(CouplingTraceEntry{
            name, producer, consumer,
            std::move(source_domain), std::move(target_domain)});
    }

    // Material State Field — persistent per-object surface burn state.
    MaterialStateFieldSystem material_state_fields_;
    std::vector<MoltenMassTransferRequest> molten_mass_transfer_queue_;
    MoltenMassTransferStats molten_mass_transfer_stats_;
    uint64_t next_molten_mass_transfer_sequence_ = 1;
    // ★ AUTHORED STATE THE SIMULATION IS BORROWING, keyed by domain name.
    //
    // Routing molten plastic into a domain has to give that domain plastic's
    // chemistry, viscosity and surface-SDF render mode — but those live on the
    // DESCRIPTOR, which is authored configuration and is what gets serialized.
    // Writing them directly meant one melting object permanently rewrote the
    // user's domain: reopen the project and it was Custom/SurfaceSDF/flammable
    // with no record of who did it, and no way back short of redoing it by hand.
    //
    // So the first time a domain is adapted, its authored form is copied here and
    // the live desc becomes simulation-owned. discardMoltenMassTransferState()
    // puts it back, which makes the borrow last exactly as long as the sim run.
    std::unordered_map<std::string, SimulationGridDomainDesc>
        molten_domain_authored_backup_;
    // Restores the authored descriptors without touching the queue. Returns the
    // number of domains put back.
    std::size_t restoreMoltenDomainDescriptors();
    // Copies the authored form aside on first adaptation. No-op afterwards.
    void backupMoltenDomainDescriptor(const SimulationGridDomainDesc& desc);
    float automatic_molten_readback_seconds_ = 0.0f;
    WorldThermalState world_thermal_;
    std::function<bool(const SimulationGridDomainDesc&, Vec3&, Vec3&)> grid_domain_bounds_resolver_;
    std::function<bool(const SimulationFlowSourceDesc&, Vec3&, Vec3&)> flow_source_bounds_resolver_;
    std::function<bool(const std::string&, Matrix4x4&)> flow_source_transform_resolver_;
    std::function<bool(const SimulationFlowSourceDesc&, uint32_t, ParticleSurfaceSample&)> flow_source_surface_sampler_;
    std::function<std::shared_ptr<const Fluid::MeshVolumeTest>(const std::string&)> mesh_volume_resolver_;
    bool enabled_ = true;
    bool collision_plane_enabled_ = false;
    float collision_plane_y_ = 0.0f;
    float collision_restitution_ = 0.35f;
    Vec3 gravity_ = Vec3(0.0f, -9.81f, 0.0f);
    float linear_drag_ = 0.0f;
    ParticlePhysicsSettings physics_settings_;
    ParticleSimulationStats stats_;
    std::size_t alive_count_ = 0;
    uint64_t data_version_ = 1;
    uint32_t emitter_spawn_serial_ = 1;
};

} // namespace RayTrophiSim
