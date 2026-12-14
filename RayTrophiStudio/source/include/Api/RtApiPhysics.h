#pragma once
/*
* RtApiPhysics.h - rtapi facade, physics engine and force fields.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Physics Engine (Faz 5.3a). Rigid Body, Soft Body, and Cloth simulation.
// ---------------------------------------------------------------------------
struct PhysicsBodyInfo {
    std::string object_name;
    std::string kind;        // "rigid", "soft", "cloth"
    std::string render_writeback = "bake"; // "bake" | "transform"
    std::string motion_type; // "dynamic", "static", "kinematic"
    std::string shape;       // "box", "sphere", "capsule", "mesh"
    bool enabled = true;
    float mass = 1.0f;
    float friction = 0.5f;
    float restitution = 0.2f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    float gravity_scale = 1.0f;
    float soft_stiffness = 0.8f;
    float soft_pressure = 0.0f;
    float soft_damping = 0.05f;
    // Collider fit. "auto" = rest-pose bounds of the source mesh in the object's
    // own axes; "manual" = collider_center / collider_half_extents (object space).
    std::string collider_fit = "auto";
    Vec3 collider_center = Vec3(0.0f, 0.0f, 0.0f);          // authored (object space)
    Vec3 collider_half_extents = Vec3(0.5f, 0.5f, 0.5f);    // authored (object space)
    // What the engine resolves right now (world space), whichever the fit mode.
    bool resolved_valid = false;
    Vec3 resolved_center = Vec3(0.0f, 0.0f, 0.0f);          // body centre, world
    Vec3 resolved_half_extents = Vec3(0.0f, 0.0f, 0.0f);    // along the body axes
    Vec3 resolved_aabb_min = Vec3(0.0f, 0.0f, 0.0f);        // world AABB of the oriented box
    Vec3 resolved_aabb_max = Vec3(0.0f, 0.0f, 0.0f);
};

Result getPhysicsBody(const std::string& object_name, PhysicsBodyInfo& out_info);
// Sets the collider fit of an existing body. `fit` is "auto" or "manual"; center and
// half_extents (object space) are applied when given. Manual needs half extents > 0.
Result setPhysicsColliderFit(const std::string& object_name, const std::string* fit,
                             const Vec3* center, const Vec3* half_extents,
                             PhysicsBodyInfo& out_info);
Result addPhysicsBody(const std::string& object_name, const std::string& kind,
                      const std::string& motion_type, const std::string& shape,
                      float mass, PhysicsBodyInfo& out_info,
                      const std::string& render_writeback = "bake");
Result removePhysicsBody(const std::string& object_name);
Result updatePhysicsBody(const std::string& object_name,
                        const std::string* kind = nullptr, const std::string* motion_type = nullptr,
                        const std::string* shape = nullptr, const bool* enabled = nullptr,
                        const float* mass = nullptr, const float* friction = nullptr, const float* restitution = nullptr,
                        const float* linear_damping = nullptr, const float* angular_damping = nullptr,
                        const float* gravity_scale = nullptr, const float* soft_stiffness = nullptr,
                        const float* soft_pressure = nullptr, const float* soft_damping = nullptr,
                        const std::string* render_writeback = nullptr);
Result resetPhysicsSimulation();
// ★★★★ Advances the solver AND the playhead, and claims the timeline for
// the caller until the user takes it back.
//
// It used to advance only the solver. The playhead stayed put, so the frame
// loop saw a rigid state that disagreed with the displayed frame and corrected
// it - resetting the runtime to the rest pose and erasing every scripted step,
// while this call kept returning success. Measured over IPC 2026-08-19:
// 0.29 m of real motion (exactly gravity, read inside one batch), 100% of it
// gone one call later. A caller did real work, was told it worked, measured
// nothing, and had every reason to blame the solver.
//
// The timeline is still the USER's: scrubbing, play or stop drop the claim on
// the spot. What the caller gets is not ownership, it is NOTICE - see
// getSimControlState.
Result stepPhysicsSimulation(float dt = 0.0166667f);

// Who last moved the solvers, and an epoch that changes whenever anything
// does. Read it before and after a measurement: if it moved, the measurement
// is void. Without it a reverted pose and an unmoved body read identically.
struct SimControlStateInfo {
    unsigned long long epoch = 0;
    std::string driver = "none";   // none | user | playback | script
    bool script_driving = false;
    double script_sim_seconds = 0.0;
    int frame = 0;
    bool playing = false;
    // ★★★★ Names of fluid domains the MOST RECENT resetSimulationToStart()
    // wiped and did not refill — a one-shot fluid.seed() domain (the default:
    // no `persistent`/`fluid_reseed_on_reset`), by design, does not survive a
    // reset. That reset runs automatically whenever the scene's sim config
    // signature changes ANYWHERE (e.g. an unrelated new domain), so without
    // this a domain's particles could vanish with no error at all. Empty most
    // of the time; check it after creating a domain if another one just went
    // quiet. See docs/dev/NEXT_BUILD_CHECKS.md §A1.
    std::vector<std::string> dropped_seeds;
    // What the timeline's setup-signature watcher saw the last time the
    // signature moved: the frame, the FIRST signature section that differed
    // from the last matching tick, whether the fluid coupling moved too, and
    // whether the seed-start drift guard kept the bake instead of rewinding.
    bool last_rewind_valid = false;
    int last_rewind_frame = -1;
    std::string last_rewind_part;
    bool last_rewind_absorbed = false;
    bool last_rewind_fluid_affected = false;
    struct RewindEntry {
        int frame = -1;
        std::string first_changed_part;
        bool absorbed = false;
        bool fluid_affected = false;
    };
    std::vector<RewindEntry> rewind_history;  // oldest first, at most 8
};
Result getSimControlState(SimControlStateInfo& out);
Result setPhysicsGravity(Vec3 gravity);
Result getPhysicsGravity(Vec3& out_gravity);

// What a cut actually produced. `shard_objects` is what you hand to
// makePhysicsFractureGroup, and `shard_clusters` is the parallel cluster index
// per shard — same order, same length, so the two cannot drift.
struct FractureResultInfo {
    std::string object;
    std::vector<std::string> shard_objects;
    std::vector<int> shard_clusters;
    int cluster_count = 0;
    // Sites the generator settled on, which is NOT always what was asked for:
    // candidates outside the hull are rejected. Reported so a test can tell
    // "the pattern starved" apart from "the cut failed".
    int site_count = 0;
};

// Cut `node` into Voronoi shards. The object is parked (kept alive, pulled out
// of the scene) and the shards take its place, exactly as the panel does — this
// drives the same generator, so there is one parking/naming/erasing path.
// `pattern`: 0 uniform, 1 impact-clustered, 2 thermal (burn-guided).
Result fractureObject(const std::string& node, int site_count, uint32_t seed,
                      int pattern, int cluster_count, bool exact_surface,
                      float preview_gap, FractureResultInfo& out_info);
// Drop the shards and restore the parked original.
Result unfractureObject(const std::string& node);
// The group names + members "Make Breakable" would create for this object, so a
// script registers the same clusters the panel would.
Result fractureClusterGroups(const std::string& node,
                             std::vector<std::string>& out_groups,
                             std::vector<std::vector<std::string>>& out_members);

struct FractureGroupInfo {
    std::string group;
    int shard_count = 0;
    int broken_count = 0;
    // ★ The authored resistance, in METRES PER SECOND: the velocity change this
    // group absorbs before it comes apart. Mass-free, so one value reads the
    // same on a plank and on a tower leg.
    float base_break_velocity = 0.0f;
    // Summed shard mass [kg]. The two impulse figures below are this times the
    // velocity above, which is the only reason they can be compared against an
    // incoming impulse at all.
    float group_mass_kg = 0.0f;
    float base_break_impulse = 0.0f;      // N.s, = velocity * mass
    float effective_break_impulse = 0.0f; // N.s, after thermal weakening
    bool integrity_weakening = true;
    float integrity_exponent = 1.5f;
    float minimum_threshold_scale = 0.15f;
    float mean_integrity = 1.0f;
    float minimum_integrity = 1.0f;
    float remaining_support_ratio = 1.0f;
    // World centre of the group's shards. Exposed so a test can tell "survived
    // because it was out of range" apart from "survived because it held" — a
    // localisation check that cannot measure distance is really a radius check
    // wearing a strength check's clothes.
    Vec3 world_center = Vec3(0.0f, 0.0f, 0.0f);
    // World AABB size of the group. The pressure bridge derives its impulse from
    // the projection of exactly this box, so when a blast lands harder on a far
    // cluster than a near one, this is the number that explains it — a finely
    // shattered region has smaller boxes and therefore catches less of the front.
    // Without it that observation can only be guessed at from one aggregate.
    Vec3 world_extent = Vec3(0.0f, 0.0f, 0.0f);
    // ★ Where the integrity numbers above came from, so a test can tell a
    // per-cluster reading apart from the whole-object average silently
    // substituted when the cluster's region held no elements. Several clusters
    // reporting the identical mean is the visible symptom of that fallback and
    // reads exactly like uniform damage without these two fields.
    bool integrity_regional = false;
    int integrity_sampled_elements = 0;
};

Result makePhysicsFractureGroup(const std::string& group,
                                const std::vector<std::string>& shard_objects,
                                float break_velocity,   // m/s, times mass = N.s
                                bool integrity_weakening,
                                float integrity_exponent,
                                float minimum_threshold_scale,
                                FractureGroupInfo& out_info,
                                // Node the shards were cut from — the one that
                                // carries the MSF field. Required whenever the
                                // group name differs from the object name (i.e.
                                // any structural cluster), or the group finds no
                                // damage and never thermally weakens.
                                const std::string& source_object = "");
Result getPhysicsFractureGroup(const std::string& group,
                               FractureGroupInfo& out_info);
Result breakPhysicsFractureGroup(const std::string& group, float strength);
Result applyPhysicsFractureImpulse(const std::string& group, Vec3 point,
                                   Vec3 direction, float impulse,
                                   bool& out_triggered);

struct StructuralImpulseInfo {
    uint64_t queued = 0;
    uint64_t consumed = 0;
    uint64_t affected_groups = 0;
    uint64_t fractured_groups = 0;
    float last_peak_pressure_kpa = 0.0f;
    // ★ Now real newton-seconds: pressure x projected area x duration x coupling.
    // Fracture thresholds authored against the old area-free expression are not
    // comparable with these numbers.
    float last_max_impulse = 0.0f;
    float last_projected_area_m2 = 0.0f;
};
Result emitGasPressurePulse(const std::string& domain, Vec3 center,
                            float radius, float peak_pressure_kpa,
                            float duration_seconds, float coupling,
                            uint64_t& out_sequence);
Result getStructuralImpulseInfo(StructuralImpulseInfo& out_info);

struct AshDebrisInfo {
    bool enabled = true;
    uint64_t max_particles = 4096;
    float particles_per_kg = 120.0f;
    float near_distance = 12.0f;
    float far_lod_scale = 0.25f;
    float lifetime_seconds = 5.0f;
    uint64_t alive_particles = 0;
    uint64_t events = 0;
    uint64_t requested_particles = 0;
    uint64_t spawned_particles = 0;
    uint64_t lod_reduced_particles = 0;
    uint64_t budget_rejected_particles = 0;
    float accepted_mass_kg = 0.0f;
    // Debris mass held back by a full particle budget. Budget limits VISUAL
    // detail; it is never allowed to destroy mass, so anything unrepresented
    // waits here for the next event instead of vanishing.
    float reservoir_mass_kg = 0.0f;
};
Result configureAshDebris(bool enabled, uint64_t max_particles,
                          float particles_per_kg, float near_distance,
                          float far_lod_scale, float lifetime_seconds);
Result emitAshDebris(Vec3 center, Vec3 velocity, float mass_kg,
                     float camera_distance, uint32_t seed,
                     uint64_t& out_spawned);
Result getAshDebrisInfo(AshDebrisInfo& out_info);
// ---------------------------------------------------------------------------
// Force fields (Faz 5.6a, implemented in RtApiForceField.cpp). One field drives
// every simulation family at once — gas, particles, cloth, rigid bodies and the
// APIC liquid — through Physics::ForceFieldManager, so this is the highest-
// leverage sim surface a script can reach.
//
// Fields are addressed by ID or by name (`id_or_name`); the manager assigns the
// ID and keeps it stable for the field's lifetime, while names are only uniqued
// on create, so prefer the ID when a script holds a handle across edits.
//
// The write surface is deliberately ONE function: read with getForceField(),
// modify the struct, write it back with updateForceField(). A field carries ~35
// parameters and per-parameter setters would have meant ~35 entry points on
// every layer (facade + binding + IPC dispatch + capability). The bindings turn
// this into a kwargs patch, so from a script it still reads as a partial edit.
//
// NOT undoable — matches the force-field panel, which mutates the manager
// directly. Every mutation runs the panel's own post-edit step: invalidate the
// rigid-body cache and reset CPU + backend accumulation. Skipping that leaves a
// stale simulation cache and a stale image, so a scripted edit would appear to
// do nothing until the next unrelated scene change.
//
// evaluateForceFields() is a read-only probe of the combined field at a point —
// the same evaluation the solvers run. It is what lets a script verify a field
// does what it intends without stepping a simulation.
// ---------------------------------------------------------------------------
struct ForceFieldInfo {
    int id = -1;
    std::string name;
    // wind | gravity | attractor | repeller | vortex | turbulence | curlnoise |
    // drag | magnetic | directionalnoise | thermal
    std::string type = "wind";
    std::string shape = "sphere";     // infinite | sphere | box | cylinder | cone
    // none | linear | smooth | sphere | inverse_square | exponential | custom
    std::string falloff = "smooth";
    bool enabled = true;
    bool visible = true;              // viewport gizmo only, not a force switch

    Vec3 position;
    Vec3 rotation;                    // euler degrees
    Vec3 scale = Vec3(1.0f, 1.0f, 1.0f);
    Vec3 direction = Vec3(0.0f, -1.0f, 0.0f);   // wind / gravity
    Vec3 axis = Vec3(0.0f, 1.0f, 0.0f);         // vortex

    float strength = 1.0f;
    float falloff_radius = 5.0f;      // outer radius where the force reaches 0
    float inner_radius = 0.0f;        // inner radius at full strength

    bool use_noise = false;
    int noise_octaves = 4;
    int noise_seed = 42;
    float noise_frequency = 0.5f;
    float noise_lacunarity = 2.0f;
    float noise_persistence = 0.5f;
    float noise_amplitude = 1.0f;
    float noise_speed = 0.1f;

    float inward_force = 0.0f;        // vortex: spiral pull toward the centre
    float upward_force = 0.0f;        // vortex: lift along the axis (tornado)
    float linear_drag = 0.1f;         // drag: F = -drag * v
    float quadratic_drag = 0.0f;      // drag: F = -drag * v^2

    // thermal: Kelvin added on top of the local ambient at the core, attenuated
    // by the falloff. A Thermal field exerts no force at all — it drives Material
    // State Field surface heating (ignition, char, incandescence) only.
    float thermal_delta_kelvin = 600.0f;
    // thermal: relaxation rate toward ambient + delta inside the field (1/s),
    // for matter parcels and MSF surfaces alike.
    float thermal_rate_per_s = 2.0f;

    // Wind -> APIC liquid coupling. With the drag model on, `strength` is read
    // as the TARGET surface speed (m/s) rather than an acceleration, and only
    // the horizontal band just below the free surface is pushed.
    bool fluid_surface_drag = true;
    float fluid_drag_coupling = 4.0f;
    float fluid_surface_depth = 0.5f;
    float fluid_curl_detail = 0.0f;

    float start_frame = 0.0f;
    float end_frame = -1.0f;          // -1 = never stops
    float phase = 0.0f;

    bool affects_gas = true;
    bool affects_particles = true;
    bool affects_cloth = true;
    bool affects_rigidbody = true;
    bool affects_fluid = true;
};

std::vector<std::string> forceFieldTypes();
std::vector<ForceFieldInfo> listForceFields();
Result getForceField(const std::string& id_or_name, ForceFieldInfo& out);
// Seeds the per-type defaults the panel's "add field" menu uses (noise on for
// turbulence/curl, a cylinder + spiral for vortex, linear drag for drag), so a
// scripted field behaves like one created from the UI.
Result createForceField(const std::string& type, const std::string& requested_name,
                        ForceFieldInfo& out);
Result removeForceField(const std::string& id_or_name);
Result updateForceField(const std::string& id_or_name, const ForceFieldInfo& info);
Result evaluateForceFields(Vec3 world_position, float time, Vec3 velocity, Vec3& out_force);

} // namespace rtapi
