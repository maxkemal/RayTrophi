#pragma once
/*
* RtApiFluid.h - rtapi facade, fluid / matter simulation.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Api/RtApiParticle.h"
#include "Vec3.h"
#include "Fluid/SourceSplatGeometry.h"
#include "Fluid/FluidParticleLabels.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace RayTrophiSim { namespace Fluid { struct FoamParams; } }

namespace rtapi {

// ---------------------------------------------------------------------------
// Fluid Simulation Engine (Faz 5.3b). APIC liquid & grid domain simulation.
// ---------------------------------------------------------------------------
struct FluidDomainInfo {
    uint32_t id = 0;
    std::string name;
    std::string type;        // "fluid", "gas", or unified "matter"
    std::vector<std::string> phases; // Active physical phases in this domain.
    Vec3 domain_min;
    Vec3 domain_max;
    float voxel_size = 0.05f;
    size_t particle_count = 0;
    size_t fluid_model_particles = 0;
    size_t granular_model_particles = 0;
    size_t elastic_model_particles = 0;
    size_t unresolved_model_particles = 0;
    // Density grid the liquid splats every step (the Volume render mode's
    // input). Valid only when live_state is true, like particle_count.
    size_t active_density_cells = 0;
    float  max_density = 0.0f;
    double gas_phase_mass_kg = 0.0;
    double gas_phase_energy_j = 0.0;
    size_t gas_phase_active_cells = 0;
    Vec3 gas_phase_mass_centroid;
    // Fog water carried by the air (GasSaturation.h): kg total, cells holding
    // it, and the mean concentration over those cells in kg/m^3 (the
    // atmosphere layer's unit). gas_phase_mass_kg above is VAPOUR only.
    double gas_condensate_kg = 0.0;
    size_t gas_condensate_cells = 0;
    double gas_condensate_mean_kg_m3 = 0.0;
    // Last gas step's saturation adjustment. saturation_measured false = it
    // did not run (no thermal chain and no fog water, or no vapour data).
    bool   saturation_measured = false;
    std::string condensable_substance;
    double fog_condensed_kg = 0.0;
    double fog_evaporated_kg = 0.0;
    double fog_latent_to_air_j = 0.0;
    double fog_autoconverted_kg = 0.0;   // fog water -> rain water, last step
    double rained_kg = 0.0;              // rain water -> liquid (parcels + absorbed)
    // Liquid-source emission the Max Particles ceiling withheld, kg (last
    // step / since the reset): the sources are refilling losses, not pouring
    // their authored rate.
    double emission_withheld_kg_step = 0.0;
    double emission_withheld_kg_total = 0.0;
    double rain_absorbed_kg = 0.0;       // the part absorbed by liquid surface parcels
    size_t rain_parcels = 0;
    // Rain water in the air (falling or pooled), kg and cells holding it.
    double gas_rain_kg = 0.0;
    size_t gas_rain_cells = 0;
    // Non-condensable gas in the air (fuel vapour, combustion products and any
    // boiled substance that is not condensable_substance), kg and cells. Never
    // in gas_phase_mass_kg, never condenses into fog water.
    double gas_foreign_kg = 0.0;
    size_t gas_foreign_cells = 0;
    // Mass-weighted centre of the rain water in the air (0 when none): wind
    // drift shows as its horizontal shift.
    Vec3 gas_rain_centroid;
    // ★★★ particle_count is only a MEASUREMENT when this is true.
    //
    // Measured 2026-08-16: fluid.get reported particle_count = 0 for a domain
    // that fluid.list_domains reported as 9963 at the same instant. get resolves
    // through the ACTIVE particle system only, list walks every system; when the
    // lookup missed, get fell back to the legacy FluidObject mirror, which
    // deliberately owns no stepped particle copy and is therefore always empty.
    // Zero read as "the domain is empty" instead of "I could not measure it".
    //
    // A script watching a burn would have concluded there was nothing left to
    // burn — a plausible, completely wrong observation, which is the worst kind.
    // Callers must check this before acting on particle_count.
    bool live_state = false;
    std::string render_mode; // "fog" (liquid), "volume" (gas), "surface", "particles"
    std::string backend;     // "cpu", "gpu", "vulkan", "cpu_sparse"
    std::string boundary;    // "closed", "open", "periodic"
    // The domain's material: a substance name (substance.list). Replaces the
    // `preset` key (a FluidPreset name). Accepted on write by fluid.set_param.
    // Empty for a gas-only domain, which has no liquid material.
    std::string default_substance;
    // ★ Everything from here to the granular block is RESOLVED from the
    // substance each step (read-only here; edit it with substance.set).
    // Kinematic viscosity in m²/s; 0 when below what the voxel resolves.
    float kinematic_viscosity = 0.0f;
    int   viscosity_sweeps = 8;
    float viscosity_wall_slip = 1.0f;  // 0 = no-slip, 1 = free-slip
    // Whose liquid physics run: default_substance, or the dominant parcel
    // liquid when the domain holds none of its default (adoptParcelLiquidSubstance).
    std::string liquid_physics_substance;
    bool  granular_enabled = false;
    float granular_friction_angle_degrees = 35.0f;
    float granular_cohesion = 0.0f;
    float granular_dilatancy_degrees = 5.0f;
    float granular_young_modulus = 2.0e5f;
    float granular_poisson_ratio = 0.25f;
    float granular_tensile_cutoff = 0.0f;
    float granular_hardening = 0.0f;
    float granular_compaction_hardening = 0.0f;
    float granular_compaction_limit = 0.0f;
    float granular_fracture_strain = 0.04f;
    float granular_damage_rate = 6.0f;
    float granular_healing_rate = 0.0f;
    bool  granular_rebonding = false;
    // Stomakhin 2013 snow plasticity from the Default Substance; when true the
    // Drucker-Prager fields above are inert.
    bool  granular_snow_plasticity = false;
    float granular_snow_critical_compression = 0.025f;
    float granular_snow_critical_stretch = 0.0075f;
    float granular_snow_hardening = 10.0f;
    float granular_snow_max_hardening = 5.0f;
    float granular_snow_min_hardening = 0.1f;
    float granular_snow_heterogeneity = 0.1f;
    float granular_snow_clump_size = 0.12f;
    float granular_density = 1600.0f;
    // What this material costs per frame at rest, from the same arithmetic the
    // planner runs (Granular::planGranularSubsteps): the elastic wave CFL at the
    // timeline fps. The live run adds strain-rate/velocity terms
    // (granular_solver_substeps). The panel shows the same numbers.
    int   granular_predicted_substeps = 0;
    float granular_wave_speed_m_s = 0.0f;
    float granular_sizing_young_modulus = 0.0f;
    float granular_frame_dt = 0.0f;
    int   granular_max_solver_substeps = 32;
    // Thermal/burn softening of the skeleton. 0 K disables it.
    float granular_softening_temperature = 0.0f;
    float granular_softening_range = 40.0f;
    float granular_residual_strength = 0.05f;
    float granular_tack_peak = 1.0f;
    float granular_thermal_conductivity = 0.0f;
    // Material shading the SurfaceSDF isosurface; empty = built-in dielectric.
    std::string surface_material;
    // Explicit material shading splat geometry. Empty means scene default for
    // Built-in Icosphere or preserved per-face materials for a scene object.
    std::string splat_material;
    // Splat geometry, as written by setFluidSplatGeometry / the Splat Geometry
    // panel. splat_triangles is what ONE splat costs: the icosphere count for
    // "icosphere", 0 for "scene_object" (depends on the node, not measured here).
    std::string splat_geometry;          // "icosphere" | "scene_object"
    std::string splat_geometry_source;   // scene node name, "" when unset
    int   splat_subdivisions = 0;        // 0..3
    int   splat_triangles = 0;
    float splat_radius_factor = 0.0f;
    float splat_size_multiplier = 0.0f;
    int   virtual_grains_requested = 1;
    int   virtual_grains_effective = 1;
    int   primary_visual_children = 1;
    int   whitewater_visual_children = 1;
    bool  granular_physical_carriers = true;
    uint64_t virtual_grain_count = 0;
    uint64_t virtual_grain_budget = 0;
    uint64_t virtual_grain_rt_estimated_bytes = 0;
    float grain_size_variation = 0.0f;
    // Near-camera grain meshes: settings, then the split the render bridge
    // produced on its last pass ("off" / "active" / why it is not running).
    bool  grain_mesh_near_enabled = false;
    bool grain_mesh_near_source_materials = false;
    std::string grain_mesh_near_shape = "scene";
    std::vector<std::string> grain_mesh_near_sources;
    float grain_mesh_near_distance = 0.0f;
    uint32_t grain_mesh_near_budget = 0;
    std::string grain_mesh_near_status = "off";
    uint32_t grain_mesh_near_exemplars = 0;
    uint32_t grain_mesh_near_exemplars_without_volume = 0;
    uint64_t grain_mesh_near_exemplar_triangles = 0;
    float grain_mesh_near_mean_volume_scale = 1.0f;
    uint32_t grain_mesh_near_mesh_sources = 0;
    uint64_t grain_mesh_near_instances = 0;
    uint64_t grain_mesh_near_over_budget = 0;
    uint64_t grain_mesh_near_sphere_instances = 0;
    uint64_t grain_mesh_near_mesh_slots = 0;
    // VolumeFog Gaussian spread (sigma, simulation voxels); 0 = raw splat.
    float fog_spread_voxels = 0.0f;
    // VolumeFog world-space erosion (fluid.set_fog); strength 0 = off.
    float fog_erosion_strength = 0.0f;
    float fog_erosion_size = 0.2f;
    int   fog_erosion_detail = 3;
    int   fog_erosion_seed = 0;
    float fog_erosion_depth = 0.0f;           // 0 = thin-fog remap; > 0 = surface band, world units
    int   fog_resolution_multiplier = 1;      // fog grid / solver grid, 1..4
    // Particle temperature range, Kelvin, over parcels that carry one (> 0).
    // Measured on every read, whether or not the thermal chain is on: this is
    // what the fog's blackbody emission is fed. particle_kelvin_measured is
    // false when no particle carries a temperature.
    bool  particle_kelvin_measured = false;
    float particle_min_kelvin = 0.0f;
    float particle_max_kelvin = 0.0f;
    // Zero-level-set displacement in simulation voxels. This is the canonical
    // geometric fullness control; optical volume density must never be used to
    // grow or shrink a SurfaceSDF.
    float surface_offset_voxels = 0.65f;
    // Procedural porosity on the isosurface (fermented dough / aerated batter /
    // pumice). Bubbles are cut out of the FIELD before the surface is found, so
    // the pore rims are real geometry with real normals — not an alpha cutout.
    // 0 = off. Bubble size is in world units, so it survives resolution changes.
    float pore_amount = 0.0f;
    float pore_scale  = 0.05f;
    float pore_detail = 0.5f;
    // Coordinate space every isosurface pattern is addressed in.
    // 0 = Material, 1 = Domain, 2 = World. See setFluidSurface's coord_space.
    int   coord_space = 0;
    // ── Material coordinate (UVW) diagnostics ───────────────────────────────
    // Read-only. There is nothing to author here — the coordinate is carried by
    // the particles automatically — but it MUST be observable, or the only way
    // to tell a working anchor from a silent fallback to world space is to look
    // at a render and judge.
    //
    // ★ uvw_drift is the measurement that separates those two. It is the mean
    // |uvw - position| over the particles: the average distance each parcel of
    // liquid has travelled since birth, in world units.
    //   ~0            -> nothing has moved (or the coordinate is being reseeded
    //                    every frame, which is the failure this catches)
    //   grows with the pour -> the coordinate is being carried, as intended
    // A test asserts that it RISES while liquid falls. Asserting it is merely
    // non-zero would pass on a coordinate that was seeded once and then frozen.
    // ── Substance breakdown ─────────────────────────────────────────────────
    // Which substances are actually present in this domain right now, and how
    // much of each. One entry per distinct tag found on the live particles.
    //
    // ★ Reported by NAME wherever a flow source in this domain claims the tag,
    // because a hash is not something a caller can act on. Unresolvable tags
    // (liquid poured by a source that has since been renamed or deleted, or
    // handed over by a mass transfer) keep their number and an empty name —
    // "present but unnamed" is a real and different state from "absent", and
    // collapsing the two would hide exactly the case where identity outlived
    // its source.
    struct SubstanceCount {
        std::string name;        // empty when the tag resolves to nothing
        uint32_t    tag = 0u;    // 0 = untagged liquid (domain material)
        uint64_t    particles = 0;
    };
    std::vector<SubstanceCount> substances;
    // Substance -> material bindings authored on this domain. material_id -1
    // means "the built-in dielectric FOR THAT SUBSTANCE" — a real choice, not
    // an unset value.
    struct SubstanceMaterialBinding {
        std::string substance;
        int         material_id = -1;
        std::string material;    // resolved name, empty when id is -1 or stale
        std::string representation;
        // What this substance is ACTUALLY drawn as, with "inherit" already
        // resolved against the domain's own mode: "splat" or "sdf".
        //
        // ★★★ REPORTED BECAUSE "inherit" IS NOT AN ANSWER. Two knobs decide one
        // question here — the domain default and this override — and reading
        // back "inherit" tells a script only that the question was delegated,
        // not what came out of it. A test asserting on `representation` passes
        // happily while the substance is drawn the other way. The panel shows
        // the same resolution, so the script and the picture can be compared.
        // Read-only: routing is still authored through `representation`.
        std::string effective_representation; // "splat", "sdf", "fog"
        // ★ REPORTED AS AUTHORED, including the -1 sentinel: a reader has to be
        // able to tell "inherits the domain" from "was explicitly set to the
        // same number the domain happens to have". Resolving it here would make
        // the two indistinguishable and a test could not prove the override was
        // ever written.
        float kinematic_viscosity = -1.0f;  // < 0 = inherit domain
        float miscibility = 1.0f;
        // "liquid" or "solid" — a state of MATTER, reported separately from
        // `representation` above because they are separate axes: a solid can be
        // drawn as splat spheres or reconstructed into the isosurface.
        std::string phase;
    };
    std::vector<SubstanceMaterialBinding> substance_materials;
    // What the view resolver decided, one entry per view this domain holds a
    // resource for ("sdf" | "splat" | "fog"). `live`: some parcel present now
    // resolves there. `vdb_id`: the volume the view is published on (-1 for
    // splat, or before the first publish). Same plan the renderer and the
    // panel's "Now drawing" read; compare it with render.volume_slots.
    struct ViewInfo {
        std::string view;
        std::vector<std::string> substances;  // named bindings resolving here
        bool untagged = false;                // untagged parcels resolve here
        bool live = false;
        int  vdb_id = -1;
        // State labels (body, spray, ...) of live parcels resolving here, and
        // how many parcels are drawn in this view (countParticlesPerView).
        std::vector<std::string> labels;
        uint64_t particles = 0;
        // Whitewater particles drawn in this view (routed by the same labels).
        uint64_t whitewater = 0;
    };
    std::vector<ViewInfo> views;
    bool views_measured = false;  // false: no live state, views are authored only
    // Parcels routed to no view (a label route set to "hidden").
    uint64_t hidden_particles = 0;
    // Particle budget: seeding and emitters stop here (fluid.set_param max_particles).
    uint64_t max_particles = 0;
    // Per-axis grid density knob (fluid.set_param max_auto_resolution).
    int max_auto_resolution = 0;
    // Where each state label is drawn: (label, route) with route one of
    // follow | sdf | splat | fog | hidden. fluid.set_label_views edits it.
    std::vector<std::pair<std::string, std::string>> label_routes;
    RayTrophiSim::Fluid::ParticleLabelReport particle_labels;
    bool  uvw_available = false;   // the domain published a coordinate field
    int   uvw_dim[3] = { 0, 0, 0 };
    // World placement of that grid, as the SHADER will index it. Reported so a
    // script can check producer and consumer agree without a render.
    // ★ Worth reporting because the failure it catches is silent: a grid indexed
    // over the wrong region still shades, it just smears the pattern along the
    // flow — which looks like a quality limit rather than like a wiring bug.
    float uvw_origin[3] = { 0.0f, 0.0f, 0.0f };
    float uvw_voxel = 0.0f;
    // Solver steps between resets of one coordinate generation. Two run half a
    // period apart and are blended, which is what bounds the stretch.
    int   uvw_refresh_period = 240;
    float uvw_drift = 0.0f;        // mean |uvw - position|, world units
    uint64_t uvw_particles = 0;    // particles the drift was averaged over
    // ── Solid-phase measurement (last simulated step) ───────────────────────
    // Parcels carrying a substance the domain declares SOLID, and the cells
    // they actually blocked.
    //
    // ★★★ BOTH, because the pair is the diagnosis and either alone lies. Zero
    // parcels means the binding or the emitter never took. Parcels with zero
    // cells means the phase DID land and the chunk is simply thinner than the
    // voxel size can express — the fix is resolution, not the binding, and no
    // amount of re-authoring the material would ever reveal that. This is the
    // number a script asserts on; the rendered picture cannot distinguish the
    // two states at all.
    uint64_t solid_phase_particles = 0;
    uint64_t solid_phase_cells = 0;
    // ── Sealed pressure pockets (last simulated step) ───────────────────
    // Fluid regions the projection found with no pressure reference — every
    // face fluid-fluid or closed — and the cells they held. Such a region makes
    // the Poisson block singular, and a singular block does not fail loudly: the
    // pressure simply grows with the ITERATION COUNT and hurls the particles at
    // its boundary. Liquid trapped under a collider is the usual way one forms.
    //
    // ★★ A SCRIPT CAN ASSERT ON THIS AND A PICTURE CANNOT. On screen a sealed
    // pocket looks like "the solver is unstable"; only this counter says which
    // frame it appeared and how big it was. Non-zero is not automatically a bug
    // (a genuinely enclosed volume is legal, and the solver now handles it), but
    // it is always the first number to read when contact goes violent.
    uint64_t sealed_pockets = 0;
    uint64_t sealed_pocket_cells = 0;
    // False when the scan did not run at all (GPU pressure path, or the
    // non-free-surface solver). Assert on THIS before asserting on the counts,
    // or a test that never exercised the scan will report a clean bill of health.
    bool sealed_pockets_measured = false;
    // Fluid cells with liquid on all six sides (see active_fluid_cells for the
    // total). Near zero while particles are plentiful = the liquid is thinner
    // than one voxel everywhere, so there is no pressure field and no splash;
    // raise the emission rate or lower the voxel size. A script can assert on
    // this ratio; a rendered frame cannot be told apart from a viscous liquid.
    uint64_t interior_fluid_cells = 0;
    uint64_t reseed_added_particles = 0;
    uint64_t reseed_removed_particles = 0;
    uint64_t granular_yielded_particles = 0;
    uint64_t granular_detached_particles = 0;
    uint64_t granular_invalid_particles = 0;
    uint64_t granular_sleeping_particles = 0;
    uint64_t granular_damaged_particles = 0;
    uint64_t granular_damage_over_10_particles = 0;
    uint64_t granular_damage_over_50_particles = 0;
    uint64_t granular_damage_over_90_particles = 0;
    float granular_max_yield = 0.0f;
    float granular_max_plastic_increment = 0.0f;
    float granular_max_accumulated_plastic = 0.0f;
    float granular_mean_accumulated_plastic = 0.0f;
    float granular_max_fracture_history = 0.0f;
    float granular_mean_fracture_history = 0.0f;
    float granular_max_damage = 0.0f;
    float granular_mean_damage = 0.0f;
    float granular_requested_young_modulus = 0.0f;
    float granular_effective_young_modulus = 0.0f;
    int granular_required_substeps = 1;
    int granular_solver_substeps = 1;
    bool granular_stiffness_capped = false;
    // Law the MPM lane ran last step: "drucker_prager", "snow", "elastic", or
    // "none" (no MPM parcel / not measured). docs/dev/ELASTIK_MPM.md.
    std::string mpm_law = "none";
    // Which limit sized the subcycle, and whether the shader had to clamp the
    // deformation-gradient increment because it was not granted.
    int granular_wave_substeps = 1;
    int granular_strain_substeps = 1;
    float granular_strain_rate = 0.0f;
    uint64_t granular_strain_limited_particles = 0;
    uint64_t granular_compaction_capped_particles = 0;
    // Snow: parcels whose hardened modulus hit the substep's wave limit.
    uint64_t granular_hardening_capped_particles = 0;
    // J_P = det(F_P): < 1 compacted (harder), > 1 loosened/torn (softer).
    float granular_min_plastic_jacobian = 1.0f;
    float granular_max_plastic_jacobian = 1.0f;
    float granular_mean_plastic_jacobian = 1.0f;
    uint64_t granular_counted_particles = 0;
    // False = no backend counted the constitutive state: every granular_*
    // counter is then a default, not a measured zero.
    bool granular_material_measured = false;
    // Melt readout: how far the weakest particle has softened, and how many
    // have softened at all. below_load is judged on the SOFTENED stiffness.
    float granular_min_softening = 1.0f;
    uint64_t granular_softened_particles = 0;
    // Material validity: the load this domain puts on its own bottom layer and
    // the stiffness the small-strain model needs to carry it.
    float granular_overburden_pressure = 0.0f;
    float granular_young_modulus_for_load = 0.0f;
    bool granular_stiffness_below_load = false;
    // Domain-wide solid-phase coupling: master switch, and how full of solid
    // parcels a cell must be to block flow (fraction of the seed density).
    bool  solid_phase_enabled = true;
    float solid_phase_fill = 0.25f;
    // ── Surface reconstruction (SurfaceSDF) ─────────────────────────────────
    // The level-set controls that decide how fine and how clean the rendered
    // liquid surface is. Written through setFluidSurfaceDetail. Until
    // 2026-09-25 these were panel-only, so the one lever that refines the
    // surface WITHOUT raising the simulation cost could not be measured or
    // A/B-rendered by a script.
    int   surface_resolution_multiplier = 1;   // SDF grid = sim grid x this (1..4)
    float kernel_radius_voxels = 2.0f;
    float particle_radius_voxels = 0.55f;
    float narrow_band_voxels = 3.0f;
    int   smoothing_iterations = 2;
    bool  anisotropy_enabled = false;
    float anisotropy_radius_voxels = 2.5f;
    float anisotropy_max_stretch = 4.0f;
    int   anisotropy_neighbor_min = 6;
    float position_smoothing = 0.9f;
    // Build the surface on the simulation Vulkan device (GPU_YUZEY_LEVEL_SET.md).
    bool  surface_gpu = true;
    // Measured, from the last surface build. surface_measured false = no build
    // has happened for this domain yet (not "zero cost").
    bool  surface_measured = false;
    int   surface_grid_dim[3] = {0, 0, 0};
    float surface_voxel = 0.0f;
    float surface_build_ms = 0.0f;
    float surface_bin_ms = 0.0f;
    float surface_anisotropy_ms = 0.0f;
    float surface_schedule_ms = 0.0f;
    float surface_gather_ms = 0.0f;
    float surface_smooth_ms = 0.0f;
    uint64_t surface_active_cells = 0;
    uint64_t surface_work_cells = 0;
    uint64_t surface_bin_cells = 0;
    // Which builder made the last surface: "cpu", "gpu_host" (GPU, proxy read
    // back for a host consumer), "gpu_live" (Vulkan RT reads the device buffers).
    // surface_gpu_status names why a requested GPU build fell back to the CPU.
    std::string surface_route;
    std::string surface_gpu_status;
    uint64_t surface_upload_bytes = 0;
    uint64_t surface_download_bytes = 0;
    // ── Thermal liquid (cooling / ν(T) / freezing) ─────────────────────────
    // See APICSolverParams::thermal_* and FluidThermalLiquid.h. Written through
    // setFluidThermal.
    bool  thermal_liquid_enabled = false;
    // Fog water microphysics of the domain's air (APICSolverParams::fog_*):
    // kg/m^3 autoconversion onset, 1/s rate, kg/m^3 hard ceiling.
    float fog_autoconversion_kg_m3 = 1.0e-3f;
    float fog_autoconversion_rate = 1.0e-3f;
    float fog_ceiling_kg_m3 = 5.0e-3f;
    // The temperature parcels cool toward and are born at (domain override or
    // world ambient), resolved — so a script need not repeat that rule.
    float thermal_ambient_kelvin = 293.0f;
    // Measured, last simulated frame. thermal_measured false = the chain did
    // not run (off, granular, empty), NOT "nothing is hot".
    bool     thermal_measured = false;
    uint64_t thermal_frozen_particles = 0;
    uint64_t thermal_froze_this_frame = 0;
    uint64_t thermal_melted_this_frame = 0;
    // Cold enough to set but touching no support. Non-zero with zero frozen is
    // the reading for "the wax touches nothing it can set against".
    uint64_t thermal_cold_unsupported = 0;
    // Fusion latent heat: parcels part solid/part liquid, held at their melt
    // point, and the latent heat freezing released / melting absorbed.
    uint64_t thermal_mushy_particles = 0;
    double   thermal_fusion_released_j = 0.0;
    double   thermal_fusion_absorbed_j = 0.0;
    uint64_t thermal_air_cooled_particles = 0;
    uint64_t thermal_field_heated_particles = 0;  // inside a Thermal force field
    uint64_t thermal_convecting_particles = 0;  // Boussinesq kick this step
    uint64_t thermal_conducting_cells = 0;        // liquid cells in the conduction pass
    uint64_t thermal_gas_exchange_particles = 0; // surface parcels trading heat with gas
    double   thermal_heat_to_gas_j = 0.0;        // net liquid -> gas heat this step
    double   thermal_evaporated_kg = 0.0;        // below-boiling evaporation this step
    double   thermal_condensed_kg = 0.0;         // vapour condensed onto the surface this step
    uint64_t thermal_condensation_splits = 0;    // parcels grown past 2x mass and split
    uint64_t thermal_solid_contact_particles = 0; // parcels trading heat with MSF surfaces
    double   thermal_heat_to_solid_j = 0.0;        // net liquid -> surfaces this step
    double   thermal_heat_to_ambient_j = 0.0;      // walls + outside air (films) this step
    // Contact-weighted temperatures the touching parcels saw (K, 0 = none).
    double   thermal_contact_shell_kelvin = 0.0;
    double   thermal_contact_parcel_kelvin = 0.0;
    uint64_t thermal_contact_shell_cells = 0;
    // Grain carriers in the thermal chain (2026-10-19, MatterGrainThermal).
    // thermal_grain_measured false: no grains or the pass did not run.
    bool     thermal_grain_measured = false;
    uint64_t thermal_grain_count = 0;
    uint64_t thermal_grain_wetted = 0;
    float    thermal_grain_min_kelvin = 0.0f;
    float    thermal_grain_mean_kelvin = 0.0f;
    float    thermal_grain_max_kelvin = 0.0f;
    double   thermal_grain_heat_to_liquid_j = 0.0;
    double   thermal_grain_heat_to_gas_j = 0.0;
    double   thermal_grain_heat_to_walls_j = 0.0;
    double   thermal_grain_energy_residual_j = 0.0;
    float    thermal_grain_ms = 0.0f;
    // Parcels of one cell trading heat (snow beside water), 2026-10-20.
    uint64_t thermal_in_cell_mixed_cells = 0;
    double   thermal_in_cell_heat_j = 0.0;
    // P9: the grain-air film read a vapour inventory (host or device readback);
    // false with a humid gas lane = it treated the air as dry.
    bool     thermal_grain_air_humid = false;
    // Seed settle (2026-10-19, MatterSeedSettle): the settings, and what the
    // last relaxation did. first/residual: 95th percentile of per-carrier
    // displacement in the first and last relaxation step (m per step);
    // plateau = stopped at the solver's floor, not at rest.
    bool     settle_on_seed = true;
    int      settle_max_steps = 240;
    float    settle_displacement_m = 0.0002f;
    bool     settle_pending = false;
    bool     settle_ran = false;
    bool     settle_converged = false;
    bool     settle_plateau = false;
    int      settle_steps = 0;
    uint64_t settle_particles = 0;
    float    settle_first_p95_m = 0.0f;
    float    settle_residual_p95_m = 0.0f;
    float    settle_ms = 0.0f;
    // Live carrier speeds now (every particle of the domain, m/s): "is it at
    // rest" for liquid too, which acceptance_metrics covers only for grains.
    float    live_max_speed_m_s = 0.0f;
    float    live_mean_speed_m_s = 0.0f;
    // Last frame's displacement of a carrier sample (up to 4096, matched by
    // id; m per frame). Positions, so a velocity column cannot fool it.
    uint64_t live_motion_samples = 0;
    float    live_motion_mean_m = 0.0f;
    float    live_motion_p95_m = 0.0f;
    float    live_motion_max_m = 0.0f;
    // Liquid pressure solve (2026-10-20): the cap and the relative tolerance,
    // and what the last step used. iterations == max_iterations with a
    // residual above the tolerance = the solve stopped unconverged.
    int      pressure_iterations = 24;
    float    pressure_relative_residual = 1.0e-5f;
    bool     pressure_iterations_grid_scaled = true;
    int      pressure_cg_iterations = 0;
    int      pressure_cg_max_iterations = 0;
    double   pressure_cg_final_relative_residual = 0.0;
    bool     pressure_cg_multigrid = false;
    // Seed recipe (fluid.seed) and what the last seed did. seed_truncated:
    // the particle budget cut it; the liquid then ends at seed_top_y, below
    // seed_region_top_y.
    std::string seed_mode;            // "box" | "fill_level" | "mesh_volume"
    std::string seed_mesh_object;     // Mesh Volume: the object whose inside is filled
    std::string seed_error;           // why the last seed emitted nothing (empty = ok)
    Vec3     seed_min = Vec3(0.0f);
    Vec3     seed_max = Vec3(0.0f);
    int      seed_particles_per_cell = 8;
    // Birth water of seeded DEM grains, 0..1 of their capacity (0 = dry).
    float    seed_grain_saturation = 0.0f;
    float    seed_fill_level = 0.5f;
    bool     seed_ran = false;
    bool     seed_truncated = false;
    uint64_t seed_requested_particles = 0;
    uint64_t seed_emitted_particles = 0;
    float    seed_top_y = 0.0f;
    float    seed_region_top_y = 0.0f;
    uint64_t thermal_contact_cooled_particles = 0;
    float    thermal_min_kelvin = 0.0f;
    float    thermal_mean_kelvin = 0.0f;
    float    thermal_max_kelvin = 0.0f;
    bool     thermal_viscosity_field = false;
    float    thermal_min_viscosity = 0.0f;
    float    thermal_max_viscosity = 0.0f;
    bool enabled = true;
    bool visible = true;
};

// Splat-sphere geometry of a liquid domain. Empty fields keep their value.
struct FluidSplatGeometryPatch {
    std::optional<std::string> geometry;         // icosphere | icosphere_mesh | scene_object
    std::optional<std::string> geometry_source;  // live scene node; "" clears
    std::optional<int>   subdivisions;           // 0..3 (20/80/320/1280 tris)
    // Procedural granular spheres use max(radius_factor*size_multiplier,
    // equivalent MPM point-volume radius). Scene-object geometry is unmodified.
    std::optional<float> radius_factor;          // 0.05..1.5, x voxel size
    std::optional<float> size_multiplier;        // 0.05..8
    std::optional<int> virtual_grains;            // 1..32 per physical carrier
    std::optional<float> grain_size_variation;   // 0..0.75, volume-normalized
    std::optional<bool> granular_physical_carriers;
    std::optional<uint64_t> virtual_grain_budget; // 1M..32M visual spheres
    // Near-camera grain meshes (Fluid/GrainMeshNear.h). Needs geometry
    // 'icosphere' and one visual sphere per particle; sources are live scene
    // nodes (e.g. the shard_objects of physics.fracture_object).
    std::optional<bool> near_mesh_enabled;
    std::optional<bool> near_mesh_source_materials;
    std::optional<std::string> near_mesh_shape; // scene | rock | voronoi
    std::optional<std::vector<std::string>> near_mesh_sources;  // live scene nodes
    std::optional<float> near_mesh_distance;     // > 0 m from the camera
    std::optional<uint32_t> near_mesh_budget;    // mesh instances; 0 = all spheres
};

// Volumetric Fog shaping of a liquid domain. Empty fields keep their value.
struct FluidFogPatch {
    std::optional<float> spread_voxels;  // 0..6, Gaussian sigma; 0 = raw splat
    std::optional<float> erosion_strength;  // 0..1; 0 = off
    std::optional<float> erosion_size;      // 0.001..100 world units, largest feature
    std::optional<int>   erosion_detail;    // 1..6 fBm octaves
    std::optional<int>   erosion_seed;
    std::optional<float> erosion_depth;          // 0..1 world units; 0 = thin-fog remap
    std::optional<int>   resolution_multiplier;  // 1..4
};

// Overlay patches: fields left empty keep their value.
struct FluidSurfaceDetailPatch {
    std::optional<int>   surface_resolution_multiplier;  // 1..4
    std::optional<float> kernel_radius_voxels;           // 0.5..6
    std::optional<float> particle_radius_voxels;         // 0.05..2
    std::optional<float> narrow_band_voxels;             // 1..8
    std::optional<int>   smoothing_iterations;           // 0..8
    std::optional<bool>  anisotropy_enabled;
    std::optional<float> anisotropy_radius_voxels;       // 1..6
    std::optional<float> anisotropy_max_stretch;         // 1..8
    std::optional<int>   anisotropy_neighbor_min;        // 1..24
    std::optional<float> position_smoothing;             // 0..1
    std::optional<bool>  surface_gpu;
};

struct FluidThermalPatch {
    std::optional<bool>  enabled;
    std::optional<float> fog_autoconversion_kg_m3;   // 0..1000 kg/m^3
    std::optional<float> fog_autoconversion_rate;    // 0..100 1/s
    std::optional<float> fog_ceiling_kg_m3;          // 0..1000 kg/m^3
    // The freeze point (melt_kelvin), the near-freeze viscosity curve and parcel
    // conduction are the default substance's: edit them with substance.set.
};

struct GasDomainSettings {
    std::string quality_profile = "preview"; // interactive, preview, final, cinema, custom
    uint32_t resource_budget_mb = 4096;
    bool enforce_resource_budget = true;
    bool use_sparse_tiles = true;
    bool render_to_nanovdb = true;
    bool fire_enabled = false;
    float ignition_temperature = 0.3f;
    float burn_rate = 1.5f;
    float heat_release = 2.0f;
    float smoke_generation = 0.6f;
    float flame_dissipation = 3.0f;
    float fire_max_temperature = 10.0f;
    // Combustion -> structure. See SimulationGridDomainDesc for why the
    // pressure scale is a CALIBRATION knob and not a physical constant.
    bool  structural_coupling_enabled = false;
    float structural_pressure_scale = 400.0f;
    float structural_min_intensity = 0.05f;
    float structural_event_interval = 0.25f;
    float buoyancy_heat = 1.0f;
    float buoyancy_density = 0.08f;
    // Stable stratification in heat units per world unit ABOVE THE DOMAIN
    // FLOOR. 0 = uniform ambient. A rising plume settles at
    // h* = anomaly / ambient_stratification instead of climbing to the lid, so
    // this is the knob that gives a mushroom cap an altitude the author owns.
    float ambient_stratification = 0.0f;
    // Faz 2: derive the stratification from the climate lapse rate. The
    // authored value above is then ignored; effective_ambient_stratification
    // is what the solver runs with (normalized heat units per metre).
    bool  inherit_atmosphere = false;
    float effective_ambient_stratification = 0.0f;   // read-only
    // Red-black SOR sweeps in the pressure projection. A convergence dial:
    // too few and the field stops being divergence-free, which reads as gas
    // leaking and losing its swirl rather than as a softer image.
    int pressure_iterations = 40;
    float vorticity = 0.35f;
    // Per-second loss rates for the domain's own fields. Off by default, in
    // which case the solver's global rates apply -- those are tuned for
    // spark-carried smoke (0.5/s) and will erase a long-lived cloud. See
    // SimulationGridDomainDesc for the measurement that found this.
    // Wind-lofted surface dust. Off by default. When on, any surface seeing a
    // horizontal wind faster than `surface_dust_threshold` releases smoke in
    // proportion to the excess — which is how a blast's ground skirt gets a
    // radius the shock earned rather than one the author typed.
    bool  surface_dust_enabled = false;
    float surface_dust_threshold = 6.0f;
    float surface_dust_emission = 0.25f;
    // Heat carried by lofted ground. 0 = cold dust, which spreads as a flat
    // density current and never billows. Keep it small; see the note on
    // gas_surface_dust_temperature in ParticleSimulation.h.
    float surface_dust_temperature = 0.0f;
    float surface_dust_max_density = 2.0f;
    // Total density one ground column can ever release. 0 = unlimited, which
    // turns the blast's travelling ring into a uniform carpet.
    float surface_dust_supply = 3.0f;
    bool  dissipation_override = false;
    float density_dissipation = 0.5f;
    float temperature_dissipation = 0.5f;
    float fuel_dissipation = 0.25f;
    float fire_expansion = 0.0f;
    float turbulence_strength = 0.0f;
    float turbulence_scale = 1.2f;
    int turbulence_octaves = 3;
    float turbulence_lacunarity = 2.0f;
    float turbulence_persistence = 0.5f;
    float turbulence_speed = 0.5f;
    // ★ MEASUREMENT, NOT A SETTING. Octaves the grid can actually carry at this
    // voxel size; writes to it are ignored. `turbulence_octaves` above is what
    // was asked for, and the two differ whenever the finest octave's wavelength
    // falls under four cells — at which point the noise is grid-scale speckle
    // rather than turbulence, and a dial reading 5 while 3 run is exactly the
    // panel-lies failure this field exists to prevent.
    int turbulence_octaves_effective = 3;
};

// The chemistry itself (flammable, flash point, vaporization) is the domain's
// default substance; these are the combustion controls layered on top.
struct CombustibleFluidSettings {
    bool enabled = false;
    bool auto_ignite = false;
    float ignition_temperature = 0.8f;
    float evaporation_rate = 0.35f;
    float surface_fuel_capacity = 4.0f;
    float heat_release = 2.0f;
    float smoke_yield = 0.45f;
    float surface_cooling = 0.35f;
};

// ★★★★ Moving a simulation domain carries everything anchored to it.
//   Until 2026-09-24 there was no way to move a domain from a script at all,
//   which is why this failure went uncaught: the box moved, its emitters stayed
//   where they were, and the re-simulated smoke reappearing at the old spot read
//   as a stale cache instead of as stale emitters.
//   ★ `sources_carried` is the measurement that tells the two apart. A move that
//   reports 0 on a domain that visibly owns emitters means they are PARENTED --
//   those follow their parent object, not the domain, on purpose.
struct SimulationDomainMoveResult {
    int sources_carried = 0;
    Vec3 center;
    Vec3 bounds_min;
    Vec3 bounds_max;
};

// Works for gas AND fluid domains: they share one descriptor, so they share one
// mover. Fails when no domain carries that name.
Result moveSimulationDomain(const std::string& domain_name, const Vec3& delta,
                            SimulationDomainMoveResult& out);

struct SimulationFlowSourceInfo {
    uint64_t producer_uid = 0; // Read-only stable timeline identity.
    std::string name;
    std::string domain;
    std::string phase = "auto";
    std::string source_mode = "point"; // point|object_bounds|mesh_surface
    std::string source_object;
    bool enabled = true;
    // Object binding. When set, `position`/`velocity` are parent-LOCAL.
    std::string parent_object;
    std::string velocity_space = "local"; // local|world
    float inherit_velocity = 1.0f;
    Vec3 position = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 velocity = Vec3(0.0f, 1.0f, 0.0f);
    float radius = 0.35f;
    float velocity_coupling = 8.0f;
    float density = 1.0f;
    float temperature = 0.0f;
    float fuel = 0.0f;
    float falloff = 1.0f;
    // Liquid source mode; runtime diagnostics below are read-only.
    std::string liquid_emission = "rate"; // rate|inflow|outflow
    double fluid_flux_m3_s = 0;
    double fluid_flux_target_m3_s = 0;
    int fluid_overpack_dropped_total = 0;
    double drained_mass_kg_step = 0;
    double drained_mass_kg_total = 0;
    std::string liquid_emission_status;
    float fluid_particles_per_second = 1000.0f;
    float particle_pool_weight = 1.0f;
    int pool_requested_particles = 0;
    int pool_granted_particles = 0;
    float fluid_velocity_spread = 0.15f;
    bool fluid_emit_along_normal = false;
    // Substance this source pours; empty = untagged (domain material).
    std::string fluid_substance;
    // Kelvin the emitted liquid is born at. Off = the domain ambient. NOT the
    // `temperature` above, which is the gas solver's normalised unit.
    bool  fluid_temperature_override = false;
    float fluid_temperature_kelvin = 353.0f;
    // Read-only (2026-10-20, replaces fluid_born_solid, which said "solid" for
    // a liquid capped at its boiling point too, and reported a birth for gas
    // sources): the Kelvin particles are born at, the constitutive model they
    // are born in ("fluid", "granular", "elastic"; "" = this source pours no
    // particles - a gas source of a domain with a gas phase), and why the
    // ambient was overridden: "solid_under_melt" (Snow, Ice kept solid in a
    // warmer domain), "liquid_at_boiling" (a liquid never born above Tb), or "".
    float       fluid_birth_kelvin = 0.0f;
    std::string fluid_birth_model;
    std::string fluid_birth_lowered;
    // Wet-at-birth fraction of the grain substance's water capacity (0..1).
    RayTrophiSim::Fluid::SourceSplatGeometry splat_geometry;
    float grain_birth_saturation = 0.0f;
    bool use_time_limit = false;
    float start_time = 0.0f;
    float end_time = 5.0f;
    // Total material this source may pour, kg (rest mass + birth pore water).
    // Replaced use_particle_limit/max_emitted_particles (2026-10-27).
    bool use_mass_limit = false;
    float max_emitted_mass_kg = 100.0f;
    // Read-only runtime: emitted since the reset, and what the domain's Max
    // Particles ceiling withheld (last step / since the reset). withheld > 0
    // means the source is not pouring its authored rate.
    int total_emitted_particles = 0;
    double total_emitted_mass_kg = 0.0;
    // Read-only: one parcel's birth mass for this source now (grain sphere
    // mass, or the liquid voxel/PPC mass); 0 = it pours no particles. A mass
    // budget for N parcels is N x this.
    double parcel_mass_kg = 0.0;
    double withheld_mass_kg_step = 0.0;
    double withheld_mass_kg_total = 0.0;
};

struct SimulationColliderInfo {
    std::string name;
    std::string source_mode = "plane"; // plane|sphere|capsule|aabb|obb|mesh_sdf|convex|mesh_bvh
    std::string source_object;
    bool enabled = true;
    bool fluid_collision_enabled = true;
    float plane_y = 0.0f;
    Vec3 sphere_center = Vec3(0.0f, 1.0f, 0.0f);
    float sphere_radius = 1.0f;
    Vec3 capsule_start = Vec3(0.0f);
    Vec3 capsule_end = Vec3(0.0f, 2.0f, 0.0f);
    float capsule_radius = 0.5f;
    Vec3 bounds_min = Vec3(-1.0f);
    Vec3 bounds_max = Vec3(1.0f);
    float friction = 0.0f;       // particle systems: tangential speed lost per hit, 0..1
    float restitution = 0.35f;
    float thickness = 0.0f;
    // Contact surface for continuum bodies (docs/dev/COLLIDER_TEMAS_YUZEYI.md):
    // Coulomb mu of the MPM lane's wall contact, and the tensile stress (Pa) the
    // surface holds before a body lets go. Not `friction` above: that one is a
    // per-hit speed loss fraction for particle systems, a different unit.
    float contact_friction = 0.5f;
    float contact_adhesion_pa = 0.0f;
    int sdf_resolution_mode = 1; // 0=32^3, 1=64^3, 2=128^3
    bool sdf_ready = false;      // read-only asynchronous cook status
    int sdf_resolution = 0;      // read-only cooked cubic resolution
    int sdf_dims[3] = {0, 0, 0}; // read-only cooked lattice (Auto is per axis)
    bool sdf_cooked_on_gpu = false; // read-only: P2 GPU cook, else CPU worker
    float sdf_cook_ms = 0.0f;       // read-only: last cook's wall time
    // Read-only: the shape the solvers actually resolve THIS frame. For an
    // object-bound collider bounds_min/max above are only the authored fallback
    // box; the live shape comes from the source object, and a reader that only
    // saw bounds_min/max could not tell a collider that follows its object from
    // one stuck at an old pose. resolved_size is the oriented box edge lengths
    // (OBB-family modes) or the world AABB size (aabb).
    bool resolved_valid = false;
    Vec3 resolved_world_min = Vec3(0.0f);
    Vec3 resolved_world_max = Vec3(0.0f);
    Vec3 resolved_size = Vec3(0.0f);
    bool gas_interaction_enabled = false;
    float gas_density_rate = 0.0f;
    float gas_temperature_rate = 0.0f;
    float gas_fuel_rate = 0.0f;
    float gas_flame_rate = 0.0f;
    bool gas_ignite_on_contact = false;
    // ── Material State Field (thermo-chemistry) ──────────────────────────────
    // What this object is made of. Drives pyrolysis/ignition/charring from real
    // physical constants; see MaterialStateField.h. This is how "the crate in
    // the room catches fire from the burning floor" is authored.
    std::string msf_substance = "Wood (Oak)";
    bool  msf_override_ignition = false;
    float msf_ignition_kelvin = 573.0f;
    float msf_burn_rate_scale = 1.0f;
    float msf_fuel_capacity_scale = 1.0f;
    int   msf_mask_resolution = 128;
    bool  msf_generate_char_mask = true;
    bool  msf_auto_transfer = false;
    std::string msf_transfer_domain;
    float msf_transfer_rate_kg_s = 0.10f;
    float msf_transfer_min_mass_kg = 0.01f;
    float msf_transfer_particles_per_kg = 2048.0f;
    uint32_t msf_transfer_max_batch_particles = 256u;
    Vec3 msf_transfer_velocity = Vec3(0.0f, -0.1f, 0.0f);
    bool msf_melt_flow_enabled = true;
    float msf_melt_height_loss = 0.85f;
    float msf_melt_spread = 1.50f;
    bool msf_melt_sdf_refresh = false; // legacy; explicit force rebuild is authoritative
    uint32_t msf_melt_sdf_revision_interval = 4u;
    float msf_melt_sdf_change_threshold = 0.025f;
};

// Per-domain volume appearance. Separated from GasDomainSettings because it is
// a LOOK, not a solver setting — and because a fire domain rendered with the
// default smoke preset has no blackbody emission at all, so it simulates fire
// correctly and shows flat grey. Scripts need to be able to fix that.
struct GasShaderSettings {
    std::string preset = "fire";   // fire|smoke  (applied first, then overrides)
    float density_multiplier = 1.0f;
    float density_cutoff = 0.01f;
    float blackbody_intensity = 5.0f;
    float temperature_min = 800.0f;   // Kelvin
    float temperature_max = 1900.0f;  // Kelvin
    float scattering_coefficient = 0.15f;
    float absorption_coefficient = 0.5f;
    // ── Ray march budget ────────────────────────────────────────────────────
    // Panel-only until 2026-09-20, which made the march impossible to tune or
    // verify from a script — and the march is exactly what the blocking
    // complaint was about. voxel_step_multiplier is the primary sample spacing
    // in VOXELS (0.5 = one sample every other voxel), so it follows the domain
    // resolution instead of a world-space constant. max_steps is a strict
    // per-ray ceiling; the realtime raster viewport applies its own ceiling on
    // top (96/256/512 by viewport quality preset), so raising max_steps past
    // that does nothing there while still affecting RT and the final render.
    float voxel_step_multiplier = 0.5f;
    int   max_steps = 128;
    int   shadow_steps = 8;
    int   shadow_stride = 4;
    float shadow_strength = 0.8f;
    // Path-traced multiple scattering (Vulkan RT random walk); see
    // VolumeShader::ScatteringSettings::random_walk. Off = the march.
    bool  random_walk = false;
    int   random_walk_max_events = 32;   // 8..512
    int   random_walk_exact_events = 4;   // 1..512, then similarity (sigma_s(1-g), isotropic)
};

Result getGasShaderSettings(const std::string& domain_id_or_name,
                            GasShaderSettings& out_settings);
Result updateGasShaderSettings(const std::string& domain_id_or_name,
                               const GasShaderSettings& settings);

// The FOG view's medium of a liquid domain (desc.fluid_fog_shader), the shader
// the panel's "Edit Fog Medium..." opens. Was panel-only: a black region inside
// fog could not be A/B'd against "less fog" without a human dragging a slider.
// Reading a domain whose fog has not drawn yet reports the default recipe
// (makeLiquidFogShader) and `created: false`; writing creates it from that
// recipe first, exactly as the fog sync would.
struct FluidFogShaderSettings {
    bool  created = false;   // false: no fog drawn yet, values are the default recipe
    float density_multiplier = 50.0f;
    float density_cutoff = 0.01f;
    float scattering_coefficient = 1.0f;
    Vec3  scattering_color = Vec3(0.55f, 0.74f, 0.92f);
    float anisotropy = 0.0f;
    float anisotropy_back = -0.3f;   // backward HG lobe, -0.99..0
    float lobe_mix = 0.7f;           // 1 = all forward lobe
    float multi_scatter = 0.3f;      // multi-scatter approximation (0..1), see the volume panel
    float absorption_coefficient = 2.0f;
    Vec3  absorption_color = Vec3(0.15f, 0.42f, 0.78f);
    float voxel_step_multiplier = 1.0f;
    int   max_steps = 128;
    int   shadow_steps = 8;
    int   shadow_stride = 1;
    float shadow_strength = 1.0f;
    // Path-traced multiple scattering (Vulkan RT random walk); see
    // VolumeShader::ScatteringSettings::random_walk. Off = the march.
    bool  random_walk = false;
    int   random_walk_max_events = 32;   // 8..512
    int   random_walk_exact_events = 4;   // 1..512, then similarity (sigma_s(1-g), isotropic)
};
// A domain's thermal environment (gas OR liquid): the world ambient/oxygen, or
// the domain's own override inside its bounds. The panel's Environment tab
// edits the same three fields. The liquid's cooling reads the override too
// (fluidDomainAmbientKelvin) although the panel used to offer it on gas only.
struct DomainEnvironmentInfo {
    bool  override_enabled = false;
    float ambient_kelvin = 293.0f;      // the domain's own value (used when overriding)
    float oxygen = 1.0f;                // 0..1, the domain's own value
    float effective_ambient_kelvin = 293.0f;   // what the solvers read
    float effective_oxygen = 1.0f;
    float world_ambient_kelvin = 293.0f;
    float world_oxygen = 1.0f;
};
Result getDomainEnvironment(const std::string& domain_id_or_name, DomainEnvironmentInfo& out);
// Unset optionals are left alone. ambient_kelvin is rejected outside [0, 3000]
// (the panel's range); oxygen is clamped to 0..1 like world.set_thermal.
Result setDomainEnvironment(const std::string& domain_id_or_name,
                            std::optional<bool> override_enabled,
                            std::optional<float> ambient_kelvin,
                            std::optional<float> oxygen);

Result getFluidFogShaderSettings(const std::string& domain_id_or_name,
                                 FluidFogShaderSettings& out_settings);
Result updateFluidFogShaderSettings(const std::string& domain_id_or_name,
                                    const FluidFogShaderSettings& settings);
// The liquid BODY behind a SurfaceSDF isosurface. The iso walk reads exactly
// three fields of the domain's surface volume shader (desc.shader):
//   absorption_color x absorption_coefficient — Beer-Lambert depth absorption
//     of the body, applied under a bound surface material too;
//   refraction_tint — the colour cast of the BUILT-IN dielectric's refracted
//     lobe only; a bound material owns its own transmission colour
//     (tint_active reports which case holds).
// Density, emission and the rest of that shader are fog controls and do not
// reach the surface, which is why this is not a full shader editor.
// The shader is created and tuned by the render sync on the first surface
// draw; writing before that fails instead of installing an untuned preset
// (an untuned gas preset walks 16 steps and renders the body black).
struct FluidSurfaceInteriorSettings {
    bool  created = false;
    bool  tint_active = true;
    Vec3  absorption_color = Vec3(0.85f, 0.40f, 0.12f);
    float absorption_coefficient = 2.5f;     // per world unit of depth
    Vec3  refraction_tint = Vec3(0.92f, 0.96f, 1.0f);
};
// Route parcels of a state label to a view: `routes` maps label name
// (unknown, body, spray, foam, bubble, mist, frozen) to follow | sdf | splat |
// fog | hidden. reset_defaults first restores the design table. Unknown
// names fail the whole call and change nothing. Render only: never re-simulates.
Result setFluidLabelRoutes(const std::string& domain_id_or_name,
                           const std::vector<std::pair<std::string, std::string>>& routes,
                           bool reset_defaults);
Result getFluidSurfaceInterior(const std::string& domain_id_or_name,
                               FluidSurfaceInteriorSettings& out);

// Fingerprint of a liquid domain's live particle state, for determinism
// probes. The hashes are over the exact float BITS (FNV-1a), so two runs
// match only if every parcel is bit-identical in the same order; the
// centroid and mean speed are the tolerant view of the same state.
// Whitewater (massless secondary) particles are reported separately: the
// Faz 2-W gate is that enabling whitewater leaves the PRIMARY hashes intact.
struct FluidStateDigest {
    bool     live = false;
    uint64_t particles = 0;
    uint64_t position_hash = 0, velocity_hash = 0;
    double   centroid[3] = { 0.0, 0.0, 0.0 };
    double   mean_speed = 0.0;
    bool bounds_measured = false;
    double bounds_min[3] = {0.0, 0.0, 0.0};
    double bounds_max[3] = {0.0, 0.0, 0.0};
    // 5th/95th percentile per axis: the body's extent without the few strays
    // that set bounds_min/max (an elastic test read 0.35 vs 0.64 m width from
    // run to run on the same shape, 2026-11-02).
    double bounds_p05[3] = {0.0, 0.0, 0.0};
    double bounds_p95[3] = {0.0, 0.0, 0.0};
    uint64_t whitewater_particles = 0;
    uint64_t whitewater_position_hash = 0;
};
Result getFluidStateDigest(const std::string& domain_id_or_name, FluidStateDigest& out);

// The hottest and coldest live particles of a domain, each with what it is
// (2026-10-21). thermal_max_kelvin says THAT a parcel ran past every source;
// only this says WHICH one: its substance, solver model, mass and phase share.
// Unwritten particles (0 K or non-finite) are skipped, as in particle_max_kelvin.
struct FluidParticleProbe {
    uint64_t    index = 0;          // slot in the live particle arrays (not stable)
    uint64_t    particle_id = 0;    // stable identity; 0 = the domain keeps none
    std::string substance;          // resolved name; "" = untagged (domain default)
    uint32_t    substance_tag = 0;
    std::string model;              // fluid | granular | elastic | auto
    std::string granular_transport; // dem | mpm for a granular parcel, else ""
    float       kelvin = 0.0f;
    float       mass_fraction = 0.0f;
    float       rest_mass_kg = 0.0f;
    float       fusion_solid_fraction = -1.0f;  // -1 = unresolved (NaN) or absent
    float       pore_water_kg = 0.0f;
    bool        frozen = false;     // kParticleFlagFrozen
    double      position[3] = { 0.0, 0.0, 0.0 };
    double      velocity[3] = { 0.0, 0.0, 0.0 };
    float       speed = 0.0f;
    // MPM granular state (zero / false where the parcel carries none).
    bool        granular_sleeping = false;   // settle's sleep flag
    bool        granular_detached = false;   // cohesion broken (snow/soil)
    float       granular_damage = 0.0f;
    float       granular_pressure = 0.0f;    // -trace(stress)/3, Pa per unit density
    // Settle's support measure: mean acceleration along gravity (m/s^2);
    // "supported" below 0.25 g. -1 = not yet measured.
    float       support_accel = -1.0f;
};
struct FluidParticleExtremes {
    bool     live = false;
    uint64_t particles = 0;         // live particle count
    uint64_t measured = 0;          // particles with a written temperature
    std::vector<FluidParticleProbe> hottest;  // descending kelvin
    std::vector<FluidParticleProbe> coldest;  // ascending kelvin
    // Descending speed: what keeps an MPM domain from sleeping.
    std::vector<FluidParticleProbe> fastest;
};
// count 1..64 per list.
Result getFluidParticleExtremes(const std::string& domain_id_or_name, uint32_t count,
                                FluidParticleExtremes& out);

// GPU surface builder vs the CPU reference on the same live particles
// (docs/dev/GPU_YUZEY_LEVEL_SET.md). Metres; compared = cells where either
// side is inside the narrow band. gpu_ok=false with gpu_status = why the GPU
// route refused (or failed); live=false = the domain has not stepped.
struct FluidSurfaceParity {
    bool     live = false;
    bool     gpu_ok = false;
    std::string gpu_status;
    uint64_t particles = 0;
    int      grid[3] = {0, 0, 0};
    float    voxel = 0.0f;
    uint64_t cells = 0;
    uint64_t compared_cells = 0;
    uint64_t cpu_active = 0;
    uint64_t gpu_active = 0;
    uint64_t band_mismatch = 0;     // inside the band on one side only
    uint64_t sign_mismatch = 0;     // the surface on opposite sides of a cell
    double   max_abs_phi = 0.0;
    double   mean_abs_phi = 0.0;
    double   max_abs_phi_over_h = 0.0;
    bool     uvw_compared = false;
    double   uvw_max_abs = 0.0;     // material-coordinate residual, metres
    // Per-substance material mixture: whether each side built one (a single-
    // material domain builds none on either), cells whose material pair
    // differs, largest blend-weight difference.
    bool     composition_cpu = false;
    bool     composition_gpu = false;
    uint64_t composition_slot_mismatch = 0;
    double   composition_weight_max_abs = 0.0;
    double   cpu_ms = 0.0;
    double   gpu_ms = 0.0;          // host wall time including the device wait
    uint64_t upload_bytes = 0;
    uint64_t download_bytes = 0;
};
Result getFluidSurfaceParity(const std::string& domain_id_or_name, FluidSurfaceParity& out);

// The hottest and the most vapour-laden air cells of a Matter domain's gas
// grid (2026-10-21). Rain parcels are born at their cell's rain temperature,
// so a parcel past every source means an air cell past it; this says which
// cell and what it holds. air_kelvin is T (the field holds Tv); vapour above
// pure_vapour_kg_m3 (1 atm of pure vapour at that T) is vapour past its
// physical ceiling.
struct FluidGasCellProbe {
    uint64_t cell = 0;
    int      ijk[3] = { 0, 0, 0 };
    double   center[3] = { 0.0, 0.0, 0.0 };
    float    virtual_kelvin = 0.0f;     // the field's Tv
    float    air_kelvin = 0.0f;         // T behind Tv
    float    vapour_kg = 0.0f;
    float    vapour_kg_m3 = 0.0f;
    float    pure_vapour_kg_m3 = 0.0f;  // P Mv / (R T)
    float    condensate_kg = 0.0f;      // fog water
    float    rain_kg = 0.0f;
    float    rain_kelvin = 0.0f;        // rain energy / (c rain); 0 = no rain
    float    foreign_kg = 0.0f;
    float    energy_j = 0.0f;
    bool     solid = false;
};
struct FluidGasCellExtremes {
    bool     live = false;
    bool     inventory = false;   // the domain carries a vapour inventory
    std::string condensable_substance;
    uint64_t cells = 0;
    double   voxel_m = 0.0;
    float    max_vapour_over_pure = 0.0f;  // over every fluid cell
    std::vector<FluidGasCellProbe> hottest;       // by air_kelvin, descending
    std::vector<FluidGasCellProbe> most_vapour;   // by vapour_kg_m3, descending
};
// count 1..64 per list.
Result getFluidGasCellExtremes(const std::string& domain_id_or_name, uint32_t count,
                               FluidGasCellExtremes& out);

// The collider distance the MPM grid contact reads (grid.solid_phi, metres,
// < 0 inside), at world points (fluid.sample_solid_phi).
struct FluidSolidPhiSample {
    int32_t ijk[3] = {0, 0, 0};  // cell holding the point (clamped)
    bool  solid = false;         // the cell mask (centre inside a collider)
    bool  cell_has_phi = false;  // a collider wrote this cell's distance
    float cell_phi = 0.0f;       // the cell centre's distance
    // Trilinear over the 8 surrounding cell centres, cells without a distance
    // read as 2 h: the value the parcel safety push and phi_face see.
    float phi = 0.0f;
};
// 1..4096 points. voxel_m is the grid's h; has_phi_field false = no collider
// stamped a distance (the field is not allocated).
Result sampleFluidSolidPhi(const std::string& domain_id_or_name,
                           const std::vector<std::array<float, 3>>& points,
                           std::vector<FluidSolidPhiSample>& out, double& voxel_m,
                           bool& has_phi_field);

// A liquid domain's particle budget (the panel's Max Particles). Seeding and
// emitters stop at it. No ceiling (at least 1); the panel's 10M is a drag range.
Result setFluidMaxParticles(const std::string& domain_id_or_name, uint64_t max_particles);
// Liquid pressure solve: iteration cap (>= 1), relative residual (> 0;
// the solvers clamp to [1e-8, 1e-2]) and whether the cap grows with the grid
// (effective cap = max(cap, 4 x longest axis)). Null keeps a value.
// fluid.set_param pressure_iterations / pressure_relative_residual /
// pressure_iterations_grid_scaled.
Result setFluidPressureSolver(const std::string& domain_id_or_name, const int* iterations,
                              const float* relative_residual,
                              const bool* grid_scaled = nullptr);
// The grid's per-axis density knob (panel: Max Auto Resolution), gas or liquid.
// No ceiling (at least 32). The resource budget, when enforced, may still
// coarsen the grid, and a GPU grid stops at ~1080^3 cells (32-bit face
// indices); read the result back as fluid.get resolution / voxel_size.
Result setFluidMaxResolution(const std::string& domain_id_or_name, int max_auto_resolution);

// Whitewater (Ihmsen spray / foam / bubbles): the secondary, massless particle
// layer, a stand-in for what the solver cannot resolve. `params` is the
// domain's FoamParams. WHERE each type is drawn is not a whitewater setting:
// the domain's label routes decide it (fluid.set_label_views), the same rows
// that route the solver's own spray / foam / bubble parcels.
struct WhitewaterStats {
    bool     live = false;          // the domain has a live state to count
    uint64_t alive = 0, spray = 0, foam = 0, bubble = 0, spawned = 0;
    float    gen_ms = 0.0f, advect_ms = 0.0f;
    bool     crit_on_gpu = false, neigh_on_gpu = false;
    bool     inputs_current = false, overflow_fallback = false;
    uint64_t bin_cells = 0, bin_bytes = 0;
    float    input_ms = 0.0f;
    // Resolved view per type ("sdf" | "splat" | "fog" | "hidden"): the answer
    // of the label routes, not live content.
    std::string spray_view, foam_view, bubble_view;
    // Live whitewater per resolved view (0 without a live state).
    uint64_t in_sdf = 0, in_splat = 0, in_fog = 0, hidden = 0;
};
Result getFluidWhitewater(const std::string& domain_id_or_name,
                          RayTrophiSim::Fluid::FoamParams& params,
                          WhitewaterStats& stats);
// Validates everything before writing: a range with min >= max, a bubble
// threshold not above the spray threshold or a negative rate fails the call
// and changes nothing. A change to generation or
// dynamics drops the RAM timeline cache (the foam is simulated state); a
// render-only change just repaints.
Result setFluidWhitewater(const std::string& domain_id_or_name,
                          const RayTrophiSim::Fluid::FoamParams& params);
// Unset optionals are left alone. Colours are clamped to 0..1, the
// coefficient to >= 0.
Result setFluidSurfaceInterior(const std::string& domain_id_or_name,
                               std::optional<Vec3> absorption_color,
                               std::optional<float> absorption_coefficient,
                               std::optional<Vec3> refraction_tint);
// Substance library: built-ins (read-only) followed by project substances
// derived from them (docs/dev/MADDE_TIPLERI_TASARIMI.md). Temperatures are
// Kelvin, energy J/kg, viscosity m^2/s; every field is keyed as in
// RayTrophiSim::substanceFieldSpecs().
struct SubstanceSummary {
    std::string name;
    std::string based_on;   // empty for a built-in
    std::string category;   // liquid | granular | solid | fuel
    bool builtin = false;
    std::string catalogue_json; // Shared family/tier/origin metadata, JSON object.
};
Result listSubstances(std::vector<SubstanceSummary>& out);
// Resolved fields/overrides, catalogue metadata, edit_scope and affected_references.
Result getSubstance(const std::string& name, std::string& out_json);
// A new project substance identical to `based_on`. Built-ins are edited this way.
Result deriveSubstance(const std::string& name, const std::string& based_on);
// Patch fields of a project substance; null drops an override. Transactional.
// Invalidates the simulation: the frames were solved with the old values.
Result setSubstanceFields(const std::string& name, const std::string& fields_json);
// Refuses while a flow source, collider, domain binding or another substance
// still names it ("missing" must never read as "deleted").
Result removeSubstance(const std::string& name);

struct MaterialFieldInfo {
    std::string object_key;
    std::string substance;
    uint64_t topology_generation = 0;
    uint64_t content_generation = 0;
    uint32_t element_count = 0;
    int mask_resolution = 0;
    bool centers_dirty = false;
    float mean_integrity = 1.0f;
    float minimum_integrity = 1.0f;
    float mass_loss = 0.0f;
    float initial_mass = 0.0f;
    float solid_mass = 0.0f;
    float pyrolyzed_mass = 0.0f;
    float molten_reservoir_mass = 0.0f;
    float transferred_mass = 0.0f;
    // Contact-heat body model: each element stands for area * thermal_depth_m
    // of the body. A closed mesh gets volume/area (capped at the Biot depth),
    // an open one a 1 mm sheet. surface_area_m2 * thermal_depth_m * rho * c is
    // the heat capacity the liquid sees, so "hot iron in water" can tell a
    // solid block from a hollow shell without guessing from the decay curve.
    float thermal_depth_m = 0.0f;
    float surface_area_m2 = 0.0f;
    // Surface water held now (host copy), kg, and the wettest element's
    // saturation water / water_capacity_kg_m2 (2026-10-18).
    double surface_water_kg = 0.0;
    float max_water_saturation = 0.0f;
    // ★ Read the header comment on MaterialMassBudgetSummary before treating
    // mass_conservation_error as a pass/fail gate. It is now measured on the RAW
    // field, so it can be non-zero — that is the whole point. It used to be
    // derived from the four clamped masses above, which made it structurally
    // incapable of reporting anything but 0.0.
    float mass_conservation_error = 0.0f;
    // The two independent ways the budget can break, reported separately so a
    // failure names itself: overflow = one kilogram spent by two processes,
    // negative = a sink ran backwards.
    float mass_budget_overflow = 0.0f;
    float mass_negative = 0.0f;
    uint32_t mass_invalid_elements = 0u;
    // Element temperature (Kelvin) from the last host readback; valid=false
    // until one has landed, so a missing copy never reads as "293 K".
    bool temperature_valid = false;
    // ★ valid says a copy EXISTS, not that it is current: an empty domain
    // requests no readback, so the copy can date from the field's creation
    // (Ek 11, 2026-10-19: 293.7 K reported while the shell was at 390 K).
    // fresh = taken after the last device dispatch. Every msf.fields call
    // requests the next one, so a stale read heals after one step.
    bool temperature_fresh = false;
    float mean_kelvin = 0.0f;
    float min_kelvin = 0.0f;
    float max_kelvin = 0.0f;
    std::vector<std::string> semantics;
};

// Read-only Phase-0 field-contract view used by scripts and diagnostics.
Result listMaterialFields(std::vector<MaterialFieldInfo>& out_fields);
// One-shot ignition (RtApiFluid.cpp). There is no direct "set surface
// temperature" path: MSF surfaces are heated by Thermal force fields, so this
// places a short-lived Thermal field (sphere, `radius` = falloff radius) that
// relaxes the surface under it toward ambient + delta_kelvin, then expires by
// its own end_frame (expired ones are removed on the next call). Whether the
// surface then burns is the substance's call (ignition_kelvin, fuel).
// entity: heats the object's whole MSF field (radius <= 0: its bounding
// radius). position: needs radius > 0. Fails with "no MSF domain in scene"
// when no object carries a Material State Field.
struct MsfIgniteRequest {
    bool has_position = false;
    Vec3 position;
    std::string entity;
    float radius = 0.0f;
    float delta_kelvin = 900.0f;
    float duration_s = 1.0f;
};
struct MsfIgniteInfo {
    std::string field_name;    // the ephemeral Thermal force field
    Vec3 position;
    float radius = 0.0f;
    int start_frame = 0;
    int end_frame = 0;
    int fields_in_scene = 0;   // MSF fields existing (objects that can burn)
};
Result msfIgnite(const MsfIgniteRequest& request, MsfIgniteInfo& out);

// The host surface-water budget of the last frame (2026-10-18): water is mass,
// taken from liquid parcels (absorbed) and released as vapour into a gas
// inventory or the atmosphere (vented), its latent heat paid by the surface.
// stale = a wet surface waited for a fresh host copy (the budget did not run).
struct SurfaceWaterBudgetInfo {
    bool ran = false;
    bool stale = false;
    double surface_water_kg = 0.0;
    double absorbed_kg = 0.0;
    double evaporated_kg = 0.0;
    double evaporation_latent_j = 0.0;
    double vapour_vented_kg = 0.0;
    float mean_kg_m2 = 0.0f;
    float max_kg_m2 = 0.0f;
    uint32_t wet_elements = 0;
};
Result getSurfaceWaterBudget(SurfaceWaterBudgetInfo& out);

struct MoltenMassTransferInfo {
    uint64_t queued = 0, completed = 0;
    uint64_t deferred_no_domain = 0, deferred_no_capacity = 0;
    // Requests that ended without transferring and without being retried, and
    // requests thrown away because the simulation was reset or a cached frame
    // restored. Both used to be invisible.
    uint64_t dropped = 0, discarded_on_reset = 0;
    float requested_mass = 0.0f, transferred_mass = 0.0f;
    uint64_t spawned_particles = 0;
    std::string last_object, last_domain, last_substance;
    float last_temperature_kelvin = 0.0f;
    float last_combustible_fraction = 0.0f;
    uint64_t live_tagged_particles = 0;
    float mean_remaining_mass_fraction = 0.0f;
};
Result queueMoltenMassTransfer(const std::string& object_key,
                               const std::string& preferred_domain,
                               float mass_kg, float particles_per_kg,
                               Vec3 velocity, uint64_t& out_sequence);
Result getMoltenMassTransferInfo(MoltenMassTransferInfo& out);

Result createFluidDomain(const std::string& name, Vec3 domain_min, Vec3 domain_max,
                         float voxel_size, const std::string& type, FluidDomainInfo& out_info);
Result removeFluidDomain(const std::string& domain_id_or_name);
Result getFluidDomain(const std::string& domain_id_or_name, FluidDomainInfo& out_info);
// Enumerate every simulation grid domain (liquid AND gas) across all particle
// systems. Without this a script can only address domains whose names it
// authored itself, so it can never clean up what a UI preset left behind.
Result listFluidDomains(std::vector<FluidDomainInfo>& out_domains);
// ★★★ seed_min/seed_max are POINTERS, and null means "derive from the domain".
//
// Both channels used to substitute the same hardcoded box, (-0.5, 1.0, -0.5) to
// (0.5, 1.5, 0.5), when the caller omitted the region. That box is not derived
// from anything: any domain that does not happen to contain it seeds nothing.
// Combined with the empty-overlap silence this produced a call that succeeded,
// created no particles, and left the caller to blame the solver (measured
// 2026-08-19).
//
// Null now fills the bottom half of the domain, inset by one voxel, which is
// what "seed this tank" means and is correct for every domain rather than for
// one. Passing a region explicitly is unchanged, and a region that does not
// overlap the domain is now REFUSED with both boxes in the message.
Result seedFluidParticles(const std::string& domain_id_or_name,
                           const Vec3* seed_min, const Vec3* seed_max,
                           int particles_per_cell = 4, bool replace = true,
                           bool persistent = false, float fill_level = -1.0f,
                           float grain_saturation = -1.0f);
// fill_level >= 0: Fill Domain (resting tank up to that fraction of the domain
// height, a persistent FillLevel recipe; seed_min/max ignored). Seeded parcels
// are the domain's Default Substance in either mode.
Result clearFluidParticles(const std::string& domain_id_or_name,
                           bool clear_seed_recipe = false);
// Fill the INSIDE of a scene object (Seed Mode "Mesh Volume"), e.g. a hidden
// castle mesh seeded with sand. Liquid/MPM parcels use particles_per_cell like
// a box seed; DEM grains use their physical packing. Fails (and seeds nothing)
// when the object is missing, does not overlap the domain, or has no inside on
// the domain grid (an open surface).
Result seedFluidParticlesFromMesh(const std::string& domain_id_or_name,
                                  const std::string& object_name,
                                  int particles_per_cell = 8, bool replace = true,
                                  bool persistent = false,
                                  float grain_saturation = -1.0f);
// Seed settle: a seed (and on request any current particles) is relaxed to
// rest before t = 0 without advancing time (MatterSeedSettle). Null keeps a
// setting; request = settle the current particles at the start of the next
// step. fluid.list_domains reports settle_*.
Result settleFluidDomain(const std::string& domain_id_or_name, const bool* on_seed,
                         const int* max_steps, const float* displacement_m, bool request);
// Assign by material NAME so scripts never depend on unstable registry ids.
// Empty clears the override (scene default / source-object face materials).
Result setFluidSplatMaterial(const std::string& domain_id_or_name,
                             const std::string& material_name);
Result updateFluidDomain(const std::string& domain_id_or_name,
                         const Vec3* domain_min = nullptr, const Vec3* domain_max = nullptr,
                         const float* voxel_size = nullptr, const std::string* render_mode = nullptr,
                         const std::string* backend = nullptr, const std::string* boundary = nullptr,
                         // The domain's material, by substance NAME (substance.list).
                         // Writes the substance's solver hints once and resolves
                         // its physics; viscosity and the granular skeleton are
                         // edited on the substance, not here.
                         const std::string* default_substance = nullptr,
                         const int* viscosity_sweeps = nullptr,
                         const float* viscosity_wall_slip = nullptr,
                         // Scene material shading the SurfaceSDF isosurface, BY NAME.
                         // Empty string clears it back to the built-in dielectric.
                         // A name and not an index: material ids shift as the scene
                         // is edited, so an id in a script is a number nobody can
                         // check, and pointing at the wrong material is silent.
                         const std::string* surface_material = nullptr,
                         // Geometric SurfaceSDF dilation in simulation voxels.
                         // Bounded to [-0.75, 1.25]; constant reconstruction cost.
                         const float* surface_offset_voxels = nullptr,
                         // Procedural porosity — see FluidDomainInfo::pore_*.
                         // On the DOMAIN because a pore is a property of the
                         // SUBSTANCE, and because the gas/liquid handoff arbiter
                         // evaluates the same field: the two must agree term for
                         // term or smoke is clipped against a surface the shader
                         // never draws.
                         const float* pore_amount = nullptr,
                         const float* pore_scale = nullptr,
                         const float* pore_detail = nullptr,
                         // Coordinate space every isosurface pattern is
                         // addressed in — textures, resin interior, porosity and
                         // the opacity mask, all through one anchor.
                         // 0 = Material (carried by the liquid, default and
                         //     identical to World until something moves),
                         // 1 = Domain (carried by the container),
                         // 2 = World (fixed to the scene).
                         // Out-of-range values are clamped, not rejected: this
                         // is a look control and refusing a script mid-sequence
                         // over a typo'd enum is worse than snapping it.
                         const int* coord_space = nullptr,
                         // Solver steps between resets of one material-coordinate
                         // generation. Clamped to >= 2: below that the two
                         // generations reset on the same step and stop being two.
                         const int* uvw_refresh_period = nullptr,
                         // Solid-phase coupling for this domain.
                         //   solid_phase       — master switch. Off leaves every
                         //     substance's authored phase intact and simply
                         //     stamps nothing, so it is the one control that
                         //     answers "is the solid causing this?" without
                         //     destroying the setup being tested.
                         //   solid_phase_fill  — cell fill fraction (of the seed
                         //     density) required to block. Too low dams a
                         //     channel with one stray parcel; too high blocks
                         //     nothing while the panel still says Solid.
                         const bool* solid_phase = nullptr,
                         const float* solid_phase_fill = nullptr,
                         const bool* enabled = nullptr, const bool* visible = nullptr,
                         const int* granular_max_solver_substeps = nullptr);
// Surface reconstruction controls of a fluid domain (see FluidDomainInfo's
// surface_* block). Out-of-range values are REJECTED, not clamped: these decide
// cost as much as look (the multiplier is cubic), and a silently snapped 8 -> 4
// would let a script believe it had asked for a detail level it did not get.
// Rebuilds the surface on the next bridge update; the simulation is untouched.
Result setFluidSurfaceDetail(const std::string& domain_id_or_name,
                             const FluidSurfaceDetailPatch& patch);
// Splat geometry (the Splat Geometry & Preview panel). Rejected, not clamped,
// like setFluidSurfaceDetail: subdivision multiplies every splat's triangles
// by four per level. "scene_object" needs a live scene node, either in this
// patch or already on the domain; a missing node would silently fall back to
// the icosphere. Procedural granular spheres retain a PPC-derived physical
// volume floor; larger authored sizes win. Takes effect on the next bridge
// update, no simulation reset.
Result setFluidSplatGeometry(const std::string& domain_id_or_name,
                             const FluidSplatGeometryPatch& patch);
// VolumeFog shaping. Render-side only (the solver density is untouched), so
// it applies to a paused frame without re-simulating. Rejected, not clamped.
Result setFluidFog(const std::string& domain_id_or_name,
                   const FluidFogPatch& patch);
// Thermal-liquid chain of a fluid domain (cooling, ν(T), freezing). Editing it
// demotes the rheology preset to "custom", like any other rheology field.
Result setFluidThermal(const std::string& domain_id_or_name,
                       const FluidThermalPatch& patch);
// Bind a material to a SUBSTANCE within one fluid domain. An empty
// `material_name` clears the binding; the literal "dielectric" binds the
// built-in refractive liquid for that substance specifically, which is how one
// substance can be a full Principled BSDF while another stays plain water in
// the same body.
//
// ★ Keyed by substance NAME rather than by emitter: at a surface point where two
// streams have met there is no "which emitter", but there is a mixture of
// substances — so this is the only key the shading question can be answered
// with, and two emitters pouring the same substance are one body.
//
// ★★ Also carries the substance's PHYSICS, because a substance is one authored
// thing. Splitting "what it looks like" from "how it flows" across two calls is
// what let the panel imply that mixing was a shading choice. Both are optional:
// a null pointer leaves the current value, it does not reset it.
//   kinematic_viscosity — ABSOLUTE m^2/s. Negative means inherit the domain's.
//   miscibility         — 1 fully miscible (soft gradient), 0 immiscible
//                         (sharp front). The pair uses the MINIMUM of its two.
//   phase               — "liquid" (default) or "solid". A solid substance's
//                         parcels are rasterized into the grid's solid mask
//                         every step, so the liquid flows around them and
//                         clings to them.
//
// ★★★ `phase` IS NOT `representation`. Representation says how a parcel is
// DRAWN; phase says what it IS. They are kept apart so a scene's flow can
// never change because somebody switched a display mode — the same rule the
// substance viscosity gather is built on.
//
// ★ A solid here is an OBSTACLE with mass and velocity, not a rigid body: the
// parcels have no cohesion, so a pile spreads under load. Dragged cohesive
// clusters belong to Jolt rather than to a second rigid solver in the fluid
// step, and saying so is more useful to a caller than a number that quietly
// under-delivers.
Result setFluidSubstanceMaterial(const std::string& domain_id_or_name,
                                 const std::string& substance,
                                 const std::string& material_name,
                                 const std::string* representation = nullptr,
                                 const float* kinematic_viscosity = nullptr,
                                 const float* miscibility = nullptr,
                                 const std::string* phase = nullptr);

Result getGasDomainSettings(const std::string& domain_id_or_name, GasDomainSettings& out_settings);
Result updateGasDomainSettings(const std::string& domain_id_or_name, const GasDomainSettings& settings);
Result getCombustibleFluidSettings(const std::string& domain_id_or_name,
                                   CombustibleFluidSettings& out_settings);
Result updateCombustibleFluidSettings(const std::string& domain_id_or_name,
                                      const CombustibleFluidSettings& settings);
// One timeline key on a flow source. Only the channels whose has_* flag is set
// are written, so two calls can key different channels on the same frame — the
// same independent-channel model the panel's diamond buttons author.
struct SimulationFlowSourceKey {
    int frame = 0;
    bool has_enabled = false;           bool  enabled = true;
    bool has_position = false;          Vec3  position;
    bool has_velocity = false;          Vec3  velocity;
    bool has_radius = false;            float radius = 0.35f;
    bool has_density = false;           float density = 1.0f;
    bool has_temperature = false;       float temperature = 0.0f;
    bool has_fuel = false;              float fuel = 0.0f;
    bool has_falloff = false;           float falloff = 1.0f;
    bool has_velocity_coupling = false; float velocity_coupling = 8.0f;
    bool has_flow_rate = false;         float flow_rate = 1000.0f;
};
Result keySimulationFlowSource(const std::string& name, const SimulationFlowSourceKey& key);
Result clearSimulationFlowSourceKey(const std::string& name, int frame);

struct ParticleEmitterKey {
    int frame = 0;
    bool has_enabled = false;   bool  enabled = true;
    bool has_rate = false;      float rate_per_second = 32.0f;
    bool has_speed = false;     float speed = 2.0f;
    bool has_spread = false;    float spread = 0.35f;
    bool has_point = false;     Vec3  point;
    bool has_direction = false; Vec3  direction;
};
Result keyParticleEmitter(const std::string& name, const ParticleEmitterKey& key,
                          const ParticleSystemRef& system = {});
Result clearParticleEmitterKey(const std::string& name, int frame,
                               const ParticleSystemRef& system = {});

Result listSimulationFlowSources(std::vector<SimulationFlowSourceInfo>& out_sources);
Result getSimulationFlowSource(const std::string& name, SimulationFlowSourceInfo& out_source);
Result createSimulationFlowSource(const SimulationFlowSourceInfo& source,
                                  SimulationFlowSourceInfo& out_source);
Result updateSimulationFlowSource(const std::string& name,
                                  const SimulationFlowSourceInfo& source);
Result removeSimulationFlowSource(const std::string& name);
Result listSimulationColliders(std::vector<SimulationColliderInfo>& out_colliders);
Result getSimulationCollider(const std::string& name, SimulationColliderInfo& out_collider);
Result createSimulationCollider(const SimulationColliderInfo& collider,
                                SimulationColliderInfo& out_collider);
Result updateSimulationCollider(const std::string& name,
                                const SimulationColliderInfo& collider);
Result removeSimulationCollider(const std::string& name);
Result rebuildSimulationColliderSDF(const std::string& name);
Result resetFluidSimulation();
Result stepFluidSimulation(float dt = 0.0166667f);

} // namespace rtapi
