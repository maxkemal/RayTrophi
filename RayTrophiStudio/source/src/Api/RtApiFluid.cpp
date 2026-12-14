#ifdef RT_NO_OPENVDB
#include "Utils/OpenVdbUnavailable.h"
#endif
#include "Fluid/LiquidEmissionAuthoring.h"
#include "Api/MatterSeedSourcesApi.h"
/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          Api/RtApiFluid.cpp
 * Author:        Kemal Demirtas
 * License:       MIT
 * =========================================================================
 */

#include "RtApiInternal.h"
#include "Renderer.h"
#include "scene_ui.h"
#include "RtManualSimulationStep.h"
#include "Api/SourceSplatGeometryApi.h"
#include "Fluid/MatterGrain.h"
#include "Fluid/GasInventoryGpu.h"
#include <exception>
#include "Fluid/MatterSubstanceState.h"
#include "Fluid/FluidPhysicalMass.h"
#include "Fluid/MatterEmissionBudget.h"
#include "Fluid/FluidObject.h"
#include "Fluid/FluidFogDensity.h"
#include "Fluid/FluidSimulationSystem.h"
#include "Fluid/SubstanceTag.h"
#include "Fluid/FluidViewResolver.h"
#include "Fluid/APICFluidSolver.h"
#include "Fluid/GranularGpuDispatch.h"
#include "Fluid/FluidDomainSubstance.h"
#include "Fluid/FluidSplatMaterialAuthoring.h"
#include "Fluid/FluidRenderProxy.h"
#include "Fluid/GrainMeshNear.h"
#include "ParticleSimulation.h"
#include "Fluid/MatterPhaseGrid.h"
#include "MaterialStateField.h"
#include "MaterialManager.h"
#include "VolumeShader.h"
#include <algorithm>
#include <limits>
#include <cctype>
#include <cmath>     // std::sqrt, for the material-coordinate drift measurement
#include <sstream>   // locale-independent numbers in the seed-overlap refusal
#include <locale>
#include "Api/RtApiFluid.h"
#include "Api/RtApiPhysics.h"
#include "Api/RtApiParticle.h"
#include "Api/RtApiRender.h"

namespace rtapi {

namespace {

const char* fluidRenderModeName(RayTrophiSim::Fluid::FluidRenderMode mode) {
    using Mode = RayTrophiSim::Fluid::FluidRenderMode;
    switch (mode) {
        case Mode::Particles:        return "particles";
        case Mode::SurfaceSDF:       return "surface";
        case Mode::VolumeFog:        return "fog";
        case Mode::Volume:
        default:                     return "volume";
    }
}

const char* domainTypeName(RayTrophiSim::SimulationDomainType type) {
    (void)type;
    return "matter";
}

void fillDomainPhases(const RayTrophiSim::SimulationGridDomainDesc& domain,
                      FluidDomainInfo& info) {
    info.type = domainTypeName(domain.type);
    info.phases.clear();
    if (RayTrophiSim::simulationDomainHasGas(domain)) {
        info.phases.emplace_back("gas");
    }
    if (RayTrophiSim::simulationDomainHasLiquid(domain)) {
        info.phases.emplace_back(domain.fluid_params.granular_enabled
                                     ? "granular"
                                     : "liquid");
    }
}

// Copy the rheology block a script can read back. Kept together so a new
// rheology field cannot reach one reporting path and miss another.
void fillFluidRheology(const RayTrophiSim::Fluid::APICSolverParams& params,
                       FluidDomainInfo& info) {
    info.default_substance   = params.default_substance;
    info.kinematic_viscosity = params.kinematic_viscosity;
    info.viscosity_sweeps    = params.viscosity_sweeps;
    info.viscosity_wall_slip = params.viscosity_wall_slip;
    info.liquid_physics_substance = params.liquid_physics_substance.empty()
        ? params.default_substance : params.liquid_physics_substance;
    info.granular_enabled = params.granular_enabled;
    info.granular_friction_angle_degrees = params.granular_friction_angle_degrees;
    info.granular_cohesion = params.granular_cohesion;
    info.granular_dilatancy_degrees = params.granular_dilatancy_degrees;
    info.granular_young_modulus = params.granular_young_modulus;
    info.granular_poisson_ratio = params.granular_poisson_ratio;
    info.granular_tensile_cutoff = params.granular_tensile_cutoff;
    info.granular_hardening = params.granular_hardening;
    info.granular_compaction_hardening = params.granular_compaction_hardening;
    info.granular_compaction_limit = params.granular_compaction_limit;
    info.granular_fracture_strain = params.granular_fracture_strain;
    info.granular_damage_rate = params.granular_damage_rate;
    info.granular_healing_rate = params.granular_healing_rate;
    info.granular_rebonding = params.granular_rebonding;
    info.granular_snow_plasticity = params.granular_snow_plasticity;
    info.granular_snow_critical_compression = params.granular_snow_critical_compression;
    info.granular_snow_critical_stretch = params.granular_snow_critical_stretch;
    info.granular_snow_hardening = params.granular_snow_hardening;
    info.granular_snow_max_hardening = params.granular_snow_max_hardening;
    info.granular_snow_min_hardening = params.granular_snow_min_hardening;
    info.granular_snow_heterogeneity = params.granular_snow_heterogeneity;
    info.granular_snow_clump_size = params.granular_snow_clump_size;
    info.granular_density = params.granular_density;
    if (params.granular_enabled && info.voxel_size > 0.0f) {
        // Same plan the domain panel draws; info.voxel_size is filled first by
        // every caller of this function.
        const int fps = g_ctx ? std::max(1, g_ctx->render_settings.animation_fps) : 24;
        const auto plan = RayTrophiSim::Fluid::Granular::planGranularSubsteps(
            params.granular_young_modulus, params.granular_snow_plasticity,
            params.granular_snow_max_hardening, params.granular_density,
            info.voxel_size, 1.0f / static_cast<float>(fps));
        info.granular_predicted_substeps = plan.wave_substeps;
        info.granular_wave_speed_m_s = plan.wave_speed_m_s;
        info.granular_sizing_young_modulus = plan.sizing_young_modulus;
        info.granular_frame_dt = plan.frame_dt;
    }
    info.granular_max_solver_substeps = params.granular_max_solver_substeps;
    info.granular_softening_temperature = params.granular_softening_temperature;
    info.granular_softening_range = params.granular_softening_range;
    info.granular_residual_strength = params.granular_residual_strength;
    info.granular_tack_peak = params.granular_tack_peak;
    info.granular_thermal_conductivity = params.granular_thermal_conductivity;
    info.thermal_liquid_enabled = params.thermal_liquid_enabled;
    info.fog_autoconversion_kg_m3 = params.fog_autoconversion_kg_m3;
    info.fog_autoconversion_rate = params.fog_autoconversion_rate;
    info.fog_ceiling_kg_m3 = params.fog_ceiling_kg_m3;
}

// Surface reconstruction controls (descriptor) plus the last build's measured
// grid, when the scene layer has built one for this domain. `sdf` is null when
// no build exists yet — reported as surface_measured=false, never as zeros that
// would read as "a free, empty surface".
void fillFluidSurfaceDetail(const RayTrophiSim::SimulationGridDomainDesc& d,
                            const RayTrophiSim::Fluid::LevelSetStats* sdf,
                            FluidDomainInfo& info) {
    const auto& l = d.fluid_level_set_params;
    info.surface_resolution_multiplier = l.surface_resolution_multiplier;
    info.kernel_radius_voxels = l.kernel_radius_voxels;
    info.particle_radius_voxels = l.particle_radius_voxels;
    info.narrow_band_voxels = l.narrow_band_voxels;
    info.smoothing_iterations = l.smoothing_iterations;
    info.anisotropy_enabled = l.anisotropy_enabled;
    info.anisotropy_radius_voxels = l.anisotropy_radius_voxels;
    info.anisotropy_max_stretch = l.anisotropy_max_stretch;
    info.anisotropy_neighbor_min = l.anisotropy_neighbor_min;
    info.position_smoothing = l.position_smoothing;
    info.surface_gpu = l.gpu_build;
    info.surface_measured = sdf != nullptr && sdf->eff_nx > 0;
    if (info.surface_measured) {
        info.surface_grid_dim[0] = sdf->eff_nx;
        info.surface_grid_dim[1] = sdf->eff_ny;
        info.surface_grid_dim[2] = sdf->eff_nz;
        info.surface_voxel = sdf->eff_voxel;
        info.surface_build_ms = sdf->build_ms;
        info.surface_bin_ms = sdf->bin_ms;
        info.surface_anisotropy_ms = sdf->anisotropy_ms;
        info.surface_schedule_ms = sdf->schedule_ms;
        info.surface_gather_ms = sdf->gather_ms;
        info.surface_smooth_ms = sdf->smooth_ms;
        info.surface_active_cells = static_cast<uint64_t>(sdf->active_cells);
        info.surface_work_cells = static_cast<uint64_t>(sdf->work_cells);
        info.surface_bin_cells = static_cast<uint64_t>(sdf->bin_cells);
        info.surface_route = sdf->route == 2 ? "gpu_live"
                           : sdf->route == 1 ? "gpu_host" : "cpu";
        info.surface_gpu_status = sdf->gpu_status;
        info.surface_upload_bytes = static_cast<uint64_t>(sdf->upload_bytes);
        info.surface_download_bytes = static_cast<uint64_t>(sdf->download_bytes);
    }
}

// The scene-layer surface stats for domain `index` of runtime `sys`. They live
// on the ParticleSystemObject that OWNS the runtime, which is not necessarily
// the active one.
const RayTrophiSim::Fluid::LevelSetStats* findFluidSurfaceStats(
    const RayTrophiSim::ParticleSimulationSystem* sys, std::size_t index) {
    if (!g_ctx || !sys) return nullptr;
    for (const auto& ps : g_ctx->scene.particle_systems) {
        if (ps.runtime.get() != sys) continue;
        return index < ps.domain_sdf_stats.size() ? &ps.domain_sdf_stats[index] : nullptr;
    }
    return nullptr;
}

// What the view resolver decided for this domain, per view, with the volume
// each view is published on. The same plan the volume route, the splat bridge
// and the panel read, so a script can compare it with the picture.
void fillFluidSettle(const RayTrophiSim::SimulationGridDomainDesc& d,
                     const RayTrophiSim::SimulationGridDomainState* state,
                     FluidDomainInfo& info) {
    info.settle_on_seed = d.fluid_seed_settle;
    info.pressure_iterations = d.fluid_params.pressure_iterations;
    info.pressure_iterations_grid_scaled = d.fluid_params.pressure_iterations_grid_scaled;
    info.pressure_relative_residual = d.fluid_params.pressure_relative_residual;
    info.seed_mode = d.fluid_seed_mode == RayTrophiSim::FluidSeedMode::FillLevel
        ? "fill_level"
        : (d.fluid_seed_mode == RayTrophiSim::FluidSeedMode::MeshVolume ? "mesh_volume" : "box");
    info.seed_mesh_object = d.fluid_seed_mesh_object;
    info.seed_min = d.fluid_seed_min;
    info.seed_max = d.fluid_seed_max;
    info.seed_particles_per_cell = d.fluid_seed_particles_per_cell;
    info.seed_grain_saturation = d.fluid_seed_grain_saturation;
    info.seed_fill_level = d.fluid_fill_level;
    info.settle_max_steps = d.fluid_settle_max_steps;
    info.settle_displacement_m = d.fluid_settle_displacement_m;
    if (!state) return;
    const auto& st = state->settle_stats;
    info.settle_pending = st.pending || d.fluid_pending_settle;
    info.settle_ran = st.ran;
    info.settle_converged = st.converged;
    info.settle_plateau = st.plateau;
    info.settle_steps = st.steps;
    info.settle_particles = static_cast<uint64_t>(st.particles);
    info.settle_first_p95_m = st.first_p95_m;
    info.settle_residual_p95_m = st.residual_p95_m;
    info.settle_ms = st.ms;
    double speed_sum = 0.0;
    float speed_max = 0.0f;
    for (const auto& v : state->particles.velocity) {
        const float speed = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        speed_sum += speed;
        speed_max = std::max(speed_max, speed);
    }
    const auto n = state->particles.velocity.size();
    info.live_max_speed_m_s = speed_max;
    info.live_mean_speed_m_s = n ? static_cast<float>(speed_sum / double(n)) : 0.0f;
    const auto& probe = state->motion_probe;
    info.live_motion_samples = static_cast<uint64_t>(probe.samples);
    info.live_motion_mean_m = probe.mean_m;
    info.live_motion_p95_m = probe.p95_m;
    info.live_motion_max_m = probe.max_m;
    const auto& fs = state->fluid_stats;
    info.pressure_cg_iterations = fs.pressure_cg_iterations;
    info.pressure_cg_max_iterations = fs.pressure_cg_max_iterations;
    info.pressure_cg_final_relative_residual = fs.pressure_cg_final_relative_residual;
    info.pressure_cg_multigrid = fs.pressure_cg_multigrid;
    const auto& seed = state->seed_stats;
    info.seed_ran = seed.ran;
    info.seed_error = seed.error;
    info.seed_truncated = seed.truncated;
    info.seed_requested_particles = static_cast<uint64_t>(seed.requested);
    info.seed_emitted_particles = static_cast<uint64_t>(seed.emitted);
    info.seed_top_y = seed.top_y;
    info.seed_region_top_y = seed.region_top_y;
}

void fillFluidViews(const RayTrophiSim::SimulationGridDomainDesc& d,
                    const RayTrophiSim::ParticleSimulationSystem* sys, std::size_t index,
                    const RayTrophiSim::SimulationGridDomainState* state,
                    FluidDomainInfo& info) {
    using RayTrophiSim::Fluid::FluidView;
    // Every domain read goes through here with its desc and state.
    fillFluidSettle(d, state, info);
    info.views.clear();
    info.views_measured = false;
    info.particle_labels = RayTrophiSim::Fluid::inspectParticleLabels(state);
    info.hidden_particles = 0;
    info.label_routes.clear();
    if (!RayTrophiSim::simulationDomainHasLiquid(d)) return;
    info.label_routes = RayTrophiSim::Fluid::labelRoutesToNames(d.fluid_label_routes);
    const std::vector<RayTrophiSim::Fluid::FluidViewKey> live = state
        ? RayTrophiSim::Fluid::cachedDistinctViewKeys(state->particles, state->version)
        : std::vector<RayTrophiSim::Fluid::FluidViewKey>{};
    const RayTrophiSim::Fluid::FluidViewPlan plan = RayTrophiSim::Fluid::resolveFluidViews(d, live);
    int surface_id = -1, fog_id = -1;
    if (g_ctx && sys) {
        for (const auto& ps : g_ctx->scene.particle_systems) {
            if (ps.runtime.get() != sys) continue;
            if (index < ps.domain_vdb_ids.size()) surface_id = ps.domain_vdb_ids[index];
            if (index < ps.domain_fog_vdb_ids.size()) fog_id = ps.domain_fog_vdb_ids[index];
        }
    }
    const RayTrophiSim::Fluid::FluidViewCounts counts = state
        ? RayTrophiSim::Fluid::countParticlesPerView(plan, state->particles)
        : RayTrophiSim::Fluid::FluidViewCounts{};
    const RayTrophiSim::Fluid::FluidViewCounts ww_counts =
        state && d.fluid_foam_params.enabled
        ? RayTrophiSim::Fluid::countWhitewaterPerView(plan, state->foam.type)
        : RayTrophiSim::Fluid::FluidViewCounts{};
    info.hidden_particles = counts.hidden;
    const FluidView order[] = { FluidView::Surface, FluidView::Splat, FluidView::Fog };
    for (FluidView v : order) {
        const bool allocated = v == FluidView::Surface ? plan.surface
                             : v == FluidView::Splat   ? plan.splat : plan.fog;
        if (!allocated) continue;
        FluidDomainInfo::ViewInfo out;
        out.view = RayTrophiSim::Fluid::fluidViewName(v);
        for (const auto& e : plan.entries) {
            if (e.view != v) continue;
            if (e.substance.empty()) out.untagged = true;
            else out.substances.push_back(e.substance);
        }
        out.live = plan.anyLiveIn(v);
        for (const auto& k : plan.liveKeysIn(v)) {
            const std::string name = RayTrophiSim::Fluid::particleLabelName(k.label);
            if (std::find(out.labels.begin(), out.labels.end(), name) == out.labels.end())
                out.labels.push_back(name);
        }
        out.particles = v == FluidView::Surface ? counts.surface
                      : v == FluidView::Splat   ? counts.splat : counts.fog;
        out.whitewater = v == FluidView::Surface ? ww_counts.surface
                       : v == FluidView::Splat   ? ww_counts.splat : ww_counts.fog;
        out.vdb_id = v == FluidView::Surface ? surface_id
                   : v == FluidView::Fog     ? fog_id : -1;
        info.views.push_back(std::move(out));
    }
    info.views_measured = state != nullptr;
}

void finalizeFluidRenderProxyStats(
    const RayTrophiSim::SimulationGridDomainDesc& d,
    FluidDomainInfo& info);

// Report the isosurface material by NAME. Lives on the grid descriptor rather
// than in APICSolverParams (it is a look, not rheology), so it needs its own
// helper next to fillFluidRheology instead of riding along inside it.
void fillFluidSurfaceMaterial(const RayTrophiSim::SimulationGridDomainDesc& d,
                              FluidDomainInfo& info) {
    // Porosity rides along here for the same reason: it is surface LOOK, and a
    // script has to be able to read back what it set or it cannot tell "the
    // value never landed" from "the value landed and did nothing".
    info.pore_amount = d.fluid_surface_pore_amount;
    info.pore_scale  = d.fluid_surface_pore_scale;
    info.pore_detail = d.fluid_surface_pore_detail;
    info.surface_offset_voxels = d.fluid_level_set_params.surface_offset_voxels;
    info.coord_space = d.fluid_surface_coord_space;
    info.solid_phase_enabled = d.fluid_solid_phase_enabled;
    info.solid_phase_fill = d.fluid_solid_phase_fill;
    info.uvw_refresh_period = d.fluid_params.uvw_refresh_period;
    info.splat_material = RayTrophiSim::Fluid::fluidSplatMaterialName(d);
    info.splat_geometry = d.fluid_particle_geometry_mode == 1 ? "scene_object"
        : d.fluid_particle_geometry_mode == 2 ? "icosphere_mesh" : "icosphere";
    info.splat_geometry_source = d.fluid_particle_geometry_source;
    info.splat_subdivisions = std::clamp(d.fluid_particle_subdivisions, 0, 3);
    info.grain_mesh_near_enabled = d.fluid_grain_mesh_near_enabled;
    info.grain_mesh_near_source_materials = d.fluid_grain_mesh_near_source_materials;
    info.grain_mesh_near_shape = d.fluid_grain_mesh_near_shape;
    info.grain_mesh_near_sources = d.fluid_grain_mesh_near_sources;
    info.grain_mesh_near_distance = d.fluid_grain_mesh_near_distance;
    info.grain_mesh_near_budget = d.fluid_grain_mesh_near_budget;
    // The split itself is the render bridge's measurement, not a setting:
    // read what it published, never re-derive it here.
    RayTrophiSim::Fluid::GrainMeshNearStats split;
    if (RayTrophiSim::Fluid::readGrainMeshNearStats(d.name, split)) {
        info.grain_mesh_near_status = split.status;
        info.grain_mesh_near_exemplars = split.exemplars;
        info.grain_mesh_near_exemplars_without_volume = split.exemplars_without_volume;
        info.grain_mesh_near_exemplar_triangles = split.exemplar_triangles;
        info.grain_mesh_near_mean_volume_scale = split.mean_volume_scale;
        info.grain_mesh_near_mesh_sources = split.mesh_sources;
        info.grain_mesh_near_instances = split.near_instances;
        info.grain_mesh_near_over_budget = split.near_over_budget;
        info.grain_mesh_near_sphere_instances = split.sphere_instances;
        info.grain_mesh_near_mesh_slots = split.mesh_slots;
    } else if (d.fluid_grain_mesh_near_enabled) {
        info.grain_mesh_near_status = "not yet split (no render pass since the change)";
    }
    // Same clamp the bridge applies; 20 * 4^level icosahedron faces.
    // 'icosphere' is the procedural sphere cloud on RT (no triangles);
    // 'icosphere_mesh' is the triangle icosphere.
    info.splat_triangles = d.fluid_particle_geometry_mode == 2
        ? (20 << (2 * info.splat_subdivisions)) : 0;
    info.splat_radius_factor = d.fluid_particle_radius_factor;
    info.splat_size_multiplier = d.fluid_particle_size_multiplier;
    info.virtual_grains_requested = std::clamp(
        d.fluid_particle_visual_children,
        1,
        static_cast<int>(RayTrophiSim::Fluid::kFluidRenderProxyMaxChildren));
    info.grain_size_variation = std::clamp(
        d.fluid_particle_visual_size_variation,
        0.0f,
        RayTrophiSim::Fluid::kFluidRenderProxyMaxSizeVariation);
    info.granular_physical_carriers =
        d.fluid_granular_physical_carriers;
    info.virtual_grain_budget = std::clamp(
        d.fluid_particle_visual_budget,
        RayTrophiSim::Fluid::kFluidRenderProxyMinVisualSphereBudget,
        RayTrophiSim::Fluid::kFluidRenderProxyMaxVisualSphereBudget);
    info.fog_spread_voxels = d.fluid_fog_spread_voxels;
    info.fog_erosion_strength = d.fluid_fog_erosion_strength;
    info.fog_erosion_size = d.fluid_fog_erosion_size;
    info.fog_erosion_detail = d.fluid_fog_erosion_detail;
    info.fog_erosion_seed = d.fluid_fog_erosion_seed;
    info.fog_erosion_depth = d.fluid_fog_erosion_depth;
    info.fog_resolution_multiplier = d.fluid_fog_resolution_multiplier;
    info.max_particles = d.fluid_max_particles;
    info.max_auto_resolution = d.max_auto_resolution;

    // Substance -> material bindings, with the material NAME resolved. A script
    // that could only read the id would have to keep its own copy of the
    // material table to make sense of it.
    info.substance_materials.clear();
    {
        const auto& all = MaterialManager::getInstance().getAllMaterials();
        // The view each binding resolves to comes from the resolver the render
        // path uses; a binding's view does not depend on which tags are live.
        const RayTrophiSim::Fluid::FluidViewPlan plan =
            RayTrophiSim::Fluid::resolveFluidViews(d, {});
        for (const auto& b : d.fluid_substance_materials) {
            FluidDomainInfo::SubstanceMaterialBinding out_b;
            out_b.substance = b.substance;
            out_b.material_id = b.material_id;
            out_b.representation =
                b.representation == RayTrophiSim::Fluid::SubstanceRepresentation::Splat ? "splat" :
                b.representation == RayTrophiSim::Fluid::SubstanceRepresentation::SurfaceSDF ? "sdf" :
                b.representation == RayTrophiSim::Fluid::SubstanceRepresentation::Fog ? "fog" : "inherit";
            out_b.effective_representation = RayTrophiSim::Fluid::fluidViewName(
                plan.viewForTag(RayTrophiSim::Fluid::substanceTag(b.substance)));
            if (b.material_id >= 0 &&
                static_cast<std::size_t>(b.material_id) < all.size() &&
                all[static_cast<std::size_t>(b.material_id)]) {
                out_b.material = all[static_cast<std::size_t>(b.material_id)]->materialName;
            }
            out_b.kinematic_viscosity = b.kinematic_viscosity;
            out_b.miscibility = b.miscibility;
            out_b.phase =
                b.phase == RayTrophiSim::Fluid::SubstancePhase::Solid ? "solid" : "liquid";
            info.substance_materials.push_back(out_b);
        }
    }

    info.surface_material.clear();
    if (d.fluid_surface_material_id < 0) return;
    const auto& mats = MaterialManager::getInstance().getAllMaterials();
    const std::size_t mi = static_cast<std::size_t>(d.fluid_surface_material_id);
    if (mi < mats.size() && mats[mi]) info.surface_material = mats[mi]->materialName;
}

Result setFluidSplatMaterialImpl(const std::string& domain_id_or_name,
                                 const std::string& material_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!system.runtime) continue;
        const auto authored = RayTrophiSim::Fluid::setFluidSplatMaterial(
            *system.runtime, domain_id_or_name, material_name);
        if (authored.status ==
            RayTrophiSim::Fluid::SplatMaterialAuthoringStatus::MaterialNotFound) {
            return Result::fail("material not found: " + material_name);
        }
        if (!authored.ok()) continue;

        if (authored.changed) {
            g_ctx->scene.requestSimulationTimelineRenderResync();
            g_ctx->renderer.resetCPUAccumulation();
            if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
            g_ctx->start_render = true;
        }
        return Result::success();
    }

    return Result::fail("fluid domain not found: " + domain_id_or_name);
}

// Material-coordinate diagnostics. Read from the LIVE state, not the descriptor:
// the coordinate is carried by particles, so the descriptor knows nothing about
// it and a report sourced there would always say "fine".
//
// ★ The measurement is mean |uvw - position| — how far the average parcel of
// liquid has moved since birth. This is the number that distinguishes a working
// anchor from a silent fall back to world space, and it is deliberately a
// TREND, not a threshold: it must RISE while liquid pours. A non-zero check
// would also pass on a coordinate that was seeded once and then frozen by a
// broken inheritance path, which is the most likely way this breaks.
// Solid-phase measurement, read from the LIVE step statistics rather than from
// the descriptor.
//
// ★★★ THE DESCRIPTOR CANNOT ANSWER THIS. It knows a substance was DECLARED
// solid; only the step knows whether any parcel of it existed and whether any
// cell was full enough to block. Sourcing it from the binding would produce a
// report that always agrees with what the caller just wrote — the shape of
// measurement with none of its value.
void fillFluidSolidPhase(const RayTrophiSim::SimulationGridDomainState& state,
                         FluidDomainInfo& info) {
    info.solid_phase_particles =
        static_cast<uint64_t>(state.fluid_stats.solid_phase_particles);
    info.solid_phase_cells =
        static_cast<uint64_t>(state.fluid_stats.solid_phase_cells);
    // Same source, same reason: only the step knows whether a region ended up
    // without a pressure reference. Nothing in the descriptor implies it.
    info.sealed_pockets =
        static_cast<uint64_t>(state.fluid_stats.sealed_pockets);
    info.sealed_pocket_cells =
        static_cast<uint64_t>(state.fluid_stats.sealed_pocket_cells);
    info.sealed_pockets_measured = state.fluid_stats.sealed_pockets_measured;
    info.interior_fluid_cells =
        static_cast<uint64_t>(state.fluid_stats.interior_fluid_cells);
    info.reseed_added_particles =
        static_cast<uint64_t>(state.fluid_stats.reseed_added_particles);
    info.reseed_removed_particles =
        static_cast<uint64_t>(state.fluid_stats.reseed_removed_particles);
    info.granular_yielded_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_yielded_particles);
    info.granular_detached_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_detached_particles);
    info.granular_invalid_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_invalid_particles);
    info.granular_sleeping_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_sleeping_particles);
    info.granular_damaged_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_damaged_particles);
    info.granular_damage_over_10_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_damage_over_10_particles);
    info.granular_damage_over_50_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_damage_over_50_particles);
    info.granular_damage_over_90_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_damage_over_90_particles);
    info.granular_max_yield = state.fluid_stats.granular_max_yield_value;
    info.granular_max_plastic_increment = state.fluid_stats.granular_max_plastic_increment;
    info.granular_max_accumulated_plastic = state.fluid_stats.granular_max_accumulated_plastic;
    info.granular_mean_accumulated_plastic = state.fluid_stats.granular_mean_accumulated_plastic;
    info.granular_max_fracture_history = state.fluid_stats.granular_max_fracture_history;
    info.granular_mean_fracture_history = state.fluid_stats.granular_mean_fracture_history;
    info.granular_max_damage = state.fluid_stats.granular_max_damage;
    info.granular_mean_damage = state.fluid_stats.granular_mean_damage;
    info.granular_requested_young_modulus = state.fluid_stats.granular_requested_young_modulus;
    info.granular_effective_young_modulus = state.fluid_stats.granular_effective_young_modulus;
    info.granular_required_substeps = state.fluid_stats.granular_required_substeps;
    {
        static const char* const kMpmLaws[] = {"drucker_prager", "snow", "elastic"};
        const int law = state.fluid_stats.mpm_law;
        info.mpm_law = law >= 0 && law <= 2 ? kMpmLaws[law] : "none";
    }
    info.granular_solver_substeps = state.fluid_stats.granular_solver_substeps;
    info.granular_stiffness_capped = state.fluid_stats.granular_stiffness_capped;
    info.granular_wave_substeps = state.fluid_stats.granular_wave_substeps;
    info.granular_strain_substeps = state.fluid_stats.granular_strain_substeps;
    info.granular_strain_rate = state.fluid_stats.granular_strain_rate;
    info.granular_strain_limited_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_strain_limited_particles);
    info.granular_compaction_capped_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_compaction_capped_particles);
    info.granular_hardening_capped_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_hardening_capped_particles);
    info.granular_min_plastic_jacobian = state.fluid_stats.granular_min_plastic_jacobian;
    info.granular_max_plastic_jacobian = state.fluid_stats.granular_max_plastic_jacobian;
    info.granular_mean_plastic_jacobian = state.fluid_stats.granular_mean_plastic_jacobian;
    info.granular_counted_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_counted_particles);
    info.granular_material_measured = state.fluid_stats.granular_material_measured;
    info.granular_min_softening = state.fluid_stats.granular_min_softening;
    info.granular_softened_particles =
        static_cast<uint64_t>(state.fluid_stats.granular_softened_particles);
    info.granular_overburden_pressure = state.fluid_stats.granular_overburden_pressure;
    info.granular_young_modulus_for_load = state.fluid_stats.granular_young_modulus_for_load;
    info.granular_stiffness_below_load = state.fluid_stats.granular_stiffness_below_load;
    const auto& ts = state.thermal_stats;
    info.thermal_measured = ts.measured;
    info.thermal_frozen_particles = static_cast<uint64_t>(ts.frozen_particles);
    info.thermal_froze_this_frame = static_cast<uint64_t>(ts.froze_this_frame);
    info.thermal_melted_this_frame = static_cast<uint64_t>(ts.melted_this_frame);
    info.thermal_cold_unsupported = static_cast<uint64_t>(ts.cold_unsupported);
    info.thermal_mushy_particles = static_cast<uint64_t>(ts.mushy_particles);
    info.thermal_fusion_released_j = ts.fusion_released_j;
    info.thermal_fusion_absorbed_j = ts.fusion_absorbed_j;
    info.thermal_air_cooled_particles = static_cast<uint64_t>(ts.air_cooled_particles);
    info.thermal_field_heated_particles = static_cast<uint64_t>(ts.field_heated_particles);
    info.thermal_convecting_particles = static_cast<uint64_t>(ts.convecting_particles);
    info.thermal_conducting_cells = static_cast<uint64_t>(ts.conducting_cells);
    info.thermal_gas_exchange_particles = static_cast<uint64_t>(ts.gas_exchange_particles);
    info.thermal_heat_to_gas_j = ts.heat_to_gas_j;
    info.thermal_evaporated_kg = ts.evaporated_kg;
    info.thermal_condensed_kg = ts.condensed_kg;
    info.thermal_condensation_splits = static_cast<uint64_t>(ts.condensation_splits);
    info.thermal_solid_contact_particles = static_cast<uint64_t>(ts.solid_contact_particles);
    info.thermal_heat_to_solid_j = ts.heat_to_solid_j;
    info.thermal_heat_to_ambient_j = ts.heat_to_ambient_j;
    info.thermal_contact_shell_kelvin = ts.solid_contact_shell_kelvin;
    info.thermal_contact_parcel_kelvin = ts.solid_contact_parcel_kelvin;
    info.thermal_contact_shell_cells = static_cast<uint64_t>(ts.solid_contact_shell_cells);
    info.thermal_grain_measured = ts.grain_measured;
    info.thermal_grain_count = static_cast<uint64_t>(ts.grain_count);
    info.thermal_grain_wetted = static_cast<uint64_t>(ts.grain_wetted);
    info.thermal_grain_min_kelvin = ts.grain_min_kelvin;
    info.thermal_grain_mean_kelvin = ts.grain_mean_kelvin;
    info.thermal_grain_max_kelvin = ts.grain_max_kelvin;
    info.thermal_grain_heat_to_liquid_j = ts.grain_heat_to_liquid_j;
    info.thermal_in_cell_mixed_cells = static_cast<uint64_t>(ts.in_cell_mixed_cells);
    info.thermal_in_cell_heat_j = ts.in_cell_heat_j;
    info.thermal_grain_heat_to_gas_j = ts.grain_heat_to_gas_j;
    info.thermal_grain_heat_to_walls_j = ts.grain_heat_to_walls_j;
    info.thermal_grain_energy_residual_j = ts.grain_energy_residual_j;
    info.thermal_grain_ms = ts.grain_thermal_ms;
    info.thermal_grain_air_humid = ts.grain_air_humid;
    info.thermal_contact_cooled_particles = static_cast<uint64_t>(ts.contact_cooled_particles);
    info.thermal_min_kelvin = ts.min_kelvin;
    info.thermal_mean_kelvin = ts.mean_kelvin;
    info.thermal_max_kelvin = ts.max_kelvin;
    info.thermal_viscosity_field = ts.viscosity_field_built;
    info.thermal_min_viscosity = ts.min_viscosity;
    info.thermal_max_viscosity = ts.max_viscosity;
}

// The splatted density grid is what the Volume (fog) render mode draws; a
// liquid that shows no fog with active_density_cells > 0 is a render problem,
// with 0 it is a producer problem.
Result fillFluidDensityStats(const RayTrophiSim::SimulationGridDomainState& state,
                           FluidDomainInfo& info) {
    info.active_density_cells = state.active_density_cells;
    info.max_density = state.max_density;
    info.gas_phase_mass_kg = 0.0;
    info.gas_phase_energy_j = 0.0;
    info.gas_phase_active_cells = 0;
    info.gas_phase_mass_centroid = Vec3();
    RayTrophiSim::Fluid::GasInventorySummary inventory;
    try {
        inventory = RayTrophiSim::Fluid::readGasInventorySummary(state);
    } catch (const std::exception& error) {
        return Result::fail(error.what());
    }
    info.gas_phase_mass_kg = inventory.mass_kg;
    info.gas_phase_energy_j = inventory.energy_j;
    info.gas_phase_active_cells = inventory.active_cells;
    info.gas_phase_mass_centroid = inventory.centroid;
    info.gas_condensate_kg = inventory.condensate_kg;
    info.gas_condensate_cells = inventory.condensate_cells;
    {
        const auto& gas = RayTrophiSim::Fluid::gasGrid(state);
        const double volume = static_cast<double>(gas.voxel_size) * gas.voxel_size * gas.voxel_size;
        info.gas_condensate_mean_kg_m3 = inventory.condensate_cells > 0 && volume > 0.0
            ? inventory.condensate_kg / (volume * static_cast<double>(inventory.condensate_cells))
            : 0.0;
    }
    const auto& gs = state.gas_stats;
    info.saturation_measured = gs.saturation_measured;
    info.condensable_substance = gs.condensable_substance;
    info.fog_condensed_kg = gs.fog_condensed_kg;
    info.fog_evaporated_kg = gs.fog_evaporated_kg;
    info.fog_latent_to_air_j = gs.fog_latent_to_air_j;
    info.rained_kg = gs.rained_kg;
    info.emission_withheld_kg_step = state.emission_withheld_kg_step;
    info.emission_withheld_kg_total = state.emission_withheld_kg_total;
    info.rain_parcels = gs.rain_parcels;
    info.fog_autoconverted_kg = gs.fog_autoconverted_kg;
    info.rain_absorbed_kg = gs.rain_absorbed_kg;
    info.gas_rain_kg = inventory.rain_kg;
    info.gas_rain_cells = inventory.rain_cells;
    info.gas_foreign_kg = inventory.foreign_kg;
    info.gas_foreign_cells = inventory.foreign_cells;
    info.gas_rain_centroid = inventory.rain_centroid;
    // 0 K marks an unwritten parcel, not a cold one (FluidParticles::temperature).
    const auto& temps = state.particles.temperature;
    float t_min = 0.0f, t_max = 0.0f;
    bool any = false;
    for (float t : temps) {
        if (!std::isfinite(t) || t <= 0.0f) continue;
        t_min = any ? std::min(t_min, t) : t;
        t_max = any ? std::max(t_max, t) : t;
        any = true;
    }
    info.particle_kelvin_measured = any;
    info.particle_min_kelvin = t_min;
    info.particle_max_kelvin = t_max;
    return Result::success();
}

void fillFluidMaterialCoords(const RayTrophiSim::SimulationGridDomainState& state,
                             FluidDomainInfo& info) {
    info.uvw_dim[0] = RayTrophiSim::Fluid::liquidGrid(state).nx;
    info.uvw_dim[1] = RayTrophiSim::Fluid::liquidGrid(state).ny;
    info.uvw_dim[2] = RayTrophiSim::Fluid::liquidGrid(state).nz;
    info.uvw_origin[0] = RayTrophiSim::Fluid::liquidGrid(state).origin.x;
    info.uvw_origin[1] = RayTrophiSim::Fluid::liquidGrid(state).origin.y;
    info.uvw_origin[2] = RayTrophiSim::Fluid::liquidGrid(state).origin.z;
    info.uvw_voxel = RayTrophiSim::Fluid::liquidGrid(state).voxel_size;

    const auto& parts = state.particles;
    const std::size_t n = parts.size();
    // A short sidecar means some producer emitted without a coordinate. Report
    // unavailable rather than averaging over the prefix: a drift computed from
    // the particles that HAPPEN to have one is a number that looks healthy while
    // the surface tears.
    if (n == 0 || parts.uvw.size() < n) {
        info.uvw_available = false;
        info.uvw_drift = 0.0f;
        info.uvw_particles = 0;
        return;
    }
    // ★★★ MEASURE THE BLEND, NOT ONE GENERATION. The shader is fed
    // w_a*(uvw_a - p) + w_b*(uvw_b - p), and that is what this number has to
    // describe. Reporting generation A alone would saw-tooth to zero every time
    // A is reset — a periodic collapse in a metric whose whole job is to catch
    // collapses, i.e. the instrument would raise an alarm about the schedule it
    // is supposed to be measuring through.
    //
    // ★ Blended, it is continuous BY CONSTRUCTION: a generation's weight is zero
    // exactly when it resets, so the discontinuity is multiplied away. The same
    // property that makes the refresh invisible on screen makes it invisible
    // here, which is the sign the two agree about what is happening.
    float w_a = 1.0f, w_b = 0.0f;
    parts.materialCoordWeights(w_a, w_b);
    const bool has_gen_b = parts.uvw_b.size() >= n;
    if (!has_gen_b) { w_a = 1.0f; w_b = 0.0f; }
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3 da = parts.uvw[i] - parts.position[i];
        const Vec3 db = has_gen_b ? (parts.uvw_b[i] - parts.position[i]) : da;
        const Vec3 d(w_a * da.x + w_b * db.x,
                     w_a * da.y + w_b * db.y,
                     w_a * da.z + w_b * db.z);
        acc += std::sqrt(static_cast<double>(d.x) * d.x +
                         static_cast<double>(d.y) * d.y +
                         static_cast<double>(d.z) * d.z);
    }
    // ── Substance census ─────────────────────────────────────────────────────
    // Counted from the LIVE particles, not from the emitter list: an emitter
    // describes what is being poured, and this has to describe what is actually
    // in the domain. The two differ constantly — after a source is disabled its
    // liquid is still there, and that liquid is exactly what a test asking
    // "did identity survive?" needs to see.
    info.substances.clear();
    info.fluid_model_particles = 0;
    info.granular_model_particles = 0;
    info.elastic_model_particles = 0;
    info.unresolved_model_particles = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto model = i < parts.constitutive_model.size()
            ? static_cast<RayTrophiSim::Fluid::MatterConstitutiveModel>(
                  parts.constitutive_model[i])
            : RayTrophiSim::Fluid::MatterConstitutiveModel::Auto;
        switch (model) {
            case RayTrophiSim::Fluid::MatterConstitutiveModel::Fluid:
                ++info.fluid_model_particles;
                break;
            case RayTrophiSim::Fluid::MatterConstitutiveModel::Granular:
                ++info.granular_model_particles;
                break;
            case RayTrophiSim::Fluid::MatterConstitutiveModel::Elastic:
                ++info.elastic_model_particles;
                break;
            default:
                ++info.unresolved_model_particles;
                break;
        }
    }
    {
        const std::size_t tag_n = parts.substance_tag.size();
        for (std::size_t i = 0; i < n && i < tag_n; ++i) {
            const uint32_t tag = parts.substance_tag[i];
            bool found = false;
            for (auto& entry : info.substances) {
                if (entry.tag == tag) { ++entry.particles; found = true; break; }
            }
            if (!found) {
                FluidDomainInfo::SubstanceCount entry;
                entry.tag = tag;
                entry.particles = 1;
                info.substances.push_back(entry);
            }
        }
        // Resolve names from the sources feeding THIS domain. A linear scan over
        // a handful of emitters per distinct tag; both counts are tiny.
        const auto& sources = scriptSimulationRuntime().flowSources();
        for (auto& entry : info.substances) {
            if (entry.tag == RayTrophiSim::Fluid::kSubstanceUntagged) continue;
            for (const auto& src : sources) {
                if (src.fluid_substance.empty()) continue;
                if (RayTrophiSim::Fluid::substanceTag(src.fluid_substance) != entry.tag)
                    continue;
                entry.name = src.fluid_substance;
                break;
            }
        }
    }

    info.uvw_available = true;
    info.uvw_particles = static_cast<uint64_t>(n);
    info.uvw_drift = static_cast<float>(acc / static_cast<double>(n));
}

// Locate a Gas domain descriptor by id or name. Shared by the shader accessors
// below; mirrors the lookup updateGasDomainSettings performs.
RayTrophiSim::SimulationGridDomainDesc* findGasDomainDesc(
    const std::string& domain_id_or_name, Result& out_error) {
    if (!g_ctx) { out_error = notBound(); return nullptr; }
    FluidDomainInfo info;
    Result found = getFluidDomain(domain_id_or_name, info);
    if (!found.ok) { out_error = found; return nullptr; }
    auto& domains = g_ctx->scene.ensureParticleSimulationSystem().gridDomains();
    auto it = std::find_if(domains.begin(), domains.end(),
        [&info](const auto& d) { return d.name == info.name; });
    if (it == domains.end() || !RayTrophiSim::simulationDomainHasGas(*it)) {
        out_error = Result::fail("gas domain not found: " + domain_id_or_name);
        return nullptr;
    }
    out_error = Result::success();
    return &(*it);
}

// The LIQUID counterpart of findGasDomainDesc: same name resolution as
// fluid.get, rejects gas domains (they have no particles to cool and no
// level set to refine).
RayTrophiSim::SimulationGridDomainDesc* findLiquidDomainDesc(
    const std::string& domain_id_or_name, Result& out_error) {
    if (!g_ctx) { out_error = notBound(); return nullptr; }
    FluidDomainInfo info;
    Result found = getFluidDomain(domain_id_or_name, info);
    if (!found.ok) { out_error = found; return nullptr; }
    auto& domains = g_ctx->scene.ensureParticleSimulationSystem().gridDomains();
    auto it = std::find_if(domains.begin(), domains.end(),
        [&info](const auto& d) { return d.name == info.name; });
    if (it == domains.end() || !RayTrophiSim::simulationDomainHasLiquid(*it)) {
        out_error = Result::fail("liquid (fluid) domain not found: " + domain_id_or_name);
        return nullptr;
    }
    out_error = Result::success();
    return &(*it);
}

} // namespace

Result setFluidSurfaceDetail(const std::string& domain_id_or_name,
                             const FluidSurfaceDetailPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    // Validate EVERYTHING before writing anything: a patch that half-applies
    // and then fails leaves a surface nobody asked for.
    auto inRange = [](float v, float lo, float hi) {
        return std::isfinite(v) && v >= lo && v <= hi;
    };
    if (patch.surface_resolution_multiplier &&
        (*patch.surface_resolution_multiplier < 1 || *patch.surface_resolution_multiplier > 4))
        return Result::fail("surface_resolution_multiplier must be in [1, 4]");
    if (patch.kernel_radius_voxels && !inRange(*patch.kernel_radius_voxels, 0.5f, 6.0f))
        return Result::fail("kernel_radius_voxels must be in [0.5, 6]");
    if (patch.particle_radius_voxels && !inRange(*patch.particle_radius_voxels, 0.05f, 2.0f))
        return Result::fail("particle_radius_voxels must be in [0.05, 2]");
    if (patch.narrow_band_voxels && !inRange(*patch.narrow_band_voxels, 1.0f, 8.0f))
        return Result::fail("narrow_band_voxels must be in [1, 8]");
    if (patch.smoothing_iterations &&
        (*patch.smoothing_iterations < 0 || *patch.smoothing_iterations > 8))
        return Result::fail("smoothing_iterations must be in [0, 8]");
    if (patch.anisotropy_radius_voxels && !inRange(*patch.anisotropy_radius_voxels, 1.0f, 6.0f))
        return Result::fail("anisotropy_radius_voxels must be in [1, 6]");
    if (patch.anisotropy_max_stretch && !inRange(*patch.anisotropy_max_stretch, 1.0f, 8.0f))
        return Result::fail("anisotropy_max_stretch must be in [1, 8]");
    if (patch.anisotropy_neighbor_min &&
        (*patch.anisotropy_neighbor_min < 1 || *patch.anisotropy_neighbor_min > 24))
        return Result::fail("anisotropy_neighbor_min must be in [1, 24]");
    if (patch.position_smoothing && !inRange(*patch.position_smoothing, 0.0f, 1.0f))
        return Result::fail("position_smoothing must be in [0, 1]");

    Result found;
    auto* dom = findLiquidDomainDesc(domain_id_or_name, found);
    if (!dom) return found;
    auto& l = dom->fluid_level_set_params;
    if (patch.surface_resolution_multiplier) l.surface_resolution_multiplier = *patch.surface_resolution_multiplier;
    if (patch.kernel_radius_voxels) l.kernel_radius_voxels = *patch.kernel_radius_voxels;
    if (patch.particle_radius_voxels) l.particle_radius_voxels = *patch.particle_radius_voxels;
    if (patch.narrow_band_voxels) l.narrow_band_voxels = *patch.narrow_band_voxels;
    if (patch.smoothing_iterations) l.smoothing_iterations = *patch.smoothing_iterations;
    if (patch.anisotropy_enabled) l.anisotropy_enabled = *patch.anisotropy_enabled;
    if (patch.anisotropy_radius_voxels) l.anisotropy_radius_voxels = *patch.anisotropy_radius_voxels;
    if (patch.anisotropy_max_stretch) l.anisotropy_max_stretch = *patch.anisotropy_max_stretch;
    if (patch.anisotropy_neighbor_min) l.anisotropy_neighbor_min = *patch.anisotropy_neighbor_min;
    if (patch.position_smoothing) l.position_smoothing = *patch.position_smoothing;
    if (patch.surface_gpu) l.gpu_build = *patch.surface_gpu;

    // Same commit the panel's sdf_changed does: rebuild the surface from the
    // current particles (no simulation reset) and drop the converged image, or
    // a script that sets a knob and renders captures mostly the OLD surface.
    g_ctx->scene.requestSimulationTimelineRenderResync();
    g_ctx->renderer.resetCPUAccumulation();
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    g_ctx->start_render = true;
    return Result::success();
}

Result setFluidSplatGeometry(const std::string& domain_id_or_name,
                             const FluidSplatGeometryPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto finiteIn = [](const std::optional<float>& v, float lo, float hi) {
        return !v || (std::isfinite(*v) && *v >= lo && *v <= hi);
    };
    int geometry_mode = -1;
    if (patch.geometry) {
        if (*patch.geometry == "icosphere") geometry_mode = 0;
        else if (*patch.geometry == "scene_object") geometry_mode = 1;
        else if (*patch.geometry == "icosphere_mesh") geometry_mode = 2;
        else return Result::fail("geometry must be 'icosphere', 'icosphere_mesh' or 'scene_object'");
    }
    if (patch.subdivisions && (*patch.subdivisions < 0 || *patch.subdivisions > 3))
        return Result::fail("subdivisions must be in [0, 3]");
    if (!finiteIn(patch.radius_factor, 0.05f, 1.5f))
        return Result::fail("radius_factor must be in [0.05, 1.5]");
    if (!finiteIn(patch.size_multiplier, 0.05f, 8.0f))
        return Result::fail("size_multiplier must be in [0.05, 8]");
    if (patch.virtual_grains &&
        (*patch.virtual_grains < 1 ||
         *patch.virtual_grains > static_cast<int>(
             RayTrophiSim::Fluid::kFluidRenderProxyMaxChildren))) {
        return Result::fail("virtual_grains must be in [1, 32]");
    }
    if (!finiteIn(
            patch.grain_size_variation,
            0.0f,
            RayTrophiSim::Fluid::kFluidRenderProxyMaxSizeVariation)) {
        return Result::fail("grain_size_variation must be in [0, 0.75]");
    }
    if (patch.virtual_grain_budget &&
        (*patch.virtual_grain_budget <
             RayTrophiSim::Fluid::kFluidRenderProxyMinVisualSphereBudget ||
         *patch.virtual_grain_budget >
             RayTrophiSim::Fluid::kFluidRenderProxyMaxVisualSphereBudget)) {
        return Result::fail("virtual_grain_budget must be in [1000000, 32000000]");
    }
    if (patch.geometry_source && !patch.geometry_source->empty() &&
        !g_ctx->scene.hasLiveSimulationObject(*patch.geometry_source))
        return Result::fail("geometry_source is not a live scene object: " +
                            *patch.geometry_source);
    if (patch.near_mesh_shape &&
        !RayTrophiSim::Fluid::isGrainMeshLibraryShape(*patch.near_mesh_shape)) {
        return Result::fail("near_mesh_shape must be scene, rock or voronoi");
    }
    if (patch.near_mesh_distance &&
        !(std::isfinite(*patch.near_mesh_distance) && *patch.near_mesh_distance > 0.0f))
        return Result::fail("near_mesh_distance must be a finite distance > 0 m");
    if (patch.near_mesh_sources) {
        for (const auto& node : *patch.near_mesh_sources) {
            if (!g_ctx->scene.hasLiveSimulationObject(node))
                return Result::fail("near_mesh_sources: not a live scene object: " + node);
        }
    }

    Result found;
    auto* dom = findLiquidDomainDesc(domain_id_or_name, found);
    if (!dom) return found;
    const std::string resulting_source =
        patch.geometry_source ? *patch.geometry_source : dom->fluid_particle_geometry_source;
    const int resulting_mode = geometry_mode >= 0 ? geometry_mode : dom->fluid_particle_geometry_mode;
    // The bridge falls back to the icosphere for a missing node and says so
    // only in the panel. A script asking for scene_object must name one.
    if (resulting_mode == 1 && !g_ctx->scene.hasLiveSimulationObject(resulting_source))
        return Result::fail("geometry 'scene_object' needs geometry_source naming a live scene object");

    if (geometry_mode >= 0) dom->fluid_particle_geometry_mode = geometry_mode;
    if (patch.geometry_source) dom->fluid_particle_geometry_source = *patch.geometry_source;
    if (patch.subdivisions) dom->fluid_particle_subdivisions = *patch.subdivisions;
    if (patch.radius_factor) dom->fluid_particle_radius_factor = *patch.radius_factor;
    if (patch.size_multiplier) dom->fluid_particle_size_multiplier = *patch.size_multiplier;
    if (patch.virtual_grains) {
        dom->fluid_particle_visual_children = *patch.virtual_grains;
    }
    if (patch.grain_size_variation) {
        dom->fluid_particle_visual_size_variation = *patch.grain_size_variation;
    }
    if (patch.granular_physical_carriers) {
        dom->fluid_granular_physical_carriers =
            *patch.granular_physical_carriers;
    }
    if (patch.virtual_grain_budget) {
        dom->fluid_particle_visual_budget = *patch.virtual_grain_budget;
    }
    if (patch.near_mesh_enabled) dom->fluid_grain_mesh_near_enabled = *patch.near_mesh_enabled;
    if (patch.near_mesh_shape) dom->fluid_grain_mesh_near_shape = *patch.near_mesh_shape;
    if (patch.near_mesh_source_materials) {
        dom->fluid_grain_mesh_near_source_materials = *patch.near_mesh_source_materials;
    }
    if (patch.near_mesh_sources) dom->fluid_grain_mesh_near_sources = *patch.near_mesh_sources;
    if (patch.near_mesh_distance) dom->fluid_grain_mesh_near_distance = *patch.near_mesh_distance;
    if (patch.near_mesh_budget) dom->fluid_grain_mesh_near_budget = *patch.near_mesh_budget;

    // Same commit as the panel: the bridge rebuilds its source on the next
    // update from the current particles; no simulation reset.
    g_ctx->scene.requestSimulationTimelineRenderResync();
    g_ctx->renderer.resetCPUAccumulation();
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    ProjectManager::getInstance().markModified();
    g_ctx->start_render = true;
    return Result::success();
}

Result setFluidFog(const std::string& domain_id_or_name,
                   const FluidFogPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (patch.spread_voxels &&
        !(std::isfinite(*patch.spread_voxels) && *patch.spread_voxels >= 0.0f &&
          *patch.spread_voxels <= RayTrophiSim::Fluid::kFogSpreadMaxVoxels))
        return Result::fail("spread_voxels must be in [0, 6]");
    if (patch.erosion_strength &&
        !(std::isfinite(*patch.erosion_strength) && *patch.erosion_strength >= 0.0f &&
          *patch.erosion_strength <= 1.0f))
        return Result::fail("erosion_strength must be in [0, 1]");
    if (patch.erosion_size &&
        !(std::isfinite(*patch.erosion_size) &&
          *patch.erosion_size >= RayTrophiSim::Fluid::kFogErosionMinSize &&
          *patch.erosion_size <= RayTrophiSim::Fluid::kFogErosionMaxSize))
        return Result::fail("erosion_size must be in [0.001, 100] world units");
    if (patch.erosion_detail &&
        (*patch.erosion_detail < 1 ||
         *patch.erosion_detail > RayTrophiSim::Fluid::kFogErosionMaxDetail))
        return Result::fail("erosion_detail must be in [1, 6]");
    if (patch.erosion_depth &&
        !(std::isfinite(*patch.erosion_depth) && *patch.erosion_depth >= 0.0f &&
          *patch.erosion_depth <= RayTrophiSim::Fluid::kFogErosionMaxDepth))
        return Result::fail("erosion_depth must be in [0, 1] world units");
    if (patch.resolution_multiplier &&
        (*patch.resolution_multiplier < 1 ||
         *patch.resolution_multiplier > RayTrophiSim::Fluid::kFogMaxResolutionMultiplier))
        return Result::fail("resolution_multiplier must be in [1, 4]");
    Result found;
    auto* dom = findLiquidDomainDesc(domain_id_or_name, found);
    if (!dom) return found;
    if (patch.spread_voxels) dom->fluid_fog_spread_voxels = *patch.spread_voxels;
    if (patch.erosion_strength) dom->fluid_fog_erosion_strength = *patch.erosion_strength;
    if (patch.erosion_size) dom->fluid_fog_erosion_size = *patch.erosion_size;
    if (patch.erosion_detail) dom->fluid_fog_erosion_detail = *patch.erosion_detail;
    if (patch.erosion_seed) dom->fluid_fog_erosion_seed = *patch.erosion_seed;
    if (patch.erosion_depth) dom->fluid_fog_erosion_depth = *patch.erosion_depth;
    if (patch.resolution_multiplier)
        dom->fluid_fog_resolution_multiplier = *patch.resolution_multiplier;
    // The bridge only re-uploads a volume when asked; on a paused timeline
    // nothing else would.
    g_ctx->scene.requestSimulationTimelineRenderResync();
    g_ctx->renderer.resetCPUAccumulation();
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    g_ctx->start_render = true;
    return Result::success();
}

Result setFluidThermal(const std::string& domain_id_or_name,
                       const FluidThermalPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto finiteIn = [](const std::optional<float>& v, float lo, float hi) {
        return !v || (std::isfinite(*v) && *v >= lo && *v <= hi);
    };
    // Rejected, not clamped — same reasoning as setFluidSurfaceDetail.
    if (!finiteIn(patch.fog_autoconversion_kg_m3, 0.0f, 1000.0f))
        return Result::fail("fog_autoconversion_kg_m3 must be in [0, 1000] kg/m^3");
    if (!finiteIn(patch.fog_autoconversion_rate, 0.0f, 100.0f))
        return Result::fail("fog_autoconversion_rate must be in [0, 100] 1/s");
    if (!finiteIn(patch.fog_ceiling_kg_m3, 0.0f, 1000.0f))
        return Result::fail("fog_ceiling_kg_m3 must be in [0, 1000] kg/m^3");

    Result found;
    auto* dom = findLiquidDomainDesc(domain_id_or_name, found);
    if (!dom) return found;
    auto& p = dom->fluid_params;
    if (patch.enabled) p.thermal_liquid_enabled = *patch.enabled;
    if (patch.fog_autoconversion_kg_m3) p.fog_autoconversion_kg_m3 = *patch.fog_autoconversion_kg_m3;
    if (patch.fog_autoconversion_rate) p.fog_autoconversion_rate = *patch.fog_autoconversion_rate;
    if (patch.fog_ceiling_kg_m3) p.fog_ceiling_kg_m3 = *patch.fog_ceiling_kg_m3;
    // The freeze point, the near-freeze viscosity curve and conduction are the
    // substance's (substance.set); this switches the chain and sets its rates.
    p.sanitizeThermalLiquid();
    // Mirror onto the legacy editor object, as setFluidDomainParams does for
    // every rheology field, so the two authoring copies cannot drift.
    for (auto& fo : g_ctx->scene.fluid_objects) {
        if (fo.name != dom->name) continue;
        fo.params.thermal_liquid_enabled = p.thermal_liquid_enabled;
        fo.params.fog_autoconversion_kg_m3 = p.fog_autoconversion_kg_m3;
        fo.params.fog_autoconversion_rate = p.fog_autoconversion_rate;
        fo.params.fog_ceiling_kg_m3 = p.fog_ceiling_kg_m3;
    }
    return Result::success();
}

Result setFluidSplatMaterial(const std::string& domain_id_or_name,
                             const std::string& material_name) {
    return setFluidSplatMaterialImpl(domain_id_or_name, material_name);
}

Result getSurfaceWaterBudget(SurfaceWaterBudgetInfo& out) {
    if (!g_ctx) return notBound();
    out = SurfaceWaterBudgetInfo{};
    auto& runtime = scriptSimulationRuntime();
    runtime.requestMaterialStateFieldReadback();
    const auto& s = runtime.materialStateFieldStats();
    out.ran = s.water_budget_ran;
    out.stale = s.water_budget_stale;
    out.surface_water_kg = s.surface_water_kg;
    out.absorbed_kg = s.absorbed_kg;
    out.evaporated_kg = s.evaporated_kg;
    out.evaporation_latent_j = s.evaporation_latent_j;
    out.vapour_vented_kg = s.vapour_vented_kg;
    out.mean_kg_m2 = s.mean_surface_water_kg_m2;
    out.max_kg_m2 = s.max_surface_water_kg_m2;
    out.wet_elements = s.wet_elements;
    return Result::success();
}

namespace {
// Thermal fields msfIgnite created and has not yet removed.
std::vector<std::string> g_igniteFields;
} // namespace

// Remove every thermal field msfIgnite created and still tracks. The playtest
// snapshot only restores fields that existed at Play, so ignition fields born
// during play would otherwise survive Stop. Declared locally by its caller;
// not part of the public API surface.
void msfClearIgnitionFields() {
    for (const std::string& name : g_igniteFields) {
        removeForceField(name);
    }
    g_igniteFields.clear();
}

Result msfIgnite(const MsfIgniteRequest& request, MsfIgniteInfo& out) {
    if (!g_ctx) return notBound();
    auto& runtime = scriptSimulationRuntime();
    const auto& fields = runtime.materialStateFields();
    if (fields.empty()) {
        return Result::fail("no MSF domain in scene: no object carries a Material State Field "
                            "(a collider with a substance, inside a simulation domain)");
    }
    if (!(request.delta_kelvin > 0.0f) || !std::isfinite(request.delta_kelvin))
        return Result::fail("delta_kelvin must be a finite number > 0");
    if (!(request.duration_s > 0.0f) || !std::isfinite(request.duration_s))
        return Result::fail("duration_s must be a finite number > 0");
    if (!std::isfinite(request.radius) || request.radius < 0.0f)
        return Result::fail("radius must be a finite number >= 0");

    Vec3 position = request.position;
    float radius = request.radius;
    if (!request.entity.empty()) {
        // Object keys are collider source names; accept any letter case.
        auto lower = [](std::string text) {
            std::transform(text.begin(), text.end(), text.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return text;
        };
        const std::string wanted = lower(request.entity);
        const RayTrophiSim::MaterialStateField* found = nullptr;
        for (const auto& entry : fields) {
            if (entry.first == request.entity || lower(entry.first) == wanted) {
                found = &entry.second;
                break;
            }
        }
        if (!found) return Result::fail("no MSF field for object '" + request.entity +
                                        "' (msf.fields lists the objects that have one)");
        const std::size_t n = found->elementCount();
        if (n == 0) return Result::fail("the object's MSF field has no elements yet");
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (std::size_t e = 0; e < n; ++e) {
            for (int a = 0; a < 3; ++a) {
                const float v = found->centers[e * 4u + static_cast<std::size_t>(a)];
                lo[a] = std::min(lo[a], v);
                hi[a] = std::max(hi[a], v);
            }
        }
        position = Vec3(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]));
        if (!(radius > 0.0f)) {
            const float dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
            radius = std::max(0.05f, 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz) * 1.05f);
        }
    } else if (!request.has_position) {
        return Result::fail("msf.ignite needs a position or an entity");
    } else if (!(radius > 0.0f)) {
        return Result::fail("msf.ignite with a position needs radius > 0 "
                            "(ignition is a coverage condition: the source must overlap the surface)");
    }

    // The field is active over sim frames [start, end]; frames are the sim
    // world's fixed steps, the same clock the snapshot rebuilds against.
    const auto context = g_ctx->scene.getSimulationWorld().makeContext(0.0f, 0, 1);
    const int frame = context.frame;
    const float fixed_dt = context.fixed_dt > 0.0f ? context.fixed_dt : (1.0f / 60.0f);
    const int span = std::max(2, static_cast<int>(std::ceil(request.duration_s / fixed_dt)));

    // Sweep fields that already ran out (or whose frame lies in the future:
    // the sim was reset to an earlier time).
    for (auto it = g_igniteFields.begin(); it != g_igniteFields.end();) {
        ForceFieldInfo old;
        const Result lookup = getForceField(*it, old);
        if (!lookup.ok) { it = g_igniteFields.erase(it); continue; }
        const bool expired = old.end_frame >= 0.0f && static_cast<float>(frame) > old.end_frame + 2.0f;
        const bool future = static_cast<float>(frame) + 1.0f < old.start_frame;
        if ((expired || future) && removeForceField(*it).ok) {
            it = g_igniteFields.erase(it);
        } else {
            ++it;
        }
    }

    ForceFieldInfo info;
    Result created = createForceField("thermal", "MsfIgnite", info);
    if (!created.ok) return created;
    info.shape = "sphere";
    info.falloff = "smooth";
    info.position = position;
    info.falloff_radius = radius;
    info.inner_radius = 0.5f * radius;
    info.thermal_delta_kelvin = request.delta_kelvin;
    info.thermal_rate_per_s = 8.0f;
    info.start_frame = static_cast<float>(frame);
    info.end_frame = static_cast<float>(frame + span);
    const std::string name = info.name;
    Result updated = updateForceField(name, info);
    if (!updated.ok) {
        removeForceField(name);
        return updated;
    }
    g_igniteFields.push_back(name);
    out = MsfIgniteInfo{};
    out.field_name = name;
    out.position = position;
    out.radius = radius;
    out.start_frame = frame;
    out.end_frame = frame + span;
    out.fields_in_scene = static_cast<int>(fields.size());
    return Result::success();
}

Result listMaterialFields(std::vector<MaterialFieldInfo>& out_fields) {
    if (!g_ctx) return notBound();
    out_fields.clear();
    auto& runtime = scriptSimulationRuntime();
    // Integrity/mass-loss live on the device during simulation. Request the
    // next scheduler step's readback before exposing the current host snapshot;
    // repeated script polling then observes a coherent completed generation
    // instead of reading the creation-time all-ones integrity forever.
    runtime.requestMaterialStateFieldReadback();
    const auto& fields = runtime.materialStateFields();
    out_fields.reserve(fields.size());
    for (const auto& entry : fields) {
        const auto& field = entry.second;
        MaterialFieldInfo info;
        info.object_key = field.object_key;
        info.substance = field.substance_name;
        info.topology_generation = field.topology_generation;
        info.content_generation = field.mask_revision;
        info.element_count = static_cast<uint32_t>(field.elementCount());
        info.mask_resolution = field.mask_resolution;
        info.centers_dirty = field.centers_dirty;
        info.thermal_depth_m = field.thermal_depth_m;
        {
            double area = 0.0, water = 0.0;
            float saturation = 0.0f;
            const std::size_t n = field.elementCount();
            constexpr std::size_t kStride = RayTrophiSim::MaterialStateField::kStateStride;
            const bool host = field.state.size() >= n * kStride;
            const float capacity = std::max(
                RayTrophiSim::findSubstance(field.substance_name).water_capacity_kg_m2, 1e-6f);
            for (std::size_t e = 0; e < n; ++e) {
                const float a = std::max(0.0f, field.centers[e * 4u + 3u]);
                area += a;
                if (!host) continue;
                const float held = std::max(0.0f, field.state[e * kStride + 3u]);
                water += double(held) * a;
                saturation = std::max(saturation, held / capacity);
            }
            info.surface_area_m2 = static_cast<float>(area);
            info.surface_water_kg = water;
            info.max_water_saturation = saturation;
        }
        const auto integrity =
            RayTrophiSim::MaterialStateFieldSystem::summarizeIntegrity(field);
        if (integrity.valid) {
            info.mean_integrity = integrity.mean_integrity;
            info.minimum_integrity = integrity.minimum_integrity;
            info.mass_loss = integrity.total_mass_loss;
        }
        const auto budget =
            RayTrophiSim::MaterialStateFieldSystem::summarizeMassBudget(field);
        if (budget.valid) {
            info.initial_mass = budget.initial_mass;
            info.solid_mass = budget.solid_mass;
            info.pyrolyzed_mass = budget.pyrolyzed_mass;
            info.molten_reservoir_mass = budget.molten_reservoir_mass;
            info.transferred_mass = budget.transferred_mass;
            info.mass_conservation_error = budget.conservation_error;
            info.mass_budget_overflow = budget.budget_overflow_mass;
            info.mass_negative = budget.negative_mass;
            info.mass_invalid_elements = budget.invalid_elements;
        }
        {
            const std::size_t n = field.elementCount();
            const std::size_t stride = RayTrophiSim::MaterialStateField::kStateStride;
            if (n > 0 && field.state.size() >= n * stride) {
                const auto scale = runtime.materialTemperatureScale();
                double sum = 0.0;
                float lo = std::numeric_limits<float>::max();
                float hi = std::numeric_limits<float>::lowest();
                for (std::size_t e = 0; e < n; ++e) {
                    const float k = scale.toKelvin(field.state[e * stride]);
                    sum += k;
                    lo = std::min(lo, k);
                    hi = std::max(hi, k);
                }
                info.temperature_valid = true;
                info.temperature_fresh = field.host_state_fresh;
                info.mean_kelvin = static_cast<float>(sum / static_cast<double>(n));
                info.min_kelvin = lo;
                info.max_kelvin = hi;
            }
        }
        info.semantics = {
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::Temperature),
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::SurfaceWater),
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::FuelRemaining),
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::Char),
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::Melt),
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::MassLoss),
            RayTrophiSim::fieldSemanticName(RayTrophiSim::FieldSemantic::Integrity)
        };
        out_fields.push_back(std::move(info));
    }
    return Result::success();
}

Result getGasShaderSettings(const std::string& domain_id_or_name,
                            GasShaderSettings& out_settings) {
    Result error;
    auto* domain = findGasDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    const auto& gas_shader = RayTrophiSim::simulationDomainHasBothPhases(*domain)
        ? RayTrophiSim::Fluid::matterGasFogShader(*domain)
        : domain->shader;
    if (!gas_shader) {
        // Not an error: the render bridge creates the shader lazily on the
        // first sync. Report the defaults the domain's intent will produce.
        out_settings = GasShaderSettings{};
        // No shader yet: the domain's combustion intent is the only signal there
        // is, so it stands in for a preset that was never chosen.
        out_settings.preset = domain->fire_enabled ? "fire" : "smoke";
        return Result::success();
    }
    const auto& s = *gas_shader;
    // ★★★ Report the preset the SHADER was built from, not the combustion flag.
    // These are two different questions and the writer only ever touched the
    // first, so reading the second made a preset change look like a no-op.
    // `fire_enabled` remains the fallback for shaders that predate the field.
    out_settings.preset = !domain->shader_preset.empty()
        ? domain->shader_preset
        : (domain->fire_enabled ? "fire" : "smoke");
    out_settings.density_multiplier = s.density.multiplier;
    out_settings.density_cutoff = s.density.cutoff_threshold;
    out_settings.blackbody_intensity = s.emission.blackbody_intensity;
    out_settings.temperature_min = s.emission.temperature_min;
    out_settings.temperature_max = s.emission.temperature_max;
    out_settings.scattering_coefficient = s.scattering.coefficient;
    out_settings.absorption_coefficient = s.absorption.coefficient;
    out_settings.voxel_step_multiplier = s.quality.voxel_step_multiplier;
    out_settings.max_steps = s.quality.max_steps;
    out_settings.shadow_steps = s.quality.shadow_steps;
    out_settings.shadow_stride = s.quality.shadow_stride;
    out_settings.shadow_strength = s.quality.shadow_strength;
    out_settings.random_walk = s.scattering.random_walk;
    out_settings.random_walk_max_events = s.scattering.random_walk_max_events;
    out_settings.random_walk_exact_events = s.scattering.random_walk_exact_events;
    return Result::success();
}

// ★★★ A SHADER EDIT THAT ONLY RAISES g_gas_volumes_dirty IS A NO-OP ON THE
// IMAGE, and it is a no-op that reads back CORRECTLY — which is why it survived.
//
// MEASURED 2026-09-20 over IPC: gas.set_shader density_multiplier 3.47 -> 0.15,
// gas.get_shader returned 0.15, and the captured viewport was BYTE-IDENTICAL to
// the frame before the call. Forcing a redraw by an unrelated route then
// changed the image completely.
//
// Two separate omissions, and fixing either alone still leaves it broken:
//   1. g_gas_volumes_dirty drives updateBackendGasVolumes — the LEGACY gas path
//      — and never reaches the volume SSBO these shaders read. The packet only
//      republishes through syncVDBVolumesToGPU, which is what the panel calls.
//   2. Nothing asked for a frame, so even a correct packet would sit unseen
//      until some other interaction happened to repaint.
static void republishGasLookAndRepaint() {
    if (!g_ctx) return;
    g_gas_volumes_dirty = true;
    SceneUI::syncVDBVolumesToGPU(*g_ctx);
    g_ctx->renderer.resetCPUAccumulation();
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    g_ctx->start_render = true;
}

Result updateGasShaderSettings(const std::string& domain_id_or_name,
                               const GasShaderSettings& settings) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Result error;
    auto* domain = findGasDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    auto& gas_shader = RayTrophiSim::simulationDomainHasBothPhases(*domain)
        ? RayTrophiSim::Fluid::matterGasFogShader(*domain)
        : domain->shader;

    std::string preset = settings.preset;
    std::transform(preset.begin(), preset.end(), preset.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // ★★★ A PRESET IS A RECIPE, so switching to a different one must let its own
    // values stand. The usual caller reads the settings, edits one field and
    // writes the whole struct back — so on a preset CHANGE every numeric field
    // in `settings` still describes the OLD preset, and applying them would
    // install the fire recipe and immediately overwrite it with smoke's numbers.
    // The preset would be a label with no effect: measured 2026-08-17 through
    // rt.gas.set_shader, which reported success and changed nothing.
    //
    // So a change installs the recipe and returns. Setting a preset AND custom
    // values is two calls, which is also the honest description of what it is.
    const bool preset_changed =
        !preset.empty() && preset != domain->shader_preset;
    if (preset == "fire") {
        gas_shader = VolumeShader::createFirePreset();
        domain->shader_preset = "fire";
    } else if (preset == "smoke") {
        gas_shader = VolumeShader::createSmokePreset();
        domain->shader_preset = "smoke";
    } else if (!preset.empty()) {
        return Result::fail("unknown gas shader preset: " + settings.preset);
    } else if (!gas_shader) {
        gas_shader = domain->fire_enabled ? VolumeShader::createFirePreset()
                                          : VolumeShader::createSmokePreset();
        domain->shader_preset = domain->fire_enabled ? "fire" : "smoke";
    }
    if (preset_changed) {
        republishGasLookAndRepaint();
        return Result::success();
    }
    auto& s = *gas_shader;
    s.density.multiplier = std::max(0.0f, settings.density_multiplier);
    s.density.cutoff_threshold = std::max(0.0f, settings.density_cutoff);
    s.emission.blackbody_intensity = std::max(0.0f, settings.blackbody_intensity);
    // A zero-width or inverted range maps every temperature to the same colour,
    // which reads as "emission is broken". Keep the pair ordered and separated.
    s.emission.temperature_min = std::max(0.0f, settings.temperature_min);
    s.emission.temperature_max =
        std::max(s.emission.temperature_min + 1.0f, settings.temperature_max);
    s.scattering.coefficient = std::max(0.0f, settings.scattering_coefficient);
    s.absorption.coefficient = std::max(0.0f, settings.absorption_coefficient);
    // Same clamps the panel applies, so a scripted value and a dragged slider
    // cannot produce different states.
    s.quality.voxel_step_multiplier =
        std::max(0.1f, std::min(8.0f, settings.voxel_step_multiplier));
    s.quality.adaptive_stepping = true;
    s.quality.max_steps = std::max(16, std::min(1024, settings.max_steps));
    s.quality.shadow_steps = std::max(0, std::min(48, settings.shadow_steps));
    s.quality.shadow_stride = std::max(1, std::min(16, settings.shadow_stride));
    s.quality.shadow_strength = std::max(0.0f, std::min(1.0f, settings.shadow_strength));
    s.scattering.random_walk = settings.random_walk;
    s.scattering.random_walk_max_events =
        std::max(8, std::min(512, settings.random_walk_max_events));
    s.scattering.random_walk_exact_events =
        std::max(1, std::min(512, settings.random_walk_exact_events));
    republishGasLookAndRepaint();
    return Result::success();
}

namespace {
// Any grid domain, gas or liquid, by the same name resolution as fluid.get.
RayTrophiSim::SimulationGridDomainDesc* findAnyDomainDesc(
    const std::string& domain_id_or_name, Result& out_error) {
    if (!g_ctx) { out_error = notBound(); return nullptr; }
    FluidDomainInfo info;
    Result found = getFluidDomain(domain_id_or_name, info);
    if (!found.ok) { out_error = found; return nullptr; }
    auto& domains = g_ctx->scene.ensureParticleSimulationSystem().gridDomains();
    auto it = std::find_if(domains.begin(), domains.end(),
        [&info](const auto& d) { return d.name == info.name; });
    if (it == domains.end()) {
        out_error = Result::fail("domain not found: " + domain_id_or_name);
        return nullptr;
    }
    out_error = Result::success();
    return &(*it);
}
} // namespace

Result setFluidMaxResolution(const std::string& domain_id_or_name, int max_auto_resolution) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (max_auto_resolution < 32) return Result::fail("max_auto_resolution must be >= 32");
    Result error;
    auto* domain = findAnyDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    const int previous = domain->max_auto_resolution;
    domain->max_auto_resolution = max_auto_resolution;
    if (max_auto_resolution != previous) {
        // Same rule as the panel: raising keeps the voxel and adds cells,
        // lowering re-derives a coarser voxel, so the grid always spans the
        // whole domain instead of a corner.
        domain->quality_profile = RayTrophiSim::SimulationDomainQualityProfile::Custom;
        domain->preserve_voxel_size_on_resize = max_auto_resolution > previous;
    }
    invalidateScriptSimulation();
    return Result::success();
}

Result getDomainEnvironment(const std::string& domain_id_or_name, DomainEnvironmentInfo& out) {
    Result error;
    auto* domain = findAnyDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    const auto& world = g_ctx->scene.ensureParticleSimulationSystem().worldThermal();
    out = DomainEnvironmentInfo{};
    out.override_enabled = domain->thermal_override_enabled;
    out.ambient_kelvin = domain->thermal_ambient_kelvin;
    out.oxygen = domain->thermal_oxygen;
    out.world_ambient_kelvin = world.ambientKelvin();  // effective (climate if inheriting)
    out.world_oxygen = world.oxygen_availability;
    // The same rule the solvers use, not a re-derivation of it.
    out.effective_ambient_kelvin = RayTrophiSim::fluidDomainAmbientKelvin(*domain, world);
    out.effective_oxygen = domain->thermal_override_enabled ? domain->thermal_oxygen
                                                           : world.oxygen_availability;
    return Result::success();
}

Result setDomainEnvironment(const std::string& domain_id_or_name,
                            std::optional<bool> override_enabled,
                            std::optional<float> ambient_kelvin,
                            std::optional<float> oxygen) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (ambient_kelvin && !(*ambient_kelvin >= 0.0f && *ambient_kelvin <= 3000.0f))
        return Result::fail("ambient_kelvin must be in [0, 3000]");
    Result error;
    auto* domain = findAnyDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    if (override_enabled) domain->thermal_override_enabled = *override_enabled;
    if (ambient_kelvin) domain->thermal_ambient_kelvin = *ambient_kelvin;
    if (oxygen) domain->thermal_oxygen = std::clamp(*oxygen, 0.0f, 1.0f);
    g_ctx->start_render = true;
    return Result::success();
}

namespace {
void readFogShader(const VolumeShader& s, FluidFogShaderSettings& out) {
    out.density_multiplier = s.density.multiplier;
    out.density_cutoff = s.density.cutoff_threshold;
    out.scattering_coefficient = s.scattering.coefficient;
    out.scattering_color = s.scattering.color;
    out.anisotropy = s.scattering.anisotropy;
    out.anisotropy_back = s.scattering.anisotropy_back;
    out.lobe_mix = s.scattering.lobe_mix;
    out.multi_scatter = s.scattering.multi_scatter;
    out.absorption_coefficient = s.absorption.coefficient;
    out.absorption_color = s.absorption.color;
    out.voxel_step_multiplier = s.quality.voxel_step_multiplier;
    out.max_steps = s.quality.max_steps;
    out.shadow_steps = s.quality.shadow_steps;
    out.shadow_stride = s.quality.shadow_stride;
    out.shadow_strength = s.quality.shadow_strength;
    out.random_walk = s.scattering.random_walk;
    out.random_walk_max_events = s.scattering.random_walk_max_events;
    out.random_walk_exact_events = s.scattering.random_walk_exact_events;
}
Vec3 clampColor(const Vec3& c) {
    return Vec3(std::max(0.0f, std::min(1.0f, c.x)),
                std::max(0.0f, std::min(1.0f, c.y)),
                std::max(0.0f, std::min(1.0f, c.z)));
}
} // namespace

Result getFluidFogShaderSettings(const std::string& domain_id_or_name,
                                 FluidFogShaderSettings& out_settings) {
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    if (RayTrophiSim::simulationDomainHasBothPhases(*domain)) {
        return Result::fail("Matter Fog uses independent volume.get_material/set_material targets");
    }
    out_settings = FluidFogShaderSettings{};
    out_settings.created = static_cast<bool>(domain->fluid_fog_shader);
    // Before the first fog draw there is no shader; report the recipe the sync
    // will install rather than the struct defaults, which could drift from it.
    const auto shader = domain->fluid_fog_shader
        ? domain->fluid_fog_shader
        : RayTrophiSim::Fluid::makeLiquidFogShader();
    readFogShader(*shader, out_settings);
    return Result::success();
}

Result updateFluidFogShaderSettings(const std::string& domain_id_or_name,
                                    const FluidFogShaderSettings& settings) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    if (RayTrophiSim::simulationDomainHasBothPhases(*domain)) {
        return Result::fail("Matter Fog uses independent volume.get_material/set_material targets");
    }
    if (!domain->fluid_fog_shader)
        domain->fluid_fog_shader = RayTrophiSim::Fluid::makeLiquidFogShader();
    // Edited IN PLACE: the fog VDB volume holds this same shared_ptr
    // (syncDomainFogVolume -> setShader), so the republish below reaches it
    // without waiting for the next simulation frame.
    auto& s = *domain->fluid_fog_shader;
    s.density.multiplier = std::max(0.0f, settings.density_multiplier);
    s.density.cutoff_threshold = std::max(0.0f, settings.density_cutoff);
    s.scattering.coefficient = std::max(0.0f, settings.scattering_coefficient);
    s.scattering.color = clampColor(settings.scattering_color);
    s.scattering.anisotropy = std::max(-0.99f, std::min(0.99f, settings.anisotropy));
    // Same ranges as the volume shader panel (scene_ui.cpp).
    s.scattering.anisotropy_back = std::max(-0.99f, std::min(0.0f, settings.anisotropy_back));
    s.scattering.lobe_mix = std::max(0.0f, std::min(1.0f, settings.lobe_mix));
    s.scattering.multi_scatter = std::max(0.0f, std::min(1.0f, settings.multi_scatter));
    s.absorption.coefficient = std::max(0.0f, settings.absorption_coefficient);
    s.absorption.color = clampColor(settings.absorption_color);
    // Same clamps as updateGasShaderSettings / the panel.
    s.quality.voxel_step_multiplier =
        std::max(0.1f, std::min(8.0f, settings.voxel_step_multiplier));
    s.quality.max_steps = std::max(16, std::min(1024, settings.max_steps));
    s.quality.shadow_steps = std::max(0, std::min(48, settings.shadow_steps));
    s.quality.shadow_stride = std::max(1, std::min(16, settings.shadow_stride));
    s.quality.shadow_strength = std::max(0.0f, std::min(1.0f, settings.shadow_strength));
    s.scattering.random_walk = settings.random_walk;
    s.scattering.random_walk_max_events =
        std::max(8, std::min(512, settings.random_walk_max_events));
    s.scattering.random_walk_exact_events =
        std::max(1, std::min(512, settings.random_walk_exact_events));
    republishGasLookAndRepaint();
    return Result::success();
}

Result setFluidLabelRoutes(const std::string& domain_id_or_name,
                           const std::vector<std::pair<std::string, std::string>>& routes,
                           bool reset_defaults) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    // Validate everything first so a typo cannot leave half a table applied.
    auto next = reset_defaults ? RayTrophiSim::Fluid::defaultLabelRoutes()
                               : domain->fluid_label_routes;
    for (const auto& kv : routes) {
        if (!RayTrophiSim::Fluid::setLabelRouteByName(next, kv.first, kv.second))
            return Result::fail("unknown label or route: " + kv.first + " -> " + kv.second +
                                " (labels: unknown body spray foam bubble mist frozen; "
                                "routes: follow sdf splat fog hidden; unknown may only follow)");
    }
    domain->fluid_label_routes = next;
    // Same path the panel's representation combo takes: the surface, splat and
    // fog gathers all re-read the plan on the current frame.
    g_ctx->scene.requestSimulationTimelineRenderResync();
    g_ctx->start_render = true;
    return Result::success();
}

Result setFluidMaxParticles(const std::string& domain_id_or_name, uint64_t max_particles) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    // No ceiling: the budget is the user's. Memory and the GPU paths report
    // their own limits when a step cannot run.
    domain->fluid_max_particles = static_cast<std::size_t>(std::max<uint64_t>(max_particles, 1u));
    invalidateScriptSimulation();
    return Result::success();
}

Result setFluidPressureSolver(const std::string& domain_id_or_name, const int* iterations,
                              const float* relative_residual, const bool* grid_scaled) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (iterations && *iterations < 1) return Result::fail("pressure_iterations must be >= 1");
    if (relative_residual && !(*relative_residual > 0.0f))
        return Result::fail("pressure_relative_residual must be > 0");
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    // No ceiling on the cap: the solve stops at the tolerance, and the budget
    // of time is the user's.
    if (iterations) domain->fluid_params.pressure_iterations = *iterations;
    if (relative_residual) domain->fluid_params.pressure_relative_residual = *relative_residual;
    if (grid_scaled) domain->fluid_params.pressure_iterations_grid_scaled = *grid_scaled;
    invalidateScriptSimulation();
    return Result::success();
}

namespace {
const RayTrophiSim::SimulationGridDomainState* liveStateFor(
        const RayTrophiSim::SimulationGridDomainDesc& desc) {
    auto& sys = g_ctx->scene.ensureParticleSimulationSystem();
    const auto& domains = sys.gridDomains();
    const auto& states = sys.gridDomainStates();
    for (std::size_t i = 0; i < domains.size() && i < states.size(); ++i) {
        if (&domains[i] == &desc) return states[i].valid ? &states[i] : nullptr;
    }
    return nullptr;
}

// Generation and dynamics: the foam particles they produce are simulated,
// cached state. Render fields are excluded on purpose (repaint only).
bool whitewaterSimulationDiffers(const RayTrophiSim::Fluid::FoamParams& a,
                                 const RayTrophiSim::Fluid::FoamParams& b) {
    return a.enabled != b.enabled ||
        a.trapped_air_rate != b.trapped_air_rate || a.wave_crest_rate != b.wave_crest_rate ||
        a.ta_min != b.ta_min || a.ta_max != b.ta_max || a.wc_min != b.wc_min ||
        a.wc_max != b.wc_max || a.ke_min != b.ke_min || a.ke_max != b.ke_max ||
        a.crest_cos != b.crest_cos || a.neighbor_radius_voxels != b.neighbor_radius_voxels ||
        a.spray_max_neighbors != b.spray_max_neighbors ||
        a.bubble_min_neighbors != b.bubble_min_neighbors ||
        a.lifetime != b.lifetime || a.buoyancy != b.buoyancy ||
        a.fluid_drag != b.fluid_drag || a.spray_drag != b.spray_drag ||
        a.spawn_jitter_voxels != b.spawn_jitter_voxels || a.max_foam != b.max_foam;
}
} // namespace

// getFluidStateDigest lives in RtApiFluidParticles.cpp.

Result getFluidWhitewater(const std::string& domain_id_or_name,
                          RayTrophiSim::Fluid::FoamParams& params,
                          WhitewaterStats& stats) {
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    params = domain->fluid_foam_params;
    stats = WhitewaterStats{};
    const auto* state = liveStateFor(*domain);
    const RayTrophiSim::Fluid::FluidViewPlan plan = RayTrophiSim::Fluid::resolveFluidViews(
        *domain, state ? RayTrophiSim::Fluid::cachedDistinctViewKeys(
                             state->particles, state->version)
                       : std::vector<RayTrophiSim::Fluid::FluidViewKey>{});
    using RayTrophiSim::Fluid::FoamType;
    auto viewName = [&plan](FoamType t) {
        return std::string(RayTrophiSim::Fluid::fluidViewName(
            plan.viewForWhitewater(static_cast<uint8_t>(t))));
    };
    stats.spray_view = viewName(FoamType::Spray);
    stats.foam_view = viewName(FoamType::Foam);
    stats.bubble_view = viewName(FoamType::Bubble);
    if (state) {
        const auto& fs = state->foam_stats;
        stats.live = true;
        const auto c = RayTrophiSim::Fluid::countWhitewaterPerView(plan, state->foam.type);
        stats.in_sdf = c.surface;
        stats.in_splat = c.splat;
        stats.in_fog = c.fog;
        stats.hidden = c.hidden;
        stats.alive = state->foam.size();
        stats.spray = fs.spray;
        stats.foam = fs.foam;
        stats.bubble = fs.bubble;
        stats.spawned = fs.spawned;
        stats.gen_ms = fs.gen_ms;
        stats.advect_ms = fs.advect_ms;
        stats.crit_on_gpu = fs.crit_on_gpu;
        stats.neigh_on_gpu = fs.neigh_on_gpu;
        stats.inputs_current = fs.inputs_current;
        stats.overflow_fallback = fs.overflow_fallback;
        stats.bin_cells = fs.bin_cells;
        stats.bin_bytes = fs.bin_bytes;
        stats.input_ms = fs.crit_gpu_ms;
    }
    return Result::success();
}

Result setFluidWhitewater(const std::string& domain_id_or_name,
                          const RayTrophiSim::Fluid::FoamParams& p) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    if (p.trapped_air_rate < 0.0f || p.wave_crest_rate < 0.0f)
        return Result::fail("generation rates must be >= 0");
    if (!(p.ta_min < p.ta_max) || !(p.wc_min < p.wc_max) || !(p.ke_min < p.ke_max))
        return Result::fail("each potential range needs min < max (ta, wc, ke)");
    if (p.crest_cos < -1.0f || p.crest_cos > 1.0f)
        return Result::fail("crest_cos must be in [-1, 1]");
    if (p.neighbor_radius_voxels < 0.5f || p.neighbor_radius_voxels > 4.0f)
        return Result::fail("neighbor_radius_voxels must be in [0.5, 4]");
    if (p.spray_max_neighbors < 0 || p.bubble_min_neighbors <= p.spray_max_neighbors)
        return Result::fail("need 0 <= spray_max_neighbors < bubble_min_neighbors");
    if (!(p.lifetime > 0.0f)) return Result::fail("lifetime must be > 0");
    if (p.buoyancy < 0.0f || p.fluid_drag < 0.0f || p.spray_drag < 0.0f ||
        p.spawn_jitter_voxels < 0.0f)
        return Result::fail("buoyancy, drags and spawn jitter must be >= 0");
    if (p.max_foam > 10000000u) return Result::fail("max_foam must be <= 10,000,000");
    if (p.volume_opacity < 0.0f || p.volume_density < 0.0f ||
        p.volume_bubble_strength < 0.0f || p.volume_spray_strength < 0.0f)
        return Result::fail("volume_* values must be >= 0");

    auto next = p;
    next.volume_color = clampColor(p.volume_color);
    const bool resimulate = whitewaterSimulationDiffers(domain->fluid_foam_params, next);
    domain->fluid_foam_params = next;
    if (resimulate) {
        invalidateScriptSimulation();
    } else {
        // Render-only: the medium / sphere look.
        g_gas_volumes_dirty = true;
        g_ctx->scene.requestSimulationTimelineRenderResync();
    }
    g_ctx->start_render = true;
    return Result::success();
}

Result getFluidSurfaceInterior(const std::string& domain_id_or_name,
                               FluidSurfaceInteriorSettings& out) {
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    out = FluidSurfaceInteriorSettings{};
    out.tint_active = domain->fluid_surface_material_id < 0;
    out.created = static_cast<bool>(domain->shader);
    if (!domain->shader) return Result::success();  // struct defaults = the sync's SDF recipe
    const auto& s = *domain->shader;
    out.absorption_color = s.absorption.color;
    out.absorption_coefficient = s.absorption.coefficient;
    out.refraction_tint = s.scattering.color;
    return Result::success();
}

Result setFluidSurfaceInterior(const std::string& domain_id_or_name,
                               std::optional<Vec3> absorption_color,
                               std::optional<float> absorption_coefficient,
                               std::optional<Vec3> refraction_tint) {
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Result error;
    auto* domain = findLiquidDomainDesc(domain_id_or_name, error);
    if (!domain) return error;
    if (!domain->shader)
        return Result::fail("the surface shader does not exist yet; it is created on the "
                            "domain's first surface draw");
    auto& s = *domain->shader;
    if (absorption_color) s.absorption.color = clampColor(*absorption_color);
    if (absorption_coefficient) s.absorption.coefficient = std::max(0.0f, *absorption_coefficient);
    if (refraction_tint) s.scattering.color = clampColor(*refraction_tint);
    // Shared by pointer with the surface volume; republish the volume table so
    // the paused frame repaints (the panel does the same).
    g_ctx->scene.refreshFluidSurfaceMaterial();
    republishGasLookAndRepaint();
    return Result::success();
}

Result createFluidDomain(const std::string& name, Vec3 domain_min, Vec3 domain_max,
                         float voxel_size, const std::string& type, rtapi::FluidDomainInfo& out_info) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    std::string domain_name = name.empty() ? "Fluid" : name;
    std::string dom_type = type;
    std::transform(dom_type.begin(), dom_type.end(), dom_type.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    const bool is_gas = (dom_type == "gas" || dom_type == "smoke" || dom_type == "fire");
    const bool is_matter = (dom_type == "matter" || dom_type == "unified");
    const bool is_fluid = (dom_type == "fluid" || dom_type == "liquid");
    if (!is_gas && !is_matter && !is_fluid) {
        return Result::fail("unknown domain type '" + type +
                            "'; expected fluid, gas, or matter");
    }
    const auto domain_type = is_matter
        ? RayTrophiSim::SimulationDomainType::Matter
        : (is_gas ? RayTrophiSim::SimulationDomainType::LegacyGas
                  : RayTrophiSim::SimulationDomainType::LegacyFluid);

    // 1. Ensure high-level Physics UI Panel domain descriptor exists
    auto& p_sys = g_ctx->scene.ensureParticleSimulationSystem();
    auto& domains = p_sys.gridDomains();
    RayTrophiSim::SimulationGridDomainDesc* grid_dom = nullptr;
    for (auto& d : domains) {
        if (d.name == domain_name) { grid_dom = &d; break; }
    }
    if (!grid_dom) {
        RayTrophiSim::SimulationGridDomainDesc desc;
        desc.name = domain_name;
        desc.type = domain_type;
        // Both gas and liquid start on the same backend as panel-created
        // domains: Vulkan compute when the device supports it, CUDA only when
        // Vulkan compute is missing, CPU when neither is usable.
        desc.backend = RayTrophiSim::defaultSimulationDomainBackend();
        desc.boundary_mode = is_gas
            ? RayTrophiSim::SimulationGridDomainBoundaryMode::Open
            : RayTrophiSim::SimulationGridDomainBoundaryMode::Closed;
        desc.bounds_min = domain_min;
        desc.bounds_max = domain_max;
        if (voxel_size > 0.001f) desc.voxel_size = voxel_size;
        desc.enabled = true;
        g_ctx->scene.addSimulationGridDomain(desc);
        // addSimulationGridDomain may reallocate the descriptor vector; resolve
        // the pointer again so the returned API state reports the real backend.
        for (auto& d : p_sys.gridDomains()) {
            if (d.name == domain_name) { grid_dom = &d; break; }
        }
    } else {
        grid_dom->type = domain_type;
        grid_dom->boundary_mode = is_gas
            ? RayTrophiSim::SimulationGridDomainBoundaryMode::Open
            : RayTrophiSim::SimulationGridDomainBoundaryMode::Closed;
        grid_dom->bounds_min = domain_min;
        grid_dom->bounds_max = domain_max;
        if (voxel_size > 0.001f) grid_dom->voxel_size = voxel_size;
    }

    if (grid_dom) {
        RayTrophiSim::canonicalizeMatterDomain(*grid_dom, p_sys.flowSources(),
            static_cast<int>(grid_dom - p_sys.gridDomains().data()));
    }

    // ★ A GAS domain gets NO legacy FluidObject.
    //
    // FluidObject is the pre-grid-domain APIC LIQUID container (particles, seed
    // box, level set). Creating one for gas left a ghost that nothing simulated
    // but that syncFluidRenderVolumes still walked EVERY FRAME: it built a
    // density volume from the ghost's grid, found it empty, and called
    // destroyFluidRenderVolume — which unconditionally raises g_geometry_dirty +
    // g_vulkan_rebuild_pending. That is a full TLAS rebuild per frame, and it is
    // exactly why a scripted gas domain churned while a panel-created one (grid
    // domain only) did not. The grid domain is the authority; getFluidDomain
    // resolves gas domains from it directly.
    if (is_gas) {
        if (!grid_dom) return Result::fail("failed to create gas domain: " + domain_name);
        out_info.id = 0;
        out_info.name = grid_dom->name;
        fillDomainPhases(*grid_dom, out_info);
        out_info.domain_min = grid_dom->bounds_min;
        out_info.domain_max = grid_dom->bounds_max;
        out_info.voxel_size = grid_dom->voxel_size;
        out_info.particle_count = 0;
        out_info.render_mode = "volume";
        out_info.boundary =
            (grid_dom->boundary_mode == RayTrophiSim::SimulationGridDomainBoundaryMode::Open) ? "open" :
            (grid_dom->boundary_mode == RayTrophiSim::SimulationGridDomainBoundaryMode::Periodic) ? "periodic" : "closed";
        out_info.default_substance.clear();
        out_info.backend =
            (grid_dom->backend == RayTrophiSim::SimulationDomainBackend::GPU_Compute) ? "gpu" :
            (grid_dom->backend == RayTrophiSim::SimulationDomainBackend::GPU_Vulkan) ? "vulkan" :
            (grid_dom->backend == RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB) ? "cpu_sparse" : "cpu";
        out_info.enabled = grid_dom->enabled;
        out_info.visible = true;
        return Result::success();
    }

    // 2. Ensure low-level FluidObject exists (liquid domains only)
    auto existing = g_ctx->scene.findFluidObjectByName(domain_name);
    RayTrophiSim::Fluid::FluidObject* obj = existing;
    if (!obj) {
        obj = g_ctx->scene.addFluidObject(domain_name);
    }
    if (!obj) return Result::fail("failed to create fluid domain: " + domain_name);

    obj->params.boundary = is_gas ? RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Open : RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Closed;
    obj->domain_min = domain_min;
    obj->domain_max = domain_max;
    if (voxel_size > 0.001f) obj->voxel_size = voxel_size;
    obj->grid_dirty = true;
    obj->ensureGrid();

    out_info.id = obj->id;
    out_info.name = obj->name;
    fillDomainPhases(*grid_dom, out_info);
    out_info.domain_min = obj->domain_min;
    out_info.domain_max = obj->domain_max;
    out_info.voxel_size = obj->voxel_size;
    out_info.particle_count = obj->particles.size();
    out_info.render_mode = fluidRenderModeName(obj->render_mode);
    out_info.boundary = (obj->params.boundary == RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Open) ? "open" :
                        (obj->params.boundary == RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Periodic) ? "periodic" : "closed";
    fillFluidRheology(obj->params, out_info);
    // ★★★ THE GRID DESCRIPTOR IS THE LIVE APIC AUTHORITY, and getFluidDomain
    // has always said so (see the same override there). This listing did not,
    // so it reported the legacy editor mirror for every rheology field.
    //
    // Measured divergence on a real scene: fluid.list_domains said
    // granular_enabled = true while fluid.get said false for the SAME domain,
    // with every other granular field agreeing. The solver reads the grid
    // descriptor, so the listing was the one lying — and it is the surface a
    // script reaches for first when it asks "which domains are granular?".
    // Filtering on it would pick a domain the solver is not running as granular
    // at all, and nothing would report an error.
    if (grid_dom) {
        out_info.render_mode = fluidRenderModeName(grid_dom->fluid_render_mode);
        out_info.boundary =
            (grid_dom->fluid_params.boundary == RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Open) ? "open" :
            (grid_dom->fluid_params.boundary == RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Periodic) ? "periodic" : "closed";
        fillFluidRheology(grid_dom->fluid_params, out_info);
    }
    out_info.backend = (grid_dom && grid_dom->backend == RayTrophiSim::SimulationDomainBackend::GPU_Compute) ? "gpu" :
                       (grid_dom && grid_dom->backend == RayTrophiSim::SimulationDomainBackend::GPU_Vulkan) ? "vulkan" :
                       (grid_dom && grid_dom->backend == RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB) ? "cpu_sparse" : "cpu";
    out_info.enabled = obj->enabled;
    out_info.visible = obj->visible;
    return Result::success();
}

Result getFluidDomain(const std::string& domain_id_or_name, rtapi::FluidDomainInfo& out_info) {
    if (!g_ctx) return notBound();

    RayTrophiSim::Fluid::FluidObject* obj = nullptr;
    try {
        size_t idx = 0;
        uint32_t id = static_cast<uint32_t>(std::stoul(domain_id_or_name, &idx));
        if (idx == domain_id_or_name.size()) {
            for (auto& fo : g_ctx->scene.fluid_objects) {
                if (fo.id == id) { obj = &fo; break; }
            }
        }
    } catch (...) {}

    if (!obj) obj = g_ctx->scene.findFluidObjectByName(domain_id_or_name);
    if (!obj) {
        // ★★★★★ THE DEAD TWIN. This branch is labelled "gas domains own no
        // FluidObject", but what it actually tests is "no FluidObject carries
        // this NAME" — and a GRID-BASED FLUID domain satisfies that too. So a
        // live fluid domain with 30,000 particles fell in here and was answered
        // from a bare descriptor: particle_count hardcoded to 0, preset forced
        // to "custom", every granular field left at its struct default.
        //
        // ★★★ It returns no error. It returns a PLAUSIBLE domain that reads
        // "granular disabled, nothing simulated", while fluid.list_domains
        // reports the same domain at the same instant as granular_enabled=true
        // with 30,000 particles. Measured 2026-08-16 over IPC.
        //
        // ★★ That false reading is what produced the diagnosis "the thermal
        // chain is off on this domain" — the chain was fine, the INSTRUMENT was
        // lying. This is the QA read path agents drive the app through, so a
        // silent wrong answer here costs a whole debugging round.
        //
        // ★ Same class as "a default is not a measurement": absence of a
        // FluidObject was silently converted into "I measured zero particles".
        // The cure is to answer from the same authority list_domains uses — the
        // grid domains of EVERY particle system, preferring one with a stepped
        // state — and to leave live_state false when there is genuinely no
        // measurement to report.
        RayTrophiSim::SimulationGridDomainDesc* gd = nullptr;
        RayTrophiSim::ParticleSimulationSystem* gd_sys = nullptr;
        std::size_t gd_index = 0u;
        auto considerNamed = [&](RayTrophiSim::ParticleSimulationSystem& sys) {
            const auto& domains = sys.gridDomains();
            const auto& states = sys.gridDomainStates();
            for (std::size_t i = 0; i < domains.size(); ++i) {
                if (domains[i].name != domain_id_or_name) continue;
                const bool live = i < states.size() && states[i].valid;
                if (gd && !live) continue;          // keep the better candidate
                gd = const_cast<RayTrophiSim::SimulationGridDomainDesc*>(&domains[i]);
                gd_sys = &sys;
                gd_index = i;
                if (live) return true;              // cannot do better
            }
            return false;
        };
        for (auto& system : g_ctx->scene.particle_systems) {
            if (!system.runtime) continue;
            if (considerNamed(*system.runtime)) break;
        }
        if (!gd) considerNamed(g_ctx->scene.ensureParticleSimulationSystem());
        if (!gd) return Result::fail("fluid domain not found: " + domain_id_or_name);

        out_info = FluidDomainInfo{};
        out_info.id = 0;
        out_info.name = gd->name;
        fillDomainPhases(*gd, out_info);
        out_info.domain_min = gd->bounds_min;
        out_info.domain_max = gd->bounds_max;
        out_info.voxel_size = gd->voxel_size;
        out_info.particle_count = 0;
        out_info.render_mode = fluidRenderModeName(gd->fluid_render_mode);
        out_info.boundary =
            (gd->boundary_mode == RayTrophiSim::SimulationGridDomainBoundaryMode::Open) ? "open" :
            (gd->boundary_mode == RayTrophiSim::SimulationGridDomainBoundaryMode::Periodic) ? "periodic" : "closed";
        out_info.backend =
            (gd->backend == RayTrophiSim::SimulationDomainBackend::GPU_Compute) ? "gpu" :
            (gd->backend == RayTrophiSim::SimulationDomainBackend::GPU_Vulkan) ? "vulkan" :
            (gd->backend == RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB) ? "cpu_sparse" : "cpu";
        out_info.enabled = gd->enabled;
        out_info.visible = true;
        // The real parameters, not struct defaults: preset, rheology and every
        // granular dial come from the descriptor the solver is actually running.
        fillFluidRheology(gd->fluid_params, out_info);
        fillFluidSurfaceMaterial(*gd, out_info);
        fillFluidSurfaceDetail(*gd, findFluidSurfaceStats(gd_sys, gd_index), out_info);
        {
            const RayTrophiSim::SimulationGridDomainState* st = nullptr;
            if (gd_sys && gd_index < gd_sys->gridDomainStates().size() &&
                gd_sys->gridDomainStates()[gd_index].valid)
                st = &gd_sys->gridDomainStates()[gd_index];
            fillFluidViews(*gd, gd_sys, gd_index, st, out_info);
        }
        if (gd_sys) {
            out_info.thermal_ambient_kelvin = RayTrophiSim::fluidDomainAmbientKelvin(
                *gd, gd_sys->worldThermal());
            const auto& states = gd_sys->gridDomainStates();
            if (gd_index < states.size() && states[gd_index].valid) {
                out_info.particle_count = states[gd_index].particles.size();
                out_info.live_state = true;  // only now is the count a measurement
                fillFluidMaterialCoords(states[gd_index], out_info);
                const auto inventory_result = fillFluidDensityStats(states[gd_index], out_info);
                if (!inventory_result.ok) {
                    return inventory_result;
                }
                fillFluidSolidPhase(states[gd_index], out_info);
            }
        }
        finalizeFluidRenderProxyStats(*gd, out_info);
        return Result::success();
    }

    // ★ Search EVERY particle system, not just the active one. fluid.list_domains
    // already walks them all, and resolving the same domain name through two
    // different scopes is how the two calls came to disagree (9963 vs 0) about
    // the same domain at the same instant. Sim APIs are otherwise locked to the
    // active system on purpose; a read-only lookup must not inherit that limit,
    // because the answer it falls back to is indistinguishable from a real zero.
    // ★★ Prefer the system that actually HAS a stepped state for this name, not
    // simply the first system that carries the name.
    //
    // Searching every system (rather than only the active one) was needed
    // because fluid.get and fluid.list_domains disagreed — 9963 vs 0 — about the
    // same domain at the same instant. But "first match wins" then picked up a
    // stale same-named descriptor from an inactive system, which reported
    // granular_enabled=false while the panel showed the granular solver plainly
    // running. Trading one wrong answer for a different wrong answer.
    //
    // A descriptor with a live state is the only one that can answer a question
    // about the simulation, so that is the one to return. The nameless fallback
    // below still resolves authored parameters for a domain that has never been
    // stepped — but live_state stays false there, which is the caller's signal
    // that no measurement was taken.
    RayTrophiSim::SimulationGridDomainDesc* grid_dom = nullptr;
    RayTrophiSim::ParticleSimulationSystem* owning_sys = nullptr;
    std::size_t grid_index = 0u;
    auto consider = [&](RayTrophiSim::ParticleSimulationSystem& sys) {
        const auto& domains = sys.gridDomains();
        const auto& states = sys.gridDomainStates();
        for (std::size_t i = 0; i < domains.size(); ++i) {
            if (domains[i].name != obj->name) continue;
            const bool live = i < states.size() && states[i].valid;
            if (grid_dom && !live) continue;   // keep the better candidate
            grid_dom = const_cast<RayTrophiSim::SimulationGridDomainDesc*>(&domains[i]);
            owning_sys = &sys;
            grid_index = i;
            if (live) return true;             // cannot do better than a live one
        }
        return false;
    };
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!system.runtime) continue;
        if (consider(*system.runtime)) break;
    }
    if (!grid_dom) consider(g_ctx->scene.ensureParticleSimulationSystem());

    out_info.id = obj->id;
    out_info.name = obj->name;
    if (grid_dom) {
        fillDomainPhases(*grid_dom, out_info);
    } else {
        out_info.type = "fluid";
        out_info.phases = {"liquid"};
    }
    out_info.domain_min = obj->domain_min;
    out_info.domain_max = obj->domain_max;
    out_info.voxel_size = obj->voxel_size;
    out_info.particle_count = obj->particles.size();
    out_info.render_mode = fluidRenderModeName(obj->render_mode);
    out_info.boundary = (obj->params.boundary == RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Open) ? "open" :
                        (obj->params.boundary == RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Periodic) ? "periodic" : "closed";
    fillFluidRheology(obj->params, out_info);
    out_info.surface_offset_voxels = obj->level_set_params.surface_offset_voxels;
    out_info.backend = (grid_dom && grid_dom->backend == RayTrophiSim::SimulationDomainBackend::GPU_Compute) ? "gpu" :
                       (grid_dom && grid_dom->backend == RayTrophiSim::SimulationDomainBackend::GPU_Vulkan) ? "vulkan" :
                       (grid_dom && grid_dom->backend == RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB) ? "cpu_sparse" : "cpu";
    out_info.enabled = obj->enabled;
    out_info.visible = obj->visible;
    // The grid descriptor is the live APIC authority. Automatic molten
    // transfer may specialize an empty domain without mutating the legacy
    // editor mirror, so report those live values when available.
    if (grid_dom) {
        out_info.render_mode = fluidRenderModeName(grid_dom->fluid_render_mode);
        fillFluidRheology(grid_dom->fluid_params, out_info);
        fillFluidSurfaceMaterial(*grid_dom, out_info);
        fillFluidSurfaceDetail(*grid_dom, findFluidSurfaceStats(owning_sys, grid_index), out_info);
        {
            const RayTrophiSim::SimulationGridDomainState* st = nullptr;
            if (owning_sys && grid_index < owning_sys->gridDomainStates().size() &&
                owning_sys->gridDomainStates()[grid_index].valid)
                st = &owning_sys->gridDomainStates()[grid_index];
            fillFluidViews(*grid_dom, owning_sys, grid_index, st, out_info);
        }
        out_info.thermal_ambient_kelvin = RayTrophiSim::fluidDomainAmbientKelvin(
            *grid_dom, owning_sys->worldThermal());
        const auto& states = owning_sys->gridDomainStates();
        // Index comes from the search above, not from pointer arithmetic: the
        // candidate may have been picked in an earlier system than the one this
        // pointer now belongs to, and `&d - data()` would then index the wrong
        // state array without any sign that it had.
        const std::size_t index = grid_index;
        if (index < states.size() && states[index].valid) {
            out_info.particle_count = states[index].particles.size();
            out_info.live_state = true;   // only now is the count a measurement
            fillFluidMaterialCoords(states[index], out_info);
            const auto inventory_result = fillFluidDensityStats(states[index], out_info);
            if (!inventory_result.ok) {
                return inventory_result;
            }
            fillFluidSolidPhase(states[index], out_info);
        }
        finalizeFluidRenderProxyStats(*grid_dom, out_info);
    }
    return Result::success();
}

Result listFluidDomains(std::vector<rtapi::FluidDomainInfo>& out_domains) {
    if (!g_ctx) return notBound();
    out_domains.clear();

    // The grid-domain list is the authority for BOTH types (a gas domain owns no
    // FluidObject at all). Walk every particle system, not just the active one —
    // presets and imported scenes can leave a second system behind, and a domain
    // the caller cannot see is a domain it cannot delete.
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!system.runtime) continue;
        for (const auto& d : system.runtime->gridDomains()) {
            FluidDomainInfo info;
            info.name = d.name;
            fillDomainPhases(d, info);
            info.domain_min = d.bounds_min;
            info.domain_max = d.bounds_max;
            info.voxel_size = d.voxel_size;
            info.boundary =
                (d.boundary_mode == RayTrophiSim::SimulationGridDomainBoundaryMode::Open) ? "open" :
                (d.boundary_mode == RayTrophiSim::SimulationGridDomainBoundaryMode::Periodic) ? "periodic" : "closed";
            info.backend =
                (d.backend == RayTrophiSim::SimulationDomainBackend::GPU_Compute) ? "gpu" :
                (d.backend == RayTrophiSim::SimulationDomainBackend::GPU_Vulkan) ? "vulkan" :
                (d.backend == RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB) ? "cpu_sparse" : "cpu";
            info.enabled = d.enabled;
            info.visible = true;
            info.render_mode = "volume";
            info.default_substance.clear();
            info.particle_count = 0;
            fillFluidSurfaceMaterial(d, info);
            // Liquid domains additionally carry a legacy FluidObject; take the
            // id/editor visibility from it. Live particles and rheology remain
            // grid-domain authoritative: the mirror intentionally owns no
            // independently stepped particle copy.
            if (RayTrophiSim::simulationDomainHasLiquid(d)) {
                if (auto* obj = g_ctx->scene.findFluidObjectByName(d.name)) {
                    info.id = obj->id;
                    info.visible = obj->visible;
                }
                info.render_mode = fluidRenderModeName(d.fluid_render_mode);
                fillFluidRheology(d.fluid_params, info);
            }

            // Same authoritative diagnostics fluid.get reports. Keep this
            // after the legacy metadata block so particle_count can never be
            // overwritten by the deliberately empty FluidObject mirror.
            {
                const auto& all = system.runtime->gridDomains();
                const auto& states = system.runtime->gridDomainStates();
                const std::size_t index = static_cast<std::size_t>(&d - all.data());
                if (RayTrophiSim::simulationDomainHasLiquid(d)) {
                    fillFluidSurfaceDetail(d, index < system.domain_sdf_stats.size()
                                                  ? &system.domain_sdf_stats[index] : nullptr,
                                           info);
                    info.thermal_ambient_kelvin = RayTrophiSim::fluidDomainAmbientKelvin(
                        d, system.runtime->worldThermal());
                }
                fillFluidViews(d, system.runtime.get(), index,
                               (index < states.size() && states[index].valid)
                                   ? &states[index] : nullptr,
                               info);
                if (index < states.size() && states[index].valid) {
                    info.particle_count = states[index].particles.size();
                    info.live_state = true;   // only now is the count a measurement
                    fillFluidMaterialCoords(states[index], info);
                    const auto inventory_result = fillFluidDensityStats(states[index], info);
                    if (!inventory_result.ok) {
                        return inventory_result;
                    }
                    fillFluidSolidPhase(states[index], info);
                }
            }
            finalizeFluidRenderProxyStats(d, info);
            out_domains.push_back(std::move(info));
        }
    }
    return Result::success();
}

Result removeFluidDomain(const std::string& domain_id_or_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    rtapi::FluidDomainInfo info;
    if (!getFluidDomain(domain_id_or_name, info).ok) {
        return Result::fail("fluid domain not found: " + domain_id_or_name);
    }

    bool grid_removed = false;
    for (std::size_t si = 0; si < g_ctx->scene.particle_systems.size() && !grid_removed; ++si) {
        auto& system = g_ctx->scene.particle_systems[si];
        if (!system.runtime) continue;
        const auto& domains = system.runtime->gridDomains();
        for (std::size_t di = 0; di < domains.size(); ++di) {
            if (domains[di].name == info.name) {
                grid_removed = g_ctx->scene.removeSimulationGridDomain(si, di);
                break;
            }
        }
    }
    // Gas domains report id 0 because they own no FluidObject; do not hand that
    // to removeFluidObject, which would be a lookup for an unrelated object.
    const bool object_removed =
        (info.type == "gas") ? false : g_ctx->scene.removeFluidObject(info.id);
    if (!grid_removed && !object_removed)
        return Result::fail("failed to remove fluid domain: " + info.name);
    // ★★ The domain's scoped node graph goes with it. A graph outliving the
    // entity it names is the shape that let fracture UI state survive a scene
    // change: it keeps drawing, keeps accepting edits, and drives nothing.
    // Removed AFTER the domain is actually gone, so a failed removal above
    // cannot take the graph with it.
    g_ctx->scene.simulation_domain_graphs.erase(info.name);
    return Result::success();
}

Result seedFluidParticles(const std::string& domain_id_or_name,
                           const Vec3* in_seed_min, const Vec3* in_seed_max,
                           int particles_per_cell, bool replace, bool persistent,
                           float fill_level, float grain_saturation) {
    if (!g_ctx) return notBound();
    if (fill_level > 1.0f) return Result::fail("fill_level must be 0..1");
    if (grain_saturation > 1.0f) return Result::fail("grain_saturation must be 0..1");
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    rtapi::FluidDomainInfo info;
    if (!getFluidDomain(domain_id_or_name, info).ok) {
        return Result::fail("fluid domain not found: " + domain_id_or_name);
    }

    if (const auto seed_access = validateSingleRegionSeedRequest(info.name); !seed_access.ok) {
        return seed_access;
    }

    // Null region = "fill this tank": the bottom half of the domain, inset by a
    // voxel so the seed does not start inside the boundary cells. Derived from
    // the domain that was actually resolved above, so it is right for every
    // domain instead of for the one the old hardcoded box happened to fit.
    Vec3 seed_min, seed_max;
    if (fill_level >= 0.0f) {
        // Fill Domain derives its own footprint; the box only has to pass
        // the overlap check below.
        seed_min = info.domain_min;
        seed_max = info.domain_max;
    } else if (in_seed_min && in_seed_max) {
        seed_min = *in_seed_min;
        seed_max = *in_seed_max;
    } else {
        const float inset = info.voxel_size;
        seed_min = Vec3(info.domain_min.x + inset,
                        info.domain_min.y + inset,
                        info.domain_min.z + inset);
        seed_max = Vec3(info.domain_max.x - inset,
                        info.domain_min.y + 0.5f * (info.domain_max.y - info.domain_min.y),
                        info.domain_max.z - inset);
    }

    // ★★★ An empty overlap is a FAILED seed, not a quiet one.
    //
    // The region is clamped to the domain, which is right. But when the clamp
    // leaves nothing, this used to return success having created zero
    // particles - measured 2026-08-19 on three independent regions (above the
    // domain, below it, and starting exactly on the top face). For a caller
    // driving this from a script that is silent lost work: it seeds, steps,
    // measures nothing, and concludes the SOLVER is broken. The one thing that
    // would have told it otherwise was the return value of the call it already
    // made.
    //
    // Report the two boxes, not just the verdict: "outside the domain" sends
    // the reader looking at the wrong end when the real mistake is a domain
    // that is not where they think it is.
    const Vec3 lo = Vec3::min(seed_min, seed_max);
    const Vec3 hi = Vec3::max(seed_min, seed_max);
    const bool overlaps =
        lo.x < info.domain_max.x && hi.x > info.domain_min.x &&
        lo.y < info.domain_max.y && hi.y > info.domain_min.y &&
        lo.z < info.domain_max.z && hi.z > info.domain_min.z;
    if (!overlaps) {
        // ★★ The stream is imbued with the CLASSIC locale on purpose. Main.cpp
        // calls setlocale(LC_ALL, "Turkish") at startup, so the printf family
        // and any default-locale stream emit a decimal COMMA - measured here,
        // this message first came out as "region (-0,400 5,000 ...". A number
        // meant to be read by a script must not change shape with the UI
        // language.
        std::ostringstream msg;
        msg.imbue(std::locale::classic());
        msg.setf(std::ios::fixed);
        msg.precision(3);
        msg << "seed region does not overlap the domain, so it would create no "
               "particles: region (" << lo.x << " " << lo.y << " " << lo.z
            << ")-(" << hi.x << " " << hi.y << " " << hi.z
            << ") vs domain '" << info.name << "' ("
            << info.domain_min.x << " " << info.domain_min.y << " " << info.domain_min.z
            << ")-(" << info.domain_max.x << " " << info.domain_max.y << " "
            << info.domain_max.z << ")";
        return Result::fail(msg.str());
    }

    // `fluid.get` and every simulation authoring facade resolve against the
    // active particle system. Prefer that same runtime here; scanning the scene
    // from index zero first could seed a stale preset system carrying the same
    // domain name while get() honestly reported zero from the active one.
    const auto active_runtime = g_ctx->scene.getParticleSimulationSystem();
    bool grid_seeded = active_runtime &&
        active_runtime->seedFluidDomainParticles(
            info.name, seed_min, seed_max, particles_per_cell, replace,
            persistent, fill_level, grain_saturation);
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!grid_seeded && system.runtime &&
            system.runtime != active_runtime &&
            system.runtime->seedFluidDomainParticles(
                info.name, seed_min, seed_max, particles_per_cell, replace,
                persistent, fill_level, grain_saturation)) {
            grid_seeded = true;
            break;
        }
    }
    if (!grid_seeded) {
        return Result::fail("authoritative fluid grid domain not found: " + info.name);
    }

    // FluidObject is a legacy authoring/render mirror. It must never own a
    // second live copy of a grid-domain seed: SimulationWorld steps both
    // systems, so the duplicate ignored domain motion and appeared as a second
    // stream passing through the real granular block.
    for (auto& obj : g_ctx->scene.fluid_objects) {
        if (obj.name != info.name) continue;
        obj.seed_min = Vec3::min(seed_min, seed_max);
        obj.seed_max = Vec3::max(seed_min, seed_max);
        obj.seed_particles_per_cell = std::clamp(particles_per_cell, 1, 64);
        obj.replace_on_seed = replace;
        obj.pending_seed = false;
        obj.resetState();
        break;
    }

    // Seed is an executed initial-state action, not merely a descriptor edit.
    // Drop stale baked frames, then rebase the signature watcher on this live
    // result so its next UI tick does not interpret the new PPC/recipe fields
    // as another edit and reset a one-shot seed back to zero.
    invalidateScriptSimulation();
    g_ctx->scene.adoptSeedAsSimulationStart();
    return Result::success();
}

Result seedFluidParticlesFromMesh(const std::string& domain_id_or_name,
                                  const std::string& object_name,
                                  int particles_per_cell, bool replace,
                                  bool persistent, float grain_saturation) {
    if (!g_ctx) return notBound();
    if (grain_saturation > 1.0f) return Result::fail("grain_saturation must be 0..1");
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (object_name.empty()) return Result::fail("object is required");

    rtapi::FluidDomainInfo info;
    if (!getFluidDomain(domain_id_or_name, info).ok) {
        return Result::fail("fluid domain not found: " + domain_id_or_name);
    }
    if (const auto seed_access = validateSingleRegionSeedRequest(info.name); !seed_access.ok) {
        return seed_access;
    }
    const auto volume = g_ctx->scene.resolveMeshVolumeForSimulation(object_name);
    if (!volume) {
        return Result::fail("object not found or has no triangles: " + object_name);
    }
    const Vec3 lo = volume->boundsMin();
    const Vec3 hi = volume->boundsMax();
    const bool overlaps =
        lo.x < info.domain_max.x && hi.x > info.domain_min.x &&
        lo.y < info.domain_max.y && hi.y > info.domain_min.y &&
        lo.z < info.domain_max.z && hi.z > info.domain_min.z;
    if (!overlaps) {
        std::ostringstream msg;
        msg.imbue(std::locale::classic());
        msg.setf(std::ios::fixed);
        msg.precision(3);
        msg << "object '" << object_name << "' (" << lo.x << " " << lo.y << " " << lo.z
            << ")-(" << hi.x << " " << hi.y << " " << hi.z << ") does not overlap domain '"
            << info.name << "'";
        return Result::fail(msg.str());
    }

    const auto active_runtime = g_ctx->scene.getParticleSimulationSystem();
    bool seeded = active_runtime &&
        active_runtime->seedFluidDomainFromMesh(info.name, object_name,
            particles_per_cell, replace, persistent, grain_saturation);
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!seeded && system.runtime && system.runtime != active_runtime &&
            system.runtime->seedFluidDomainFromMesh(info.name, object_name,
                particles_per_cell, replace, persistent, grain_saturation)) {
            seeded = true;
            break;
        }
    }
    if (!seeded) {
        return Result::fail("authoritative fluid grid domain not found: " + info.name);
    }
    invalidateScriptSimulation();
    g_ctx->scene.adoptSeedAsSimulationStart();
    // ★ The seed ran synchronously; an inside-less mesh emitted nothing and
    // says why. Report it as a failure, not as a quiet success with zero.
    rtapi::FluidDomainInfo after;
    if (getFluidDomain(info.name, after).ok && !after.seed_error.empty()) {
        return Result::fail(after.seed_error);
    }
    return Result::success();
}

Result clearFluidParticles(const std::string& domain_id_or_name,
                           bool clear_seed_recipe) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    rtapi::FluidDomainInfo info;
    if (!getFluidDomain(domain_id_or_name, info).ok) {
        return Result::fail("fluid domain not found: " + domain_id_or_name);
    }

    const auto active_runtime = g_ctx->scene.getParticleSimulationSystem();
    bool grid_cleared = active_runtime &&
        active_runtime->clearFluidDomainParticles(info.name,
                                                  clear_seed_recipe);
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!grid_cleared && system.runtime &&
            system.runtime != active_runtime &&
            system.runtime->clearFluidDomainParticles(info.name,
                                                       clear_seed_recipe)) {
            grid_cleared = true;
            break;
        }
    }

    bool mirror_cleared = false;
    for (auto& obj : g_ctx->scene.fluid_objects) {
        if (obj.name == info.name) {
            obj.pending_seed = false;
            obj.resetState();
            mirror_cleared = true;
            break;
        }
    }
    if (!grid_cleared && !mirror_cleared)
        return Result::fail("fluid domain not found: " + info.name);
    invalidateScriptSimulation();
    g_ctx->scene.preserveScriptSimulationPreview();
    return Result::success();
}

Result settleFluidDomain(const std::string& domain_id_or_name, const bool* on_seed,
                         const int* max_steps, const float* displacement_m, bool request) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (max_steps && *max_steps < 1) return Result::fail("max_steps must be >= 1");
    if (displacement_m && !(*displacement_m >= 0.0f)) return Result::fail("displacement_m must be >= 0");

    rtapi::FluidDomainInfo info;
    if (!getFluidDomain(domain_id_or_name, info).ok) {
        return Result::fail("fluid domain not found: " + domain_id_or_name);
    }
    // No invalidation: the request acts on the live particles (a bed poured
    // by sources); the settings are hashed with the domain like any other.
    const auto active_runtime = g_ctx->scene.getParticleSimulationSystem();
    bool done = active_runtime &&
        active_runtime->configureFluidDomainSettle(info.name, on_seed, max_steps,
                                                   displacement_m, request);
    for (auto& system : g_ctx->scene.particle_systems) {
        if (done) break;
        if (system.runtime && system.runtime != active_runtime &&
            system.runtime->configureFluidDomainSettle(info.name, on_seed, max_steps,
                                                       displacement_m, request)) {
            done = true;
        }
    }
    if (!done) return Result::fail("authoritative fluid grid domain not found: " + info.name);
    return Result::success();
}

namespace {
RayTrophiSim::SimulationGridDomainBoundaryMode parseGridBoundary(std::string b) {
    std::transform(b.begin(), b.end(), b.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    return b == "open"
        ? RayTrophiSim::SimulationGridDomainBoundaryMode::Open
        : (b == "periodic" ? RayTrophiSim::SimulationGridDomainBoundaryMode::Periodic
                            : RayTrophiSim::SimulationGridDomainBoundaryMode::Closed);
}

RayTrophiSim::SimulationDomainBackend parseDomainBackend(std::string dev) {
    std::transform(dev.begin(), dev.end(), dev.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    if (dev == "gpu" || dev == "gpu_compute" || dev == "cuda" || dev == "compute") {
        return RayTrophiSim::SimulationDomainBackend::GPU_Compute;
    }
    if (dev == "vulkan" || dev == "gpu_vulkan") {
        return RayTrophiSim::SimulationDomainBackend::GPU_Vulkan;
    }
    if (dev == "cpu_sparse" || dev == "sparse" || dev == "vdb") {
        return RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB;
    }
    return RayTrophiSim::SimulationDomainBackend::CPU_Dense;
}
} // namespace

Result updateFluidDomain(const std::string& domain_id_or_name,
                         const Vec3* domain_min, const Vec3* domain_max,
                         const float* voxel_size, const std::string* render_mode,
                         const std::string* backend, const std::string* boundary,
                         const std::string* default_substance,
                         const int* viscosity_sweeps,
                         const float* viscosity_wall_slip,
                         const std::string* surface_material,
                         const float* surface_offset_voxels,
                         const float* pore_amount,
                         const float* pore_scale,
                         const float* pore_detail,
                         const int* coord_space,
                         const int* uvw_refresh_period,
                         const bool* solid_phase,
                         const float* solid_phase_fill,
                         const bool* enabled, const bool* visible,
                         const int* granular_max_solver_substeps) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
#ifdef RT_NO_OPENVDB
    if (backend && parseDomainBackend(*backend) == RayTrophiSim::SimulationDomainBackend::CPU_SparseVDB) {
        return Result::fail(OpenVdbUnavailable::report());
    }
#endif
    if (surface_offset_voxels &&
        (!std::isfinite(*surface_offset_voxels) ||
         *surface_offset_voxels < -0.75f || *surface_offset_voxels > 1.25f)) {
        return Result::fail("surface_offset_voxels must be finite and in [-0.75, 1.25]");
    }

    rtapi::FluidDomainInfo info;
    if (!getFluidDomain(domain_id_or_name, info).ok) {
        return Result::fail("fluid domain not found: " + domain_id_or_name);
    }

    RayTrophiSim::Fluid::FluidObject* obj = nullptr;
    for (auto& fo : g_ctx->scene.fluid_objects) {
        if (fo.id == info.id) { obj = &fo; break; }
    }

    auto& p_sys_upd = g_ctx->scene.ensureParticleSimulationSystem();
    RayTrophiSim::SimulationGridDomainDesc* grid_dom = nullptr;
    for (auto& d : p_sys_upd.gridDomains()) {
        if (d.name == info.name) { grid_dom = &d; break; }
    }
    if (!obj && !grid_dom) return Result::fail("fluid domain not found");
    const RayTrophiSim::SubstanceProfile* chosen_substance = nullptr;
    if (default_substance) {
        chosen_substance = RayTrophiSim::tryFindSubstance(*default_substance);
        if (!chosen_substance) {
            return Result::fail("unknown substance: " + *default_substance +
                                " (substance.list names every one; derive to customize)");
        }
    }
    // A grain domain cannot be moved off what the grain solver needs; checked
    // before any field is written so a rejected call changes nothing.
    if (grid_dom && (backend || boundary || solid_phase) &&
        RayTrophiSim::Fluid::matterGrainsInUse(scriptSimulationRuntime(), *grid_dom)) {
        auto candidate = *grid_dom;
        if (backend) candidate.backend = parseDomainBackend(*backend);
        if (boundary) candidate.boundary_mode = parseGridBoundary(*boundary);
        if (solid_phase) candidate.fluid_solid_phase_enabled = *solid_phase;
        // ★ The blockers directly, not validateMatterGrainDomain: that one
        // passes whenever grain.enabled is false, and enabled is DERIVED at the
        // first step. A domain whose substances only WANT grains (after reset,
        // before stepping) could be moved to CPU / an open boundary unchecked
        // (H1 readiness arm, 2026-10-19).
        std::string error;
        for (const auto& blocker : RayTrophiSim::Fluid::matterGrainBlockers(candidate)) {
            error += (error.empty() ? "" : " ") + blocker.message;
        }
        if (!error.empty()) {
            return Result::fail("grains are enabled: " + error);
        }
    }

    if (obj) {
        if (domain_min) { obj->domain_min = *domain_min; obj->grid_dirty = true; }
        if (domain_max) { obj->domain_max = *domain_max; obj->grid_dirty = true; }
        if (voxel_size && *voxel_size > 0.001f) {
            obj->voxel_size = *voxel_size;
            obj->grid_dirty = true;
        }
    }
    if (grid_dom) {
        if (domain_min) grid_dom->bounds_min = *domain_min;
        if (domain_max) grid_dom->bounds_max = *domain_max;
        if (voxel_size && *voxel_size > 0.001f) grid_dom->voxel_size = *voxel_size;
    }

    if (render_mode) {
        std::string rm = *render_mode;
        std::transform(rm.begin(), rm.end(), rm.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        // ★★★ UNKNOWN VALUES ARE REJECTED, NOT FOLDED INTO 'volume'. Every
        // unrecognised string used to land on Volume — which is not a valid
        // liquid mode and is normalised to the isosurface downstream. So
        // render_mode="splat" (an entirely reasonable guess) silently produced
        // the SURFACE: the opposite of the request, with no error, and the
        // script's own read-back agreeing with the mistake.
        //
        // ★★ The two aliases exist because this project already has two words
        // for these two things: a substance's `representation` says
        // "splat"/"sdf" and a domain's render_mode says "particles"/"surface".
        // One vocabulary for one question — the panel confusion the user
        // reported starts here, in the API that taught the two names.
        RayTrophiSim::Fluid::FluidRenderMode grid_mode;
        if (rm == "surface" || rm == "sdf") {
            grid_mode = RayTrophiSim::Fluid::FluidRenderMode::SurfaceSDF;
        } else if (rm == "virtual_particles" || rm == "virtual" ||
                   rm == "adaptive") {
            // Retired, and refused rather than aliased: for liquids it drew
            // exactly what 'particles' draws, and quietly answering an old
            // script with a different mode is how a request's meaning drifts.
            return Result::fail(
                "render_mode '" + *render_mode + "' was removed. It rendered "
                "liquids identically to 'particles'; use 'particles' (alias "
                "'splat') or 'surface' (alias 'sdf').");
        } else if (rm == "particles" || rm == "splat") {
            grid_mode = RayTrophiSim::Fluid::FluidRenderMode::Particles;
        } else if (rm == "fog" || rm == "volume_fog" || rm == "volume") {
            // A liquid gets the fog mode it asked for. 'volume' on a liquid
            // used to be accepted and then silently normalised to the
            // isosurface -- the request and the picture disagreed. A gas
            // domain keeps the plain Volume value (its route ignores it).
            const bool liquid = obj ||
                (grid_dom && RayTrophiSim::simulationDomainHasLiquid(*grid_dom));
            grid_mode = liquid ? RayTrophiSim::Fluid::FluidRenderMode::VolumeFog
                               : RayTrophiSim::Fluid::FluidRenderMode::Volume;
        } else {
            return Result::fail(
                "render_mode '" + *render_mode + "' is not a render mode. "
                "Use 'particles' (alias 'splat'), 'surface' (alias 'sdf'), "
                "or 'fog' (aliases 'volume_fog', 'volume').");
        }
        if (grid_dom) grid_dom->fluid_render_mode = grid_mode;
        if (obj) {
            obj->render_mode = grid_mode;
        }
        // Same request the panel combo makes. Without it a paused timeline never
        // re-runs the volume route, so the raster viewport keeps drawing the
        // PREVIOUS representation (Rendered re-syncs on its own and hides this).
        g_ctx->scene.requestSimulationTimelineRenderResync();
        g_ctx->start_render = true;
    }

    // ★ The material goes to BOTH representations. The grid domain descriptor
    // is what the solver steps; the FluidObject is the authoring-side copy.
    // Writing only one meant a script got success() and no change.
    // Choosing a substance writes its solver hints once (editable afterwards)
    // and resolves its physics now, so a read straight after this call already
    // shows what the next step will run.
    if (chosen_substance) {
        const auto choose = [&](RayTrophiSim::Fluid::APICSolverParams& p, float voxel) {
            p.default_substance = chosen_substance->name;
            RayTrophiSim::Fluid::applySubstanceSolverHints(p, *chosen_substance);
            // These are now the chosen substance's hints. Should the domain hold
            // only another liquid's parcels, the next step re-copies THAT
            // liquid's hints (adoptParcelLiquidSubstance sees a change).
            p.liquid_physics_substance = chosen_substance->name;
            std::string error;
            RayTrophiSim::Fluid::resolveDomainSubstancePhysics(p, voxel,
                scriptSimulationRuntime().worldThermal().scale(), error);
        };
        if (obj) choose(obj->params, obj->voxel_size);
        if (grid_dom) {
            choose(grid_dom->fluid_params, grid_dom->voxel_size);
            // The descriptor's combustion switches follow the chemistry, as the
            // removed Chemistry Preset combo did: a fuel must expose a
            // flammable surface.
            const auto& chemistry = grid_dom->fluid_params.fuel_profile;
            grid_dom->fluid_flammable = chemistry.flammable;
            grid_dom->fluid_ignition_temperature = chemistry.flash_temperature;
            grid_dom->fluid_evaporation_rate = chemistry.vaporization_rate;
        }
        invalidateScriptSimulation();
    }

    if (boundary) {
        std::string b = *boundary;
        std::transform(b.begin(), b.end(), b.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        if (grid_dom) grid_dom->boundary_mode = parseGridBoundary(b);
        if (obj) {
            if (b == "open") obj->params.boundary = RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Open;
            else if (b == "periodic") obj->params.boundary = RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Periodic;
            else obj->params.boundary = RayTrophiSim::Fluid::APICSolverParams::BoundaryMode::Closed;
        }
    }

    // Numerical settings only. Viscosity and the granular skeleton belong to
    // the substance (substance.set); the domain resolves them every step.
    if (viscosity_sweeps) {
        const int sweeps = std::clamp(*viscosity_sweeps, 1, 64);
        if (obj)      obj->params.viscosity_sweeps = sweeps;
        if (grid_dom) grid_dom->fluid_params.viscosity_sweeps = sweeps;
    }
    if (viscosity_wall_slip) {
        const float w = std::clamp(*viscosity_wall_slip, 0.0f, 1.0f);
        if (obj)      obj->params.viscosity_wall_slip = w;
        if (grid_dom) grid_dom->fluid_params.viscosity_wall_slip = w;
    }
    if (granular_max_solver_substeps) {
        const int substeps = std::clamp(*granular_max_solver_substeps, 1, 64);
        if (obj)      obj->params.granular_max_solver_substeps = substeps;
        if (grid_dom) grid_dom->fluid_params.granular_max_solver_substeps = substeps;
    }

    if (backend) {
        if (grid_dom) grid_dom->backend = parseDomainBackend(*backend);
    }

    if (surface_material && grid_dom) {
        if (surface_material->empty()) {
            grid_dom->fluid_surface_material_id = -1;
        } else {
            auto& mm = MaterialManager::getInstance();
            const auto& mats = mm.getAllMaterials();
            int found = -1;
            for (std::size_t mi = 0; mi < mats.size(); ++mi) {
                if (mats[mi] && mats[mi]->materialName == *surface_material) {
                    found = static_cast<int>(mi);
                    break;
                }
            }
            // Fail loudly. A missing material silently left as the built-in
            // dielectric would look like "the material had no effect", which is
            // exactly the report nobody can act on.
            if (found < 0) {
                return Result::fail("material not found: " + *surface_material);
            }
            grid_dom->fluid_surface_material_id = found;
        }
        g_ctx->scene.refreshFluidSurfaceMaterial();
    }

    // Canonical geometric fullness. Apply to both authoring representations so
    // switching between the legacy FluidObject and the live grid domain cannot
    // resurrect an older silhouette. This deliberately does not mark rheology
    // Custom: it is reconstruction state, not material physics.
    if (surface_offset_voxels) {
        if (obj) obj->level_set_params.surface_offset_voxels = *surface_offset_voxels;
        if (grid_dom) grid_dom->fluid_level_set_params.surface_offset_voxels = *surface_offset_voxels;

        // scene_data hashes the level-set parameters, so the next bridge update
        // rebuilds the field without a simulation reset. Clear both progressive
        // accumulators or the new silhouette would be averaged with the old one.
        g_ctx->renderer.resetCPUAccumulation();
        if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
        g_ctx->start_render = true;
    }

    // Procedural porosity. Clamped the same way the GPU packer clamps, so a
    // scripted value and a panel value cannot mean different things.
    if (grid_dom && pore_amount) {
        grid_dom->fluid_surface_pore_amount = (std::max)(0.0f, *pore_amount);
    }
    if (grid_dom && pore_scale) {
        grid_dom->fluid_surface_pore_scale = (std::max)(1e-4f, *pore_scale);
    }
    if (grid_dom && pore_detail) {
        grid_dom->fluid_surface_pore_detail =
            (std::max)(0.0f, (std::min)(1.0f, *pore_detail));
    }
    if (grid_dom && coord_space) {
        // Clamped rather than rejected. The shader clamps too, so a stray value
        // could never corrupt anything — but accepting it silently at one layer
        // and snapping it at another means fluid.get reports a number the render
        // does not use. Snap here, once, so the read-back is the truth.
        grid_dom->fluid_surface_coord_space =
            (std::max)(0, (std::min)(2, *coord_space));
    }
    if (grid_dom && solid_phase) {
        grid_dom->fluid_solid_phase_enabled = *solid_phase;
    }
    if (grid_dom && solid_phase_fill) {
        // ★ REJECTED, not clamped, outside a sane band. This dial decides
        // whether matter blocks flow at all; silently snapping 0 to 0.01 would
        // let a script believe it had disabled blocking while the solid kept
        // walling the domain off.
        if (*solid_phase_fill < 0.01f || *solid_phase_fill > 4.0f)
            return Result::fail("solid_phase_fill must be in [0.01, 4.0] (fraction of the seed density)");
        grid_dom->fluid_solid_phase_fill = *solid_phase_fill;
    }
    if (grid_dom && uvw_refresh_period) {
        // Same snap-here rule as coord_space. Below 2 there is no second half to
        // stagger against, so both generations would reset on the same step and
        // collapse into one — the stretch cure would report as on and do
        // nothing, which is the failure mode worth spending a clamp on.
        grid_dom->fluid_params.uvw_refresh_period =
            (std::max)(2, (std::min)(20000, *uvw_refresh_period));
    }
    // ★ PUSH AND RESET. Writing the descriptor is not the same as changing the
    // render: these values live in the volume table, and until
    // refreshFluidSurfaceMaterial copies them onto the render volume (and sets
    // g_gas_volumes_dirty) the shader is still reading the old ones.
    //
    // Clearing the accumulator matters just as much and is easier to miss. A
    // converged image is an AVERAGE over past samples; without a reset the new
    // value only dilutes into it, so a script that sets a knob and renders
    // immediately captures mostly the OLD look. That failure is worst exactly
    // where it is least visible — an automated visual test, which converges
    // longer than a human would wait and therefore hides the change best.
    //
    // Only when something actually changed: an unconditional reset here would
    // let any fluid.set_param call (a viscosity tweak, an enable toggle) throw
    // away a converging render.
    if (grid_dom && (pore_amount || pore_scale || pore_detail || coord_space ||
                     uvw_refresh_period)) {
        g_ctx->scene.refreshFluidSurfaceMaterial();
        g_ctx->renderer.resetCPUAccumulation();
        if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
        g_ctx->start_render = true;
    }

    if (obj && enabled) obj->enabled = *enabled;
    if (obj && visible) obj->visible = *visible;
    if (grid_dom && enabled) grid_dom->enabled = *enabled;

    if (obj) obj->ensureGrid();
    return Result::success();
}

Result setFluidSubstanceMaterial(const std::string& domain_id_or_name,
                                 const std::string& substance,
                                 const std::string& material_name,
                                 const std::string* representation,
                                 const float* kinematic_viscosity,
                                 const float* miscibility,
                                 const std::string* phase) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (substance.empty())
        return Result::fail("substance name is required");

    Result found;
    // ★ The LIQUID lookup. This used findGasDomainDesc ("same lookup the gas
    // settings use"), which rejects every non-gas domain — and substances only
    // exist in liquid domains, so on a fluid domain this call could only ever
    // answer "gas domain not found". Found by reading, 2026-09-25; the check
    // list carries the non-mutating probe that confirms it on a live build.
    RayTrophiSim::SimulationGridDomainDesc* dom =
        findLiquidDomainDesc(domain_id_or_name, found);
    if (!dom) return found;

    // Resolve the material FIRST. Writing the binding and then discovering the
    // material does not exist would leave a table entry pointing at nothing,
    // and the producer would silently fall back to the domain material — the
    // script would have "succeeded" and changed no pixel.
    int material_id = -1;
    bool clear = material_name.empty();
    if (!clear && material_name != "dielectric") {
        const auto& mats = MaterialManager::getInstance().getAllMaterials();
        bool resolved = false;
        for (std::size_t i = 0; i < mats.size(); ++i) {
            if (!mats[i] || mats[i]->materialName != material_name) continue;
            material_id = static_cast<int>(i);
            resolved = true;
            break;
        }
        if (!resolved)
            return Result::fail("material not found: " + material_name);
    }

    auto& table = dom->fluid_substance_materials;
    auto it = std::find_if(table.begin(), table.end(),
        [&](const RayTrophiSim::SimulationGridDomainDesc::SubstanceMaterial& b) {
            return b.substance == substance;
        });
    RayTrophiSim::Fluid::SubstanceRepresentation rep =
        RayTrophiSim::Fluid::SubstanceRepresentation::Inherit;
    if (representation) {
        std::string r;
        for (unsigned char ch : *representation) {
            if (ch == '_' || ch == '-' || std::isspace(ch)) continue;
            r.push_back(static_cast<char>(std::tolower(ch)));
        }
        if (r == "splat" || r == "particles")
            rep = RayTrophiSim::Fluid::SubstanceRepresentation::Splat;
        else if (r == "sdf" || r == "surface" || r == "surfacesdf")
            rep = RayTrophiSim::Fluid::SubstanceRepresentation::SurfaceSDF;
        else if (r == "fog" || r == "volumefog")
            rep = RayTrophiSim::Fluid::SubstanceRepresentation::Fog;
        else if (r != "inherit" && r != "domain")
            return Result::fail("representation must be inherit, splat, sdf, or fog");
    }
    if (miscibility && (*miscibility < 0.0f || *miscibility > 1.0f))
        return Result::fail("miscibility must be in [0, 1]");

    RayTrophiSim::Fluid::SubstancePhase phase_value =
        RayTrophiSim::Fluid::SubstancePhase::Liquid;
    if (phase) {
        std::string p;
        for (unsigned char ch : *phase) {
            if (ch == '_' || ch == '-' || std::isspace(ch)) continue;
            p.push_back(static_cast<char>(std::tolower(ch)));
        }
        if (p == "solid" || p == "frozen")
            phase_value = RayTrophiSim::Fluid::SubstancePhase::Solid;
        // ★ REJECTED, not snapped to liquid. Phase decides whether matter
        // blocks flow, so a typo silently read as "liquid" would leave a script
        // believing it froze something while the sim kept pouring. Unlike the
        // look controls elsewhere in this file, guessing here changes physics.
        else if (p != "liquid" && p != "fluid")
            return Result::fail("phase must be liquid or solid");
    }

    // ★ A physics-only call must NOT delete the binding. `clear` means "no
    // material name given"; combined with a viscosity, miscibility or phase
    // argument that is a request to author physics on an existing substance,
    // and erasing the row would throw away the material binding the caller
    // never mentioned.
    const bool physics_only = clear && !representation &&
                              (kinematic_viscosity || miscibility || phase);
    if (clear && !representation && !physics_only) {
        if (it != table.end()) table.erase(it);
    } else if (it != table.end()) {
        if (!clear) it->material_id = material_id;
        if (representation) it->representation = rep;
        // ★ Negative is a MEANINGFUL value here (inherit the domain), so it is
        // stored as given rather than clamped up to 0 — clamping would make
        // "inherit" unauthorable through the script layer while the panel could
        // still set it, which is exactly the parity gap the project's first rule
        // exists to prevent.
        if (kinematic_viscosity) it->kinematic_viscosity = *kinematic_viscosity;
        if (miscibility)         it->miscibility = *miscibility;
        if (phase)               it->phase = phase_value;
    } else {
        if (table.size() >= RayTrophiSim::Fluid::kMaxFluidSubstanceMaterials) {
            return Result::fail(
                "this domain already binds the maximum number of substances (" +
                std::to_string(RayTrophiSim::Fluid::kMaxFluidSubstanceMaterials) +
                "); the composition field carries two per cell and an unbounded "
                "table would make the gather cost invisible");
        }
        RayTrophiSim::SimulationGridDomainDesc::SubstanceMaterial entry;
        entry.substance = substance;
        entry.material_id = material_id;
        entry.representation = rep;
        if (kinematic_viscosity) entry.kinematic_viscosity = *kinematic_viscosity;
        if (miscibility)         entry.miscibility = *miscibility;
        if (phase)               entry.phase = phase_value;
        table.push_back(entry);
    }

    // Bindings change the composition field, not just volume shader properties.
    g_ctx->scene.refreshFluidSurfaceMaterialBindings();
    g_ctx->renderer.resetCPUAccumulation();
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    g_ctx->start_render = true;
    return Result::success();
}

Result getGasDomainSettings(const std::string& domain_id_or_name, GasDomainSettings& out) {
    if (!g_ctx) return notBound();
    FluidDomainInfo info;
    Result found = getFluidDomain(domain_id_or_name, info);
    if (!found.ok) return found;

    auto& domains = g_ctx->scene.ensureParticleSimulationSystem().gridDomains();
    auto it = std::find_if(domains.begin(), domains.end(),
        [&info](const auto& d) { return d.name == info.name; });
    if (it == domains.end() || !RayTrophiSim::simulationDomainHasGas(*it))
        return Result::fail("gas domain not found: " + domain_id_or_name);

    switch (it->quality_profile) {
        case RayTrophiSim::SimulationDomainQualityProfile::Interactive: out.quality_profile = "interactive"; break;
        case RayTrophiSim::SimulationDomainQualityProfile::Preview: out.quality_profile = "preview"; break;
        case RayTrophiSim::SimulationDomainQualityProfile::Final: out.quality_profile = "final"; break;
        case RayTrophiSim::SimulationDomainQualityProfile::Cinema: out.quality_profile = "cinema"; break;
        default: out.quality_profile = "custom"; break;
    }
    out.resource_budget_mb = it->resource_budget_mb;
    out.enforce_resource_budget = it->enforce_resource_budget;
    out.use_sparse_tiles = it->use_sparse_tiles;
    out.render_to_nanovdb = it->render_to_nanovdb;
    out.fire_enabled = it->fire_enabled;
    out.ignition_temperature = it->ignition_temperature;
    out.burn_rate = it->burn_rate;
    out.heat_release = it->heat_release;
    out.smoke_generation = it->smoke_generation;
    out.flame_dissipation = it->flame_dissipation;
    out.fire_max_temperature = it->fire_max_temperature;
    out.structural_coupling_enabled = it->structural_coupling_enabled;
    out.structural_pressure_scale = it->structural_pressure_scale;
    out.structural_min_intensity = it->structural_min_intensity;
    out.structural_event_interval = it->structural_event_interval;
    out.buoyancy_heat = it->gas_buoyancy_heat;
    out.buoyancy_density = it->gas_buoyancy_density;
    out.ambient_stratification = it->gas_ambient_stratification;
    out.inherit_atmosphere = it->gas_inherit_atmosphere;
    out.effective_ambient_stratification = RayTrophiSim::gasEffectiveStratification(
        *it, g_ctx->scene.ensureParticleSimulationSystem().worldThermal());
    out.pressure_iterations = it->gas_pressure_iterations;
    out.surface_dust_enabled = it->gas_surface_dust_enabled;
    out.surface_dust_threshold = it->gas_surface_dust_threshold;
    out.surface_dust_emission = it->gas_surface_dust_emission;
    out.surface_dust_temperature = it->gas_surface_dust_temperature;
    out.surface_dust_max_density = it->gas_surface_dust_max_density;
    out.surface_dust_supply = it->gas_surface_dust_supply;
    out.dissipation_override = it->gas_dissipation_override;
    out.density_dissipation = it->gas_density_dissipation;
    out.temperature_dissipation = it->gas_temperature_dissipation;
    out.fuel_dissipation = it->gas_fuel_dissipation;
    out.vorticity = it->gas_vorticity;
    out.fire_expansion = it->fire_expansion;
    out.turbulence_strength = it->turbulence_strength;
    out.turbulence_scale = it->turbulence_scale;
    out.turbulence_octaves = it->turbulence_octaves;
    out.turbulence_lacunarity = it->turbulence_lacunarity;
    out.turbulence_persistence = it->turbulence_persistence;
    out.turbulence_speed = it->turbulence_speed;
    out.turbulence_octaves_effective = RayTrophiSim::effectiveTurbulenceOctaves(
        it->turbulence_octaves, it->turbulence_scale,
        it->turbulence_lacunarity, it->voxel_size);
    return Result::success();
}

Result updateGasDomainSettings(const std::string& domain_id_or_name, const GasDomainSettings& s) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    FluidDomainInfo info;
    Result found = getFluidDomain(domain_id_or_name, info);
    if (!found.ok) return found;

    auto& domains = g_ctx->scene.ensureParticleSimulationSystem().gridDomains();
    auto it = std::find_if(domains.begin(), domains.end(),
        [&info](const auto& d) { return d.name == info.name; });
    if (it == domains.end() || !RayTrophiSim::simulationDomainHasGas(*it))
        return Result::fail("gas domain not found: " + domain_id_or_name);

    std::string profile = s.quality_profile;
    std::transform(profile.begin(), profile.end(), profile.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (profile == "interactive") it->quality_profile = RayTrophiSim::SimulationDomainQualityProfile::Interactive;
    else if (profile == "preview") it->quality_profile = RayTrophiSim::SimulationDomainQualityProfile::Preview;
    else if (profile == "final") it->quality_profile = RayTrophiSim::SimulationDomainQualityProfile::Final;
    else if (profile == "cinema") it->quality_profile = RayTrophiSim::SimulationDomainQualityProfile::Cinema;
    else if (profile == "custom") it->quality_profile = RayTrophiSim::SimulationDomainQualityProfile::Custom;
    else return Result::fail("unknown gas quality_profile: " + s.quality_profile);

    it->resource_budget_mb = s.resource_budget_mb;
    it->enforce_resource_budget = s.enforce_resource_budget;
    it->use_sparse_tiles = s.use_sparse_tiles;
    it->render_to_nanovdb = s.render_to_nanovdb;
    it->fire_enabled = s.fire_enabled;
    it->ignition_temperature = std::max(0.0f, s.ignition_temperature);
    it->burn_rate = std::max(0.0f, s.burn_rate);
    it->heat_release = std::max(0.0f, s.heat_release);
    it->smoke_generation = std::max(0.0f, s.smoke_generation);
    it->flame_dissipation = std::max(0.0f, s.flame_dissipation);
    it->fire_max_temperature = std::max(0.0f, s.fire_max_temperature);
    it->structural_coupling_enabled = s.structural_coupling_enabled;
    it->structural_pressure_scale = std::max(0.0f, s.structural_pressure_scale);
    it->structural_min_intensity = std::max(0.0f, s.structural_min_intensity);
    it->structural_event_interval = std::max(1.0f / 120.0f, s.structural_event_interval);
    it->gas_buoyancy_heat = s.buoyancy_heat;
    it->gas_buoyancy_density = s.buoyancy_density;
    it->gas_ambient_stratification = std::max(0.0f, s.ambient_stratification);
    it->gas_inherit_atmosphere = s.inherit_atmosphere;
    it->gas_pressure_iterations = std::clamp(s.pressure_iterations, 1, 200);
    it->gas_surface_dust_enabled = s.surface_dust_enabled;
    it->gas_surface_dust_threshold = std::max(0.0f, s.surface_dust_threshold);
    it->gas_surface_dust_emission = std::max(0.0f, s.surface_dust_emission);
    it->gas_surface_dust_temperature = std::max(0.0f, s.surface_dust_temperature);
    it->gas_surface_dust_max_density = std::max(0.0f, s.surface_dust_max_density);
    it->gas_surface_dust_supply = std::max(0.0f, s.surface_dust_supply);
    it->gas_dissipation_override = s.dissipation_override;
    it->gas_density_dissipation = std::max(0.0f, s.density_dissipation);
    it->gas_temperature_dissipation = std::max(0.0f, s.temperature_dissipation);
    it->gas_fuel_dissipation = std::max(0.0f, s.fuel_dissipation);
    it->gas_vorticity = std::max(0.0f, s.vorticity);
    it->fire_expansion = std::max(0.0f, s.fire_expansion);
    it->turbulence_strength = std::max(0.0f, s.turbulence_strength);
    it->turbulence_scale = std::max(0.001f, s.turbulence_scale);
    it->turbulence_octaves = std::clamp(s.turbulence_octaves, 1, 8);
    it->turbulence_lacunarity = std::max(1.0f, s.turbulence_lacunarity);
    it->turbulence_persistence = std::clamp(s.turbulence_persistence, 0.0f, 1.0f);
    it->turbulence_speed = s.turbulence_speed;
    return Result::success();
}

Result measureGasPlume(const std::string& domain_id_or_name,
                       float density_threshold,
                       GasPlumeMeasurement& out) {
    out = GasPlumeMeasurement{};
    out.threshold = (density_threshold > 0.0f) ? density_threshold : 0.01f;
    if (!g_ctx) return notBound();

    // Resolve to the LIVE state, preferring a stepped domain over a merely
    // declared one — same rule as getFluidDomain, and for the same reason: a
    // name can exist on a runtime that has never run.
    const RayTrophiSim::SimulationGridDomainState* state = nullptr;
    const RayTrophiSim::SimulationGridDomainDesc* desc = nullptr;
    // ★ The owning runtime and index are kept too: the pressure field is no
    // longer downloaded every step, so measuring it means asking the runtime
    // that holds the device buffer, not reading the state's host vector.
    RayTrophiSim::ParticleSimulationSystem* owner = nullptr;
    std::size_t owner_index = 0;
    auto consider = [&](RayTrophiSim::ParticleSimulationSystem& sys) {
        const auto& domains = sys.gridDomains();
        const auto& states = sys.gridDomainStates();
        for (std::size_t i = 0; i < domains.size(); ++i) {
            if (domains[i].name != domain_id_or_name) continue;
            const bool live = (i < states.size() && states[i].valid);
            if (desc && !live) continue;
            desc = &domains[i];
            state = live ? &states[i] : nullptr;
            owner = live ? &sys : nullptr;
            owner_index = i;
            if (live) return true;
        }
        return false;
    };
    for (auto& system : g_ctx->scene.particle_systems) {
        if (!system.runtime) continue;
        if (consider(*system.runtime)) break;
    }
    if (!desc) consider(g_ctx->scene.ensureParticleSimulationSystem());

    if (!desc) return Result::fail("gas domain not found: " + domain_id_or_name);
    if (!RayTrophiSim::simulationDomainHasGas(*desc))
        return Result::fail("not a gas domain: " + domain_id_or_name);

    // ★ Everything below this point leaves `measured` false rather than
    // reporting zeros. A domain that exists but has never been stepped, or whose
    // density channel is off, has NOT been measured as empty — the difference is
    // the whole reason this flag exists.
    if (!state) return Result::success();
    const auto& grid = state->grid;
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const std::size_t cells =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    if (cells == 0u || grid.density.size() != cells) return Result::success();
    const bool has_temp = (grid.temperature.size() == cells);

    out.measured = true;
    out.total_cells = static_cast<uint64_t>(cells);

    const float h = grid.voxel_size;
    const Vec3 origin = grid.origin;

    int min_i = nx, min_j = ny, min_k = nz;
    int max_i = -1, max_j = -1, max_k = -1;
    double wsum = 0.0, cx = 0.0, cy = 0.0, cz = 0.0, tsum = 0.0;
    uint64_t active = 0;
    float peak_t = 0.0f;

    // Per-layer horizontal extent, so the widest slice and ITS height fall out
    // of the same pass. For a mushroom these two numbers are what separate a
    // capped cloud from a column that is still climbing.
    std::vector<int> layer_min_i(static_cast<std::size_t>(ny), nx);
    std::vector<int> layer_max_i(static_cast<std::size_t>(ny), -1);
    std::vector<int> layer_min_k(static_cast<std::size_t>(ny), nz);
    std::vector<int> layer_max_k(static_cast<std::size_t>(ny), -1);

    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = grid.cellIndex(i, j, k);
                const float d = grid.density[c];
                if (!(d > out.threshold)) continue;
                ++active;
                if (i < min_i) min_i = i;  if (i > max_i) max_i = i;
                if (j < min_j) min_j = j;  if (j > max_j) max_j = j;
                if (k < min_k) min_k = k;  if (k > max_k) max_k = k;
                const std::size_t jj = static_cast<std::size_t>(j);
                if (i < layer_min_i[jj]) layer_min_i[jj] = i;
                if (i > layer_max_i[jj]) layer_max_i[jj] = i;
                if (k < layer_min_k[jj]) layer_min_k[jj] = k;
                if (k > layer_max_k[jj]) layer_max_k[jj] = k;
                const double w = static_cast<double>(d);
                wsum += w;
                cx += w * (origin.x + (static_cast<double>(i) + 0.5) * h);
                cy += w * (origin.y + (static_cast<double>(j) + 0.5) * h);
                cz += w * (origin.z + (static_cast<double>(k) + 0.5) * h);
                if (has_temp) {
                    const float t = grid.temperature[c];
                    tsum += static_cast<double>(t);
                    if (t > peak_t) peak_t = t;
                }
            }

    out.active_cells = active;
    out.fill_fraction = static_cast<float>(
        static_cast<double>(active) / static_cast<double>(cells));
    if (active == 0) {
        // Measured, and genuinely empty. Bounds stay min > max so a caller that
        // ignores active_cells still gets an obviously empty box rather than a
        // plausible one centred on the origin.
        out.bounds_min = Vec3(1.0f, 1.0f, 1.0f);
        out.bounds_max = Vec3(-1.0f, -1.0f, -1.0f);
        return Result::success();
    }

    out.bounds_min = Vec3(origin.x + static_cast<float>(min_i) * h,
                          origin.y + static_cast<float>(min_j) * h,
                          origin.z + static_cast<float>(min_k) * h);
    out.bounds_max = Vec3(origin.x + static_cast<float>(max_i + 1) * h,
                          origin.y + static_cast<float>(max_j + 1) * h,
                          origin.z + static_cast<float>(max_k + 1) * h);
    if (wsum > 0.0) {
        out.centroid = Vec3(static_cast<float>(cx / wsum),
                            static_cast<float>(cy / wsum),
                            static_cast<float>(cz / wsum));
    }
    out.top_above_floor = out.bounds_max.y - origin.y;
    out.centroid_above_floor = out.centroid.y - origin.y;

    for (int j = 0; j < ny; ++j) {
        const std::size_t jj = static_cast<std::size_t>(j);
        if (layer_max_i[jj] < 0) continue;
        const float wx = static_cast<float>(layer_max_i[jj] - layer_min_i[jj] + 1) * h;
        const float wz = static_cast<float>(layer_max_k[jj] - layer_min_k[jj] + 1) * h;
        const float w = std::max(wx, wz);
        if (w > out.max_width) {
            out.max_width = w;
            out.max_width_height = (static_cast<float>(j) + 0.5f) * h;
        }
    }

    // Pressure field shape (see GasPlumeMeasurement: a projection multiplier,
    // not pascals). Swept over the WHOLE domain, not just the active cells: the
    // rarefaction behind a shock sits in air the density threshold rejects.
    //
    // ★★★ THE GATE USED TO BE `grid.pressure.size() == cells` AND THAT WAS A
    // LIE WAITING TO HAPPEN. The vector stays allocated for the life of the
    // domain, so the size test answers "the field is here" about storage, not
    // about content. Now that the solver keeps pressure on the device, the host
    // vector would have passed that test while holding whatever was left from
    // the last step that happened to read it back — and pressure_measured
    // would have said true over it.
    //
    // Ask the runtime instead: it consults the ledger and either hands back the
    // current host copy or pulls the device one. A failure leaves
    // pressure_measured false, which is the honest answer.
    std::vector<float> pressure;
    if (owner &&
        owner->downloadGasPressureField(owner_index,
                                        g_ctx->scene.simulation_world.compute(),
                                        pressure) &&
        pressure.size() == cells) {
        float pmin = pressure[0], pmax = pressure[0];
        int pmin_j = 0;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const float pv = pressure[grid.cellIndex(i, j, k)];
                    if (pv < pmin) { pmin = pv; pmin_j = j; }
                    if (pv > pmax) pmax = pv;
                }
        out.pressure_measured = true;
        out.pressure_min = pmin;
        out.pressure_max = pmax;
        out.pressure_min_height = (static_cast<float>(pmin_j) + 0.5f) * h;
    }

    out.peak_temperature = peak_t;
    out.mean_temperature = has_temp
        ? static_cast<float>(tsum / static_cast<double>(active))
        : 0.0f;
    // The lid test uses the top CELL, not a world epsilon: a plume occupying the
    // last layer is clipped regardless of how big the voxels are.
    out.touching_ceiling = (max_j >= ny - 1);
    return Result::success();
}

Result getCombustibleFluidSettings(
    const std::string& domain_id_or_name,
    CombustibleFluidSettings& out) {
    if (!g_ctx) return notBound();
    FluidDomainInfo info;
    Result found=getFluidDomain(domain_id_or_name,info);
    if(!found.ok) return found;
    auto& simulation = g_ctx->scene.ensureParticleSimulationSystem();
    auto& domains=simulation.gridDomains();
    auto it=std::find_if(domains.begin(),domains.end(),
        [&info](const auto& d){return d.name==info.name;});
    if(it==domains.end() ||
       !RayTrophiSim::simulationDomainHasLiquid(*it))
        return Result::fail("fluid domain not found: "+domain_id_or_name);
    out.enabled=it->fluid_flammable;
    out.auto_ignite=it->fluid_auto_ignite;
    out.ignition_temperature=it->fluid_ignition_temperature;
    out.evaporation_rate=it->fluid_evaporation_rate;
    out.surface_fuel_capacity=it->fluid_surface_fuel_capacity;
    out.heat_release=it->fluid_combustion_heat_release;
    out.smoke_yield=it->fluid_combustion_smoke_yield;
    out.surface_cooling=it->fluid_surface_cooling;
    return Result::success();
}

Result updateCombustibleFluidSettings(
    const std::string& domain_id_or_name,
    const CombustibleFluidSettings& s) {
    if(!g_ctx) return notBound();
    if(renderJobActive())
        return Result::fail("scene is locked by the final render job");
    FluidDomainInfo info;
    Result found=getFluidDomain(domain_id_or_name,info);
    if(!found.ok) return found;
    auto& simulation = g_ctx->scene.ensureParticleSimulationSystem();
    auto& domains=simulation.gridDomains();
    auto it=std::find_if(domains.begin(),domains.end(),
        [&info](const auto& d){return d.name==info.name;});
    if(it==domains.end() ||
       !RayTrophiSim::simulationDomainHasLiquid(*it))
        return Result::fail("fluid domain not found: "+domain_id_or_name);
    // The chemistry is the domain's default substance (fuel_profile is
    // resolved from it every step); refresh it now so this call reads it.
    {
        std::string error;
        if (!RayTrophiSim::Fluid::resolveDomainSubstancePhysics(it->fluid_params,
                it->voxel_size, simulation.worldThermal().scale(), error))
            return Result::fail(error);
    }
    // The substance's chemistry owns the physical interaction mode: a
    // script can switch burning off, never make a non-fuel flammable.
    const auto& profile = it->fluid_params.fuel_profile;
    it->fluid_flammable = s.enabled && profile.flammable;
    it->fluid_auto_ignite=s.auto_ignite;
    it->fluid_ignition_temperature=std::max(0.0f,s.ignition_temperature);
    it->fluid_evaporation_rate=std::max(0.0f,s.evaporation_rate);
    it->fluid_surface_fuel_capacity=std::max(0.0f,s.surface_fuel_capacity);
    it->fluid_combustion_heat_release=std::max(0.0f,s.heat_release);
    it->fluid_combustion_smoke_yield=std::max(0.0f,s.smoke_yield);
    it->fluid_surface_cooling=std::max(0.0f,s.surface_cooling);
    return Result::success();
}

// Shared with RtApiParticle.cpp (declared in RtApiInternal.h): the emitters,
// colliders and grid domains all hang off the SAME runtime, so both facades
// must reach it through one accessor and invalidate it the same way.
RayTrophiSim::ParticleSimulationSystem& scriptSimulationRuntime() {
    return g_ctx->scene.ensureParticleSimulationSystem();
}

void invalidateScriptSimulation() {
    g_ctx->scene.clearSimFrameCache();
    g_ctx->scene.requestSimulationTimelineRenderResync();
}

namespace {

std::string lowerCopy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

int scriptDomainIndex(RayTrophiSim::ParticleSimulationSystem& runtime,
                      const std::string& domain_name) {
    const auto& domains = runtime.gridDomains();
    for (std::size_t i = 0; i < domains.size(); ++i) {
        if (domains[i].name == domain_name) return static_cast<int>(i);
    }
    return -1;
}

RayTrophiSim::SimulationFlowSourceMode flowModeFromString(const std::string& value,
                                                          bool& ok) {
    const std::string mode = lowerCopy(value);
    ok = true;
    if (mode == "point") return RayTrophiSim::SimulationFlowSourceMode::Point;
    if (mode == "object_bounds" || mode == "bounds")
        return RayTrophiSim::SimulationFlowSourceMode::ObjectBounds;
    if (mode == "mesh_surface" || mode == "surface")
        return RayTrophiSim::SimulationFlowSourceMode::MeshSurface;
    ok = false;
    return RayTrophiSim::SimulationFlowSourceMode::Point;
}

std::string flowModeToString(RayTrophiSim::SimulationFlowSourceMode mode) {
    switch (mode) {
        case RayTrophiSim::SimulationFlowSourceMode::ObjectBounds: return "object_bounds";
        case RayTrophiSim::SimulationFlowSourceMode::MeshSurface: return "mesh_surface";
        default: return "point";
    }
}

void finalizeFluidRenderProxyStats(
    const RayTrophiSim::SimulationGridDomainDesc& d,
    FluidDomainInfo& info) {
    finalizeSourceSplatProxyStats(d, info);
}

SimulationFlowSourceInfo flowInfoFromDesc(
    const RayTrophiSim::SimulationFlowSourceDesc& source,
    const std::vector<RayTrophiSim::SimulationGridDomainDesc>& domains,
    const std::vector<RayTrophiSim::SimulationGridDomainState>* states = nullptr) {
    SimulationFlowSourceInfo out;
    RayTrophiSim::Fluid::copyLiquidEmissionInfo(source, out);
    out.producer_uid = source.timeline_uid;
    out.name = source.name;
    if (source.domain_index >= 0 &&
        source.domain_index < static_cast<int>(domains.size()))
        out.domain = domains[static_cast<std::size_t>(source.domain_index)].name;
    out.phase = source.phase == RayTrophiSim::SimulationFlowSourceDesc::Phase::Liquid
        ? "liquid" : "gas";
    out.source_mode = flowModeToString(source.source_mode);
    out.source_object = source.source_name;
    out.enabled = source.enabled;
    out.parent_object = source.parent_object;
    out.velocity_space =
        (source.velocity_space == RayTrophiSim::SimulationEmissionVelocitySpace::World)
            ? "world" : "local";
    out.inherit_velocity = source.inherit_velocity;
    out.position = source.position;
    out.velocity = source.velocity;
    out.radius = source.radius;
    out.velocity_coupling = source.velocity_coupling;
    out.density = source.density;
    out.temperature = source.temperature;
    out.fuel = source.fuel;
    out.falloff = source.falloff;
    out.fluid_particles_per_second = source.fluid_particles_per_second;
    out.particle_pool_weight = source.particle_pool_weight;
    out.pool_requested_particles = source.pool_requested_particles;
    out.pool_granted_particles = source.pool_granted_particles;
    out.fluid_velocity_spread = source.fluid_velocity_spread;
    out.fluid_emit_along_normal = source.fluid_emit_along_normal;
    out.fluid_substance = source.fluid_substance;
    out.fluid_temperature_override = source.fluid_temperature_override;
    out.fluid_temperature_kelvin = source.fluid_temperature_kelvin;
    // The emitter's own rule (MatterDomainSources.inl), not a re-derivation.
    out.fluid_birth_kelvin = source.fluid_temperature_kelvin;
    const bool in_domain = source.domain_index >= 0 &&
        source.domain_index < static_cast<int>(domains.size());
    const auto* birth_domain = in_domain ? &domains[static_cast<std::size_t>(source.domain_index)]
                                         : nullptr;
    // The same routing as MatterDomainSources.inl: a domain with a gas phase
    // turns a non-liquid source into density, not particles.
    const bool pours_particles = birth_domain &&
        RayTrophiSim::simulationDomainHasLiquid(*birth_domain) &&
        source.phase == RayTrophiSim::SimulationFlowSourceDesc::Phase::Liquid;
    if (!pours_particles) {
        out.fluid_birth_kelvin = 0.0f;
    }
    if (g_ctx && pours_particles && !source.fluid_temperature_override) {
        const auto& domain = *birth_domain;
        const auto& world = g_ctx->scene.ensureParticleSimulationSystem().worldThermal();
        const uint32_t tag = RayTrophiSim::Fluid::substanceTag(source.fluid_substance);
        bool lowered = false;
        out.fluid_birth_kelvin = RayTrophiSim::Fluid::substanceAmbientBirthKelvin(
            tag, domain.fluid_params, RayTrophiSim::fluidDomainAmbientKelvin(domain, world),
            &lowered);
        if (lowered) {
            out.fluid_birth_lowered = RayTrophiSim::Fluid::substanceHasSolidSkeleton(
                RayTrophiSim::Fluid::particleSubstance(tag, domain.fluid_params))
                ? "solid_under_melt" : "liquid_at_boiling";
        }
    }
    if (pours_particles) {
        const auto& params = birth_domain->fluid_params;
        const uint32_t tag = RayTrophiSim::Fluid::substanceTag(source.fluid_substance);
        const auto model = RayTrophiSim::Fluid::substanceBirthModel(
            tag, params, out.fluid_birth_kelvin);
        out.fluid_birth_model = RayTrophiSim::Fluid::matterConstitutiveModelName(model);
        // One parcel's birth mass, by the emitter's own rule (grain sphere
        // mass, or the voxel/PPC mass on the live liquid grid when there is
        // one): what a mass budget is sized with.
        const auto* substance = RayTrophiSim::Fluid::domainSubstance(params);
        const bool legacy = params.granular_enabled && !params.grain.enabled;
        if (RayTrophiSim::Fluid::substanceTransportOwner(tag, model, params) ==
            RayTrophiSim::Fluid::MatterTransportOwner::Grain) {
            out.parcel_mass_kg = RayTrophiSim::Fluid::matterGrainRestMassKg(
                params.grain, tag, substance, model, params.granular_enabled);
        } else {
            const auto index = static_cast<std::size_t>(source.domain_index);
            const float voxel = states && index < states->size() && (*states)[index].valid
                ? (*states)[index].voxel_size : birth_domain->voxel_size;
            out.parcel_mass_kg = RayTrophiSim::Fluid::fluidParticleRestMassKg(
                tag, substance, voxel, params.particles_per_cell, model, legacy);
        }
    }
    out.splat_geometry = source.splat_geometry;
    out.grain_birth_saturation = source.grain_birth_saturation;
    out.use_time_limit = source.use_time_limit;
    out.start_time = source.start_time;
    out.end_time = source.end_time;
    out.use_mass_limit = source.use_mass_limit;
    out.max_emitted_mass_kg = source.max_emitted_mass_kg;
    out.total_emitted_particles = source.total_emitted_particles;
    out.total_emitted_mass_kg = source.total_emitted_mass_kg;
    out.withheld_mass_kg_step = source.withheld_mass_kg_step;
    out.withheld_mass_kg_total = source.withheld_mass_kg_total;
    return out;
}

Result flowDescFromInfo(const SimulationFlowSourceInfo& info,
                        RayTrophiSim::ParticleSimulationSystem& runtime,
                        RayTrophiSim::SimulationFlowSourceDesc& out) {
    const int domain_index = scriptDomainIndex(runtime, info.domain);
    if (domain_index < 0) return Result::fail("simulation domain not found: " + info.domain);
    bool mode_ok = false;
    out.name = info.name.empty() ? "Flow Source" : info.name;
    out.domain_index = domain_index;
    bool liquid_phase = false;
    std::string phase_error;
    if (!RayTrophiSim::resolveMatterSourcePhase(runtime.gridDomains()[domain_index],
            info.phase, liquid_phase, phase_error)) {
        return Result::fail(phase_error);
    }
    out.phase = liquid_phase ? RayTrophiSim::SimulationFlowSourceDesc::Phase::Liquid
                            : RayTrophiSim::SimulationFlowSourceDesc::Phase::Gas;
    out.source_mode = flowModeFromString(info.source_mode, mode_ok);
    if (!mode_ok) return Result::fail("unknown flow source_mode: " + info.source_mode);
    out.source_name = info.source_object;
    out.enabled = info.enabled;
    out.parent_object = info.parent_object;
    {
        const std::string space = lowerCopy(info.velocity_space);
        if (space == "world") {
            out.velocity_space = RayTrophiSim::SimulationEmissionVelocitySpace::World;
        } else if (space.empty() || space == "local") {
            out.velocity_space = RayTrophiSim::SimulationEmissionVelocitySpace::Local;
        } else {
            return Result::fail("unknown flow velocity_space: " + info.velocity_space);
        }
    }
    out.inherit_velocity = info.inherit_velocity;
    out.position = info.position;
    out.velocity = info.velocity;
    out.radius = std::max(0.001f, info.radius);
    out.velocity_coupling = std::max(0.0f, info.velocity_coupling);
    out.density = std::max(0.0f, info.density);
    out.temperature = std::max(0.0f, info.temperature);
    out.fuel = std::max(0.0f, info.fuel);
    out.falloff = std::max(0.0f, info.falloff);
    out.fluid_particles_per_second = std::max(0.0f, info.fluid_particles_per_second);
    if (const char* error = RayTrophiSim::Fluid::validateMatterPoolWeight(info.particle_pool_weight)) {
        return Result::fail(error);
    }
    out.particle_pool_weight = info.particle_pool_weight;
    out.fluid_velocity_spread = std::max(0.0f, info.fluid_velocity_spread);
    out.fluid_emit_along_normal = info.fluid_emit_along_normal;
    out.fluid_substance = info.fluid_substance;
    if (!std::isfinite(info.fluid_temperature_kelvin) || info.fluid_temperature_kelvin < 1.0f ||
        info.fluid_temperature_kelvin > 5000.0f)
        return Result::fail("fluid_temperature_kelvin must be in [1, 5000] K");
    out.fluid_temperature_override = info.fluid_temperature_override;
    out.fluid_temperature_kelvin = info.fluid_temperature_kelvin;
    if (!(info.grain_birth_saturation >= 0.0f && info.grain_birth_saturation <= 1.0f))
        return Result::fail("grain_birth_saturation must be in [0, 1] of the grain water capacity");
    const auto geometry_status = validateSourceSplatGeometry(info.splat_geometry);
    if (!geometry_status.ok) return geometry_status;
    out.splat_geometry = info.splat_geometry;
    out.grain_birth_saturation = info.grain_birth_saturation;
    out.use_time_limit = info.use_time_limit;
    out.start_time = info.start_time;
    out.end_time = std::max(info.start_time, info.end_time);
    if (!std::isfinite(info.max_emitted_mass_kg) || info.max_emitted_mass_kg < 0.0f) {
        return Result::fail("max_emitted_mass_kg must be a finite mass >= 0 kg");
    }
    out.use_mass_limit = info.use_mass_limit;
    out.max_emitted_mass_kg = info.max_emitted_mass_kg;
    std::string emission_error;
    if (!RayTrophiSim::Fluid::configureLiquidEmission(info, out, emission_error)) {
        return Result::fail(emission_error);
    }
    return Result::success();
}

RayTrophiSim::ParticleColliderSourceMode colliderModeFromString(
    const std::string& value, bool& ok) {
    const std::string mode = lowerCopy(value);
    ok = true;
    if (mode == "plane" || mode == "plane_y") return RayTrophiSim::ParticleColliderSourceMode::PlaneY;
    if (mode == "sphere") return RayTrophiSim::ParticleColliderSourceMode::Sphere;
    if (mode == "capsule") return RayTrophiSim::ParticleColliderSourceMode::Capsule;
    if (mode == "aabb" || mode == "object_aabb") return RayTrophiSim::ParticleColliderSourceMode::ObjectAABB;
    if (mode == "obb" || mode == "object_obb") return RayTrophiSim::ParticleColliderSourceMode::ObjectOBB;
    if (mode == "mesh_sdf" || mode == "sdf") return RayTrophiSim::ParticleColliderSourceMode::ObjectMeshSDF;
    if (mode == "convex" || mode == "convex_decomp") return RayTrophiSim::ParticleColliderSourceMode::ObjectConvexDecomp;
    if (mode == "mesh_bvh" || mode == "bvh") return RayTrophiSim::ParticleColliderSourceMode::ObjectMeshBVH;
    ok = false;
    return RayTrophiSim::ParticleColliderSourceMode::PlaneY;
}

std::string colliderModeToString(RayTrophiSim::ParticleColliderSourceMode mode) {
    switch (mode) {
        case RayTrophiSim::ParticleColliderSourceMode::ObjectAABB: return "aabb";
        case RayTrophiSim::ParticleColliderSourceMode::ObjectOBB: return "obb";
        case RayTrophiSim::ParticleColliderSourceMode::Sphere: return "sphere";
        case RayTrophiSim::ParticleColliderSourceMode::Capsule: return "capsule";
        case RayTrophiSim::ParticleColliderSourceMode::ObjectMeshSDF: return "mesh_sdf";
        case RayTrophiSim::ParticleColliderSourceMode::ObjectConvexDecomp: return "convex";
        case RayTrophiSim::ParticleColliderSourceMode::ObjectMeshBVH: return "mesh_bvh";
        default: return "plane";
    }
}

SimulationColliderInfo colliderInfoFromDesc(const RayTrophiSim::ParticleColliderDesc& c) {
    SimulationColliderInfo out;
    out.name = c.name;
    out.source_mode = colliderModeToString(c.source_mode);
    out.source_object = c.source_name;
    out.enabled = c.enabled;
    out.fluid_collision_enabled = c.fluid_collision_enabled;
    out.plane_y = c.plane_y;
    out.sphere_center = c.sphere_center;
    out.sphere_radius = c.sphere_radius;
    out.capsule_start = c.capsule_start;
    out.capsule_end = c.capsule_end;
    out.capsule_radius = c.capsule_radius;
    out.bounds_min = c.bounds_min;
    out.bounds_max = c.bounds_max;
    out.friction = c.friction;
    out.restitution = c.restitution;
    out.thickness = c.thickness;
    out.contact_friction = c.contact_friction;
    out.contact_adhesion_pa = c.contact_adhesion_pa;
    out.sdf_resolution_mode = c.sdf_resolution_mode;
    out.sdf_dims[0] = c.sdf_nx;
    out.sdf_dims[1] = c.sdf_ny;
    out.sdf_dims[2] = c.sdf_nz;
    out.sdf_cooked_on_gpu = c.sdf_cooked_on_gpu;
    out.sdf_cook_ms = c.sdf_cook_ms;
    out.sdf_ready = c.sdf_grid_data && !c.sdf_grid_data->empty();
    out.sdf_resolution = c.sdf_nx;
    out.gas_interaction_enabled = c.gas_interaction_enabled;
    out.gas_density_rate = c.gas_density_rate;
    out.gas_temperature_rate = c.gas_temperature_rate;
    out.gas_fuel_rate = c.gas_fuel_rate;
    out.gas_flame_rate = c.gas_flame_rate;
    out.gas_ignite_on_contact = c.gas_ignite_on_contact;
    out.msf_substance = c.msf_substance;
    out.msf_override_ignition = c.msf_override.override_ignition;
    out.msf_ignition_kelvin = c.msf_override.ignition_kelvin;
    out.msf_burn_rate_scale = c.msf_override.burn_rate_scale;
    out.msf_fuel_capacity_scale = c.msf_override.fuel_capacity_scale;
    out.msf_mask_resolution = c.msf_mask_resolution;
    out.msf_generate_char_mask = c.msf_generate_char_mask;
    out.msf_auto_transfer = c.msf_auto_transfer;
    out.msf_transfer_domain = c.msf_transfer_domain;
    out.msf_transfer_rate_kg_s = c.msf_transfer_rate_kg_s;
    out.msf_transfer_min_mass_kg = c.msf_transfer_min_mass_kg;
    out.msf_transfer_particles_per_kg = c.msf_transfer_particles_per_kg;
    out.msf_transfer_max_batch_particles = c.msf_transfer_max_batch_particles;
    out.msf_transfer_velocity = c.msf_transfer_velocity;
    out.msf_melt_flow_enabled = c.msf_melt_flow_enabled;
    out.msf_melt_height_loss = c.msf_melt_height_loss;
    out.msf_melt_spread = c.msf_melt_spread;
    out.msf_melt_sdf_refresh = c.msf_melt_sdf_refresh;
    out.msf_melt_sdf_revision_interval = c.msf_melt_sdf_revision_interval;
    out.msf_melt_sdf_change_threshold = c.msf_melt_sdf_change_threshold;

    // Resolve the live shape through the SAME scene resolvers the solvers use,
    // so this reports what the simulation sees, not what was authored.
    if (g_ctx && !c.source_name.empty()) {
        using Mode = RayTrophiSim::ParticleColliderSourceMode;
        if (c.source_mode == Mode::ObjectOBB || c.source_mode == Mode::ObjectMeshSDF ||
            c.source_mode == Mode::ObjectConvexDecomp || c.source_mode == Mode::ObjectMeshBVH) {
            RayTrophiSim::ParticleColliderOBB obb;
            if (g_ctx->scene.resolveObjectOBBForSimulation(c.source_name, obb)) {
                const Vec3& lo = obb.local_bounds_min;
                const Vec3& hi = obb.local_bounds_max;
                Vec3 world_min(std::numeric_limits<float>::max());
                Vec3 world_max(-std::numeric_limits<float>::max());
                for (int corner = 0; corner < 8; ++corner) {
                    const Vec3 local((corner & 1) ? hi.x : lo.x,
                                     (corner & 2) ? hi.y : lo.y,
                                     (corner & 4) ? hi.z : lo.z);
                    const Vec3 world = obb.local_to_world.transform_point(local);
                    world_min = Vec3::min(world_min, world);
                    world_max = Vec3::max(world_max, world);
                }
                const Matrix4x4& m = obb.local_to_world;
                const Vec3 axis_scale(
                    Vec3(m.m[0][0], m.m[1][0], m.m[2][0]).length(),
                    Vec3(m.m[0][1], m.m[1][1], m.m[2][1]).length(),
                    Vec3(m.m[0][2], m.m[1][2], m.m[2][2]).length());
                out.resolved_valid = true;
                out.resolved_world_min = world_min;
                out.resolved_world_max = world_max;
                out.resolved_size = (hi - lo) * axis_scale;
            }
        } else if (c.source_mode == Mode::ObjectAABB) {
            Vec3 mn, mx;
            if (g_ctx->scene.resolveObjectBoundsForSimulation(c.source_name, mn, mx)) {
                out.resolved_valid = true;
                out.resolved_world_min = Vec3::min(mn, mx);
                out.resolved_world_max = Vec3::max(mn, mx);
                out.resolved_size = out.resolved_world_max - out.resolved_world_min;
            }
        }
    }
    return out;
}

Result colliderDescFromInfo(const SimulationColliderInfo& info,
                            RayTrophiSim::ParticleColliderDesc& out) {
    bool mode_ok = false;
    out.name = info.name.empty() ? "Simulation Collider" : info.name;
    out.source_mode = colliderModeFromString(info.source_mode, mode_ok);
    if (!mode_ok) return Result::fail("unknown collider source_mode: " + info.source_mode);
    out.source_name = info.source_object;
    out.enabled = info.enabled;
    out.fluid_collision_enabled = info.fluid_collision_enabled;
    out.plane_y = info.plane_y;
    out.sphere_center = info.sphere_center;
    out.sphere_radius = std::max(0.001f, info.sphere_radius);
    out.capsule_start = info.capsule_start;
    out.capsule_end = info.capsule_end;
    out.capsule_radius = std::max(0.001f, info.capsule_radius);
    out.bounds_min = Vec3::min(info.bounds_min, info.bounds_max);
    out.bounds_max = Vec3::max(info.bounds_min, info.bounds_max);
    out.friction = std::clamp(info.friction, 0.0f, 1.0f);
    out.restitution = std::clamp(info.restitution, 0.0f, 1.0f);
    out.thickness = std::max(0.0f, info.thickness);
    out.contact_friction = std::max(0.0f, info.contact_friction);
    out.contact_adhesion_pa = std::max(0.0f, info.contact_adhesion_pa);
    // 0..2 = 32/64/128 cubic, 3 = 256 cubic, 4 = Auto (cook cell <= half the
    // finest domain voxel, per axis; COLLIDER_TEMAS_YUZEYI.md P2).
    out.sdf_resolution_mode = std::clamp(info.sdf_resolution_mode, 0, 4);
    out.gas_interaction_enabled = info.gas_interaction_enabled;
    out.gas_density_rate = std::max(0.0f, info.gas_density_rate);
    out.gas_temperature_rate = std::max(0.0f, info.gas_temperature_rate);
    out.gas_fuel_rate = std::max(0.0f, info.gas_fuel_rate);
    out.gas_flame_rate = std::max(0.0f, info.gas_flame_rate);
    out.gas_ignite_on_contact = info.gas_ignite_on_contact;
    if (!info.msf_substance.empty()) {
        // Validate against the library rather than storing an unknown name that
        // would silently degrade to the "Custom" profile at simulation time.
        if (!RayTrophiSim::tryFindSubstance(info.msf_substance)) return Result::fail("unknown msf_substance: " + info.msf_substance);
        out.msf_substance = info.msf_substance;
    }
    out.msf_override.override_ignition = info.msf_override_ignition;
    out.msf_override.ignition_kelvin = std::max(0.0f, info.msf_ignition_kelvin);
    out.msf_override.burn_rate_scale = std::max(0.0f, info.msf_burn_rate_scale);
    out.msf_override.fuel_capacity_scale = std::max(0.0f, info.msf_fuel_capacity_scale);
    out.msf_mask_resolution = std::clamp(info.msf_mask_resolution, 0, 4096);
    out.msf_generate_char_mask = info.msf_generate_char_mask;
    out.msf_auto_transfer = info.msf_auto_transfer;
    out.msf_transfer_domain = info.msf_transfer_domain;
    out.msf_transfer_rate_kg_s = std::max(0.0f, info.msf_transfer_rate_kg_s);
    out.msf_transfer_min_mass_kg = std::max(0.0f, info.msf_transfer_min_mass_kg);
    out.msf_transfer_particles_per_kg = std::clamp(
        info.msf_transfer_particles_per_kg, 1.0f, 100000.0f);
    out.msf_transfer_max_batch_particles = std::clamp(
        info.msf_transfer_max_batch_particles, 1u, 4096u);
    out.msf_transfer_velocity = info.msf_transfer_velocity;
    out.msf_melt_flow_enabled = info.msf_melt_flow_enabled;
    out.msf_melt_height_loss = std::clamp(info.msf_melt_height_loss, 0.0f, 0.92f);
    out.msf_melt_spread = std::clamp(info.msf_melt_spread, 0.0f, 2.5f);
    out.msf_melt_sdf_refresh = info.msf_melt_sdf_refresh;
    out.msf_melt_sdf_revision_interval = std::clamp<uint32_t>(
        info.msf_melt_sdf_revision_interval, 1u, 60u);
    out.msf_melt_sdf_change_threshold = std::clamp(
        info.msf_melt_sdf_change_threshold, 0.001f, 0.25f);
    return Result::success();
}

} // namespace

Result listSimulationFlowSources(std::vector<SimulationFlowSourceInfo>& out) {
    if (!g_ctx) return notBound();
    auto& runtime = scriptSimulationRuntime();
    out.clear();
    out.reserve(runtime.flowSources().size());
    for (const auto& source : runtime.flowSources())
        out.push_back(flowInfoFromDesc(source, runtime.gridDomains(), &runtime.gridDomainStates()));
    return Result::success();
}

Result getSimulationFlowSource(const std::string& name, SimulationFlowSourceInfo& out) {
    if (!g_ctx) return notBound();
    auto& runtime = scriptSimulationRuntime();
    const auto it = std::find_if(runtime.flowSources().begin(), runtime.flowSources().end(),
        [&name](const auto& source) { return source.name == name; });
    if (it == runtime.flowSources().end()) return Result::fail("flow source not found: " + name);
    out = flowInfoFromDesc(*it, runtime.gridDomains(), &runtime.gridDomainStates());
    return Result::success();
}

Result createSimulationFlowSource(const SimulationFlowSourceInfo& info,
                                  SimulationFlowSourceInfo& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    if (std::any_of(runtime.flowSources().begin(), runtime.flowSources().end(),
                    [&info](const auto& source) { return source.name == info.name; }))
        return Result::fail("flow source already exists: " + info.name);
    RayTrophiSim::SimulationFlowSourceDesc desc;
    Result converted = flowDescFromInfo(info, runtime, desc);
    if (!converted.ok) return converted;
    auto& created = runtime.addFlowSource(desc);
    out = flowInfoFromDesc(created, runtime.gridDomains(), &runtime.gridDomainStates());
    invalidateScriptSimulation();
    return Result::success();
}

Result updateSimulationFlowSource(const std::string& name,
                                  const SimulationFlowSourceInfo& info) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    auto it = std::find_if(runtime.flowSources().begin(), runtime.flowSources().end(),
        [&name](const auto& source) { return source.name == name; });
    if (it == runtime.flowSources().end()) return Result::fail("flow source not found: " + name);
    RayTrophiSim::SimulationFlowSourceDesc desc;
    Result converted = flowDescFromInfo(info, runtime, desc);
    if (!converted.ok) return converted;
    desc.timeline_uid = it->timeline_uid;
    // Keys are animation, not configuration: a property update must not wipe
    // them. This whole-desc assignment silently discarded the keyframe map
    // before flow sources on Fluid domains were keyable and nobody noticed.
    desc.keyframes = it->keyframes;
    *it = std::move(desc);
    invalidateScriptSimulation();
    return Result::success();
}

Result keySimulationFlowSource(const std::string& name,
                               const SimulationFlowSourceKey& key) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    auto it = std::find_if(runtime.flowSources().begin(), runtime.flowSources().end(),
        [&name](const auto& source) { return source.name == name; });
    if (it == runtime.flowSources().end()) return Result::fail("flow source not found: " + name);

    // Merge into any key already at this frame so two calls can key different
    // channels on the same frame without erasing each other.
    auto& stored = it->keyframes[key.frame];
    if (key.has_enabled)  { stored.has_enabled = true;  stored.enabled = key.enabled; }
    if (key.has_position) { stored.has_position = true; stored.position = key.position; }
    if (key.has_velocity) { stored.has_velocity = true; stored.velocity = key.velocity; }
    if (key.has_radius)   { stored.has_radius = true;   stored.radius = std::max(0.001f, key.radius); }
    if (key.has_density)  { stored.has_density = true;  stored.density = std::max(0.0f, key.density); }
    if (key.has_temperature) { stored.has_temperature = true; stored.temperature = std::max(0.0f, key.temperature); }
    if (key.has_fuel)     { stored.has_fuel = true;     stored.fuel = std::max(0.0f, key.fuel); }
    if (key.has_falloff)  { stored.has_falloff = true;  stored.falloff = std::max(0.0f, key.falloff); }
    if (key.has_velocity_coupling) {
        stored.has_velocity_coupling = true;
        stored.velocity_coupling = std::max(0.0f, key.velocity_coupling);
    }
    if (key.has_flow_rate) { stored.has_flow_rate = true; stored.flow_rate = std::max(0.0f, key.flow_rate); }
    invalidateScriptSimulation();
    return Result::success();
}

Result clearSimulationFlowSourceKey(const std::string& name, int frame) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    auto it = std::find_if(runtime.flowSources().begin(), runtime.flowSources().end(),
        [&name](const auto& source) { return source.name == name; });
    if (it == runtime.flowSources().end()) return Result::fail("flow source not found: " + name);
    it->keyframes.erase(frame);
    invalidateScriptSimulation();
    return Result::success();
}

Result removeSimulationFlowSource(const std::string& name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    auto& sources = runtime.flowSources();
    const auto it = std::find_if(sources.begin(), sources.end(),
        [&name](const auto& source) { return source.name == name; });
    if (it == sources.end()) return Result::fail("flow source not found: " + name);
    sources.erase(it);
    invalidateScriptSimulation();
    return Result::success();
}

Result listSimulationColliders(std::vector<SimulationColliderInfo>& out) {
    if (!g_ctx) return notBound();
    const auto& colliders = scriptSimulationRuntime().colliders();
    out.clear();
    out.reserve(colliders.size());
    for (const auto& collider : colliders) out.push_back(colliderInfoFromDesc(collider));
    return Result::success();
}

Result getSimulationCollider(const std::string& name, SimulationColliderInfo& out) {
    if (!g_ctx) return notBound();
    const auto& colliders = scriptSimulationRuntime().colliders();
    const auto it = std::find_if(colliders.begin(), colliders.end(),
        [&name](const auto& collider) { return collider.name == name; });
    if (it == colliders.end()) return Result::fail("simulation collider not found: " + name);
    out = colliderInfoFromDesc(*it);
    return Result::success();
}

Result createSimulationCollider(const SimulationColliderInfo& info,
                                SimulationColliderInfo& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    if (std::any_of(runtime.colliders().begin(), runtime.colliders().end(),
                    [&info](const auto& collider) { return collider.name == info.name; }))
        return Result::fail("simulation collider already exists: " + info.name);
    RayTrophiSim::ParticleColliderDesc desc;
    Result converted = colliderDescFromInfo(info, desc);
    if (!converted.ok) return converted;
    matter::applyObjectSubstance(g_ctx->scene, desc);
    auto& created = runtime.addCollider(desc);
    out = colliderInfoFromDesc(created);
    invalidateScriptSimulation();
    // UI creation starts the asynchronous SDF cook immediately. Scripted
    // creation must use the same path; invalidating the timeline alone never
    // populates sdf_grid_data, so mesh_sdf silently behaved like no collider.
    g_ctx->scene.rebuildSDFColliderAsync(created);
    return Result::success();
}

Result updateSimulationCollider(const std::string& name,
                                const SimulationColliderInfo& info) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    auto& colliders = runtime.colliders();
    auto it = std::find_if(colliders.begin(), colliders.end(),
        [&name](const auto& collider) { return collider.name == name; });
    if (it == colliders.end()) return Result::fail("simulation collider not found: " + name);
    RayTrophiSim::ParticleColliderDesc desc;
    Result converted = colliderDescFromInfo(info, desc);
    if (!converted.ok) return converted;
    if (!matter::colliderMatchesObjectSubstance(g_ctx->scene, desc)) {
        return Result::fail("Collider material follows the object; use substance.set_object");
    }
    *it = std::move(desc);
    invalidateScriptSimulation();
    g_ctx->scene.rebuildSDFColliderAsync(*it);
    return Result::success();
}

Result rebuildSimulationColliderSDF(const std::string& name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& colliders = scriptSimulationRuntime().colliders();
    auto it = std::find_if(colliders.begin(), colliders.end(),
        [&name](const auto& collider) { return collider.name == name; });
    if (it == colliders.end()) return Result::fail("simulation collider not found: " + name);
    if (it->source_mode != RayTrophiSim::ParticleColliderSourceMode::ObjectMeshSDF)
        return Result::fail("simulation collider is not mesh_sdf: " + name);
    it->sdf_grid_data.reset();
    it->sdf_nx = it->sdf_ny = it->sdf_nz = 0;
    g_ctx->scene.rebuildSDFColliderAsync(*it);
    invalidateScriptSimulation();
    return Result::success();
}

Result removeSimulationCollider(const std::string& name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& runtime = scriptSimulationRuntime();
    auto& colliders = runtime.colliders();
    const auto it = std::find_if(colliders.begin(), colliders.end(),
        [&name](const auto& collider) { return collider.name == name; });
    if (it == colliders.end()) return Result::fail("simulation collider not found: " + name);
    colliders.erase(it);
    invalidateScriptSimulation();
    return Result::success();
}

Result resetFluidSimulation() {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    // Reset both the legacy FluidObject bridge and the unified particle/grid
    // runtime used by scripted Gas + APIC domains, including source counters,
    // collider history and the timeline frame cache.
    g_ctx->scene.ensureFluidSimulationSystem();
    g_ctx->scene.resetSimulation();
    return Result::success();
}

Result stepFluidSimulation(float dt) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (dt <= 0.0f) dt = 0.0166667f;

    // Script-authored APIC/gas domains live on ParticleSimulationSystem, while
    // legacy FluidObject instances live on FluidSimulationSystem. Both are
    // registered with SimulationWorld. Calling only the legacy system here left
    // every scripted gas domain, MSF gather and coupling stage completely
    // unstepped even though rt.fluid.step() returned success. Use the same
    // one-shot scheduler path as the main timeline so system ordering, force
    // snapshots and all registered runtimes are exercised exactly once.
    g_ctx->scene.syncSimulationWorld();
    // Scripts panel runs while the timeline is commonly paused. stepOnce()
    // intentionally honours that global mode and would otherwise return before
    // executing any system, despite this API being an explicit manual-step
    // request. Temporarily unpause only for this call and restore the user's
    // timeline state immediately afterwards.
    const auto previousMode = g_ctx->scene.simulation_world.getMode();
    if (previousMode == RayTrophiSim::SimulationMode::Paused)
        g_ctx->scene.simulation_world.setMode(RayTrophiSim::SimulationMode::Realtime);
    g_ctx->scene.simulation_world.stepOnce(dt);
    g_ctx->scene.preserveScriptSimulationPreview();
    publishManualSimulationStep(*g_ctx, dt);
    if (previousMode == RayTrophiSim::SimulationMode::Paused)
        g_ctx->scene.simulation_world.setMode(previousMode);
    const std::string inventory_error = RayTrophiSim::Fluid::gasInventoryStepError(g_ctx->scene);
    if (!inventory_error.empty()) {
        return Result::fail(inventory_error);
    }
    return Result::success();
}

// ---------------------------------------------------------------------------
// Moving a domain (gas OR fluid) -- and everything anchored to it.
//
// ★★★★★ This capability did not exist over IPC at all. A domain could only be
//   moved by dragging its gizmo or typing into the panel, which is exactly why
//   the bug it fixes was never caught: moving the box left its emitters behind,
//   the re-simulated smoke reappeared at the old place, and that reads as a
//   STALE CACHE rather than as stale emitters. Two symptoms, one cause, and the
//   wrong story is the easier one to believe.
//
// ★★ One method for both domain types on purpose. Gas and fluid share
//   SimulationGridDomainDesc; giving them `gas.move_domain` and
//   `fluid.move_domain` would be two bodies that must not diverge, and in this
//   repo they always do.
// ---------------------------------------------------------------------------
Result moveSimulationDomain(const std::string& domain_name, const Vec3& delta,
                            SimulationDomainMoveResult& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!std::isfinite(delta.x) || !std::isfinite(delta.y) || !std::isfinite(delta.z))
        return Result::fail("delta must be finite");

    auto& p_sys = g_ctx->scene.ensureParticleSimulationSystem();
    auto& domains = p_sys.gridDomains();
    std::size_t index = domains.size();
    for (std::size_t i = 0; i < domains.size(); ++i) {
        if (domains[i].name == domain_name) { index = i; break; }
    }
    if (index >= domains.size())
        return Result::fail("no simulation domain named '" + domain_name + "'");

    out.sources_carried = p_sys.translateGridDomain(index, delta);
    const Vec3 mn = Vec3::min(domains[index].bounds_min, domains[index].bounds_max);
    const Vec3 mx = Vec3::max(domains[index].bounds_min, domains[index].bounds_max);
    out.bounds_min = mn;
    out.bounds_max = mx;
    out.center = (mn + mx) * 0.5f;

    // ★★★ The descriptor is not what gets simulated or drawn: the solver and the
    //   RT volume read the published domain STATE, written only by a sim step.
    //   While the timeline is parked -- the normal authoring case -- no step
    //   runs, so without this the box would move in the outliner and stay put on
    //   screen. Same reason the gizmo path calls it.
    p_sys.synchronizeGridDomainsNow();

    // ★★★★ The bake is KEPT. translateGridDomain only ever translates, and a
    //   translated domain's cached cells are still the same cells -- the restore
    //   re-seats them onto the new box (rebaseRestoredGridDomainStates). Telling
    //   the frame loop to adopt the new signature is what stops its own
    //   auto-invalidate from deleting the bake a tick later.
    g_ctx->scene.acceptSimConfigAsBaked();
    g_ctx->scene.requestSimulationTimelineRenderResync();
    resetAccumulation();
    g_ctx->start_render = true;
    ProjectManager::getInstance().markModified();
    return Result::success();
}

} // namespace rtapi
