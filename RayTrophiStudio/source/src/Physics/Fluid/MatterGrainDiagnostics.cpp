#include "Fluid/MatterGrain.h"
#include "Fluid/FluidParticles.h"
#include "Fluid/MatterSubstanceState.h"
#include "Fluid/APICFluidSolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <iterator>
#include <utility>
#include <vector>

namespace RayTrophiSim::Fluid {

nlohmann::json matterGrainPileProfile(const std::vector<Vec3>& centres, float radius) {
    if (centres.size() < 32 || !(radius > 0.0f)) {
        return {{"measured", false}, {"grains", centres.size()}};
    }
    double floor = std::numeric_limits<double>::max();
    for (const auto& c : centres) {
        floor = std::min(floor, double(c.y) - radius);
    }
    // Centre of the pile, not of every grain: grains above the first layer
    // stand in the pile; a monolayer scattered over the floor (bounced or
    // rolled away, piled against a wall) must not drag the axis off-centre.
    double cx = 0.0, cz = 0.0;
    std::size_t stacked = 0;
    for (const auto& c : centres) {
        if (double(c.y) - floor > 3.0 * radius) {
            cx += c.x;
            cz += c.z;
            ++stacked;
        }
    }
    if (stacked == 0) {
        for (const auto& c : centres) {
            cx += c.x;
            cz += c.z;
        }
        stacked = centres.size();
    }
    cx /= double(stacked);
    cz /= double(stacked);
    // Second pass: a clump stacked against a wall is stacked too. Keep the
    // stacked grains within twice their median distance of the first centre.
    {
        std::vector<double> distances;
        for (const auto& c : centres) {
            if (double(c.y) - floor > 3.0 * radius) {
                distances.push_back(std::hypot(double(c.x) - cx, double(c.z) - cz));
            }
        }
        if (distances.size() >= 8) {
            std::nth_element(distances.begin(), distances.begin() + distances.size() / 2,
                distances.end());
            const double reach = 2.0 * distances[distances.size() / 2] + 2.0 * radius;
            double nx = 0.0, nz = 0.0;
            std::size_t kept = 0;
            for (const auto& c : centres) {
                if (double(c.y) - floor > 3.0 * radius &&
                    std::hypot(double(c.x) - cx, double(c.z) - cz) <= reach) {
                    nx += c.x;
                    nz += c.z;
                    ++kept;
                }
            }
            if (kept > 0) {
                cx = nx / double(kept);
                cz = nz / double(kept);
            }
        }
    }
    const double ring = 2.0 * radius;
    std::vector<double> top;
    std::vector<std::size_t> count;
    for (const auto& c : centres) {
        const double distance = std::hypot(double(c.x) - cx, double(c.z) - cz);
        const auto k = static_cast<std::size_t>(distance / ring);
        if (k >= top.size()) {
            top.resize(k + 1, 0.0);
            count.resize(k + 1, 0);
        }
        top[k] = std::max(top[k], double(c.y) + radius - floor);
        ++count[k];
    }
    // The pile is the run of rings from the axis that hold more than a
    // monolayer: coverage = grains x (2r)^2 / ring area, 1 = one square-packed
    // layer. The first thinner ring is the toe; everything outside it is
    // scattered (reported, never fitted -- a few grains against a wall used
    // to make the profile rise outwards and the slope positive).
    std::size_t pile_rings = 0;
    for (std::size_t k = 0; k < top.size(); ++k) {
        const double area = 3.14159265358979 * ring * ring * double(2 * k + 1);
        if (double(count[k]) * ring * ring / area < 1.5) {
            break;
        }
        pile_rings = k + 1;
    }
    std::size_t scattered = 0;
    for (std::size_t k = pile_rings; k < count.size(); ++k) {
        scattered += count[k];
    }
    double peak = 0.0;
    for (std::size_t k = 0; k < pile_rings; ++k) {
        peak = std::max(peak, top[k]);
    }
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    int used = 0;
    for (std::size_t k = 1; k < pile_rings; ++k) {
        if (top[k] < .2 * peak || top[k] > .8 * peak) {
            continue;
        }
        const double x = (double(k) + .5) * ring;
        sx += x;
        sy += top[k];
        sxx += x * x;
        sxy += x * top[k];
        ++used;
    }
    nlohmann::json angle = nullptr;
    const double denominator = used * sxx - sx * sx;
    if (used >= 3 && denominator > 0.0) {
        const double slope = (used * sxy - sx * sy) / denominator;
        if (slope < 0.0) {
            angle = std::atan(-slope) * 57.29577951308232;
        }
    }
    const char* reason = angle != nullptr ? ""
        : pile_rings < 4 ? "no_pile: fewer than 4 rings hold more than a monolayer (grains spread flat)"
        : used < 3 ? "too_few_slope_rings" : "slope_not_decreasing";
    return {{"measured", angle != nullptr}, {"grains", centres.size()},
        {"centre_xz", {cx, cz}}, {"peak_height_m", peak},
        {"base_radius_m", double(pile_rings) * ring}, {"rings_fit", used},
        {"scattered_grains", scattered},
        {"scattered_fraction", double(scattered) / double(centres.size())},
        {"max_extent_m", double(top.size()) * ring},
        {"reason", reason}, {"repose_angle_deg", angle}};
}

nlohmann::json matterGrainDiagnostics(const FluidParticles& p, const MatterGrainParams& params,
                                     const MatterGrainStepReport* report,
                                     const APICSolverParams* owner_params) {
    APICSolverParams fallback;
    fallback.default_substance = "Sand";
    fallback.grain = params;
    const auto& transport = owner_params ? *owner_params : fallback;
    // Liquid parcels of the domain: count, centre height and the 95th
    // percentile height (the free surface, robust to a few splash parcels).
    std::vector<float> liquid_heights;
    double liquid_mass = 0.0, liquid_moment = 0.0;
    for (std::size_t i = 0; i < p.size() && i < p.constitutive_model.size(); ++i) {
        if (p.constitutive_model[i] != static_cast<uint8_t>(MatterConstitutiveModel::Fluid) ||
            i >= p.rest_mass_kg.size() || i >= p.mass_fraction.size()) {
            continue;
        }
        const double mass = double(p.rest_mass_kg[i]) * p.mass_fraction[i];
        liquid_heights.push_back(p.position[i].y);
        liquid_mass += mass;
        liquid_moment += mass * p.position[i].y;
    }
    nlohmann::json liquid_shape = {{"parcels", liquid_heights.size()}};
    if (!liquid_heights.empty()) {
        const auto rank = static_cast<std::size_t>(.95 * double(liquid_heights.size() - 1));
        std::nth_element(liquid_heights.begin(), liquid_heights.begin() + rank, liquid_heights.end());
        liquid_shape["surface_p95_m"] = liquid_heights[rank];
        liquid_shape["center_y_m"] = liquid_mass > 0.0 ? liquid_moment / liquid_mass : 0.0;
    }
    double spin_energy = 0.0, maximum_spin = 0.0;
    double minimum_radius = 1e30, maximum_radius = 0.0, sphere_volume = 0.0;
    std::size_t small_grains = 0, large_grains = 0;
    double angular[3] = {};
    std::vector<Vec3> centres;
    centres.reserve(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) {
        // Liquid parcels of the same domain are not grains: no spin, no pile.
        if (i >= p.rest_mass_kg.size() || i >= p.mass_fraction.size() || i >= p.affine.size() ||
            i >= p.constitutive_model.size() || p.constitutive_model[i] !=
                static_cast<uint8_t>(MatterConstitutiveModel::Granular)) {
            continue;
        }
        const uint32_t tag = i < p.substance_tag.size() ? p.substance_tag[i] : 0u;
        if (substanceTransportOwner(tag, MatterConstitutiveModel::Granular, transport) !=
            MatterTransportOwner::Grain) {
            continue;
        }
        centres.push_back(p.position[i]);
        const auto& a = p.affine[i];
        const Vec3 w = Vec3(a.col1.z - a.col2.y, a.col2.x - a.col0.z,
                            a.col0.y - a.col1.x) * .5f;
        const double mass = double(p.rest_mass_kg[i]) * p.mass_fraction[i];
        const double radius = matterGrainRadius(params, p, i);
        minimum_radius = std::min(minimum_radius, radius);
        maximum_radius = std::max(maximum_radius, radius);
        sphere_volume += 4.18879020478639 * radius * radius * radius;
        if (radius > 0.5 * (params.radius_m + matterGrainMaximumRadius(params))) {
            ++large_grains;
        } else {
            ++small_grains;
        }
        const double inertia = .4 * mass * radius * radius;
        const double w2 = double(w.x) * w.x + double(w.y) * w.y + double(w.z) * w.z;
        spin_energy += .5 * inertia * w2;
        maximum_spin = std::max(maximum_spin, std::sqrt(w2));
        const auto orbital = p.position[i].cross(p.velocity[i]);
        angular[0] += mass * orbital.x + inertia * w.x;
        angular[1] += mass * orbital.y + inertia * w.y;
        angular[2] += mass * orbital.z + inertia * w.z;
    }
    const bool history = params.tangential_stiffness_ratio > 0.0f;
    nlohmann::json runtime = nullptr;
    if (report && report->substeps > 0) {
        runtime = {{"substeps", report->substeps}, {"dispatches", report->dispatches},
            {"sleep_work_mode", report->compact_sleep_work ? "compact" : "dense"},
            {"substep_dt_s", report->substep_dt}, {"substep_limit", report->limit},
            {"max_contacts_per_grain", report->max_contacts},
            {"cfl_contacts_per_grain", report->cfl_contacts},
            {"cfl_stiffness_mass_rate_s2", report->cfl_stiffness_mass_rate_s2},
            {"cfl_contact_budget_retry", report->cfl_budget_retry},
            {"cfl_contacts_exceeded", report->cfl_contacts_exceeded},
            {"neighbour_list_builds", report->list_rebuilds},
            {"neighbour_list_capacity", report->neighbour_list_capacity},
            {"neighbour_list_retries", report->neighbour_list_retries},
            {"contact_history_capacity", report->contact_history_capacity},
            {"contact_history_retries", report->contact_history_retries},
            {"sleeping_grains", report->sleeping_grains},
            {"cost_last_substep", {{"neighbour_candidates", report->neighbour_candidates},
                {"grain_pairs", report->grain_pairs},
                {"history_probes", report->history_probes},
                {"contactless_grains", report->contactless_grains},
                {"collider_nodes_visited", report->collider_nodes_visited}}},
            {"contacts_last_substep", report->contacts},
            {"normal_contact_damping", {
                {"measured", report->contact_damping_measured},
                {"energy_j", report->contact_damping_energy_j},
                {"duration_seconds", report->contact_damping_duration_seconds},
                {"position", {report->contact_damping_position.x,
                    report->contact_damping_position.y, report->contact_damping_position.z}}}},
            {"sliding_contact_work", {{"measured", report->friction_measured},
                {"energy_j", report->friction_energy_j}}},
            {"rolling_twist_contact_work", {{"measured", report->rolling_measured},
                {"energy_j", report->rolling_energy_j}}},
            {"sticking_contacts_last_substep", report->sticking_contacts},
            {"history_reset_this_step", report->history_reset},
            {"history_reset_reason", report->history_reset_reason},
            {"history_remapped", report->history_remapped},
            {"state_resident", report->state_resident},
            {"upload_bytes", report->upload_bytes},
            {"download_bytes", report->download_bytes},
            {"audio_telemetry_enabled", report->audio_telemetry_enabled},
            {"audio_readback_bytes", report->audio_readback_bytes},
            {"diagnostics_readback_bytes", report->diagnostics_readback_bytes},
            {"transfer_batches", report->transfer_batches},
            {"host_ms", {{"order", report->host_order_ms}, {"prepare", report->host_prepare_ms},
                {"gpu_wait", report->gpu_wait_ms}, {"publish", report->host_publish_ms},
                {"merge", report->host_merge_ms}, {"coupling", report->host_coupling_ms},
                {"motion", report->host_motion_ms}, {"upload", report->upload_ms},
                {"download", report->download_ms}, {"step_total", report->host_step_ms}}},
            {"cell_order", {{"disorder", report->cell_order_disorder},
                {"resorted", report->cell_resorted}}},
            {"working_set_bytes", report->working_set_bytes},
            {"mpm_contact", {{"parcels", report->mpm_parcels},
                {"events", report->mpm_contact_events},
                {"grain_impulse_magnitude_n_s", report->mpm_contact_impulse},
                {"max_neighbours", report->mpm_contact_max_neighbours},
                {"momentum_residual_n_s", report->mpm_contact_momentum_residual},
                {"schedule", report->common_clock
                    ? "shared_transport_contact_advection" : "continuum_frame_then_dem_substep_contact"}}},
            {"common_clock", {{"enabled", report->common_clock},
                {"transport_steps", report->substeps},
                {"continuum_substeps", report->common_continuum_substeps},
                {"dem_substeps_per_continuum", report->dem_substeps_per_continuum},
                {"continuum_grid_steps", report->liquid_substeps},
                {"liquid_reaction_on_gpu", report->liquid_reaction_on_gpu},
                {"liquid_support", report->liquid_support_dynamic
                    ? "device_rebin_each_tick" : "frame_sparse_cfd_dem"}}},
            {"collider_faces", report->collider_faces},
            {"collider_objects", report->collider_objects},
            {"collider_blas_builds", report->collider_blas_builds},
            {"collider_raw_objects", report->collider_raw_objects},
            {"collider_refit_dispatches", report->collider_refit_dispatches},
            {"collider_upload_bytes", report->collider_upload_bytes},
            {"ice_faces", report->ice_faces},
            {"closed_collider_faces", report->closed_collider_faces},
            {"pore_heat_mixed_j", report->pore_heat_mixed_j},
            {"collider_speed_max_m_s", report->collider_speed_max},
            {"separation_speed_cap_m_s", report->separation_speed_cap_m_s},
            {"field_acceleration_max_m_s2", report->field_acceleration_max},
            {"collider_manifold_truncated", report->collider_manifold_truncated}};
    }
    nlohmann::json liquid = nullptr;
    if (report) {
        const auto vec = [](const Vec3& v) { return nlohmann::json{v.x, v.y, v.z}; };
        liquid = {{"grains", report->grains}, {"liquid_parcels", report->liquid_parcels},
            {"coupling_enabled", report->coupling_enabled},
            {"coupled_grains", report->coupled_grains},
            {"drag_impulse_n_s", vec(report->drag_impulse)},
            {"buoyancy_impulse_n_s", vec(report->buoyancy_impulse)},
            {"liquid_reaction_n_s", vec(report->liquid_reaction)},
            {"momentum_residual_n_s", report->momentum_residual},
            {"unmatched_impulse_n_s", report->unmatched_impulse},
            {"max_drag_coefficient_kg_s", report->max_drag_coefficient},
            {"max_submerged_fraction", report->max_submerged_fraction},
            {"gas_coupled_grains", report->gas_coupled_grains},
            {"gas_drag_impulse_n_s", vec(report->gas_drag_impulse)},
            {"gas_reaction_n_s", vec(report->gas_reaction)},
            {"gas_momentum_residual_n_s", report->gas_momentum_residual},
            {"gas_limited_cells", report->gas_limited_cells},
            {"gas_max_relative_speed_m_s", report->gas_max_relative_speed},
            {"speed_max_m_s", report->liquid_speed_max},
            {"speed_p99_m_s", report->liquid_speed_p99},
            {"liquid_substeps", report->liquid_substeps},
            {"model", report->volume_exclusion
                ? "di_felice_implicit_pair_drag+porous_projection_liquid_acceleration_force"
                : "di_felice_implicit_pair_drag+hydrostatic_buoyancy"},
            {"volume_exclusion", report->volume_exclusion},
            {"pressure_force", report->pressure_force},
            {"pressure_impulse_n_s", vec(report->pressure_impulse)},
            {"porous_cells", report->porous_cells},
            {"max_solid_fraction", report->max_solid_fraction},
            {"shape", liquid_shape},
            {"wet", {{"enabled", report->wet_grains},
                {"wet_grains", report->wet_grain_count},
                {"liquid_bridges_last_substep", report->liquid_bridges},
                {"grain_water_kg", report->grain_water_kg},
                {"absorbed_kg", report->absorbed_kg},
                {"evaporated_kg", report->evaporated_kg},
                {"water_balance_error_kg", report->water_balance_error_kg},
                {"max_saturation", report->max_grain_saturation},
                {"bridge_model", "willett_2000_pendular"}}}};
    }
    // What set the substep; present on a held frame too (no runtime block then).
    nlohmann::json cfl_terms = nullptr;
    if (report && report->cfl.measured) {
        const auto& c = report->cfl;
        cfl_terms = {{"minimum_mass_kg", c.minimum_mass_kg},
            {"contact_stiffness_n_m", c.contact_stiffness_n_m},
            {"bridge_stiffness_n_m", c.bridge_stiffness_n_m},
            {"minimum_bridge_volume_m3", c.minimum_bridge_volume_m3},
            {"effective_stiffness_n_m", c.effective_stiffness_n_m},
            {"effective_source", c.effective_source},
            {"aggregate_damping_ratio", c.aggregate_damping_ratio},
            {"measured_damping_rate_s", c.measured_damping_rate_s},
            {"accuracy_dt_s", c.accuracy_dt_s}, {"stability_dt_s", c.stability_dt_s},
            {"travel_dt_s", c.travel_dt_s}, {"contacts_assumed", c.contacts_assumed},
            {"requested_substeps", c.requested_substeps}, {"substeps", c.substeps},
            {"max_substeps", c.max_substeps}, {"stiffness_scale", c.stiffness_scale},
            {"capped", c.capped},
            {"bridge_min_volume_fraction", kMatterGrainBridgeMinVolumeFraction}};
    }
    nlohmann::json contact_probe = {{"measured", false}};
    if (report && report->contact_probe.measured) {
        const auto& probe = report->contact_probe;
        static constexpr const char* sleep_keys[] = {
            "frame_contact_skips", "frame_contact_solves", "frame_periodic_audits",
            "frame_neighbour_audits_consumed", "frame_new_neighbour_audit_requests",
            "final_linear_speed_blocked", "final_spin_speed_blocked",
            "final_force_balance_blocked", "final_torque_balance_blocked",
            "final_coupling_blocked", "final_fresh_history", "final_context_reset",
            "final_rest_time_pending", "final_rest_eligible", "final_sampled_grains",
            "final_sleep_disabled"
        };
        static_assert(std::size(sleep_keys) == 16);
        nlohmann::json sleep_probe = {
            {"counts_valid", !probe.sleep_counter_overflow},
            {"grains", probe.sleep_probe_grains},
            {"final_snapshot_complete", !probe.sleep_counter_overflow &&
                probe.sleep_counters[14] == probe.sleep_probe_grains}
        };
        for (std::size_t index = 0; index < probe.sleep_counters.size(); ++index) {
            sleep_probe[sleep_keys[index]] = probe.sleep_counters[index];
        }
        nlohmann::json failure_stages = nlohmann::json::array();
        for (const auto& stage : {std::pair<uint32_t, const char*>{32u, "collider_closest_point"},
                {64u, "substep_input"}, {128u, "contact_force"}, {256u, "integration"},
                {512u, "collider_normal"}}) {
            if ((probe.overflow_bits & stage.first) != 0u) {
                failure_stages.push_back(stage.second);
            }
        }
        contact_probe = {{"measured", true}, {"overflow_bits", probe.overflow_bits},
            {"sleep", sleep_probe},
            {"failure_stages", failure_stages},
            {"output_finite", probe.output_finite},
            {"contact_metrics_measured", probe.first_bucket_overflow_substep != 0},
            {"first_bucket_overflow_substep", probe.first_bucket_overflow_substep},
            {"overflow_grain_index", probe.overflow_grain_index},
            {"overflow_bucket_population", probe.overflow_bucket_population},
            {"overflow_cell_population", probe.overflow_cell_population},
            {"peak_bucket_population", probe.peak_bucket_population},
            {"max_grain_overlap_fraction", probe.max_grain_overlap_fraction},
            {"max_collider_overlap_fraction", probe.max_collider_overlap_fraction},
            {"max_speed_m_s", probe.max_speed_m_s},
            {"max_acceleration_m_s2", probe.max_acceleration_m_s2},
            {"max_collider_contacts", probe.max_collider_contacts}};
    }
    return {{"transport_owner", params.enabled ? "grain" : "mpm"},
        {"contact_probe", contact_probe},
        {"solver", history ? "force_dem_cundall_strack_candidate"
                           : "force_dem_viscous_sliding_candidate"},
        {"collider_structure", "flat_bvh"}, {"max_support_contacts", 12},
        {"max_surface_patches", 12}, {"contact_shader_revision", kMatterGrainShaderRevision},
        {"contact_budget", report && report->substeps > 0 ? report->contact_history_capacity :
            (matterGrainMaximumRadius(params) > params.radius_m ? 64u :
                static_cast<uint32_t>(kMatterGrainContactBudget))}, {"runtime", runtime},
        {"cfl_terms", cfl_terms},
        {"rolling_model", params.rolling_friction > 0.0f ? "epsd2_spring" : "none"},
        {"pile", matterGrainPileProfile(centres, params.radius_m)},
        {"neighbour_structure", "verlet_list_fixed_buckets"},
        {"size_population", {{"count", centres.size()},
            {"radius_min_m", centres.empty() ? nlohmann::json(nullptr) : nlohmann::json(minimum_radius)},
            {"radius_max_m", centres.empty() ? nlohmann::json(nullptr) : nlohmann::json(maximum_radius)},
            {"sphere_volume_m3", sphere_volume}, {"small_count", small_grains},
            {"large_count", large_grains}}},
        {"radius_m", params.radius_m}, {"radius_max_m", matterGrainMaximumRadius(params)},
        {"size_distribution", params.size_distribution}, {"size_seed", params.size_seed},
        {"large_grain_fraction", params.large_grain_fraction}, {"spin_energy_j", spin_energy},
        {"max_spin_rad_s", maximum_spin},
        {"angular_momentum_kg_m2_s", {angular[0], angular[1], angular[2]}},
        {"history_static_friction", history}, {"wet_coupling", params.wet_grains},
        {"liquid", liquid}, {"fluid_coupling_setting", params.fluid_coupling},
        {"dissipation_heat_coupled", false}, {"frame_end_host_publication", true}};
}

} // namespace RayTrophiSim::Fluid
