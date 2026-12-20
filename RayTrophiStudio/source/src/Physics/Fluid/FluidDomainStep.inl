// Statement fragment included inside ParticleSimulationSystem::stepGridDomains.
// Its locals and types come from ParticleSimulation.cpp, not a standalone unit.
#if !defined(__INTELLISENSE__) || defined(RT_FLUID_DOMAIN_STEP_CONTEXT)

            const auto fluid_step_begin = SimulationClock::now();
            RTPERF_FRAME_SCOPE("sim.fluid.grid");
            SimulationTransferProbeScope fluid_transfer_probe(
                context.compute, state.fluid_transfer_stats);
            bool domain_device_owned = false;
            if (i < grid_domains_.size() && i < grid_domain_compute_buffers_.size()) {
                auto& domain_bufs = grid_domain_compute_buffers_[i];
                if (domain_bufs.residency.owner == Fluid::ParticleDataOwner::Device) {
                    const bool force_fields_cpu =
                        context.force_snapshot && !context.force_snapshot->empty() &&
                        !(context.compute &&
                          context.compute->backendType() == ComputeBackendType::VulkanCompute &&
                          context.force_compute_buffer && context.force_compute_buffer->valid());
                    const bool still_eligible =
                        Fluid::canKeepDomainDeviceResident(
                            grid_domains_[i], state, grid_domains_[i].fluid_params,
                            domain_bufs.residency.cached_mixed_models, false) &&
                        !force_fields_cpu && !settling_ && !msf_fields_live &&
                        domain_bufs.residency.device_particle_count == state.particles.size() &&
                        domain_bufs.residency.device_state_version == state.version;
                    if (!still_eligible) {
                        syncDomainParticlesToHost(i, context.compute);
                    } else {
                        domain_device_owned = true;
                    }
                }
                if (!domain_device_owned) {
                    FluidGpuParticleUpload::invalidate(domain_bufs);
                }
            }
            // The domain's physics come from its Default Substance, every step,
            // so an edit to the substance reaches the solver without a second
            // copy anywhere. Written on the descriptor itself: panel and IPC
            // reads see what the solver runs.
            if (i < grid_domains_.size()) {
                static std::string s_last_substance_error;
                std::string substance_error;
                if (!Fluid::resolveDomainSubstancePhysics(grid_domains_[i].fluid_params,
                        state.voxel_size, world_thermal_.scale(), substance_error)) {
                    if (substance_error != s_last_substance_error) {
                        SCENE_LOG_WARN("[Fluid] " + grid_domains_[i].name + ": " + substance_error +
                                       "; the domain keeps its last resolved physics");
                    }
                }
                s_last_substance_error = substance_error;
                if (!domain_device_owned) {
                    // On the descriptor too, so panel and IPC read what runs.
                    Fluid::adoptParcelLiquidSubstance(grid_domains_[i].fluid_params,
                        state.particles, state.voxel_size, world_thermal_.scale());
                }
            }
            auto fluid_params = (i < grid_domains_.size())
                ? grid_domains_[i].fluid_params
                : Fluid::APICSolverParams{};
            if (!domain_device_owned) {
                Fluid::refreshMatterConstitutiveModels(state.particles, fluid_params);
                Fluid::resolveParticleGranularPhysics(fluid_params, state.particles);
            }
            const float position_density_relaxation_s = DomainScheduler::gpuResidentEnabled()
                ? 0.0f : fluid_params.density_relaxation_s;
            fluid_params.density_relaxation_s = 0.0f;
            // Pore-enabled dry runs must keep the same solver when water arrives
            // or wet response is toggled; saturation zero is the neutral limit.
            const bool mixed_models = domain_device_owned
                ? grid_domain_compute_buffers_[i].residency.cached_mixed_models
                : (matter_domain &&
                    (fluid_params.grain.enabled || fluid_params.pore_exchange.enabled ||
                     fluid_params.pore_exchange.wet_response_enabled ||
                     Fluid::requiresMatterModelBatch(state.particles,
                         fluid_params.granular_enabled) ||
                     Fluid::needsMatterPoreTransport(state.particles, fluid_params.pore_exchange)));
            // The grain solver owns every granular carrier; the legacy MPM
            // granular switch must not change Auto ownership, mass or radius.
            const bool mixed_legacy_granular = fluid_params.granular_enabled &&
                !fluid_params.grain.enabled;
            if (!mixed_models && !domain_device_owned) {
                const auto model = Fluid::resolveSingleMatterModel(
                    state.particles, mixed_legacy_granular);
                if (model == Fluid::MatterConstitutiveModel::Fluid) {
                    fluid_params.granular_enabled = false;
                } else if (model == Fluid::MatterConstitutiveModel::Granular) {
                    fluid_params.granular_enabled = true;
                }
            }
            const auto mixed_ids_before = (mixed_models && !domain_device_owned)
                ? state.particles.particle_id : std::vector<uint64_t>{};
            const auto mixed_velocity_before = (mixed_models && !domain_device_owned)
                ? state.particles.velocity : std::vector<Vec3>{};
            if (mixed_models) {
                fluid_params.granular_enabled = false;
                fluid_params.mixed_working_set_budget_bytes =
                    i < grid_domains_.size() && grid_domains_[i].enforce_resource_budget
                    ? static_cast<std::size_t>(grid_domains_[i].resource_budget_mb) * 1024 * 1024
                    : 0;
            }
            if (!domain_device_owned) {
                if (fluid_params.grain.enabled) {
                    Fluid::ensureMatterGrainRestMasses(state.particles, fluid_params.grain,
                        Fluid::domainSubstance(fluid_params), mixed_legacy_granular);
                }
                Fluid::ensureFluidParticleRestMasses(
                    state.particles,
                    Fluid::domainSubstance(fluid_params),
                    state.voxel_size,
                    fluid_params.particles_per_cell, mixed_legacy_granular);
            }
            // Mirror the domain wall mode onto the particle solver so "Open
            // (Outflow)" actually drains instead of clamping like a sealed box.
            if (i < grid_domains_.size()) {
                switch (grid_domains_[i].boundary_mode) {
                    case SimulationGridDomainBoundaryMode::Open:
                        fluid_params.boundary = Fluid::APICSolverParams::BoundaryMode::Open;
                        break;
                    case SimulationGridDomainBoundaryMode::Periodic:
                        fluid_params.boundary = Fluid::APICSolverParams::BoundaryMode::Periodic;
                        break;
                    case SimulationGridDomainBoundaryMode::Closed:
                    default:
                        fluid_params.boundary = Fluid::APICSolverParams::BoundaryMode::Closed;
                        break;
                }
            }
            const float motion_coupling = std::clamp(fluid_params.domain_motion_coupling, 0.0f, 1.0f);
            const float motion_mag =
                std::abs(state.domain_motion_delta.x) +
                std::abs(state.domain_motion_delta.y) +
                std::abs(state.domain_motion_delta.z);
            Vec3 container_velocity_delta =
                (dt > 1e-6f && motion_coupling > 0.0f && motion_mag > 1e-7f)
                    ? state.domain_motion_delta * (motion_coupling / dt)
                    : Vec3(0.0f, 0.0f, 0.0f);
            // The delta may have accumulated over many UI syncs since the last
            // step (dragging the gizmo with the timeline parked). Dividing a
            // whole drag by one step's dt would launch the liquid, so cap the
            // impulse at the solver's own velocity ceiling — a big drag then
            // reads as a hard slosh instead of an explosion.
            {
                const float impulse = container_velocity_delta.length();
                const float ceiling = std::max(0.0f, fluid_params.max_velocity);
                if (ceiling > 0.0f && impulse > ceiling) {
                    container_velocity_delta = container_velocity_delta * (ceiling / impulse);
                }
            }
            // Consumed: clear it so the next step does not re-apply the same
            // motion. This is the ONLY place that clears it for a fluid domain.
            state.domain_motion_delta = Vec3(0.0f, 0.0f, 0.0f);
            bool gpu_integrated_forces = false;
            // True once force fields have been evaluated on the CPU (force-field
            // branch below). The forces are then already baked into the particle
            // velocities, so the downstream step() calls must NOT re-apply them and
            // the container-velocity fold must not run twice — even if the GPU
            // upload that follows fails and we drop back to a CPU P2G.
            bool cpu_forces_applied = false;
            const bool fluid_gpu_requested = (i < grid_domains_.size()) &&
                (grid_domains_[i].backend == SimulationDomainBackend::GPU_CUDA ||
                 grid_domains_[i].backend == SimulationDomainBackend::GPU_Vulkan);
            const bool fluid_gpu_compute_available =
                context.compute && context.compute->supportsDispatch();
            const bool gpu_body_force_supported =
                context.compute &&
                context.compute->backendType() == ComputeBackendType::VulkanCompute &&
                context.force_compute_buffer &&
                (context.force_snapshot == nullptr ||
                 context.force_snapshot->empty() ||
                 context.force_compute_buffer->valid());
            const bool force_fields_require_cpu =
                context.force_snapshot && !context.force_snapshot->empty() &&
                !gpu_body_force_supported;
            // A mixed Vulkan step carrying MPM parcels (granular or elastic)
            // integrates gravity and packed fields on its own substeps
            // (MatterSubstepForces); only the container motion stays a frame
            // impulse here. CPU-only fields keep the once-per-frame path.
            const bool mpm_substep_forces = mixed_models && fluid_gpu_requested &&
                !fluid_params.grain.enabled && !force_fields_require_cpu &&
                (domain_device_owned
                    ? grid_domain_compute_buffers_[i].residency.cached_has_granular
                    : std::any_of(state.particles.constitutive_model.begin(),
                        state.particles.constitutive_model.end(), [&](auto value) {
                            const auto model = static_cast<Fluid::MatterConstitutiveModel>(value);
                            return model == Fluid::MatterConstitutiveModel::Granular ||
                                model == Fluid::MatterConstitutiveModel::Elastic ||
                                (model == Fluid::MatterConstitutiveModel::Auto &&
                                 mixed_legacy_granular);
                        }));
            if (fluid_gpu_requested &&
                fluid_gpu_compute_available &&
                i < grid_domain_compute_buffers_.size()) {
                auto& gpu_buffers = grid_domain_compute_buffers_[i];
                if (ensureGridDomainComputeBuffers(*context.compute, gpu_buffers, state.grid)) {
                    if (fluid_params.grain.enabled) {
                    } else if (mpm_substep_forces) {
                        if (motion_mag > 1e-7f) {
                            if (domain_device_owned) {
                                syncDomainParticlesToHost(i, context.compute);
                                domain_device_owned = false;
                            }
                            for (auto& velocity : state.particles.velocity) {
                                velocity = velocity + container_velocity_delta;
                            }
                        }
                        gpu_integrated_forces = domain_device_owned
                            ? true
                            : ensureGpuFluidParticleBuffers(state, context.compute, gpu_buffers);
                    } else if (!force_fields_require_cpu) {
                        gpu_integrated_forces = runGpuFluidParticleIntegrateForces(state,
                                                                                   fluid_params,
                                                                                   container_velocity_delta,
                                                                                   dt,
                                                                                   context.time_seconds,
                                                                                   context.force_compute_buffer,
                                                                                   context.compute,
                                                                                   gpu_buffers,
                                                                                   !domain_device_owned);
                    } else {
                        // Force fields are CPU-only (noise / wind surface-drag are not
                        // ported to the device). Evaluate them on the CPU, fold in the
                        // container velocity, then UPLOAD the post-force particle state
                        // so GPU P2G / pressure / G2P still run on the device. Only the
                        // cheap force accumulation stays on the CPU — the heavy scatter
                        // and pressure solve no longer fall back just because a force
                        // field (e.g. wind) is active.
                        Fluid::applyExternalForces(state.particles, state.grid, fluid_params,
                                                   context.force_snapshot, context.time_seconds, dt);
                        cpu_forces_applied = true;
                        if (motion_mag > 1e-7f) {
                            const std::size_t pc = state.particles.velocity.size();
                            for (std::size_t pi = 0; pi < pc; ++pi)
                                state.particles.velocity[pi] =
                                    state.particles.velocity[pi] + container_velocity_delta;
                        }
                        // Upload the post-force state for GPU P2G. If this fails the
                        // forces stay correctly applied on the CPU (cpu_forces_applied);
                        // the step falls back to a CPU P2G without re-integrating.
                        gpu_integrated_forces =
                            ensureGpuFluidParticleBuffers(state, context.compute, gpu_buffers);
                    }
                }
            }
            if (!gpu_integrated_forces && !cpu_forces_applied && motion_mag > 1e-7f) {
                const std::size_t particle_count = state.particles.velocity.size();
                for (std::size_t pi = 0; pi < particle_count; ++pi) {
                    state.particles.velocity[pi] = state.particles.velocity[pi] + container_velocity_delta;
                }
            }
            // Remove LAST step's solid-phase overlay before the voxelizer runs,
            // so its cache compares a pure collider mask against a collider
            // signature. Consume-before-service: see clearSubstanceSolidOverlay.
            clearSubstanceSolidOverlay(state.grid);
            prepareKinematicColliderGrid(state.grid);
            // Stamp the active collider set into grid.solid[] every step so
            // Fluid::step's pressure projection + enforceSolidBoundaries see
            // up-to-date boundaries (works for moving/scaled colliders too).
            bool has_kinematic_solids = false;
            {
            RTPERF_FRAME_SCOPE("sim.fluid.voxelize_colliders");
            // mesh_bvh shells query their distance on the GPU (P3); a failure
            // falls back to the CPU loop for that collider and is reported.
            last_collider_query_gpu_ = false;
            last_collider_query_ms_ = 0.0;
            last_collider_query_error_.clear();
            const std::function<bool(const ParticleColliderDesc&, const Fluid::ColliderQueryLattice&,
                                     std::vector<float>&)> gpu_mesh_query =
                [&](const ParticleColliderDesc& collider, const Fluid::ColliderQueryLattice& lattice,
                    std::vector<float>& distance) {
                    if (!context.compute || !context.compute->supportsDispatch() ||
                        !collider.local_triangles_cache) {
                        return false;
                    }
                    std::string query_error;
                    const bool ok = collider_gpu_query_.query(*context.compute,
                        collider.local_triangles_cache.get(), collider.last_mesh_cache_version,
                        *collider.local_triangles_cache, lattice, distance, query_error);
                    last_collider_query_ms_ += collider_gpu_query_.lastMilliseconds();
                    last_collider_query_gpu_ = last_collider_query_gpu_ || ok;
                    if (!ok) last_collider_query_error_ = query_error;
                    return ok;
                };
            voxelizeCollidersIntoGrid(state.grid,
                                       colliders_,
                                       collider_bounds_resolver_,
                                       collider_obb_resolver_,
                                       &collider_velocities_,
                                       nullptr,
                                       nullptr,
                                       true,
                                       &gpu_mesh_query);
            has_kinematic_solids = voxelizeKinematicColliders(
                state.grid,
                kinematic_samples,
                KinematicConsumerFluid | KinematicConsumerGranular,
                &kinematic_stamp_counts_);
            appendKinematicStampRecords(
                kinematic_stamp_log_,
                i < grid_domains_.size() ? grid_domains_[i].name : std::string(),
                KinematicConsumerFluid | KinematicConsumerGranular,
                context.frame,
                kinematic_samples,
                kinematic_stamp_counts_);
            }
            // Cached/deforming colliders can enclose particles that were valid
            // in the previous frame. Recover before P2G so neither the pressure
            // grid nor SurfaceSDF density sees hidden liquid inside solid cells.
            // MPM parcels on a collider with a distance stay where they are
            // (a curved surface leaves resting parcels in a cell whose centre
            // is solid) and take the true-surface safety push instead; the
            // header says what the teleport did to them.
            const bool auto_is_mpm = mixed_models ? mixed_legacy_granular
                                                  : fluid_params.granular_enabled;
            const std::size_t solid_recovery_count =
                (domain_device_owned || fluid_params.grain.enabled) ? 0 :
                    Fluid::recoverParticlesFromSolidCells(state.particles, state.grid, 6,
                                                          true, auto_is_mpm);
            std::size_t mpm_surface_push_count = 0u;
            if (!domain_device_owned && !fluid_params.grain.enabled) {
                // The push reads only granular_enabled (Auto ownership).
                const bool granular_was = fluid_params.granular_enabled;
                fluid_params.granular_enabled = auto_is_mpm;
                mpm_surface_push_count = Fluid::applyMpmParticleContact(
                    state.particles, state.grid, fluid_params, dt);
                fluid_params.granular_enabled = granular_was;
            }
            // GPU particle buffers were uploaded before collider voxelization.
            // Recovery changes positions on the host, so refresh the particle
            // buffers instead of changing physics models for one frame. The old
            // CPU fallback made granular piles alternate between MPM and liquid
            // pressure whenever a collider recovered even one parcel, observed
            // as a perpetual boiling layer at the contact surface.
            if (solid_recovery_count + mpm_surface_push_count > 0u && fluid_gpu_requested &&
                fluid_gpu_compute_available && context.compute &&
                i < grid_domain_compute_buffers_.size()) {
                gpu_integrated_forces = ensureGpuFluidParticleBuffers(
                    state, context.compute, grid_domain_compute_buffers_[i]);
            }

            // ── Thermal liquid: cooling, then freeze/melt ────────────────────
            // HERE, between the collider stamp and the solid-phase overlay:
            // cooling must see colliders as cold surfaces but not the overlay
            // (that is the wax itself), and the overlay must see this frame's
            // frozen set. Both calls are no-ops when the chain is off, except
            // that updateThermalFreeze clears any frozen flag left behind.
            state.thermal_stats = Fluid::ThermalLiquidStats{};
            // A seed settle moves no heat: it is not time (MatterSeedSettle).
            if (!domain_device_owned && i < grid_domains_.size() && !settling_) {
                RTPERF_FRAME_SCOPE("sim.fluid.thermal_cool_freeze");
                const float ambient_kelvin =
                    fluidDomainAmbientKelvin(grid_domains_[i], world_thermal_);
                // Thermal force fields heat matter parcels too (snow under a
                // heat field melts), with the MSF profile and stacking.
                static std::vector<MaterialStateFieldSystem::ThermalSource> s_heat_sources;
                collectThermalSources(context.force_snapshot, s_heat_sources);
                // Collider surfaces with an MSF shell trade real heat with the
                // liquid (a heated pot warms its water, an ice tray freezes it).
                // Host temperatures are one readback behind; keep them coming.
                static std::vector<float> s_shell_cap, s_shell_k, s_shell_q;
                const bool shell_contact =
                    fluid_params.thermal_liquid_enabled &&
                    !material_state_fields_.fields().empty() &&
                    material_state_fields_.gatherThermalContact(
                        state.grid.origin, state.grid.voxel_size,
                        state.grid.nx, state.grid.ny, state.grid.nz,
                        world_thermal_.scale(), s_shell_cap, s_shell_k);
                if (fluid_params.thermal_liquid_enabled &&
                    !material_state_fields_.fields().empty()) {
                    material_state_fields_.requestReadback();
                }
                // Use the same unique gas owner as all phase/heat producers.
                const bool air_through_gas = fluid_gas_owner[i] >= 0;
                Fluid::coolThermalLiquid(state.particles, state.grid, fluid_params,
                                         ambient_kelvin, dt, state.thermal_stats,
                                         &s_heat_sources, air_through_gas,
                                         shell_contact ? &s_shell_cap : nullptr);
                if (shell_contact) {
                    Fluid::exchangeLiquidSolidContact(state.particles, state.grid, fluid_params,
                                                      dt, s_shell_cap, s_shell_k, s_shell_q,
                                                      state.thermal_stats);
                    material_state_fields_.depositThermalContactHeat(
                        state.grid.origin, state.grid.voxel_size,
                        state.grid.nx, state.grid.ny, state.grid.nz,
                        world_thermal_.scale(), s_shell_cap, s_shell_q);
                }
                if (fluid_params.thermal_liquid_enabled || !s_heat_sources.empty()) {
                    Fluid::conductThermalLiquid(state.particles, state.grid, fluid_params,
                                                dt, state.thermal_stats);
                }
                // Grains carry their own temperature through the same chain
                // (2026-10-19): liquid film, air film and grain contact inside
                // each cell; conduction between cells ran just above. The air
                // is the domain's gas lane, and only where it simulates one -
                // the same rule as the grain drag: a gas lane that never
                // stepped holds no air temperature to trade with.
                if (fluid_params.grain.enabled &&
                    (fluid_params.thermal_liquid_enabled || !s_heat_sources.empty())) {
                    FluidSim::FluidGrid* grain_air =
                        matter_domain && state.gas_stats.stepped ? &Fluid::gasGrid(state) : nullptr;
                    Fluid::MatterGrainGasAir grain_gas_air{ambient_kelvin,
                                                           world_thermal_.ambientNormalized(),
                                                           world_thermal_.scale().kelvin_per_unit};
                    {
                        const auto combustion_air =
                            Fluid::gasCombustionAir(grid_domains_[i], state, world_thermal_);
                        grain_gas_air.vapour_kg = combustion_air.vapour_kg;
                        grain_gas_air.vapour_cells = combustion_air.vapour_cells;
                        grain_gas_air.vapour_molar = combustion_air.vapour_molar;
                        grain_gas_air.cell_volume = combustion_air.cell_volume;
                        // P9: a device-owned inventory left the host pointer
                        // null and grains read the air as dry. Bring the
                        // vapour column home once, only when grains trade with
                        // this air (cells x 4 bytes).
                        static std::vector<float> s_grain_vapour;
                        if (grain_air && !grain_gas_air.vapour_kg &&
                            combustion_air.vapour_molar > 0.0f && context.compute) {
                            const auto handle = Fluid::gasCombustionVapourBuffer(state);
                            const std::size_t cells = Fluid::gasGrid(state).getCellCount();
                            const std::size_t bytes = cells * sizeof(float);
                            if (handle.valid() && cells > 0 &&
                                context.compute->getBufferSize(handle) >= bytes) {
                                s_grain_vapour.resize(cells);
                                if (context.compute->downloadBuffer(handle, s_grain_vapour.data(), bytes)) {
                                    grain_gas_air.vapour_kg = s_grain_vapour.data();
                                    grain_gas_air.vapour_cells = cells;
                                }
                            }
                        }
                    }
                    Fluid::exchangeMatterGrainHeat(state.particles, state.grid, fluid_params,
                        grain_air, grain_gas_air,
                        fluid_params.thermal_liquid_enabled ? ambient_kelvin : 0.0f,
                        shell_contact ? &s_shell_cap : nullptr, dt, state.thermal_stats);
                }
                const uint64_t phase_event_id =
                    (matter_exchange_step_ << 32u) |
                    (static_cast<uint64_t>(i & 0xffffu) << 16u) |
                    uint64_t{0xF000u};
                Fluid::updateThermalFreezeAndRecord(
                    grid_domains_[i], state, fluid_params, phase_event_id,
                    matter_exchange_ledger_, !s_heat_sources.empty());
                // Natural convection carries the heat a wall or a field puts
                // in through the whole liquid (a pot boils, not just its skin).
                if (fluid_params.thermal_liquid_enabled || !s_heat_sources.empty()) {
                    Fluid::applyThermalConvection(state.particles, fluid_params, dt,
                                                  state.thermal_stats);
                }
            }
            const bool frozen_present = state.thermal_stats.frozen_particles > 0;
            // Convection also edits host velocities after the device force pass.
            const bool host_velocity_edited =
                frozen_present || state.thermal_stats.convecting_particles > 0;
            // The freeze pass pinned velocities on the HOST. The force pass
            // already uploaded post-force velocities to the device, and GPU P2G
            // reuses that copy — so a frozen parcel would still splat gravity
            // into the grid. Refresh, exactly as the solid-recovery path above.
            if (host_velocity_edited && gpu_integrated_forces && context.compute &&
                i < grid_domain_compute_buffers_.size()) {
                gpu_integrated_forces = ensureGpuFluidParticleBuffers(
                    state, context.compute, grid_domain_compute_buffers_[i]);
            }

            // ── Solid-phase substances → grid.solid overlay ──────────────────
            // Tags first: this list is what tells the particle stages "I AM the
            // solid" apart from "I am inside one", and the same list decides
            // whether the overlay is built at all.
            static std::vector<uint32_t> s_solid_tags;
            if (i < grid_domains_.size()) {
                Fluid::collectMatterStaticTags(grid_domains_[i], s_solid_tags);
            } else {
                s_solid_tags.clear();
            }
            std::size_t solid_phase_cell_count = 0;
            std::size_t solid_phase_particle_count = 0;
            // Anything that makes a parcel "the solid": a solid substance tag, or
            // a frozen thermal-liquid parcel. Every consumer below that used to
            // ask "are there solid tags?" really asks this.
            const bool solid_parcels_present = !s_solid_tags.empty() || frozen_present;
            if (solid_parcels_present) {
                RTPERF_FRAME_SCOPE("sim.fluid.solid_overlay");
                // ★ THE FILL THRESHOLD IS TIED TO THE SEED DENSITY, because that
                // is the only number in the scene that says what a FULL cell
                // means. A quarter of it: high enough that one stray parcel does
                // not dam a channel with a full h³ of wall, low enough that a
                // chunk two parcels thick still blocks. A fixed constant would
                // mean something different at every particles_per_cell setting,
                // and the difference would show up as "solid works in this scene
                // and not that one".
                const float fill_fraction = (i < grid_domains_.size())
                    ? std::max(0.01f, grid_domains_[i].fluid_solid_phase_fill)
                    : 0.25f;
                const float fill_threshold = std::max(1.0f,
                    fill_fraction * static_cast<float>(std::max(1, fluid_params.particles_per_cell)));
                static std::vector<uint32_t> s_solid_cells;
                static std::vector<Vec3>     s_solid_cell_vel;
                if (RayTrophiSim::Fluid::buildSubstanceSolidCells(
                        state.particles, state.grid,
                        s_solid_tags.data(), s_solid_tags.size(),
                        fill_threshold,
                        s_solid_cells, s_solid_cell_vel,
                        /*include_frozen=*/frozen_present)) {
                    state.grid.solid_cells_collider_count =
                        state.grid.solid_cells.size();
                    applySubstanceSolidOverlay(state.grid, s_solid_cells, s_solid_cell_vel,
                                               fluid_params.max_velocity);
                    solid_phase_cell_count = state.grid.substance_solid_cells.size();
                }
                // Counted even when no cell filled: parcels-present-with-zero-
                // cells is the reading that says "raise the resolution", and it
                // is invisible if only the cells are reported.
                for (std::size_t pi = 0; pi < state.particles.size() &&
                                         pi < state.particles.substance_tag.size(); ++pi) {
                    const uint32_t tag = state.particles.substance_tag[pi];
                    if (tag == RayTrophiSim::Fluid::kSubstanceUntagged) continue;
                    for (uint32_t st : s_solid_tags) {
                        if (st != tag) continue;
                        ++solid_phase_particle_count;
                        break;
                    }
                }
                // ★★ The overlay moves every step but does NOT invalidate the
                // collider face-weight cache any more: blockSubstanceSolidFace
                // Weights logs what it closes and clearSubstanceSolidOverlay
                // restores it, so the cache always sees pure collider weights.
                // The old invalidation forced the full mesh-collider
                // super-sample every frame (see FluidGrid::overlay_weight_restore_*).
            }
            // Variational solid coupling: fractional MAC-face open weights for
            // sub-grid-accurate boundaries + moving-collider splash. Cheap (only
            // the collider neighbourhood is super-sampled); skipped when the flag
            // is off so the binary path stays available as a fallback.
            if (fluid_params.variational_solids) {
                RTPERF_FRAME_SCOPE("sim.fluid.solid_face_weights");
                computeSolidFaceWeights(state.grid,
                                        colliders_,
                                        collider_bounds_resolver_,
                                        collider_obb_resolver_,
                                        true,
                                        has_kinematic_solids);
                // The weights above describe COLLIDERS only; close the overlay's
                // own faces or a chunk is invisible to the variational pressure
                // solve while remaining visible to the binary one.
                blockSubstanceSolidFaceWeights(state.grid);
            } else {
                // Weights aren't maintained while variational is off; mark them
                // stale so the next on-frame does a full open-init (the colliders
                // may have moved far during the gap, beyond the incremental reset).
                state.grid.collider_weights_init = false;
            }
            auto step_params = fluid_params;
            step_params.max_particles = (i < grid_domains_.size()) ? grid_domains_[i].fluid_max_particles : 100000;
            // Hand the solid tags to the solver: the mask is already stamped,
            // but the PARTICLE stages need to know which parcels are the solid
            // so they are neither advected by the flow nor ejected from their
            // own cells (see APICSolverParams::solid_substance_tags).
            step_params.solid_substance_tags =
                s_solid_tags.empty() ? nullptr : &s_solid_tags;

            // ── Per-substance viscosity field ────────────────────────────────
            // Built HERE, once per domain per step, and pointed at by the params
            // every downstream call copies — the CPU solve, the device solve and
            // both split-step halves must diffuse with the SAME field or the two
            // backends produce different liquid from the same scene.
            //
            // ★ Function-static and reused across domains: it is consumed
            // entirely within this iteration (Fluid::step and
            // runGpuFluidViscosity are both called below, before the next
            // domain), so one buffer is enough and a per-domain vector would be
            // an allocation per domain per frame.
            //
            // ★★ The gather takes NO representation/exclusion filter. Splat is
            // a RENDER routing decision; a substance drawn as spheres still has
            // mass and still resists shear. See buildSubstanceViscosityField.
            static std::vector<float> s_substance_viscosity;
            step_params.substance_viscosity = nullptr;
            if (!domain_device_owned && i < grid_domains_.size()) {
                RayTrophiSim::Fluid::SubstanceViscosityEntry visc_entries[
                    RayTrophiSim::Fluid::kMaxFluidSubstanceMaterials];
                std::size_t visc_entry_count = 0;
                for (const auto& b : grid_domains_[i].fluid_substance_materials) {
                    if (visc_entry_count >= RayTrophiSim::Fluid::kMaxFluidSubstanceMaterials)
                        break;
                    if (b.substance.empty()) continue;
                    visc_entries[visc_entry_count].tag =
                        RayTrophiSim::Fluid::substanceTag(b.substance);
                    visc_entries[visc_entry_count].kinematic_viscosity =
                        b.kinematic_viscosity;
                    ++visc_entry_count;
                }
                // Bindings first (an authored value wins), then every liquid
                // substance the parcels carry at its catalogue viscosity.
                visc_entry_count = Fluid::appendParcelSubstanceViscosities(
                    state.particles, fluid_params, state.voxel_size, visc_entries,
                    visc_entry_count, RayTrophiSim::Fluid::kMaxFluidSubstanceMaterials);
                if (visc_entry_count > 0 &&
                    RayTrophiSim::Fluid::buildSubstanceViscosityField(
                        state.particles, state.grid,
                        visc_entries, visc_entry_count,
                        fluid_params.kinematic_viscosity,
                        s_substance_viscosity)) {
                    step_params.substance_viscosity = &s_substance_viscosity;
                }
            }
            // ── Thermal viscosity ν(T) ───────────────────────────────────────
            // Layered ON TOP of the substance field (its value is the hot end of
            // each cell's ramp), and handed to the solver through the same
            // pointer, so the CPU solve, the device solve and both split-step
            // halves all see one field. A separate scratch: the substance field
            // is this call's input and must not be overwritten while read.
            static std::vector<float> s_thermal_viscosity;
            if (!domain_device_owned && fluid_params.thermal_liquid_enabled) {
                RTPERF_FRAME_SCOPE("sim.fluid.thermal_viscosity_field");
                if (Fluid::buildThermalViscosityField(state.particles, state.grid, fluid_params,
                                                      step_params.substance_viscosity,
                                                      s_thermal_viscosity,
                                                      &state.thermal_stats)) {
                    step_params.substance_viscosity = &s_thermal_viscosity;
                }
            }
            // Forces were evaluated on the CPU (force-field branch); make every
            // downstream step() skip its force stage so they are not applied twice.
            // This holds whether or not the GPU upload/P2G succeeded.
            if (cpu_forces_applied || (mixed_models && gpu_integrated_forces)) {
                step_params.external_forces_preintegrated = true;
            }

            // One-shot GPU MGPCG correctness self-test. Runs on a synthetic
            // isolated grid the first time any fluid domain is stepped — does
            // not perturb this domain's state. Always logs one line (the result
            // or a "no GPU dispatch" warning) so the outcome is visible without
            // needing an env var. Env var RAYTROPHI_MGPCG_SELFTEST can force it
            // too, but it is no longer required.
            // Auto-runs once per session on ANY GPU dispatch backend (CUDA and
            // Vulkan) so the PASS/FAIL line lands in the Console without launch
            // parameters — the user cannot pass env vars, and having the line
            // on both backends makes the perf/parity comparison symmetric.
            // Once the Vulkan port is long-term stable this can be demoted to
            // env-var-only again.
            static bool s_mgpcg_selftest_done = false;
            const bool gpu_selftest_wanted =
                context.compute &&
                context.compute->supportsDispatch();
            if (!s_mgpcg_selftest_done &&
                (gpu_selftest_wanted || std::getenv("RAYTROPHI_MGPCG_SELFTEST") != nullptr)) {
                s_mgpcg_selftest_done = true;
                SCENE_LOG_INFO(std::string("[MGPCG SelfTest] Running GPU MGPCG correctness self-test..."));
                validateGpuFluidMGPCG(context.compute);
            }

            // ── GPU P2G ──────────────────────────────────────────────────────
            // Elastic MPM stability depends on wave speed, not only particle
            // advection velocity. Subcycle the complete transfer/grid/gather/
            // advect path so the authored Young modulus is actually used.
            const float granular_frame_dt = dt;
            // The subcycle must satisfy the strain-rate CFL as well as the wave
            // CFL. Measuring ||C|| here (from the affine the last G2P wrote) is
            // what closes the soft-material hole: without it any E below
            // rho*(0.35h/dt)^2 silently returns a single full-frame substep.
            // ★ ONCE PER FRAME, before the subcycle and before the granular
            // state is uploaded. Deriving it per substep would make the melt
            // rate depend on the substep count.
            // Conduction FIRST, then the softening derivation reads the result
            // in the same frame. The other order costs a frame of latency per
            // link in the chain, which at 24 fps is visible as the melt front
            // lagging the flame.
            if (!domain_device_owned && fluid_params.granular_thermal_conductivity > 0.0f) {
                Fluid::diffuseParticleTemperature(
                    state.particles, state.grid,
                    fluid_params.granular_thermal_conductivity, granular_frame_dt);
            }
            if (!domain_device_owned && fluid_params.granular_softening_temperature > 0.0f) {
                Fluid::updateMatterMpmSoftening(state.particles, fluid_params);
            }
            if (!domain_device_owned && fluid_params.granular_enabled) {
                // Every backend uploads host state each frame after this, so
                // newly born snow parcels get their density draw here once.
                if (fluid_params.granular_snow_plasticity) {
                    Fluid::Granular::assignSnowHeterogeneity(
                        state.particles, fluid_params.granular_snow_heterogeneity,
                        fluid_params.granular_snow_clump_size, state.grid.voxel_size);
                }
            }
            Fluid::Granular::LoadMeasurement granular_load{};
            if (domain_device_owned && fluid_params.granular_enabled &&
                i < grid_domain_compute_buffers_.size()) {
                const auto& r = grid_domain_compute_buffers_[i].residency;
                granular_load.strain_rate = r.cached_strain_rate;
                granular_load.overburden_pressure = r.cached_overburden;
                granular_load.softening_min = r.cached_softening_min;
            } else if (fluid_params.granular_enabled) {
                granular_load = Fluid::Granular::measureLoad(state.particles);
            }
            const float granular_strain_rate = granular_load.strain_rate;
            const float granular_overburden = granular_load.overburden_pressure;
            // Snow: size for the hardening ceiling at the substance's density
            // (same rule as runMatterGpuStep).
            const bool granular_snow =
                fluid_params.granular_enabled && fluid_params.granular_snow_plasticity;
            const auto granular_frame_elastic = granular_snow
                ? Fluid::Granular::elasticStepInfo(
                      Fluid::Granular::snowSizingYoungModulus(
                          fluid_params.granular_young_modulus,
                          fluid_params.granular_snow_max_hardening),
                      state.grid.voxel_size, granular_frame_dt,
                      granular_strain_rate, granular_overburden,
                      granular_load.softening_min, fluid_params.granular_density)
                : Fluid::Granular::elasticStepInfo(
                      fluid_params.granular_young_modulus,
                      state.grid.voxel_size, granular_frame_dt,
                      granular_strain_rate, granular_overburden,
                      granular_load.softening_min);
            int granular_solver_substeps = fluid_params.granular_enabled
                ? Fluid::Granular::solverSubsteps(granular_frame_elastic)
                : 1;
            if (!mixed_models && fluid_params.granular_enabled) {
                const int live_cap = DomainScheduler::maxLiveSubsteps();
                if (live_cap > 0 && granular_solver_substeps > live_cap) {
                    granular_solver_substeps = live_cap;
                    const float substep_dt =
                        granular_frame_dt / static_cast<float>(granular_solver_substeps);
                    if (fluid_params.granular_density > 0.0f &&
                        state.grid.voxel_size > 0.0f &&
                        substep_dt > 0.0f) {
                        const float cfl_speed = 0.35f * state.grid.voxel_size / substep_dt;
                        const float e_stable =
                            fluid_params.granular_density * cfl_speed * cfl_speed;
                        if (e_stable < fluid_params.granular_young_modulus) {
                            fluid_params.granular_young_modulus = e_stable;
                            step_params.granular_young_modulus = e_stable;
                        }
                    }
                }
            }
            // ★ A material too soft for its own overburden is not a tuning
            // choice, it is outside the corotational model's domain: holding
            // pressure p needs volumetric strain p/K, and at E far below the
            // load that strain exceeds one. It stays stable for a while, then
            // discharges. Say so once per parameter change rather than letting
            // it read as a mysterious explosion.
            // Not for snow: its compression past theta_c is meant to be
            // permanent (J_P) and hardens the pack, it is not a small-strain
            // predictor running out of range.
            if (fluid_params.granular_enabled && !granular_snow &&
                granular_frame_elastic.below_load) {
                static float s_last_warned_young = -1.0f;
                if (s_last_warned_young != fluid_params.granular_young_modulus) {
                    s_last_warned_young = fluid_params.granular_young_modulus;
                    SCENE_LOG_WARN(
                        "[Granular] Young modulus " +
                        std::to_string(granular_frame_elastic.requested_young_modulus) +
                        " Pa is below the " +
                        std::to_string(granular_frame_elastic.young_modulus_for_load) +
                        " Pa its own overburden needs (" +
                        std::to_string(granular_load.column_height) + " m of material = " +
                        std::to_string(granular_frame_elastic.overburden_pressure) +
                        " Pa). The pile cannot hold itself in the small-strain regime: "
                        "expect compaction, a det(F) reset, and a velocity burst. This is "
                        "a material limit, not a timestep one - substeps will not fix it.");
                }
            }
            if (fluid_params.granular_enabled) {
                fluid_params.velocity_damping = Fluid::Granular::timeScaledSubstepDamping(
                    fluid_params.velocity_damping, granular_frame_dt, granular_solver_substeps);
                fluid_params.affine_damping = Fluid::Granular::timeScaledSubstepDamping(
                    fluid_params.affine_damping, granular_frame_dt, granular_solver_substeps);
                step_params.velocity_damping = fluid_params.velocity_damping;
                step_params.affine_damping = fluid_params.affine_damping;
            }
            float granular_p2g_ms_sum = 0.0f;
            float granular_pressure_ms_sum = 0.0f;
            float granular_viscosity_ms_sum = 0.0f;
            float granular_g2p_ms_sum = 0.0f;
            float granular_advect_ms_sum = 0.0f;
            int granular_advect_substeps_sum = 0;
            bool granular_substep_failed = false;
            bool granular_state_resident = false;
            // Final substep result is also consumed by the frame-level GPU
            // status/cache section after the elastic subcycle closes.
            bool g2p_on_gpu = false;
            bool particle_tail_on_gpu = false;
            const bool granular_state_can_stay_resident =
                fluid_params.granular_enabled &&
                fluid_params.boundary != Fluid::APICSolverParams::BoundaryMode::Open;

            // ── Granular grid velocity stays on the device between substeps ──
            // ★★★ MEASURED 2026-09-25: a 114^3 granular domain holding 1000
            // particles moved 1.33 GB up and 582 MB down PER FRAME. Every elastic
            // substep (up to 32, and the count rises exactly when a collider
            // strains the pile - "some frames stall") downloaded the P2G field,
            // ran the solid-face clamp on the host, and uploaded it again for G2P,
            // plus the solid velocity deinterleaved and re-uploaded although the
            // colliders cannot change inside a frame. All of it scales with the
            // GRID, none with the particles, and all of it is single-threaded
            // memcpy - the "one core busy" the user saw.
            //
            // With the clamp on the device (sim_fluid_zero_solid_faces) nothing on
            // the host reads grid.vel_* between P2G and G2P for a granular step, so
            // the field stays DEVICE-ONLY and comes home once, after the loop.
            //
            // ★ Gated to exactly the configuration where that claim holds: every
            // host stage that could read grid.vel_* mid-chain is excluded here
            // (viscosity uploads host vel; a solid substance forces the host
            // advect tail), and the ones that can still happen by failure
            // (host tail, CPU fallback) call bring_grid_velocity_home first.
            // Not const: a missing device clamp turns it off for the rest of the frame.
            bool granular_grid_can_stay_on_device =
                fluid_params.granular_enabled &&
                gpu_integrated_forces &&
                fluid_params.free_surface &&
                fluid_params.boundary != Fluid::APICSolverParams::BoundaryMode::Periodic &&
                fluid_params.kinematic_viscosity <= 0.0f &&
                step_params.substance_viscosity == nullptr &&
                !solid_parcels_present &&
                context.compute &&
                context.compute->backendType() == ComputeBackendType::VulkanCompute &&
                context.compute->supportsDispatch() &&
                i < grid_domain_compute_buffers_.size();
            GranularParticleResidency particle_residency(
                state, context.compute,
                i < grid_domain_compute_buffers_.size()
                    ? &grid_domain_compute_buffers_[i] : nullptr,
                granular_grid_can_stay_on_device &&
                    fluid_params.boundary == Fluid::APICSolverParams::BoundaryMode::Closed);
            const bool pure_liquid_device_candidate =
                !mixed_models &&
                !fluid_params.granular_enabled &&
                !settling_ &&
                !solid_parcels_present &&
                !force_fields_require_cpu &&
                !msf_fields_live &&
                gpu_integrated_forces &&
                fluid_gpu_requested &&
                fluid_params.free_surface &&
                fluid_params.boundary == Fluid::APICSolverParams::BoundaryMode::Closed &&
                context.compute &&
                context.compute->backendType() == ComputeBackendType::VulkanCompute &&
                context.compute->supportsDispatch() &&
                i < grid_domains_.size() &&
                Fluid::canKeepDomainDeviceResident(
                    grid_domains_[i], state, fluid_params, false, false);
            // True while grid.vel_* on the host is stale.
            bool grid_velocity_device_only = false;
            // Solid velocity is frame-constant (voxelized before this loop), so
            // it is deinterleaved and uploaded once, not once per substep.
            bool granular_solid_velocity_uploaded = false;
            auto bring_grid_velocity_home = [&]() -> bool {
                if (!grid_velocity_device_only) return true;
                auto& gpu_buffers = grid_domain_compute_buffers_[i];
                context.compute->beginTransferBatch();
                bool ok =
                    context.compute->downloadBuffer(gpu_buffers.vel_x, state.grid.vel_x.data(),
                                                    state.grid.vel_x.size() * sizeof(float)) &&
                    context.compute->downloadBuffer(gpu_buffers.vel_y, state.grid.vel_y.data(),
                                                    state.grid.vel_y.size() * sizeof(float)) &&
                    context.compute->downloadBuffer(gpu_buffers.vel_z, state.grid.vel_z.data(),
                                                    state.grid.vel_z.size() * sizeof(float));
                ok = context.compute->endTransferBatch() && ok;
                if (ok) grid_velocity_device_only = false;
                return ok;
            };

            for (int granular_substep = 0;
                 granular_substep < granular_solver_substeps;
                 ++granular_substep) {
                if (mixed_models) {
                    std::string mixed_error;
                    bool ok = false;
                    if (step_params.grain.enabled && i < grid_domain_compute_buffers_.size()) {
                        const bool isolated = MatterBake::beginGrains(this, grid_domains_[i].name);
                        ok = runMatterGrainStep(state, step_params, mixed_legacy_granular,
                            granular_frame_dt, context.time_seconds, context.compute,
                            grid_domain_compute_buffers_[i],
                            [&](SimulationGridDomainComputeBuffers& buffers) {
                                return context.compute && ensureGridDomainComputeBuffers(
                                    *context.compute, buffers, state.grid);
                            }, matter_exchange_ledger_, colliders_,
                            grain_collider_mesh_resolver_, collider_velocities_, kinematic_samples,
                            context.force_snapshot, context.force_compute_buffer,
                            motion_mag > 1e-7f,
                            Fluid::MatterGrainGasAir{
                                fluidDomainAmbientKelvin(grid_domains_[i], world_thermal_),
                                world_thermal_.ambientNormalized(),
                                world_thermal_.scale().kelvin_per_unit},
                            mixed_error, isolated);
                    } else if (step_params.grain.enabled) {
                        mixed_error = "grain Vulkan compute buffers unavailable";
                    } else if (!fluid_gpu_requested) {
                        auto reference_params = step_params;
                        reference_params.granular_enabled = mixed_legacy_granular;
                        ok = Fluid::stepMixedMatter(state.particles, state.grid, reference_params,
                            granular_frame_dt, cpu_forces_applied ? nullptr : context.force_snapshot,
                            context.time_seconds, state.fluid_stats, mixed_error);
                    } else if (i < grid_domain_compute_buffers_.size()) {
                        const MatterSubstepForces substep_forces{
                            context.force_snapshot && !context.force_snapshot->empty()
                                ? context.force_compute_buffer : nullptr,
                            static_cast<float>(context.time_seconds) - granular_frame_dt};
                        const bool keep_matter_device_resident =
                            i < grid_domains_.size() && !settling_ && !solid_parcels_present &&
                            !force_fields_require_cpu && !msf_fields_live &&
                            Fluid::canKeepDomainDeviceResident(
                                grid_domains_[i], state, step_params, true, false);
                        if (keep_matter_device_resident && !domain_device_owned) {
                            const auto view_plan = Fluid::resolveFluidViews(
                                grid_domains_[i],
                                Fluid::cachedDistinctViewKeys(state.particles, state.version));
                            auto& residency = grid_domain_compute_buffers_[i].residency;
                            residency.cached_has_splat = view_plan.splat;
                            residency.cached_all_splat = view_plan.allLiveIn(Fluid::FluidView::Splat);
                            residency.cached_has_surface = view_plan.surface;
                        }
                        ok = runMatterGpuStep(state, step_params, mixed_legacy_granular,
                            granular_frame_dt, context.compute, grid_domain_compute_buffers_[i],
                            [&](SimulationGridDomainComputeBuffers& buffers) {
                                return context.compute && ensureGridDomainComputeBuffers(
                                    *context.compute, buffers, state.grid);
                            }, matter_exchange_ledger_, mixed_error, nullptr,
                            mpm_substep_forces ? &substep_forces : nullptr,
                            keep_matter_device_resident);
                    }
                    if (!ok) {
                        if (domain_device_owned) {
                            syncDomainParticlesToHost(i, context.compute);
                            domain_device_owned = false;
                        } else if (state.particles.particle_id == mixed_ids_before) {
                            state.particles.velocity = mixed_velocity_before;
                        } else {
                            std::unordered_map<uint64_t, std::size_t> original;
                            for (std::size_t particle = 0; particle < mixed_ids_before.size(); ++particle) {
                                original.emplace(mixed_ids_before[particle], particle);
                            }
                            for (std::size_t particle = 0; particle < state.particles.size(); ++particle) {
                                const auto found = original.find(state.particles.particle_id[particle]);
                                if (found != original.end() && found->second < mixed_velocity_before.size()) {
                                    state.particles.velocity[particle] = mixed_velocity_before[found->second];
                                }
                            }
                        }
                        state.fluid_stats = Fluid::APICSolverStats{};
                        // Keep what set the grain substep: the held frame is
                        // the one whose reason matters (MatterGrainCflTerms).
                        if (i < grid_domain_compute_buffers_.size() &&
                            grid_domain_compute_buffers_[i].matter_runtime) {
                            state.fluid_stats.grain_report.cfl =
                                grid_domain_compute_buffers_[i].matter_runtime->grain.last_cfl;
                            state.fluid_stats.grain_report.contact_probe =
                                grid_domain_compute_buffers_[i].matter_runtime->grain.last_contact_probe;
                        }
                        if (step_params.pore_exchange.enabled) {
                            state.fluid_stats.pore_exchange.held = true;
                            state.fluid_stats.pore_exchange.status = mixed_error;
                        }
                        state.fluid_stats.gpu_fallback = true;
                        state.fluid_stats.mixed_step_held = true;
                        state.fluid_stats.gpu_status = "Mixed step held: " + mixed_error;
                        SCENE_LOG_WARN(state.fluid_stats.gpu_status);
                    }
                    if (ok && i < grid_domain_compute_buffers_.size()) {
                        MatterBake::capture(this, grid_domains_[i], state, context.compute,
                                            grid_domain_compute_buffers_[i], step_params.grain.enabled);
                    }
                    g2p_on_gpu = ok && fluid_gpu_requested && !step_params.grain.enabled;
                    particle_tail_on_gpu = ok && fluid_gpu_requested;
                    granular_substep_failed = !ok;
                    granular_p2g_ms_sum = state.fluid_stats.p2g_ms;
                    granular_pressure_ms_sum = state.fluid_stats.pressure_ms;
                    granular_viscosity_ms_sum = state.fluid_stats.viscosity_ms;
                    granular_g2p_ms_sum = state.fluid_stats.g2p_ms;
                    granular_advect_ms_sum = state.fluid_stats.advect_ms;
                    break;
                }
                if (!particle_residency.prepare()) {
                    granular_substep_failed = true;
                    break;
                }
            const std::size_t granular_particle_count_before = state.particles.size();
            const float dt = granular_frame_dt /
                static_cast<float>(granular_solver_substeps);
            step_params.stop_before_pressure = false;
            step_params.pressure_g2p_precomputed = false;
            step_params.particle_tail_precomputed = false;
            step_params.viscosity_precomputed = false;
            // Every substep starts with a P2G that rewrites the whole field, on
            // the device or (if that fails) on the host. Neither flag may carry
            // over: a stale p2g_precomputed would make the host skip its own P2G
            // and step on the previous substep's grid, and a stale device-only
            // mark would later overwrite a host P2G with that old device field.
            step_params.p2g_precomputed = false;
            grid_velocity_device_only = false;

            float gpu_p2g_ms = 0.0f;
            if (gpu_integrated_forces) {
                step_params.external_forces_preintegrated = true;
                const auto gpu_p2g_begin = SimulationClock::now();
                if (context.compute && i < grid_domain_compute_buffers_.size()) {
                    auto& gpu_buffers = grid_domain_compute_buffers_[i];
                    // The pure-liquid path reads the dense bank (only the mixed
                    // liquid lane runs compact, MATTER_SPARSE_S1_SIVI_GPU.md).
                    gpu_buffers.sparse_mac_transfer.compact_owner = false;
                    if (ensureGridDomainComputeBuffers(*context.compute, gpu_buffers, state.grid)) {
                        step_params.p2g_precomputed = runGpuFluidP2G(state,
                                                                     context.compute,
                                                                     gpu_buffers,
                                                                     step_params,
                                                                     dt,
                                                                     !granular_state_resident &&
                                                                         !domain_device_owned,
                                                                     (granular_substep == 0 ||
                                                                         particle_residency.hostStale()) &&
                                                                         !domain_device_owned,
                                                                     !granular_grid_can_stay_on_device &&
                                                                         !pure_liquid_device_candidate);
                        if (step_params.p2g_precomputed &&
                            granular_state_can_stay_resident)
                            granular_state_resident = true;
                        // A fresh P2G overwrote the whole field on the device; the
                        // host copy (from an earlier substep, or never) is stale.
                        grid_velocity_device_only = step_params.p2g_precomputed &&
                            (granular_grid_can_stay_on_device || pure_liquid_device_candidate);
                    }
                }
                if (step_params.p2g_precomputed)
                    gpu_p2g_ms = elapsedMilliseconds(gpu_p2g_begin, SimulationClock::now());
            }

            // ── GPU pressure (MGPCG) + GPU G2P ───────────────────────────────
            // The pressure projection runs on the GPU via a Jacobi-preconditioned
            // CG (runGpuFluidMGPCGPressure), validated against the CPU PCG+MIC(0)
            // to float precision. Falls back to the full CPU step if any GPU
            // stage fails.
            //
            // Pattern (all-GPU pressure+G2P when compute backend dispatches):
            //   Call 1 (stop_before_pressure=true): forces(opt) + P2G(opt) +
            //     FLIP snapshot + boundary → returns; grid.vel = post-boundary,
            //     pre-viscosity field.
            //   GPU: upload the published FLIP snapshot to scratch → viscous
            //     diffusion → MGPCG pressure projection → GPU G2P → download
            //     particle vel/affine.
            //   Call 2 (pressure_g2p_precomputed=true): air_drag + damping +
            //     advect + reseed only.
            //   Any GPU step failing falls back to the full CPU step below,
            //   which re-runs P2G and therefore redoes viscosity itself — the
            //   device result is discarded rather than applied twice.
            if (!step_params.p2g_precomputed && !particle_residency.recover()) {
                granular_substep_failed = true;
                break;
            }

            float gpu_g2p_ms = 0.0f;
            float gpu_advect_ms = 0.0f;
            int gpu_advect_substeps = 0;
            float gpu_pressure_ms = 0.0f;
            float gpu_viscosity_ms = 0.0f;
            int   gpu_viscosity_sweeps = 0;
            g2p_on_gpu = false;
            particle_tail_on_gpu = false;
            Fluid::APICSolverStats gpu_mgpcg_stats;

            const bool try_gpu_g2p =
                fluid_gpu_requested &&
                fluid_params.free_surface &&
                // Periodic boundaries need the wrap-coupled CPU PCG (the GPU MGPCG
                // still treats out-of-grid as solid, i.e. behaves as Closed); fall
                // back to CPU so Periodic is correct on every device.
                fluid_params.boundary != Fluid::APICSolverParams::BoundaryMode::Periodic &&
                context.compute &&
                context.compute->supportsDispatch() &&
                i < grid_domain_compute_buffers_.size();

            if (try_gpu_g2p) {
                auto& gpu_buffers = grid_domain_compute_buffers_[i];
                gpu_buffers.sparse_mac_transfer.compact_owner = false;
                if (ensureGridDomainComputeBuffers(*context.compute, gpu_buffers, state.grid)) {
                    // Call 1: P2G + FLIP snapshot + solid boundaries, STOP before
                    // pressure. Viscosity is claimed by the device below, so the
                    // host must not also run it.
                    auto call1_params = step_params;
                    call1_params.stop_before_pressure = true;
                    call1_params.viscosity_precomputed = true;
                    // Separating collider wall (sim_matter_liquid_wall.glsl):
                    // the host passes keep collider faces, the GPU pressure
                    // solve holds or releases them. Liquid on Vulkan with
                    // variational solids only; anything else keeps zeroing.
                    // It reads the colliders' adhesion; without that upload it
                    // does not run at all rather than run unglued.
                    const bool liquid_wall = !fluid_params.granular_enabled &&
                        fluid_params.variational_solids &&
                        context.compute->backendType() == ComputeBackendType::VulkanCompute &&
                        state.grid.hasAnySolid() &&
                        uploadGpuSolidContact(state.grid, *context.compute, gpu_buffers);
                    call1_params.liquid_collider_wall = liquid_wall;
                    gpu_buffers.matter_model.liquid_wall = liquid_wall;
                    gpu_buffers.matter_model.liquid_wall_density = fluid_params.granular_density;
                    if (liquid_wall) {
                        gpu_buffers.matter_model.boundary =
                            fluid_params.boundary == Fluid::APICSolverParams::BoundaryMode::Open
                                ? 0u : 1u;
                    }
                    auto run_call1 = [&]() {
                        Fluid::step(state.particles, state.grid, call1_params, dt,
                                    gpu_integrated_forces ? nullptr : context.force_snapshot,
                                    context.time_seconds, nullptr);
                    };
                    // ★ Skipped while the field is device-only. For a granular step
                    // with GPU forces + GPU P2G, Call 1's ONLY effect is the host
                    // solid-face clamp (forces pre-integrated, P2G precomputed, FLIP
                    // off for granular, viscosity claimed below) - and that clamp
                    // runs on the device after the mask upload instead.
                    if (!grid_velocity_device_only) run_call1();

                    // ★ The FLIP snapshot is the POST-P2G field that step() just
                    // published — NOT state.grid.vel_*, which by now carries the
                    // solid boundaries and is about to carry the viscous solve.
                    // Uploading grid.vel here is what used to cancel viscosity out
                    // of the FLIP delta entirely (see the note in Fluid::step).
                    const bool has_flip =
                        !fluid_params.granular_enabled &&
                        gpu_buffers.scratch_vel_x.valid() &&
                        gpu_buffers.scratch_vel_y.valid() &&
                        gpu_buffers.scratch_vel_z.valid() &&
                        fluid_params.flip_blend > 0.0f &&
                        (grid_velocity_device_only ? step_params.p2g_precomputed
                                                   : Fluid::hasLastFlipPreSnapshot());
                    bool upload_ok = true;
                    if (has_flip) {
                        const std::array<ComputeBufferHandle, 3> flip_sources = {
                            gpu_buffers.vel_x, gpu_buffers.vel_y, gpu_buffers.vel_z
                        };
                        const std::array<ComputeBufferHandle, 3> flip_targets = {
                            gpu_buffers.scratch_vel_x, gpu_buffers.scratch_vel_y,
                            gpu_buffers.scratch_vel_z
                        };
                        const std::array<std::size_t, 3> face_counts = {
                            state.grid.vel_x.size(), state.grid.vel_y.size(),
                            state.grid.vel_z.size()
                        };
                        const bool copied_on_gpu =
                            step_params.p2g_precomputed &&
                            (Fluid::captureSparseMacFlip(*context.compute, gpu_buffers) ||
                             FluidGpuFlipSnapshot::copyFaceFields(
                                 *context.compute, flip_sources, flip_targets,
                                 face_counts));
                        if (!copied_on_gpu) {
                            if (grid_velocity_device_only) {
                                upload_ok = false;
                            } else {
                                context.compute->beginTransferBatch();
                                upload_ok =
                                    context.compute->uploadBuffer(
                                        gpu_buffers.scratch_vel_x,
                                        Fluid::getLastFlipPreSnapshotX(),
                                        face_counts[0] * sizeof(float)) &&
                                    context.compute->uploadBuffer(
                                        gpu_buffers.scratch_vel_y,
                                        Fluid::getLastFlipPreSnapshotY(),
                                        face_counts[1] * sizeof(float)) &&
                                    context.compute->uploadBuffer(
                                        gpu_buffers.scratch_vel_z,
                                        Fluid::getLastFlipPreSnapshotZ(),
                                        face_counts[2] * sizeof(float));
                                upload_ok = context.compute->endTransferBatch() && upload_ok;
                            }
                        }
                    }

                    // Fluid mask (cell occupancy) — the viscous stencil and the
                    // pressure matrix both classify faces with it.
                    static std::vector<float> s_fluid_mask_gpu; // function-static scratch
                    if (upload_ok) {
                        upload_ok = prepareGpuFluidMask(
                            state, *context.compute, gpu_buffers, fluid_params,
                            particle_residency, s_fluid_mask_gpu,
                            granular_solid_velocity_uploaded);
                    }

                    // Device solid-face clamp for the resident chain. Reads the
                    // fluid_mask uploaded just above. If the kernel is unavailable
                    // (missing .spv) bring the field home and let Call 1 clamp it
                    // on the host - the old path, one substep at a time.
                    // A granular (MPM) chain takes the moving, separating
                    // contact; its solid velocity was uploaded with the mask.
                    if (upload_ok && grid_velocity_device_only &&
                        !(fluid_params.granular_enabled
                            ? runGpuMpmSolidFaces(state.grid, context.compute, gpu_buffers,
                                  fluid_params.boundary == Fluid::APICSolverParams::BoundaryMode::Closed,
                                  dt, fluid_params.granular_density, fluid_params)
                            : (liquid_wall
                                ? runGpuMatterLiquidWall(state.grid, context.compute, gpu_buffers, 0, dt)
                                : runGpuFluidZeroSolidFaces(state.grid, context.compute, gpu_buffers)))) {
                        static bool s_warned_zero_solid_faces = false;
                        if (!s_warned_zero_solid_faces) {
                            s_warned_zero_solid_faces = true;
                            SCENE_LOG_WARN(
                                "[SimCompute] sim_fluid_zero_solid_faces unavailable; granular "
                                "grid velocity round-trips through the host every substep. "
                                "Recompile shaders (compile_shaders.bat).");
                        }
                        granular_grid_can_stay_on_device = false;
                        upload_ok = bring_grid_velocity_home();
                        if (upload_ok) run_call1();
                    }

                    // Viscous diffusion. A requested viscosity the device cannot
                    // deliver is a FALLBACK, not something to skip: silently
                    // shipping an inviscid step for a honey preset is the exact
                    // class of failure that looks plausible and gets tuned around.
                    // With no solid cells, Call 1 only snapshots an unchanged
                    // GPU P2G field. Collider cases retain the existing uploads:
                    // a CPU boundary write must never be mistaken for residency.
                    bool pressure_device_input = upload_ok && step_params.p2g_precomputed &&
                        gpu_integrated_forces && !fluid_params.granular_enabled &&
                        (grid_velocity_device_only || !state.grid.hasAnySolid());
                    bool viscosity_ok = true;
                    // ★ step_params, NOT fluid_params: the per-substance field
                    // hangs off step_params, and passing the domain params here
                    // would run the DEVICE solve uniform while the host copy ran
                    // it variable — two backends, two liquids, no error.
                    // The field is also reason enough to run the stage: an
                    // inviscid domain pouring honey must still be honey.
                    if (upload_ok && (fluid_params.kinematic_viscosity > 0.0f ||
                                      step_params.substance_viscosity != nullptr)) {
                        const auto visc_begin = SimulationClock::now();
                        viscosity_ok = runGpuFluidViscosity(state, step_params, dt,
                                                            context.compute, gpu_buffers,
                                                            s_fluid_mask_gpu,
                                                            &gpu_viscosity_sweeps,
                                                            &gpu_mgpcg_stats,
                                                            pressure_device_input,
                                                            grid_velocity_device_only);
                        if (viscosity_ok) {
                            if (grid_velocity_device_only) {
                                if (state.grid.hasAnySolid()) {
                                    viscosity_ok = liquid_wall
                                        ? runGpuMatterLiquidWall(
                                              state.grid, context.compute, gpu_buffers, 0, dt)
                                        : runGpuFluidZeroSolidFaces(
                                              state.grid, context.compute, gpu_buffers);
                                }
                            } else {
                                enforceGridSolidFaceBoundaries(state.grid, liquid_wall);
                            }
                            // Its downloaded output still matches the device if
                            // the host boundary pass had no solid cells to edit.
                            pressure_device_input = grid_velocity_device_only ||
                                (!fluid_params.granular_enabled && !state.grid.hasAnySolid());
                            gpu_viscosity_ms = elapsedMilliseconds(visc_begin, SimulationClock::now());
                        }
                    }

                    // GPU pressure projection (MGPCG). On success grid.vel holds
                    // the projected field and the GPU vel buffers match it.
                    bool pressure_on_gpu = false;
                    if (upload_ok && viscosity_ok && fluid_params.granular_enabled) {
                        // Granular MPM is compressible. Running the liquid
                        // incompressibility projection on top of its elastic
                        // volumetric stress double-enforces volume and causes an
                        // immediate pressure explosion.
                        pressure_on_gpu = true;
                    } else if (upload_ok && viscosity_ok) {
                        const auto gpu_pressure_begin = SimulationClock::now();
                        pressure_on_gpu = runGpuFluidMGPCGPressure(state, fluid_params, dt,
                                                                   context.compute, gpu_buffers,
                                                                   s_fluid_mask_gpu,
                                                                   &gpu_mgpcg_stats,
                                                                   pressure_device_input,
                                                                   grid_velocity_device_only);
                        if (pressure_on_gpu) {
                            // CPU PCG zeros solid-adjacent faces during the
                            // projection update. The GPU gradient kernel uses
                            // the fluid mask matrix, then we mirror that final
                            // no-flow clamp here before G2P samples velocities.
                            if (grid_velocity_device_only) {
                                if (state.grid.hasAnySolid() && !liquid_wall) {
                                    runGpuFluidZeroSolidFaces(
                                        state.grid, context.compute, gpu_buffers);
                                }
                            } else {
                                enforceGridSolidFaceBoundaries(state.grid, liquid_wall);
                            }
                            gpu_pressure_ms = elapsedMilliseconds(gpu_pressure_begin, SimulationClock::now());
                        }
                    }

                    if (pressure_on_gpu) {
                        const auto gpu_g2p_begin = SimulationClock::now();
                        // ── Solid-phase parcels are not the device's to move ──
                        // ★★★ THE DEVICE G2P KERNEL HAS NO PHASE CONCEPT, so it
                        // will hand every parcel the grid velocity — including
                        // the ones that ARE the solid. Their own cells carry
                        // solid_vel, so the value it writes is close enough to
                        // look right at rest and wrong only under flow: the
                        // chunk would slowly get carried away by the liquid it
                        // is supposed to obstruct. Snapshot before, restore
                        // after; indices are stable across P2G/pressure/G2P
                        // because nothing adds or removes parcels in between.
                        //
                        // ★ Restoring rather than gating in the shader keeps the
                        // two backends answering identically without a fifth
                        // ABI mirror. If the phase ever needs to be ON the
                        // device (it does not yet — nothing there reads it), it
                        // becomes a per-particle flag, not a tag list.
                        static std::vector<uint32_t> s_solid_idx;
                        static std::vector<Vec3>     s_solid_vel_keep;
                        static std::vector<Fluid::AffineC> s_solid_affine_keep;
                        s_solid_idx.clear();
                        s_solid_vel_keep.clear();
                        s_solid_affine_keep.clear();
                        if (solid_parcels_present) {
                            for (std::size_t pi = 0; pi < state.particles.size(); ++pi) {
                                // Frozen wax is restored too: the device G2P
                                // would hand it the grid velocity and unpin it.
                                bool solid = frozen_present &&
                                             Fluid::isFrozenParticle(state.particles, pi);
                                if (!solid && pi < state.particles.substance_tag.size()) {
                                    const uint32_t tag = state.particles.substance_tag[pi];
                                    if (tag != RayTrophiSim::Fluid::kSubstanceUntagged) {
                                        for (uint32_t st : s_solid_tags) { if (st == tag) { solid = true; break; } }
                                    }
                                }
                                if (!solid) continue;
                                s_solid_idx.push_back(static_cast<uint32_t>(pi));
                                s_solid_vel_keep.push_back(state.particles.velocity[pi]);
                                if (pi < state.particles.affine.size())
                                    s_solid_affine_keep.push_back(state.particles.affine[pi]);
                                else
                                    s_solid_affine_keep.emplace_back();
                            }
                        }
                        const bool combine_g2p_tail_readback =
                            !solid_parcels_present &&
                            !fluid_params.granular_enabled &&
                            context.compute->backendType() ==
                                ComputeBackendType::VulkanCompute;
                        g2p_on_gpu = runGpuFluidG2P(
                            state, fluid_params, dt,
                            context.compute, gpu_buffers, has_flip,
                            !granular_state_can_stay_resident ||
                                granular_substep + 1 == granular_solver_substeps,
                            step_params.p2g_precomputed,
                            (!fluid_params.granular_enabled &&
                                !state.grid.hasAnySolid()) ||
                                grid_velocity_device_only,
                            combine_g2p_tail_readback ||
                                particle_residency.defer(granular_substep,
                                                         granular_solver_substeps));
                        particle_residency.afterG2P(g2p_on_gpu, granular_substep,
                                                   granular_solver_substeps);
                        if (g2p_on_gpu) {
                            gpu_g2p_ms = elapsedMilliseconds(gpu_g2p_begin, SimulationClock::now());
                            for (std::size_t n = 0; n < s_solid_idx.size(); ++n) {
                                const std::size_t pi = s_solid_idx[n];
                                if (pi >= state.particles.velocity.size()) continue;
                                state.particles.velocity[pi] = s_solid_vel_keep[n];
                                if (pi < state.particles.affine.size())
                                    state.particles.affine[pi] = s_solid_affine_keep[n];
                            }
                            // ★★ The device advect tail is skipped outright while
                            // a solid substance is live: it moves parcels by the
                            // grid field and knows nothing about the own-cell
                            // exception, so a chunk would eject itself there
                            // exactly as it would have in the host path before
                            // that exception existed. The host tail runs instead
                            // — a measurable perf cost in these scenes, not a
                            // silent difference in result.
                            if (!solid_parcels_present) {
                                const auto gpu_advect_begin = SimulationClock::now();
                                bool deferred_g2p_available = true;
                                particle_tail_on_gpu = runGpuFluidAdvectTail(
                                    state, fluid_params, dt,
                                    context.compute, gpu_buffers,
                                    &gpu_advect_substeps,
                                    combine_g2p_tail_readback,
                                    &deferred_g2p_available,
                                    particle_residency.hostStale(),
                                    particle_residency.tailDispatchFlag(),
                                    particle_residency.retainPositions(fluid_params),
                                    false,
                                    pure_liquid_device_candidate);
                                if (!particle_residency.finishTail(particle_tail_on_gpu)) {
                                    granular_substep_failed = true;
                                    break;
                                }
                                if (combine_g2p_tail_readback &&
                                    !particle_tail_on_gpu &&
                                    !deferred_g2p_available) {
                                    g2p_on_gpu = false;
                                }
                                if (particle_tail_on_gpu) {
                                    gpu_advect_ms = elapsedMilliseconds(
                                        gpu_advect_begin, SimulationClock::now());
                                }
                            }
                            // Granular counters are collected after Call 2 below:
                            // Fluid::step resets its output stats on entry.
                        }
                    }

                    if (!g2p_on_gpu) {
                        // GPU pressure or G2P failed — fall through to the full
                        // CPU step below (re-runs boundary+viscosity+pressure+G2P
                        // from the post-Call-1 grid; g2p_on_gpu stays false).
                        //
                        // Say WHICH stage gave up. This path used to be silent, and
                        // a silent fallback is indistinguishable from a slow GPU:
                        // a 4M-cell domain reported Pressure and G2P as "(CPU)"
                        // with no way to tell whether a buffer, the solver or the
                        // G2P kernel was the one that quit. Every other fallback in
                        // this file logs once; this one did not.
                        // Keyed on stage+size rather than a one-shot bool. A plain
                        // "log once per session" goes silent exactly when it is
                        // needed most: run a big sim, then start a new project in
                        // the SAME session and its fallback is invisible because
                        // the first one already burned the flag.
                        const char* stage = !upload_ok      ? "FLIP snapshot upload"
                                          : !viscosity_ok   ? "viscous diffusion"
                                          : !pressure_on_gpu ? "MGPCG pressure projection"
                                                             : "G2P";
                        const std::string key =
                            std::string(stage) + "|" +
                            std::to_string(state.grid.getCellCount());
                        static std::string last_fluid_fallback_key;
                        if (key != last_fluid_fallback_key) {
                            last_fluid_fallback_key = key;
                            SCENE_LOG_WARN(
                                "[SimCompute] GPU fluid step fell back to CPU at: " +
                                std::string(stage) +
                                " (cells=" + std::to_string(state.grid.getCellCount()) +
                                ", particles=" + std::to_string(state.particles.size()) +
                                "). Pressure and G2P now run on the host for this domain.");
                        }
                    }
                }
            }

            // ★ Every path below except "G2P and the advect tail both ran on the
            // device" reads grid.vel_* on the host: Call 2's host advect, or the
            // full CPU fallback step (which re-clamps itself, so a field the device
            // clamp never reached is still handled). Bring the field home first;
            // reading the stale copy would advect on the previous substep's
            // velocity - plausible, and wrong everywhere.
            if (!(g2p_on_gpu && particle_tail_on_gpu)) {
                if (domain_device_owned) {
                    syncDomainParticlesToHost(i, context.compute);
                    domain_device_owned = false;
                }
                if (!particle_residency.recover()) {
                    granular_substep_failed = true;
                    break;
                }
                granular_state_resident = false;
            }

            if (grid_velocity_device_only && !(g2p_on_gpu && particle_tail_on_gpu)) {
                if (!bring_grid_velocity_home()) {
                    SCENE_LOG_WARN("[SimCompute] granular grid velocity readback failed; "
                                   "substep abandoned instead of advecting on a stale field.");
                    granular_substep_failed = true;
                    break;
                }
            }

            if (g2p_on_gpu) {
                if (particle_tail_on_gpu && granular_substep + 1 == granular_solver_substeps &&
                    i < grid_domain_compute_buffers_.size()) {
                    MatterBake::capture(this, grid_domains_[i], state, context.compute,
                                        grid_domain_compute_buffers_[i], false);
                }
                const bool pure_liquid_kept_on_gpu =
                    particle_tail_on_gpu && pure_liquid_device_candidate &&
                    i < grid_domain_compute_buffers_.size();
                if (pure_liquid_kept_on_gpu) {
                    grid_velocity_device_only = false;
                    auto& residency = grid_domain_compute_buffers_[i].residency;
                    if (!domain_device_owned) {
                        const auto view_plan = Fluid::resolveFluidViews(
                            grid_domains_[i],
                            Fluid::cachedDistinctViewKeys(state.particles, state.version));
                        residency.cached_has_splat = view_plan.splat;
                        residency.cached_all_splat = view_plan.allLiveIn(Fluid::FluidView::Splat);
                        residency.cached_has_surface = view_plan.surface;
                    }
                    residency.owner = Fluid::ParticleDataOwner::Device;
                    residency.device_particle_count = static_cast<uint32_t>(state.particles.size());
                    residency.cached_mixed_models = false;
                    residency.cached_legacy_granular = false;
                    residency.cached_has_fluid = true;
                    residency.cached_has_granular = false;
                    state.fluid_stats = Fluid::APICSolverStats{};
                    state.fluid_stats.particle_count = state.particles.size();
                    state.fluid_stats.grid_cell_count = state.grid.getCellCount();
                    domain_device_owned = true;
                } else {
                    // Call 2: GPU G2P already done; run only tail stages.
                    step_params.pressure_g2p_precomputed = true;
                    step_params.particle_tail_precomputed = particle_tail_on_gpu;
                    Fluid::step(state.particles, state.grid, step_params, dt,
                                nullptr, context.time_seconds, &state.fluid_stats);
                }
                state.fluid_stats.g2p_ms       = gpu_g2p_ms;
                state.fluid_stats.g2p_on_gpu   = true;
                if (particle_tail_on_gpu) {
                    state.fluid_stats.advect_ms = gpu_advect_ms;
                    state.fluid_stats.advect_substeps = gpu_advect_substeps;
                }
                state.fluid_stats.pressure_ms     = gpu_pressure_ms;
                state.fluid_stats.pressure_on_gpu = true;
                state.fluid_stats.viscosity_ms         = gpu_viscosity_ms;
                state.fluid_stats.viscosity_on_gpu     = gpu_viscosity_sweeps > 0;
                state.fluid_stats.viscosity_sweeps_run = gpu_viscosity_sweeps;
                state.fluid_stats.viscosity_sparse_used = gpu_mgpcg_stats.viscosity_sparse_used;
                state.fluid_stats.viscosity_sparse_active_tiles =
                    gpu_mgpcg_stats.viscosity_sparse_active_tiles;
                state.fluid_stats.viscosity_sparse_allocated_tiles =
                    gpu_mgpcg_stats.viscosity_sparse_allocated_tiles;
                state.fluid_stats.viscosity_sparse_resident_bytes =
                    gpu_mgpcg_stats.viscosity_sparse_resident_bytes;
                state.fluid_stats.viscosity_pcg_iterations =
                    gpu_mgpcg_stats.viscosity_pcg_iterations;
                state.fluid_stats.viscosity_pcg_relative_residual =
                    gpu_mgpcg_stats.viscosity_pcg_relative_residual;
                state.fluid_stats.viscosity_pcg_unconverged =
                    gpu_mgpcg_stats.viscosity_pcg_unconverged;
                state.fluid_stats.pressure_cg_iterations = gpu_mgpcg_stats.pressure_cg_iterations;
                state.fluid_stats.pressure_cg_max_iterations = gpu_mgpcg_stats.pressure_cg_max_iterations;
                state.fluid_stats.pressure_cg_dot_count = gpu_mgpcg_stats.pressure_cg_dot_count;
                state.fluid_stats.pressure_cg_dot_ms = gpu_mgpcg_stats.pressure_cg_dot_ms;
                state.fluid_stats.pressure_cg_multigrid = gpu_mgpcg_stats.pressure_cg_multigrid;
                state.fluid_stats.pressure_cg_final_relative_residual =
                    gpu_mgpcg_stats.pressure_cg_final_relative_residual;
                state.fluid_stats.pressure_window_used =
                    gpu_mgpcg_stats.pressure_window_used;
                state.fluid_stats.pressure_window_cells =
                    gpu_mgpcg_stats.pressure_window_cells;
                state.fluid_stats.pressure_sparse_used = gpu_mgpcg_stats.pressure_sparse_used;
                state.fluid_stats.pressure_sparse_active_tiles =
                    gpu_mgpcg_stats.pressure_sparse_active_tiles;
                state.fluid_stats.pressure_sparse_allocated_tiles =
                    gpu_mgpcg_stats.pressure_sparse_allocated_tiles;
                state.fluid_stats.pressure_sparse_resident_bytes =
                    gpu_mgpcg_stats.pressure_sparse_resident_bytes;
                if (fluid_params.granular_enabled &&
                    granular_substep + 1 == granular_solver_substeps) {
                    Fluid::Granular::countMaterialState(state.particles, state.fluid_stats);
                    const auto elastic_step = Fluid::Granular::elasticStepInfo(
                        fluid_params.granular_young_modulus,
                        state.grid.voxel_size, dt,
                        granular_strain_rate, granular_overburden,
                granular_load.softening_min);
                    state.fluid_stats.granular_requested_young_modulus =
                        elastic_step.requested_young_modulus;
                    state.fluid_stats.granular_effective_young_modulus =
                        elastic_step.effective_young_modulus;
                    state.fluid_stats.granular_required_substeps =
                        elastic_step.required_substeps;
                    state.fluid_stats.granular_stiffness_capped = elastic_step.capped;
                }
            } else {
                // ★ Granular now has a real CPU path (Fluid::step runs the same
                // Drucker-Prager constitutive update, stress divergence and
                // settle as the Vulkan kernels), so this no longer falls through
                // to the incompressible liquid solver.
                //
                // That silent fallthrough was the worst outcome available: same
                // particles, same panel, a DIFFERENT material model, and a
                // resting sand pile turning into a boiling puddle with nothing
                // reporting it. Holding the step was the stopgap; a reference
                // implementation is the fix, and it is also what the roadmap's
                // CPU/Vulkan parity gate needs in order to be runnable at all.
                // Full CPU path (either GPU G2P not engaged or failed).
                Fluid::step(state.particles, state.grid, step_params, dt,
                            gpu_integrated_forces ? nullptr : context.force_snapshot,
                            context.time_seconds, &state.fluid_stats);
            }

            if (step_params.p2g_precomputed) {
                state.fluid_stats.p2g_ms     = gpu_p2g_ms;
                state.fluid_stats.p2g_on_gpu = true;
            }
            granular_p2g_ms_sum += state.fluid_stats.p2g_ms;
            granular_pressure_ms_sum += state.fluid_stats.pressure_ms;
            granular_viscosity_ms_sum += state.fluid_stats.viscosity_ms;
            granular_g2p_ms_sum += state.fluid_stats.g2p_ms;
            granular_advect_ms_sum += state.fluid_stats.advect_ms;
            granular_advect_substeps_sum += state.fluid_stats.advect_substeps;
            if (state.particles.size() != granular_particle_count_before)
                granular_state_resident = false;
            if (state.fluid_stats.gpu_fallback) {
                granular_substep_failed = true;
                break;
            }
            }

            // One readback per frame instead of one per substep: everything after
            // the elastic subcycle (cache, stats, render bridge, serialization)
            // sees the same host grid.vel_* the old per-substep round trip left.
            if (!particle_residency.recover()) {
                state.fluid_stats.gpu_fallback = true;
                continue;
            }

            if (grid_velocity_device_only && !bring_grid_velocity_home()) {
                SCENE_LOG_WARN("[SimCompute] granular grid velocity end-of-frame readback "
                               "failed; host grid velocity is one frame stale.");
            }

            state.fluid_stats.p2g_ms = granular_p2g_ms_sum;
            state.fluid_stats.pressure_ms = granular_pressure_ms_sum;
            state.fluid_stats.viscosity_ms = granular_viscosity_ms_sum;
            state.fluid_stats.g2p_ms = granular_g2p_ms_sum;
            state.fluid_stats.advect_ms = granular_advect_ms_sum;
            state.fluid_stats.advect_substeps = granular_advect_substeps_sum;
            if (fluid_params.granular_enabled && !granular_substep_failed) {
                const auto resolved_elastic = Fluid::Granular::elasticStepInfo(
                    fluid_params.granular_young_modulus,
                    state.grid.voxel_size,
                    granular_frame_dt / static_cast<float>(granular_solver_substeps),
                    granular_strain_rate, granular_overburden,
                granular_load.softening_min);
                state.fluid_stats.granular_requested_young_modulus =
                    granular_frame_elastic.requested_young_modulus;
                state.fluid_stats.granular_effective_young_modulus =
                    resolved_elastic.effective_young_modulus;
                state.fluid_stats.granular_required_substeps =
                    granular_frame_elastic.required_substeps;
                state.fluid_stats.granular_solver_substeps = granular_solver_substeps;
                state.fluid_stats.granular_stiffness_capped = resolved_elastic.capped;
                // Adaptive subcycling grants the full wave/strain request;
                // the legacy budget cannot change the authored material.
                state.fluid_stats.granular_wave_substeps =
                    granular_frame_elastic.wave_substeps;
                state.fluid_stats.granular_strain_substeps =
                    granular_frame_elastic.strain_substeps;
                state.fluid_stats.granular_strain_rate =
                    granular_frame_elastic.strain_rate;
                state.fluid_stats.granular_overburden_pressure =
                    granular_frame_elastic.overburden_pressure;
                state.fluid_stats.granular_load_measured = true;
                state.fluid_stats.granular_young_modulus_for_load =
                    granular_frame_elastic.young_modulus_for_load;
                state.fluid_stats.granular_stiffness_below_load =
                    granular_frame_elastic.below_load;
                state.fluid_stats.granular_min_softening =
                    granular_load.softening_min;
                state.fluid_stats.granular_softened_particles =
                    granular_load.softened_particles;
            }
            state.fluid_stats.recovered_solid_particles = std::max(
                state.fluid_stats.recovered_solid_particles,
                solid_recovery_count);
            state.fluid_stats.mpm_surface_pushed_particles = mpm_surface_push_count;
            // Patched in after the step because Fluid::step resets the stats
            // block: these two are MEASURED here, where the overlay was built,
            // and the pair is what distinguishes "no solid parcels" from
            // "parcels too thin for this voxel size" (see APICSolverStats).
            state.fluid_stats.solid_phase_particles = solid_phase_particle_count;
            state.fluid_stats.solid_phase_cells     = solid_phase_cell_count;
            state.fluid_stats.collider_query_gpu = last_collider_query_gpu_;
            state.fluid_stats.collider_query_ms = static_cast<float>(last_collider_query_ms_);
            state.fluid_stats.collider_query_error = last_collider_query_error_;

            const bool skip_density_projection =
                i < grid_domain_compute_buffers_.size() &&
                grid_domain_compute_buffers_[i].residency.owner == Fluid::ParticleDataOwner::Device;
            if (!skip_density_projection &&
                !projectMatterLiquidDensity(state, step_params, position_density_relaxation_s,
                    granular_frame_dt, context.compute,
                    i < grid_domain_compute_buffers_.size()
                        ? &grid_domain_compute_buffers_[i] : nullptr,
                    fluid_gpu_requested,
                    [&](SimulationGridDomainComputeBuffers& buffers) {
                        return context.compute && ensureGridDomainComputeBuffers(
                            *context.compute, buffers, state.grid);
                    })) {
                state.fluid_stats.gpu_fallback = true;
                state.fluid_stats.gpu_status += "; density position projection failed";
            }

            // ── Whitewater (spray/foam/bubbles) — Ihmsen 2012 ────────────────
            // Secondary render-only particles generated from the post-step liquid
            // (relative velocity / wave crest / kinetic energy). Never fed back
            // into the pressure solve, so it cannot affect liquid mass/stability.
            // stepFoam early-outs cheaply when fluid_foam_params.enabled is false.
            if (i < grid_domains_.size() && !grid_domains_[i].fluid_foam_params.enabled) {
                Fluid::disableWhitewaterRuntime(
                    state, context.compute,
                    i < grid_domain_compute_buffers_.size()
                        ? &grid_domain_compute_buffers_[i] : nullptr);
                if (matter_domain && i < matter_liquid_compute_buffers_.size()) {
                    Fluid::disableWhitewaterRuntime(
                        state, context.compute, &matter_liquid_compute_buffers_[i]);
                }
            }
            if (!settling_ && i < grid_domains_.size() &&
                grid_domains_[i].fluid_foam_params.enabled) {
                const auto& fparams = grid_domains_[i].fluid_foam_params;
                if (!particle_residency.recover()) {
                    Fluid::holdGasInventory(state, "whitewater source publication failed; reset required");
                    continue;
                }
                const uint32_t foam_seed =
                    static_cast<uint32_t>(context.time_seconds * 600.0f) +
                    static_cast<uint32_t>(i) * 9176u + 1u;
                // Spawn potentials on GPU when the domain is already solving there
                // (positions/velocities are resident, so this adds no transfer but
                // the readback). The emit RNG deliberately stays on the host: it
                // costs 0.13 ms and keeping it makes the GPU result directly
                // comparable with the CPU reference. Any failure falls through to
                // the full CPU path — foam can never go missing because of this.
                const float* gpu_expected = nullptr;
                const uint32_t* gpu_neigh = nullptr;
                float foam_crit_gpu_ms = 0.0f;
                float foam_neigh_gpu_ms = 0.0f;
                bool foam_overflow_fallback = false;
                static thread_local std::vector<float> s_foam_expected;
                static thread_local std::vector<uint32_t> s_foam_neigh;
                const bool foam_gpu_available =
                    fluid_gpu_requested && context.compute &&
                    context.compute->supportsDispatch() &&
                    i < grid_domain_compute_buffers_.size();
                if (foam_gpu_available) {
                    const auto input_begin = SimulationClock::now();
                    bool expected_ready = false;
                    bool neighbours_ready = false;
                    prepareGpuWhitewaterCurrentInputs(
                        state, fparams, dt, context.compute, grid_domain_compute_buffers_[i],
                        s_foam_expected, s_foam_neigh, expected_ready, neighbours_ready,
                        foam_overflow_fallback, fluid_params);
                    gpu_expected = expected_ready ? s_foam_expected.data() : nullptr;
                    gpu_neigh = neighbours_ready ? s_foam_neigh.data() : nullptr;
                    // Combined current-input batch; no previous-frame index reuse.
                    foam_crit_gpu_ms = elapsedMilliseconds(input_begin, SimulationClock::now());
                }
                Fluid::stepFoam(state.particles, state.grid, state.foam, fparams,
                                fluid_params.gravity, dt, foam_seed, &state.foam_stats,
                                gpu_expected, gpu_neigh, &fluid_params);
                // Foam is produced FROM the fluid and consumed by rendering; it
                // is a coupling in the same sense as the others, and a graph
                // that shows the others but hides this one would misdescribe the
                // step. Source and target are the same domain by construction.
                noteCoupling("foam_from_fluid", "fluid", "foam",
                             i < grid_domains_.size() ? grid_domains_[i].name
                                                      : std::string(),
                             i < grid_domains_.size() ? grid_domains_[i].name
                                                      : std::string());
                // Current inputs already completed in one transfer batch. No
                // post-step neighbour dispatch or second explicit fence is needed.
                const float foam_gpu_exec_ms = 0.0f;
                // stepFoam resets the stats block, so these are written after it.
                state.foam_stats.crit_on_gpu = (gpu_expected != nullptr);
                state.foam_stats.crit_gpu_ms = foam_crit_gpu_ms;
                state.foam_stats.neigh_on_gpu = (gpu_neigh != nullptr);
                state.foam_stats.neigh_gpu_ms = foam_neigh_gpu_ms;
                state.foam_stats.gpu_exec_ms = foam_gpu_exec_ms;
                state.foam_stats.inputs_current = true;
                state.foam_stats.overflow_fallback = foam_overflow_fallback;
                if (foam_gpu_available) {
                    const auto& bins = grid_domain_compute_buffers_[i];
                    if (bins.foam_bin_counts.valid() && bins.foam_bin_items.valid()) {
                        state.foam_stats.bin_cells = bins.foam_bin_cell_count;
                        state.foam_stats.bin_bytes = context.compute->getBufferSize(bins.foam_bin_counts) +
                            context.compute->getBufferSize(bins.foam_bin_items);
                    }
                }
            }

            const bool domain_device_owned_post =
                (i < grid_domain_compute_buffers_.size()) &&
                (grid_domain_compute_buffers_[i].residency.owner ==
                 Fluid::ParticleDataOwner::Device);
            Fluid::PostStepInputs post_inputs{};
            bool labels_on_gpu = false;
            if (domain_device_owned_post &&
                grid_domain_compute_buffers_[i].residency.cached_all_splat) {
                labels_on_gpu = true;
                state.particle_label_stats = {};
                state.particle_label_stats.on_gpu = true;
                state.particle_label_stats.particles = state.particles.size();
            } else {
                if (fluid_gpu_requested && context.compute &&
                    context.compute->backendType() == ComputeBackendType::VulkanCompute &&
                    !fluid_params.granular_enabled &&
                    (!step_params.solid_substance_tags ||
                     step_params.solid_substance_tags->empty()) &&
                    i < grid_domain_compute_buffers_.size()) {
                    auto& gpu_buffers = grid_domain_compute_buffers_[i];
                    post_inputs = Fluid::publishedGrainInputs(state, *context.compute, gpu_buffers);
                    if (!post_inputs.positions.valid() && ensureGpuFluidParticleBuffers(
                            state, context.compute, gpu_buffers, true)) {
                        post_inputs = {gpu_buffers.fluid_positions, gpu_buffers.fluid_mass_fraction};
                    }
                    labels_on_gpu = Fluid::classifyPostStep(state, context.compute, gpu_buffers,
                        state.particle_label_stats, post_inputs, true);
                }
                if (!labels_on_gpu) {
                    state.particle_label_stats = Fluid::updateParticleLabels(
                        state.particles, state.voxel_size, fluid_params.granular_enabled,
                        step_params.solid_substance_tags);
                }
            }

            // Mist is a low-mass liquid parcel, so it remains in the APIC SoA
            // and keeps its substance/temperature. Inside a gas domain its
            // velocity follows the carrier field on a mass-scaled response
            // time. The next APIC step consumes this host velocity normally.
            if (!domain_device_owned_post) {
                for (std::size_t gas_index = 0;
                     gas_index < grid_domains_.size() &&
                     gas_index < grid_domain_states_.size();
                     ++gas_index) {
                    if (gas_index == i) continue;
                    const std::size_t carried = Fluid::applyMistGasDrag(
                        state, grid_domains_[gas_index],
                        grid_domain_states_[gas_index], dt);
                    if (carried > 0) {
                        noteCoupling("mist_gas_drag", "gas", "fluid",
                                     grid_domains_[gas_index].name,
                                     grid_domains_[i].name);
                    }
                }
            }

            // ── GPU density splat ────────────────────────────────────────────
            const auto density_begin = SimulationClock::now();
            bool density_on_gpu = false;
            if (domain_device_owned_post &&
                grid_domain_compute_buffers_[i].residency.cached_all_splat &&
                g_solid_viewport_active) {
                density_on_gpu = true;
            } else {
                if (fluid_gpu_requested && context.compute &&
                    context.compute->supportsDispatch() &&
                    i < grid_domain_compute_buffers_.size()) {
                    auto& gpu_buffers = grid_domain_compute_buffers_[i];
                    if (ensureGridDomainComputeBuffers(*context.compute, gpu_buffers, state.grid)) {
                        // Mist drag changes velocity only. The grid allocator can
                        // replace buffers on a device switch, so recheck ownership.
                        const bool valid_positions = post_inputs.positions.valid() &&
                            (post_inputs.positions.id == gpu_buffers.fluid_positions.id ||
                             (gpu_buffers.matter_runtime && post_inputs.positions.id ==
                                gpu_buffers.matter_runtime->grain.positions.id));
                        density_on_gpu = runGpuFluidDensitySplat(state, fluid_params,
                            context.compute, gpu_buffers,
                            valid_positions ? post_inputs.positions : ComputeBufferHandle{});
                        static bool logged_gpu_density_fallback = false;
                        if (!density_on_gpu && !logged_gpu_density_fallback) {
                            SCENE_LOG_WARN("[SimCompute] GPU APIC fluid density splat failed; falling back to CPU NanoVDB density bridge.");
                            logged_gpu_density_fallback = true;
                        }
                    }
                }
                if (!density_on_gpu)
                    splatFluidDensityCPU(state, fluid_params);
            }

            const auto density_end = SimulationClock::now();
            state.fluid_stats.density_ms           = elapsedMilliseconds(density_begin, density_end);
            state.fluid_stats.density_on_gpu       = density_on_gpu;
            state.fluid_stats.active_fluid_cells   = state.active_density_cells;
            if (i < grid_domain_compute_buffers_.size()) {
                Fluid::publishSparseMacTransferStats(
                    grid_domain_compute_buffers_[i].sparse_mac_transfer, state.fluid_stats);
                state.fluid_stats.normalize_window_cells =
                    grid_domain_compute_buffers_[i].fluid_normalize_window_cells;
                state.fluid_stats.normalize_window_used = state.fluid_stats.p2g_on_gpu &&
                    grid_domain_compute_buffers_[i].fluid_normalize_window_used;
                state.fluid_stats.occupancy_on_gpu = state.fluid_stats.g2p_on_gpu &&
                    grid_domain_compute_buffers_[i].fluid_mask_device_valid;
            }
            state.fluid_stats.forces_on_gpu        = gpu_integrated_forces && !force_fields_require_cpu;
            state.fluid_stats.gpu_requested        = fluid_gpu_requested;
            state.fluid_stats.gpu_compute_available = fluid_gpu_compute_available;
            state.fluid_stats.compute_device = fluid_gpu_compute_available && context.compute
                ? context.compute->backendName() : "CPU";
            state.fluid_stats.gpu_fallback = mixed_models
                ? !state.fluid_stats.mixed_model_step :
                fluid_gpu_requested &&
                (!gpu_integrated_forces || !step_params.p2g_precomputed || !density_on_gpu);

            // GPU status string. When g2p_on_gpu is set the all-GPU path ran,
            // which now includes the MGPCG pressure projection (Jacobi-PCG).
            // Force fields keep their evaluation on the CPU (noise / wind
            // surface-drag are not ported to the device), but the post-force
            // velocities are uploaded so P2G/pressure/G2P still run on the GPU —
            // hence "forces CPU(fields)" rather than a full CPU fallback.
            const std::string forces_loc = force_fields_require_cpu
                ? "forces CPU(fields)" : "forces GPU";
            if (mixed_models) {
                // Preserve measured mixed backend/status, including held-step reason.
            } else if (!fluid_gpu_requested) {
                state.fluid_stats.gpu_status = "CPU reference path";
            } else if (!fluid_gpu_compute_available) {
                state.fluid_stats.gpu_status = "GPU requested, but no simulation compute backend available; CPU fallback.";
            } else if (!gpu_integrated_forces) {
                state.fluid_stats.gpu_status = "GPU requested on " + state.fluid_stats.compute_device + ", but force integration failed; CPU fallback.";
            } else if (!step_params.p2g_precomputed) {
                state.fluid_stats.gpu_status = "GPU requested on " + state.fluid_stats.compute_device + ", but P2G failed; CPU P2G fallback.";
            } else if (!g2p_on_gpu) {
                state.fluid_stats.gpu_status = "GPU partial on " + state.fluid_stats.compute_device + ": P2G/density GPU, pressure+G2P CPU (PCG). " + forces_loc + ".";
            } else if (!density_on_gpu) {
                state.fluid_stats.gpu_status = "GPU on " + state.fluid_stats.compute_device + ": P2G/pressure(MGPCG)/G2P. Density CPU. " + forces_loc + ".";
            } else {
                state.fluid_stats.gpu_status = "GPU on " + state.fluid_stats.compute_device +
                    ": P2G/pressure(MGPCG)/G2P/density" +
                    std::string(particle_tail_on_gpu
                        ? "/advect+boundaries. Reseed topology CPU. "
                        : ". Advect+reseed CPU fallback. ") +
                    forces_loc + ".";
            }

            // ── Material State Field: liquid -> surface water (2026-10-18) ────
            // At the very end of the fluid branch, on the parcels' end-of-step
            // positions. Per-FLUID-domain: two tanks soaking one plank is fine,
            // because every kilogram now comes out of a parcel (the old pass
            // raised a 0..1 moisture from occupancy and the liquid lost nothing).
            // The surfaces' deficit is read from the host MSF copy; what the
            // liquid gives is queued for the next ambient pass, and drying is
            // the once-per-frame host budget (stepSurfaceWater).
            if (msf_fields_live && i < grid_domains_.size()) {
                static std::vector<float> s_water_deficit, s_water_rate, s_water_kelvin;
                static std::vector<float> s_water_taken, s_water_heat;
                if (material_state_fields_.gatherWaterContact(
                        state.grid.origin, state.grid.voxel_size,
                        state.grid.nx, state.grid.ny, state.grid.nz,
                        s_water_deficit, s_water_rate, s_water_kelvin)) {
                    const Fluid::SurfaceWaterExchangeStats soaked =
                        Fluid::exchangeLiquidSurfaceWater(
                            state.particles, state.grid, grid_domains_[i].fluid_params, dt,
                            s_water_deficit, s_water_rate, s_water_kelvin,
                            s_water_taken, s_water_heat);
                    // The deficit was read from the host copy; ask for the next
                    // one while anything is in contact.
                    material_state_fields_.requestReadback();
                    if (soaked.absorbed_kg > 0.0) {
                        material_state_fields_.depositWaterContact(
                            state.grid.origin, state.grid.voxel_size,
                            state.grid.nx, state.grid.ny, state.grid.nz,
                            world_thermal_.scale(), s_water_deficit, s_water_taken,
                            s_water_heat);
                        material_state_fields_.noteAbsorbed(soaked.absorbed_kg);
                        MatterExchangeRecord record;
                        record.event_id = (matter_exchange_step_ << 32u) |
                            (static_cast<uint64_t>(i & 0xffffu) << 16u) | uint64_t{0xD100u};
                        record.kind = MatterExchangeKind::Absorption;
                        record.source = grid_domains_[i].name;
                        record.target = "surface";
                        record.substance = "Water";
                        record.source_mass_kg = soaked.absorbed_kg;
                        record.target_mass_kg = soaked.absorbed_kg;
                        record.source_energy_j = soaked.energy_j;
                        record.target_energy_j = soaked.energy_j;
                        matter_exchange_ledger_.record(std::move(record));
                        ++state.version;
                        noteCoupling("fluid_to_surface_water", "fluid", "surface",
                                     grid_domains_[i].name, std::string());
                    }
                }
            }
            // Fluid::step is split into two calls on the Vulkan path. Its own
            // total_ms is therefore only the second, tiny tail call. Publish
            // the actual liquid-domain wall time after all GPU stages, labels,
            // whitewater and the density bridge have completed.
            if (!domain_device_owned_post) {
                Fluid::DemBond::retireNonDem(state.particles, grid_domains_[i].fluid_params);
            }
            state.fluid_stats.total_ms = elapsedMilliseconds(
                fluid_step_begin, SimulationClock::now());

#endif // IntelliSense must use the including function context.
