void ParticleSimulationSystem::injectFlowSourcesIntoGridDomains(
    float dt,
    float time_seconds,
    int frame,
    SimulationComputeContext* compute) {
    for (auto& state : grid_domain_states_) {
        state.emission_withheld_kg_step = 0.0;
    }
    for (auto& source : flow_sources_) {
        source.withheld_mass_kg_step = 0.0;
    }
    if (flow_sources_.empty() || grid_domain_states_.empty()) {
        return;
    }

    const float time_scale = std::max(0.0f, dt);
    // Parent motion first, unconditionally — see advanceFlowSourceMotion().
    advanceFlowSourceMotion(dt, frame);

    using LiquidEmission = SimulationFlowSourceDesc::LiquidEmission;
    // A liquid source's inflow/outflow region this step (MatterLiquidInflow.h).
    // Inflow sweeps the nozzle upstream by what crosses its face in dt.
    const auto liquidFlowRegion = [&](SimulationFlowSourceDesc& source,
                                      const SimulationFlowSourceFrame& resolved,
                                      const SimulationGridDomainState& state,
                                      Fluid::LiquidFlowRegion& region) -> bool {
        const bool inflow = source.liquid_emission == LiquidEmission::Inflow;
        const float h = std::max(1e-4f, Fluid::liquidGrid(state).voxel_size);
        const float speed = resolved.velocity.length();
        if (inflow) {
            if (!(speed > 1e-5f)) {
                source.liquid_emission_status =
                    "inflow needs a velocity: nothing crosses the nozzle face";
                return false;
            }
            region.axis = resolved.velocity * (1.0f / speed);
            region.sweep = std::max(speed * std::max(0.0f, dt), h);
        }
        if (source.source_mode == SimulationFlowSourceMode::Point) {
            region.shape = inflow ? Fluid::LiquidFlowRegion::Shape::Disk
                                  : Fluid::LiquidFlowRegion::Shape::Sphere;
            region.center = resolved.position;
            region.radius = std::max(1e-4f, resolved.keyed.radius);
            return true;
        }
        if (source.source_mode == SimulationFlowSourceMode::ObjectBounds) {
            Vec3 a, b;
            if (!flow_source_bounds_resolver_ || !flow_source_bounds_resolver_(source, a, b)) {
                source.liquid_emission_status = "source object bounds not found";
                return false;
            }
            region.shape = Fluid::LiquidFlowRegion::Shape::Box;
            region.box_min = Vec3::min(a, b);
            region.box_max = Vec3::max(a, b);
            return true;
        }
        source.liquid_emission_status =
            "inflow/outflow need source_mode point or object_bounds";
        return false;
    };
    const auto liquidSourceActive = [&](const SimulationFlowSourceDesc& source,
                                        const SimulationFlowSourceFrame& resolved) {
        if (source.domain_index < 0 ||
            source.domain_index >= static_cast<int>(grid_domain_states_.size()) ||
            source.domain_index >= static_cast<int>(grid_domains_.size()) ||
            gridDomainRuntimeSkipped(static_cast<std::size_t>(source.domain_index))) {
            return false;
        }
        const auto& state = grid_domain_states_[static_cast<std::size_t>(source.domain_index)];
        return state.valid && !resolved.parent_missing && resolved.keyed.enabled &&
            simulationDomainHasLiquid(state) &&
            source.phase == SimulationFlowSourceDesc::Phase::Liquid &&
            !(source.use_time_limit &&
              (time_seconds < source.start_time || time_seconds > source.end_time));
    };

    // Outflow first: removal compacts the parcel arrays, and the inflow plans
    // below hold parcels by index.
    for (auto& source : flow_sources_) {
        source.fluid_flux_m3_s = 0.0;
        source.fluid_flux_target_m3_s = 0.0;
        source.liquid_emission_status.clear();
        source.drained_mass_kg_step = 0.0;
        if (source.liquid_emission == LiquidEmission::Rate) {
            source.liquid_emission_status.clear();
        }
        if (source.liquid_emission != LiquidEmission::Outflow) continue;
        const auto resolved = resolveFlowSourceFrame(source, frame);
        if (!liquidSourceActive(source, resolved)) continue;
        auto& state = grid_domain_states_[static_cast<std::size_t>(source.domain_index)];
        if (isDomainDeviceResident(static_cast<std::size_t>(source.domain_index)) &&
            !syncDomainParticlesToHost(static_cast<std::size_t>(source.domain_index), compute)) {
            continue;
        }
        Fluid::LiquidFlowRegion region;
        if (!liquidFlowRegion(source, resolved, state, region)) continue;
        source.liquid_emission_status.clear();
        std::vector<uint8_t> remove;
        if (Fluid::markLiquidOutflow(region, state.particles, remove) == 0) continue;
        // Match the solver's mass preparation before removing even the first
        // seed parcel. Grain sphere masses must be resolved before voxel masses.
        const auto& params = grid_domains_[source.domain_index].fluid_params;
        const bool legacy_granular = params.granular_enabled && !params.grain.enabled;
        if (params.grain.enabled) {
            Fluid::ensureMatterGrainRestMasses(state.particles, params.grain,
                Fluid::domainSubstance(params), legacy_granular);
        }
        Fluid::ensureFluidParticleRestMasses(state.particles, Fluid::domainSubstance(params),
            state.voxel_size, params.particles_per_cell, legacy_granular);
        double drained = 0.0;
        for (std::size_t p = 0; p < remove.size(); ++p) {
            if (!remove[p]) continue;
            drained += double(p < state.particles.rest_mass_kg.size()
                                  ? state.particles.rest_mass_kg[p] : 0.0f) *
                           (p < state.particles.mass_fraction.size()
                                ? state.particles.mass_fraction[p] : 1.0f) +
                       (p < state.particles.pore_water_mass_kg.size()
                            ? state.particles.pore_water_mass_kg[p] : 0.0f);
        }
        state.particles.compact(remove);
        source.drained_mass_kg_step += drained;
        source.drained_mass_kg_total += drained;
        if (drained > 0.0) {
            MatterExchangeRecord record;
            record.kind = MatterExchangeKind::Drainage;
            record.source = "domain:" + grid_domains_[static_cast<std::size_t>(source.domain_index)].name;
            record.target = "flow_source:" + source.name;
            record.source_mass_kg = record.target_mass_kg = drained;
            matter_exchange_ledger_.record(std::move(record));
        }
    }

    // Whether a liquid-phase source pours DEM grains (granular carrier in a
    // grain-enabled domain) rather than parcels. Same resolution the emission
    // below makes; the inflow plan needs it before the pool is shared out.
    const auto flowSourceBirthsGrains = [&](const SimulationFlowSourceDesc& source) {
        const auto& domain = grid_domains_[static_cast<std::size_t>(source.domain_index)];
        const uint32_t tag = RayTrophiSim::Fluid::substanceTag(source.fluid_substance);
        const float kelvin = source.fluid_temperature_override
            ? std::max(1.0f, source.fluid_temperature_kelvin)
            : Fluid::substanceAmbientBirthKelvin(tag, domain.fluid_params,
                  fluidDomainAmbientKelvin(domain, world_thermal_));
        return Fluid::substanceTransportOwner(tag,
                   Fluid::substanceBirthModel(tag, domain.fluid_params, kelvin),
                   domain.fluid_params) == Fluid::MatterTransportOwner::Grain;
    };

    // Inflow plans: which parcels the nozzle needs and which it holds.
    std::vector<Fluid::LiquidInflowPlan> inflow_plans(flow_sources_.size());
    // Plan all liquid sources before any source consumes the shared free slots.
    // This is an emission allocation, not ownership of existing material points.
    std::vector<std::vector<Fluid::MatterEmissionRequest>> pool_requests(
        grid_domain_states_.size(),
        std::vector<Fluid::MatterEmissionRequest>(flow_sources_.size()));
    for (std::size_t si = 0; si < flow_sources_.size(); ++si) {
        auto& source = flow_sources_[si];
        source.pool_requested_particles = 0;
        source.pool_granted_particles = 0;
        if (source.domain_index < 0 ||
            source.domain_index >= static_cast<int>(grid_domain_states_.size()) ||
            source.domain_index >= static_cast<int>(grid_domains_.size()) ||
            gridDomainRuntimeSkipped(static_cast<std::size_t>(source.domain_index))) {
            continue;
        }
        const auto& state = grid_domain_states_[source.domain_index];
        const auto resolved = resolveFlowSourceFrame(source, frame);
        if (!state.valid || resolved.parent_missing || !resolved.keyed.enabled ||
            !simulationDomainHasLiquid(state) ||
            source.phase != SimulationFlowSourceDesc::Phase::Liquid ||
            (source.use_time_limit &&
             (time_seconds < source.start_time || time_seconds > source.end_time))) {
            continue;
        }
        if (source.liquid_emission == LiquidEmission::Outflow) continue;
        const auto& lattice_grid = Fluid::liquidGrid(state);
        const int ppc = std::max(1, grid_domains_[static_cast<std::size_t>(source.domain_index)]
                                        .fluid_params.particles_per_cell);
        const double parcel_volume = double(lattice_grid.voxel_size) * lattice_grid.voxel_size *
                                     lattice_grid.voxel_size / ppc;
        int count = 0;
        if (source.liquid_emission == LiquidEmission::Inflow) {
            Fluid::LiquidFlowRegion region;
            if (!liquidFlowRegion(source, resolved, state, region)) continue;
            source.liquid_emission_status.clear();
            source.fluid_flux_target_m3_s =
                double(Fluid::liquidFlowRegionArea(region)) * resolved.velocity.length();
            const auto& inflow_params =
                grid_domains_[static_cast<std::size_t>(source.domain_index)].fluid_params;
            if (flowSourceBirthsGrains(source)) {
                // DEM grains: layers extruded through the face, not a parcel
                // fill (planGrainInflow). The layer phase rides the liquid
                // nozzle's checkpointed carry field.
                const float grain_radius = Fluid::matterGrainMaximumRadius(inflow_params.grain);
                Fluid::planGrainInflow(region, resolved.velocity.length(), std::max(0.0f, dt),
                    grain_radius, source.fluid_inflow_initialized,
                    source.fluid_inflow_fractional_parcel,
                    (static_cast<uint64_t>(source.timeline_uid) << 32) ^
                        source.fluid_emit_sample_serial,
                    inflow_plans[si]);
            } else {
            Fluid::LiquidLattice lattice;
            lattice.origin = lattice_grid.origin;
            lattice.h = lattice_grid.voxel_size;
            lattice.nx = lattice_grid.nx;
            lattice.ny = lattice_grid.ny;
            lattice.nz = lattice_grid.nz;
            Fluid::planLiquidInflow(region, lattice, ppc, state.particles,
                (static_cast<uint64_t>(source.timeline_uid) << 32) ^ source.fluid_emit_sample_serial,
                inflow_plans[si]);
            Fluid::limitLiquidInflowBirths(inflow_plans[si],
                source.fluid_flux_target_m3_s * std::max(0.0f, dt) / parcel_volume,
                source.fluid_inflow_initialized, source.fluid_inflow_fractional_parcel,
                source.timeline_uid ^ source.fluid_emit_sample_serial);
            }
            count = static_cast<int>(std::min<std::size_t>(inflow_plans[si].births.size(),
                                                           2147483647u));
        } else {
            source.fluid_flux_target_m3_s =
                double(std::max(0.0f, resolved.keyed.flow_rate)) * parcel_volume;
            const double requested = source.fluid_emit_accumulator +
                std::max(0.0f, resolved.keyed.flow_rate) * std::max(0.0f, dt);
            if (!std::isfinite(requested) || requested <= 0.0) {
                continue;
            }
            count = static_cast<int>(std::min(requested, 2147483647.0));
        }
        // The exact kilogram cut happens while emitting (parcel masses are
        // resolved there); a spent budget asks the shared pool for nothing.
        if (source.use_mass_limit &&
            source.total_emitted_mass_kg >= double(source.max_emitted_mass_kg)) {
            count = 0;
        }
        source.pool_requested_particles = count;
        auto& request = pool_requests[source.domain_index][si];
        request.particles = static_cast<std::size_t>(count);
        request.weight = std::isfinite(source.particle_pool_weight)
            ? std::clamp(source.particle_pool_weight, 0.001f, 1000.0f) : 1.0f;
    }
    for (std::size_t di = 0; di < pool_requests.size() && di < grid_domains_.size(); ++di) {
        const auto maximum = grid_domains_[di].fluid_max_particles;
        const auto current = grid_domain_states_[di].particles.size();
        const auto dead_band = std::max<std::size_t>(1u, maximum / 100u);
        const auto free = current < maximum && maximum - current > dead_band
            ? maximum - current : 0u;
        const auto grants = Fluid::allocateMatterEmissionBudget(
            pool_requests[di], free, static_cast<uint64_t>(frame));
        for (std::size_t si = 0; si < grants.size(); ++si) {
            if (flow_sources_[si].domain_index == static_cast<int>(di)) {
                flow_sources_[si].pool_granted_particles = static_cast<int>(grants[si]);
            }
        }
    }
    for (auto& source : flow_sources_) {
        const SimulationFlowSourceFrame resolved = resolveFlowSourceFrame(source, frame);
        const SimulationFlowSourceDesc::Keyframe& keyed = resolved.keyed;
        if (resolved.parent_missing) continue;
        if (!keyed.enabled ||
            source.domain_index < 0 ||
            source.domain_index >= static_cast<int>(grid_domain_states_.size()) ||
            gridDomainRuntimeSkipped(static_cast<std::size_t>(source.domain_index))) {
            continue;
        }

        // Time Limit check (Houdini/Blender flow emitter style)
        if (source.use_time_limit) {
            if (time_seconds < source.start_time || time_seconds > source.end_time) {
                continue;
            }
        }

        auto& state = grid_domain_states_[static_cast<std::size_t>(source.domain_index)];
        if (!state.valid) {
            continue;
        }
        // Fluid (APIC liquid) flow sources spawn particles instead of
        // injecting density. Spawn rate accumulator survives across steps so
        // fractional rate*dt counts emit correctly. Capped by the domain's
        // max_particles.
        const bool liquid_source = simulationDomainHasLiquid(state) &&
            source.phase == SimulationFlowSourceDesc::Phase::Liquid;
        if (liquid_source) {
            if (source.liquid_emission == LiquidEmission::Outflow) continue;  // ran above
            const auto& fluid_domain = grid_domains_[static_cast<std::size_t>(source.domain_index)];
            const std::size_t si = static_cast<std::size_t>(&source - flow_sources_.data());
            const bool inflow = source.liquid_emission == LiquidEmission::Inflow;
            const Fluid::LiquidInflowPlan* plan = inflow ? &inflow_plans[si] : nullptr;
            // The nozzle carries its column's weight: v - g dt now leaves the
            // face at v after the step's gravity (MatterLiquidInflow.h).
            const Vec3 inflow_hold = resolved.velocity -
                fluid_domain.fluid_params.gravity * std::max(0.0f, dt);
            int emit_count = 0;
            if (inflow) {
                if (!source.liquid_emission_status.empty()) continue;  // no region
                for (const std::size_t held : plan->held) {
                    if (held >= state.particles.size()) continue;
                    state.particles.velocity[held] = inflow_hold;
                    if (held < state.particles.affine.size()) {
                        state.particles.affine[held] = Fluid::AffineC{};
                    }
                }
                emit_count = static_cast<int>(std::min<std::size_t>(plan->births.size(),
                                                                    2147483647u));
            } else {
                const float rate = std::max(0.0f, keyed.flow_rate);
                source.fluid_emit_accumulator += rate * std::max(0.0f, dt);
                if (!std::isfinite(source.fluid_emit_accumulator)) {
                    source.fluid_emit_accumulator = 0.0f;
                    continue;
                }
                emit_count = static_cast<int>(std::min(
                    static_cast<double>(source.fluid_emit_accumulator), 2147483647.0));
            }
            if (emit_count <= 0) continue;
            // Birth cost per liquid source. Covers the spawn that follows this
            // point in the iteration; the first-water frames showed 170-210 ms
            // spikes that no existing section attributes.
            RTPERF_FRAME_SCOPE("sim.matter.emit");
            if (!inflow) source.fluid_emit_accumulator -= static_cast<float>(emit_count);

            if (source.use_mass_limit &&
                source.total_emitted_mass_kg >= double(source.max_emitted_mass_kg)) {
                continue;
            }

            // Emission frame: keyframe channels + object parenting already
            // folded in. Using the resolved values (rather than the raw desc)
            // is what lets a nozzle ride a moving hose and be keyed at once.
            const Vec3  emit_origin = resolved.position;
            const float emit_radius = std::max(1e-4f, keyed.radius);

            // Resolve spawn volume for ObjectBounds; Point uses the resolved
            // origin + radius sphere; MeshSurface samples per-particle below.
            Vec3 bounds_min = emit_origin - Vec3(emit_radius);
            Vec3 bounds_max = emit_origin + Vec3(emit_radius);
            if (source.source_mode == SimulationFlowSourceMode::ObjectBounds && flow_source_bounds_resolver_) {
                Vec3 resolved_min, resolved_max;
                if (flow_source_bounds_resolver_(source, resolved_min, resolved_max)) {
                    bounds_min = Vec3::min(resolved_min, resolved_max);
                    bounds_max = Vec3::max(resolved_min, resolved_max);
                }
            }
            // What this source is pouring. Empty name -> untagged, which the
            // consumers read as "use the domain's single material" — the exact
            // behaviour every existing scene has.
            const uint32_t emit_substance =
                RayTrophiSim::Fluid::substanceTag(source.fluid_substance);
            // Birth temperature, Kelvin. ★ This used to be a literal 0.0f —
            // every emitted parcel was born at absolute zero, contradicting the
            // FluidParticles note that emit starts at ambient. Harmless while
            // nothing read the field; the thermal-liquid chain would freeze such
            // a parcel on its first contact.
            // Without a custom value a meltable solid is poured as itself
            // (substanceAmbientBirthKelvin): Snow at a warm ambient was born
            // above its melt point and ran as water.
            const float emit_kelvin =
                source.fluid_temperature_override
                    ? std::max(1.0f, source.fluid_temperature_kelvin)
                    : Fluid::substanceAmbientBirthKelvin(
                          emit_substance, fluid_domain.fluid_params,
                          static_cast<std::size_t>(source.domain_index) < grid_domains_.size()
                              ? fluidDomainAmbientKelvin(
                                    grid_domains_[static_cast<std::size_t>(source.domain_index)],
                                    world_thermal_)
                              : world_thermal_.ambientKelvin());

            const auto emit_model = Fluid::substanceBirthModel(
                emit_substance, fluid_domain.fluid_params, emit_kelvin);

            // Per-source-per-particle hash seed so jitter is deterministic but
            // not synchronized across sources.
            const uint32_t source_seed_base =
                static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(&source) >> 4) *
                    2654435761u;
            // Include the lifetime emission serial. Using only the per-step p
            // index respawned the exact same sample positions every frame; APIC
            // reseed then trimmed the stacked particles and a continuous hose
            // looked like a one-shot SeedBox event.
            const uint32_t emission_serial_base =
                static_cast<uint32_t>(source.fluid_emit_sample_serial);
            // Only granular carriers become grains; a liquid source in the same
            // grain-enabled domain keeps the voxel/PPC parcel birth.
            const bool grain_birth = Fluid::substanceTransportOwner(
                emit_substance, emit_model, fluid_domain.fluid_params) ==
                Fluid::MatterTransportOwner::Grain;

            // Over-pack guard: a high particles/sec dumped into a small spawn
            // volume in ONE step stacks dozens of particles into a single cell.
            // The density-correction term then sees a huge overshoot and blasts
            // them outward laterally — the source "splatters" into a disc/plate.
            // Cap this step's emission at what the spawn volume can physically
            // hold at peak packing, and return the surplus to the accumulator so
            // it emits over the following steps instead of all at once. (Mesh
            // surface emission spreads over an area, so it is left uncapped.)
            // Grains skip it: MatterGrainBirthFilter rejects overlapping births
            // itself, and the liquid PPC ceiling capped a grain burst at
            // spawn_cells x 16 (329k for a 1.7 m sphere at 0.1 m voxels).
            // Inflow fills to particles_per_cell by construction.
            if (!inflow && !grain_birth &&
                source.source_mode != SimulationFlowSourceMode::MeshSurface) {
                const float h = std::max(1e-4f, Fluid::liquidGrid(state).voxel_size);
                float spawn_volume;
                if (source.source_mode == SimulationFlowSourceMode::ObjectBounds) {
                    const Vec3 ext = bounds_max - bounds_min;
                    spawn_volume = std::max(0.0f, ext.x) * std::max(0.0f, ext.y) * std::max(0.0f, ext.z);
                } else {
                    const float r = emit_radius;
                    spawn_volume = (4.0f / 3.0f) * 3.14159265358979f * r * r * r;
                }
                const double spawn_cells = std::max(1.0, static_cast<double>(spawn_volume) / (h * h * h));
                const int pack_ceiling = std::max({ fluid_domain.fluid_params.particles_per_cell,
                                                    fluid_domain.fluid_params.reseed_max_per_cell, 1 });
                const int cap = std::max(1, static_cast<int>(spawn_cells * static_cast<double>(pack_ceiling)));
                if (emit_count > cap) {
                    // Keep at most one locally packable batch as debt. Returning
                    // every rejected particle made the accumulator grow without
                    // bound whenever authored rate exceeded local capacity; a
                    // later radius/keyframe change then released that history as
                    // the delayed particle avalanche mistaken for a seed replay.
                    const int deferred = std::min(emit_count - cap, cap);
                    source.fluid_emit_accumulator += static_cast<float>(deferred);
                    // The rest is gone: the authored rate is not what pours.
                    source.fluid_overpack_dropped_total += emit_count - cap - deferred;
                    emit_count = cap;
                }
            }
            // A physical grain is born with its own sphere mass (bulk density /
            // packing fraction), not the voxel/particles-per-cell parcel mass,
            // so grain size and grid resolution stay independent.
            const float grain_rest_mass = grain_birth
                ? Fluid::matterGrainRestMassKg(fluid_domain.fluid_params.grain, emit_substance,
                      Fluid::domainSubstance(fluid_domain.fluid_params), emit_model,
                      fluid_domain.fluid_params.granular_enabled)
                : 0.0f;
            // Liquid parcels get their mass at birth as well: the same voxel/PPC
            // mass ensureFluidParticleRestMasses would give them on the next
            // step, so what this source poured is counted in kg as it happens.
            const float liquid_rest_mass = grain_birth ? 0.0f : Fluid::fluidParticleRestMassKg(
                emit_substance, Fluid::domainSubstance(fluid_domain.fluid_params),
                state.voxel_size, fluid_domain.fluid_params.particles_per_cell, emit_model,
                fluid_domain.fluid_params.granular_enabled &&
                    !fluid_domain.fluid_params.grain.enabled);
            const double parcel_mass = grain_birth ? grain_rest_mass : liquid_rest_mass;
            if (source.use_mass_limit && parcel_mass > 0.0) {
                const double left = double(source.max_emitted_mass_kg) - source.total_emitted_mass_kg;
                emit_count = std::min<int>(emit_count, static_cast<int>(std::min(
                    std::ceil(left / parcel_mass), 2147483647.0)));
            }
            // Hysteresis gate: reseed trims over-populated cells every step,
            // creating a small capacity gap even at max_particles. Without a
            // dead-band, the emitter fills that gap each step producing a
            // visible "trickle" of particles at full capacity.
            // Only allow emission when at least 1% capacity is available so
            // normal filling (empty → full) is unaffected but steady-state
            // at-max oscillation is suppressed.
            // ★ fluid_max_particles is a RESOURCE ceiling (memory/perf), not a
            // budget on how much material may ever be introduced. An emitter
            // authored as a continuous source is SUPPOSED to keep replacing what
            // burns away; bounding total emission is what use_mass_limit and
            // use_time_limit on the source are for.
            //
            // ★★ A previous revision subtracted state.burned_particles here so
            // burned mass could not fund new emission. It was reverted: it
            // silently repurposed the ceiling, and it would have throttled every
            // ordinary fountain draining through an open boundary too. The
            // counter is kept as telemetry only — read it, do not gate on it.
            const std::size_t max_p = fluid_domain.fluid_max_particles;
            const std::size_t cur_p = state.particles.size();
            // The dead-band applies once when the shared plan is made, not
            // again after an earlier source used its allocated share.
            const std::size_t remaining =
                cur_p < max_p ? max_p - cur_p : 0u;
            const int wanted = emit_count;
            emit_count = std::min<int>(emit_count, static_cast<int>(remaining));
            emit_count = std::max(0, std::min(emit_count, source.pool_granted_particles));
            if (wanted > emit_count) {
                // The ceiling, not the source, set this step's emission. Said
                // in kg (status bar, flow_source.list, fluid.list_domains) and
                // in the exchange ledger as a balanced EmissionWithheld record.
                const double withheld = double(wanted - emit_count) * parcel_mass;
                source.withheld_mass_kg_step += withheld;
                source.withheld_mass_kg_total += withheld;
                state.emission_withheld_kg_step += withheld;
                state.emission_withheld_kg_total += withheld;
                MatterExchangeRecord record;
                record.kind = MatterExchangeKind::EmissionWithheld;
                record.source = "flow_source:" + source.name;
                record.target = "withheld:" + fluid_domain.name + ":max_particles";
                record.substance = source.fluid_substance;
                record.source_mass_kg = record.target_mass_kg = withheld;
                matter_exchange_ledger_.record(std::move(record));
            }
            if (emit_count <= 0) continue;
            if (isDomainDeviceResident(static_cast<std::size_t>(source.domain_index)) &&
                !syncDomainParticlesToHost(static_cast<std::size_t>(source.domain_index), compute)) {
                continue;
            }
            if (!grain_birth) {
                source.fluid_emit_sample_serial += static_cast<uint64_t>(emit_count);
            }

            state.particles.ensureParticleIdentities();
            const std::size_t before_emission = state.particles.size();
            state.particles.reserve(state.particles.size() + static_cast<std::size_t>(emit_count));
            Fluid::MatterGrainBirthFilter grain_filter(state.particles, Fluid::liquidGrid(state),
                grain_birth ? fluid_domain.fluid_params.grain.radius_m : 0.0f,
                &fluid_domain.fluid_params);
            // Rejected attempts (overlap filter) bound the loop, so the bound
            // scales with the request: up to 64x for small bursts, 4x for large
            // ones. A fixed 262144 used to cap a frame's grain births at ~200k
            // whatever the source asked for (the rest only carried over while
            // the source's time window stayed open).
            // A grain nozzle walks its planned layer sites once: a site the
            // filter refuses (grains standing in the nozzle) is not retried.
            const uint64_t attempt_limit = grain_birth
                ? (inflow ? static_cast<uint64_t>(plan->births.size())
                          : std::max<uint64_t>(static_cast<uint64_t>(emit_count) * 4u,
                                std::min<uint64_t>(static_cast<uint64_t>(emit_count) * 64u, 262144u)))
                : static_cast<uint64_t>(emit_count);
            uint64_t attempts = 0;
            double emitted_mass = 0.0;
            for (; attempts < attempt_limit; ++attempts) {
                if (grain_birth && state.particles.size() - before_emission >=
                    static_cast<std::size_t>(emit_count)) {
                    break;
                }
                const uint32_t s =
                    source_seed_base ^
                    ((emission_serial_base + static_cast<uint32_t>(attempts)) *
                     2246822519u);
                const float u1 = hashUnitFloat(s);
                const float u2 = hashUnitFloat(s ^ 0xdeadbeefu);
                const float u3 = hashUnitFloat(s ^ 0x9e3779b9u);
                Vec3 spawn_pos;
                Vec3 spawn_normal(0.0f, 0.0f, 0.0f); // valid only for MeshSurface
                if (inflow) {
                    spawn_pos = plan->births[static_cast<std::size_t>(attempts)];
                } else if (source.source_mode == SimulationFlowSourceMode::MeshSurface &&
                           flow_source_surface_sampler_) {
                    ParticleSurfaceSample sample;
                    if (flow_source_surface_sampler_(source, s, sample)) {
                        // Offset slightly along normal so particles spawn just
                        // off the surface, not embedded.
                        spawn_pos = sample.position + sample.normal * std::max(0.001f, emit_radius * 0.25f);
                        spawn_normal = sample.normal;
                    } else {
                        spawn_pos = emit_origin;
                    }
                } else if (source.source_mode == SimulationFlowSourceMode::ObjectBounds) {
                    spawn_pos.x = bounds_min.x + u1 * (bounds_max.x - bounds_min.x);
                    spawn_pos.y = bounds_min.y + u2 * (bounds_max.y - bounds_min.y);
                    spawn_pos.z = bounds_min.z + u3 * (bounds_max.z - bounds_min.z);
                } else {
                    // Point: rejection sample inside unit sphere then scale.
                    Vec3 d(u1 * 2.0f - 1.0f, u2 * 2.0f - 1.0f, u3 * 2.0f - 1.0f);
                    const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                    if (r2 > 1.0f) {
                        const float inv = 1.0f / std::sqrt(r2);
                        d = d * (inv * std::cbrt(hashUnitFloat(s ^ 0x68e31da4u)));
                    }
                    spawn_pos = emit_origin + d * emit_radius;
                }
                // Break the laminar stream: an APIC liquid has nothing to
                // disperse a column of identical-velocity particles mid-air, so
                // without a per-particle perturbation the emitted mass falls as
                // a coherent sheet/plate. Add random jitter scaled by the
                // emission speed (0 spread => exact source.velocity, laminar).
                Vec3 emit_vel = inflow ? inflow_hold : resolved.velocity;
                // MeshSurface + emit-along-normal: redirect the emission speed
                // along the local surface normal so the liquid sprays off the
                // geometry instead of all moving in one global direction.
                if (source.fluid_emit_along_normal &&
                    source.source_mode == SimulationFlowSourceMode::MeshSurface) {
                    const float nlen = spawn_normal.length();
                    if (nlen > 1e-5f) {
                        // Speed comes from the resolved vector so a parented
                        // nozzle still emits at its authored rate; only the
                        // DIRECTION is taken from the surface.
                        emit_vel = spawn_normal * (resolved.velocity.length() / nlen);
                    }
                }
                if (source.fluid_velocity_spread > 0.0f) {
                    const float jitter_mag = source.fluid_velocity_spread * resolved.velocity.length();
                    if (jitter_mag > 1e-6f) {
                        const uint32_t vs = s ^ 0x1b56c4e9u;
                        const Vec3 jitter(
                            hashUnitFloat(vs)               * 2.0f - 1.0f,
                            hashUnitFloat(vs ^ 0x7feb352du) * 2.0f - 1.0f,
                            hashUnitFloat(vs ^ 0x846ca68bu) * 2.0f - 1.0f);
                        emit_vel = emit_vel + jitter * jitter_mag;
                    }
                }
                // ★ Hashed ONCE per source per step, not per particle: it is a
                // property of the source, and hashing a string inside the spawn
                // loop would put a per-character cost on every emitted particle
                // for a value that cannot change between them.
                if (!Fluid::gridContains(Fluid::liquidGrid(state), spawn_pos)) {
                    continue;
                }
                const float birth_radius = grain_birth ? Fluid::matterGrainRadius(
                    fluid_domain.fluid_params.grain, state.particles.next_particle_id) : 0.0f;
                if (!grain_filter.accept(spawn_pos, birth_radius)) {
                    continue;
                }
                state.particles.emit(
                    spawn_pos, emit_vel, emit_kelvin, 0.0f, emit_substance,
                    nullptr, nullptr, grain_birth ? grain_rest_mass * std::pow(
                        birth_radius / fluid_domain.fluid_params.grain.radius_m, 3.0f)
                        : liquid_rest_mass,
                    emit_model);
                state.particles.birth_source_uid.back() = source.timeline_uid;
                if (grain_birth) {
                    Fluid::initMatterGrainBirthWater(state.particles,
                        state.particles.size() - 1, source.grain_birth_saturation,
                        fluid_domain.fluid_params.grain);
                }
                const std::size_t born = state.particles.size() - 1;
                emitted_mass += double(state.particles.rest_mass_kg[born]) *
                    state.particles.mass_fraction[born] + state.particles.pore_water_mass_kg[born];
                if (source.use_mass_limit && source.total_emitted_mass_kg + emitted_mass >=
                        double(source.max_emitted_mass_kg)) {
                    break;
                }
            }
            source.total_emitted_particles +=
                static_cast<int>(state.particles.size() - before_emission);
            source.total_emitted_mass_kg += emitted_mass;
            if (!grain_birth && dt > 0.0f) {
                const double h = Fluid::liquidGrid(state).voxel_size;
                source.fluid_flux_m3_s =
                    double(state.particles.size() - before_emission) * h * h * h /
                    std::max(1, fluid_domain.fluid_params.particles_per_cell) / dt;
            }
            if (emitted_mass > 0.0) {
                MatterExchangeRecord record;
                record.kind = MatterExchangeKind::Emission;
                record.source = "flow_source:" + source.name;
                record.target = "domain:" + fluid_domain.name;
                record.substance = source.fluid_substance;
                record.source_mass_kg = record.target_mass_kg = emitted_mass;
                matter_exchange_ledger_.record(std::move(record));
            }
            if (grain_birth) {
                source.fluid_emit_sample_serial += attempts;
                // A blocked nozzle owes nothing; only the rate source carries
                // refused births over.
                if (!inflow) {
                    source.fluid_emit_accumulator += static_cast<float>(emit_count -
                        static_cast<int>(state.particles.size() - before_emission));
                }
            }
            continue;
        }

        if (!simulationDomainHasGas(state) ||
            source.phase != SimulationFlowSourceDesc::Phase::Gas) {
            continue;
        }

        // Parented sources emit at the resolved world point. ObjectBounds /
        // MeshSurface modes overwrite this below from the bounds resolver —
        // those modes ARE an object binding, so the geometry wins over a
        // parent offset rather than the two fighting.
        Vec3 source_center = resolved.position;
        float source_radius = std::max(0.001f, keyed.radius);
        Vec3 source_min = source_center - Vec3(source_radius);
        Vec3 source_max = source_center + Vec3(source_radius);
        if ((source.source_mode == SimulationFlowSourceMode::ObjectBounds ||
            source.source_mode == SimulationFlowSourceMode::MeshSurface) &&
            flow_source_bounds_resolver_) {
            Vec3 resolved_min;
            Vec3 resolved_max;
            if (!flow_source_bounds_resolver_(source, resolved_min, resolved_max)) {
                continue;
            }
            const Vec3 mn = Vec3::min(resolved_min, resolved_max);
            const Vec3 mx = Vec3::max(resolved_min, resolved_max);
            source_center = (mn + mx) * 0.5f;
            source_min = mn;
            source_max = mx;
        }
        const Vec3 source_half_extent =
            (source.source_mode == SimulationFlowSourceMode::ObjectBounds)
                ? (source_max - source_min) * 0.5f
                : Vec3(source_radius);

        // Mesh-surface gas is represented by a deterministic set of area-weighted
        // surface samples and a shell thickness controlled by Source Radius.
        std::vector<Vec3> gas_surface_samples;
        if (source.source_mode == SimulationFlowSourceMode::MeshSurface) {
            if (!flow_source_surface_sampler_) continue;
            constexpr uint32_t kGasSurfaceSamples = 128u;
            gas_surface_samples.reserve(kGasSurfaceSamples);
            for (uint32_t sample_index = 0; sample_index < kGasSurfaceSamples; ++sample_index) {
                ParticleSurfaceSample sample;
                const uint32_t seed =
                    0x9e3779b9u ^ (sample_index * 2246822519u);
                if (flow_source_surface_sampler_(source, seed, sample)) {
                    gas_surface_samples.push_back(sample.position);
                }
            }
            if (gas_surface_samples.empty()) continue;
            source_min = source_min - Vec3(source_radius);
            source_max = source_max + Vec3(source_radius);
        }

        const Vec3 mn = state.bounds_min;
        const Vec3 mx = state.bounds_max;
        if (source_max.x < mn.x || source_min.x > mx.x ||
            source_max.y < mn.y || source_min.y > mx.y ||
            source_max.z < mn.z || source_min.z > mx.z) {
            continue;
        }

        FluidSim::FluidGrid& grid = state.grid;
        if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0) {
            continue;
        }

        // Cell range overlapping the source sphere (grid space).
        float fi0, fj0, fk0, fi1, fj1, fk1;
        grid.worldToGrid(source_min, fi0, fj0, fk0);
        grid.worldToGrid(source_max, fi1, fj1, fk1);
        const int min_x = std::clamp(static_cast<int>(std::floor(fi0)), 0, grid.nx - 1);
        const int max_x = std::clamp(static_cast<int>(std::ceil(fi1)), 0, grid.nx - 1);
        const int min_y = std::clamp(static_cast<int>(std::floor(fj0)), 0, grid.ny - 1);
        const int max_y = std::clamp(static_cast<int>(std::ceil(fj1)), 0, grid.ny - 1);
        const int min_z = std::clamp(static_cast<int>(std::floor(fk0)), 0, grid.nz - 1);
        const int max_z = std::clamp(static_cast<int>(std::ceil(fk1)), 0, grid.nz - 1);

        const float inv_radius = 1.0f / source_radius;
        const float falloff = std::max(0.0f, keyed.falloff);
        const int range_nx = max_x - min_x + 1;
        const int range_ny = max_y - min_y + 1;
        std::vector<float> gas_surface_weights;
        if (source.source_mode == SimulationFlowSourceMode::MeshSurface) {
            const int range_nz = max_z - min_z + 1;
            gas_surface_weights.assign(
                static_cast<std::size_t>(range_nx) *
                    static_cast<std::size_t>(range_ny) *
                    static_cast<std::size_t>(range_nz),
                0.0f);
            const int cell_radius = std::max(
                1, static_cast<int>(std::ceil(source_radius /
                                              std::max(grid.voxel_size, 1e-6f))));
            for (const Vec3& sample : gas_surface_samples) {
                float sample_x, sample_y, sample_z;
                grid.worldToGrid(sample, sample_x, sample_y, sample_z);
                const int center_x = static_cast<int>(std::floor(sample_x));
                const int center_y = static_cast<int>(std::floor(sample_y));
                const int center_z = static_cast<int>(std::floor(sample_z));
                for (int z = std::max(min_z, center_z - cell_radius);
                     z <= std::min(max_z, center_z + cell_radius);
                     ++z) {
                    for (int y = std::max(min_y, center_y - cell_radius);
                         y <= std::min(max_y, center_y + cell_radius);
                         ++y) {
                        for (int x = std::max(min_x, center_x - cell_radius);
                             x <= std::min(max_x, center_x + cell_radius);
                             ++x) {
                            const float distance =
                                (grid.gridToWorld(x, y, z) - sample).length();
                            if (distance > source_radius) continue;
                            const float normalized = distance * inv_radius;
                            const float shell_weight = falloff <= 0.0f
                                ? 1.0f
                                : std::pow(std::max(0.0f, 1.0f - normalized),
                                           falloff);
                            const std::size_t local =
                                static_cast<std::size_t>(x - min_x) +
                                static_cast<std::size_t>(y - min_y) *
                                    static_cast<std::size_t>(range_nx) +
                                static_cast<std::size_t>(z - min_z) *
                                    static_cast<std::size_t>(range_nx) *
                                    static_cast<std::size_t>(range_ny);
                            gas_surface_weights[local] =
                                std::max(gas_surface_weights[local], shell_weight);
                        }
                    }
                }
            }
        }
        const bool write_density = hasGridChannel(state.channels, SimulationGridDomainChannelFlags::Density);
        const bool write_temperature = hasGridChannel(state.channels, SimulationGridDomainChannelFlags::Temperature);
        const bool write_fuel = hasGridChannel(state.channels, SimulationGridDomainChannelFlags::Fuel);
        const bool write_pressure = hasGridChannel(state.channels, SimulationGridDomainChannelFlags::Pressure);
        const bool write_velocity = hasGridChannel(state.channels, SimulationGridDomainChannelFlags::Velocity);
        const float density_amount = keyed.density * time_scale;
        const float temperature_amount = keyed.temperature * time_scale;
        const float fuel_amount = keyed.fuel * time_scale;
        const float velocity_blend =
            1.0f - std::exp(-std::max(0.0f, keyed.velocity_coupling) * time_scale);

        // Keep the small authored-source deposit on the host for now. The gas
        // solve uploads these freshly injected scalar/velocity fields below and
        // then performs advection, combustion, forces and projection on Vulkan.
        // The former direct-GPU shortcut returned here, after which the normal
        // host publication uploaded the still-empty CPU arrays over the same
        // buffers and silently erased point sources (notably the pilot flame).
        // A future fully-resident source path must carry residency through the
        // velocity and scalar upload gates; dispatching only this isolated stage
        // is incorrect.

        auto sourceWeightAt = [&](const Vec3& sample_position) {
            float normalized_distance = 0.0f;
            if (source.source_mode == SimulationFlowSourceMode::ObjectBounds) {
                const Vec3 q = sample_position - source_center;
                normalized_distance = std::max({
                    std::abs(q.x) / std::max(source_half_extent.x, 1e-6f),
                    std::abs(q.y) / std::max(source_half_extent.y, 1e-6f),
                    std::abs(q.z) / std::max(source_half_extent.z, 1e-6f)});
            } else if (source.source_mode == SimulationFlowSourceMode::MeshSurface) {
                float nearest_sq = std::numeric_limits<float>::max();
                for (const Vec3& surface_sample : gas_surface_samples) {
                    const Vec3 delta = sample_position - surface_sample;
                    nearest_sq = std::min(
                        nearest_sq,
                        delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
                }
                normalized_distance = std::sqrt(nearest_sq) * inv_radius;
            } else {
                normalized_distance =
                    (sample_position - source_center).length() * inv_radius;
            }
            if (normalized_distance > 1.0f) return 0.0f;
            return falloff <= 0.0f
                ? 1.0f
                : std::pow(std::max(0.0f, 1.0f - normalized_distance), falloff);
        };

        // This runs in the frame loop with nothing above it to catch: a refused
        // source must hold its domain, not take the application and the user's
        // unsaved work with it.
        Fluid::GasSourceImage* provenance = nullptr;
        try {
            provenance = Fluid::prepareGasSourceDeposit(state,
                source.timeline_uid, source.name);
        } catch (const std::exception& exception) {
            SCENE_LOG_ERROR(std::string("[GasSource] ") + exception.what());
            Fluid::holdGasInventory(state, exception.what());
            continue;
        }
#if defined(_MSC_VER) && !defined(__clang__)
        #pragma omp parallel for schedule(static)
#else
        #pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int z = min_z; z <= max_z; ++z) {
            for (int y = min_y; y <= max_y; ++y) {
                for (int x = min_x; x <= max_x; ++x) {
                    const Vec3 cell_center = grid.gridToWorld(x, y, z);
                    float weight = 0.0f;
                    if (source.source_mode == SimulationFlowSourceMode::MeshSurface) {
                        const std::size_t local =
                            static_cast<std::size_t>(x - min_x) +
                            static_cast<std::size_t>(y - min_y) *
                                static_cast<std::size_t>(range_nx) +
                            static_cast<std::size_t>(z - min_z) *
                                static_cast<std::size_t>(range_nx) *
                                static_cast<std::size_t>(range_ny);
                        const float shell_weight = gas_surface_weights[local];
                        if (shell_weight <= 0.0f) continue;
                        weight = shell_weight;
                    } else {
                        weight = sourceWeightAt(cell_center);
                    }
                    if (weight <= 0.0f) continue;
                    const std::size_t cell = grid.cellIndex(x, y, z);

                    if (provenance) {
                        provenance->pending_density[cell] += write_density
                            ? std::max(0.0f, density_amount * weight) : 0.0f;
                        provenance->pending_fuel[cell] += write_fuel
                            ? std::max(0.0f, fuel_amount * weight) : 0.0f;
                    }
                    if (write_density) {
                        grid.density[cell] += density_amount * weight;
                    }
                    if (write_temperature) {
                        grid.temperature[cell] += temperature_amount * weight;
                    }
                    if (write_fuel) {
                        grid.fuel[cell] += fuel_amount * weight;
                    }
                    if (write_pressure) {
                        grid.pressure[cell] += density_amount * 0.2f * weight;
                    }
                }
            }
        }
        if (write_velocity && velocity_blend > 0.0f) {
            // Each loop owns one MAC face. This avoids the old cell-parallel
            // overlapping writes and relaxes toward an inflow velocity instead
            // of adding kinetic energy forever.
#if defined(_MSC_VER) && !defined(__clang__)
            #pragma omp parallel for schedule(static)
#else
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int z = min_z; z <= max_z; ++z)
                for (int y = min_y; y <= max_y; ++y)
                    for (int x = min_x; x <= std::min(grid.nx, max_x + 1); ++x) {
                        const Vec3 p = grid.origin +
                            Vec3(static_cast<float>(x),
                                 static_cast<float>(y) + 0.5f,
                                 static_cast<float>(z) + 0.5f) * grid.voxel_size;
                        const float blend =
                            std::clamp(velocity_blend * sourceWeightAt(p), 0.0f, 1.0f);
                        float& value = grid.velXAt(x, y, z);
                        value += (resolved.velocity.x - value) * blend;
                    }
#if defined(_MSC_VER) && !defined(__clang__)
            #pragma omp parallel for schedule(static)
#else
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int z = min_z; z <= max_z; ++z)
                for (int y = min_y; y <= std::min(grid.ny, max_y + 1); ++y)
                    for (int x = min_x; x <= max_x; ++x) {
                        const Vec3 p = grid.origin +
                            Vec3(static_cast<float>(x) + 0.5f,
                                 static_cast<float>(y),
                                 static_cast<float>(z) + 0.5f) * grid.voxel_size;
                        const float blend =
                            std::clamp(velocity_blend * sourceWeightAt(p), 0.0f, 1.0f);
                        float& value = grid.velYAt(x, y, z);
                        value += (resolved.velocity.y - value) * blend;
                    }
#if defined(_MSC_VER) && !defined(__clang__)
            #pragma omp parallel for schedule(static)
#else
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int z = min_z; z <= std::min(grid.nz, max_z + 1); ++z)
                for (int y = min_y; y <= max_y; ++y)
                    for (int x = min_x; x <= max_x; ++x) {
                        const Vec3 p = grid.origin +
                            Vec3(static_cast<float>(x) + 0.5f,
                                 static_cast<float>(y) + 0.5f,
                                 static_cast<float>(z)) * grid.voxel_size;
                        const float blend =
                            std::clamp(velocity_blend * sourceWeightAt(p), 0.0f, 1.0f);
                        float& value = grid.velZAt(x, y, z);
                        value += (resolved.velocity.z - value) * blend;
                    }
        }
    }
}
