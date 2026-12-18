// Included in ParticleSimulation.cpp's private namespace, after MatterGpuStep.inl.
//
// One frame of a grain-enabled Matter domain. Every carrier has exactly one
// transport owner for the frame, resolved from the substance: DEM carriers
// use the grain step, continuum carriers use the mixed Vulkan lane. MPM + DEM
// exchange unilateral contact impulses on device at every DEM substep. The two
// owners never step the same carrier and never see each other's state except
// through the coupling below, which is staggered per frame:
//   1. liquid subset: forces, pressure projection, advection (frame dt);
//   2. bin the liquid end state + grain volumes on the domain grid;
//   3. grain subset: DEM substeps with implicit drag against a private liquid
//      lump per grain + Archimedes buoyancy;
//   4. the equal and opposite impulse goes back to the liquid parcels.
// Canonical particles change only after every stage succeeded.
// Analytic colliders as triangles for the grain BVH. 24 x 12 facets keep the
// chord sag under 1% of the radius (a grain of radius r sees a facet error
// below r for colliders up to ~100 r).
void appendGrainSphereCollider(const Vec3& centre, float radius,
                               std::vector<SurfaceMeshTriangle>& out,
                               int slices = 24, int stacks = 12) {
    const auto point = [&](int stack, int slice) {
        const float theta = 3.14159265f * stack / stacks;
        const float phi = 6.28318531f * slice / slices;
        return centre + Vec3(std::sin(theta) * std::cos(phi), std::cos(theta),
                             std::sin(theta) * std::sin(phi)) * radius;
    };
    for (int a = 0; a < stacks; ++a) {
        for (int b = 0; b < slices; ++b) {
            SurfaceMeshTriangle t;
            t.p0 = point(a, b); t.p1 = point(a + 1, b); t.p2 = point(a + 1, b + 1);
            if (a + 1 < stacks) out.push_back(t);
            t.p1 = point(a + 1, b + 1); t.p2 = point(a, b + 1);
            if (a > 0) out.push_back(t);
        }
    }
}

void appendGrainCapsuleCollider(const Vec3& start, const Vec3& end, float radius,
                                std::vector<SurfaceMeshTriangle>& out,
                                int slices = 24, int stacks = 12) {
    // Two hemispheres (as spheres; the inner halves are buried) + the tube.
    appendGrainSphereCollider(start, radius, out, slices, stacks);
    appendGrainSphereCollider(end, radius, out, slices, stacks);
    const Vec3 axis = end - start;
    const float length = axis.length();
    if (!(length > 1e-6f)) return;
    const Vec3 w = axis / length;
    const Vec3 helper = std::abs(w.y) < .9f ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
    const Vec3 u = Vec3::cross(helper, w).normalize();
    const Vec3 v = Vec3::cross(w, u);
    for (int b = 0; b < slices; ++b) {
        const float a0 = 6.28318531f * b / slices, a1 = 6.28318531f * (b + 1) / slices;
        const Vec3 r0 = (u * std::cos(a0) + v * std::sin(a0)) * radius;
        const Vec3 r1 = (u * std::cos(a1) + v * std::sin(a1)) * radius;
        SurfaceMeshTriangle t;
        t.p0 = start + r0; t.p1 = end + r0; t.p2 = end + r1;
        out.push_back(t);
        t.p1 = end + r1; t.p2 = start + r1;
        out.push_back(t);
    }
}

void appendGrainBoxCollider(const Vec3& low, const Vec3& high,
                            std::vector<SurfaceMeshTriangle>& out,
                            const Matrix4x4* transform = nullptr) {
    // With a transform, low/high are local and the corners go to world.
    const auto corner = [&](int i) {
        const Vec3 local(i & 1 ? high.x : low.x, i & 2 ? high.y : low.y, i & 4 ? high.z : low.z);
        return transform ? transform->transform_point(local) : local;
    };
    static const int faces[6][4] = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                                    {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    for (const auto& f : faces) {
        SurfaceMeshTriangle t;
        t.p0 = corner(f[0]); t.p1 = corner(f[1]); t.p2 = corner(f[2]);
        out.push_back(t);
        t.p1 = corner(f[2]); t.p2 = corner(f[3]);
        out.push_back(t);
    }
}

bool runMatterGrainStep(SimulationGridDomainState& state,
    const Fluid::APICSolverParams& params, bool legacy_granular, float dt, float time_seconds,
    SimulationComputeContext* compute, SimulationGridDomainComputeBuffers& buffers,
    const std::function<bool(SimulationGridDomainComputeBuffers&)>& ensure,
    MatterExchangeLedger& ledger,
    const std::vector<ParticleColliderDesc>& colliders,
    const std::function<bool(const ParticleColliderDesc&,
        std::vector<SurfaceMeshTriangle>&, uint64_t&)>& resolve_mesh,
    const std::vector<Vec3>& collider_velocities,
    const std::vector<KinematicProxySample>& kinematic,
    const SimulationForceFieldSnapshot* forces,
    const SimulationForceFieldComputeBuffer* force_buffer,
    bool domain_moving, const Fluid::MatterGrainGasAir& gas_air, std::string& error,
    bool isolated = false) {
    const auto step_start = std::chrono::steady_clock::now();
    if (buffers.matter_runtime) {
        buffers.matter_runtime->grain.last_contact_probe = {};
    }
    if (!compute || params.boundary != Fluid::APICSolverParams::BoundaryMode::Closed ||
        params.pore_exchange.enabled || params.pore_exchange.wet_response_enabled) {
        error = "grain domain requires Closed Vulkan and MPM pore/wet physics disabled";
        return false;
    }
    if (domain_moving) {
        error = "grain domain cannot move yet (domain motion would need a frame "
            "acceleration on every grain); keep the domain still";
        return false;
    }
    // A backend change can replace buffers.matter_runtime. Establish the grid
    // before lending any grain references or persistent coupling storage.
    if (!ensure(buffers)) {
        error = "grain domain GPU grid buffers could not be allocated";
        return false;
    }
    std::vector<SurfaceMeshTriangle> triangles;
    Vec3 low, high;
    state.grid.getWorldBounds(low, high);
    // Each collider's faces as one range, so its vertex velocities can be
    // taken from its own previous vertices (rigid, rotating or skinned alike).
    struct ColliderRange {
        std::string key;
        std::size_t first = 0;
        Vec3 fallback = Vec3(0.0f);  // linear velocity when no previous vertices
        bool analytic = false;       // kinematic proxy with a known twist
        Vec3 linear = Vec3(0.0f), angular = Vec3(0.0f), centre = Vec3(0.0f);
    };
    std::vector<ColliderRange> ranges;
    for (std::size_t ci = 0; !isolated && ci < colliders.size(); ++ci) {
        const auto& collider = colliders[ci];
        if (!collider.enabled || !collider.fluid_collision_enabled) {
            continue;
        }
        ColliderRange range;
        range.key = "collider:" + std::to_string(ci) + ":" + collider.name;
        range.first = triangles.size();
        range.fallback = ci < collider_velocities.size() ? collider_velocities[ci] : Vec3(0.0f);
        ranges.push_back(range);
        if (collider.source_mode == ParticleColliderSourceMode::PlaneY) {
            if (std::abs(collider.plane_y - low.y) < 1e-6f) {
                continue;
            }
            SurfaceMeshTriangle a, b;
            a.p0 = Vec3(low.x, collider.plane_y, low.z);
            a.p1 = Vec3(high.x, collider.plane_y, low.z);
            a.p2 = Vec3(high.x, collider.plane_y, high.z);
            b.p0 = a.p0;
            b.p1 = a.p2;
            b.p2 = Vec3(low.x, collider.plane_y, high.z);
            triangles.insert(triangles.end(), {a, b});
        } else if (collider.source_mode == ParticleColliderSourceMode::ObjectMeshSDF ||
                   collider.source_mode == ParticleColliderSourceMode::ObjectMeshBVH) {
            std::vector<SurfaceMeshTriangle> flat;
            uint64_t revision = 0;
            if (!resolve_mesh || !resolve_mesh(collider, flat, revision) || flat.empty()) {
                error = "grain flat collider geometry unavailable: " + collider.name;
                return false;
            }
            triangles.insert(triangles.end(), flat.begin(), flat.end());
        } else if (collider.source_mode == ParticleColliderSourceMode::Sphere) {
            appendGrainSphereCollider(collider.sphere_center, collider.sphere_radius, triangles);
        } else if (collider.source_mode == ParticleColliderSourceMode::Capsule) {
            appendGrainCapsuleCollider(collider.capsule_start, collider.capsule_end,
                collider.capsule_radius, triangles);
        } else if (collider.source_mode == ParticleColliderSourceMode::ObjectAABB ||
                   collider.source_mode == ParticleColliderSourceMode::ObjectOBB ||
                   collider.source_mode == ParticleColliderSourceMode::ObjectConvexDecomp) {
            // Grains collide with triangles: an object-bound collider uses the
            // object's own surface (a box object is its OBB; AABB keeps the
            // world box of that surface). Without an object, the authored box.
            std::vector<SurfaceMeshTriangle> surface;
            uint64_t revision = 0;
            const bool has_surface = !collider.source_name.empty() && resolve_mesh &&
                resolve_mesh(collider, surface, revision) && !surface.empty();
            if (collider.source_mode == ParticleColliderSourceMode::ObjectAABB || !has_surface) {
                Vec3 box_low = collider.bounds_min, box_high = collider.bounds_max;
                if (has_surface) {
                    box_low = box_high = surface.front().p0;
                    for (const auto& t : surface) {
                        for (const Vec3& v : {t.p0, t.p1, t.p2}) {
                            box_low = Vec3::min(box_low, v);
                            box_high = Vec3::max(box_high, v);
                        }
                    }
                }
                appendGrainBoxCollider(box_low, box_high, triangles);
            } else {
                triangles.insert(triangles.end(), surface.begin(), surface.end());
            }
        } else {
            error = "grain collider type not supported: " + collider.name;
            return false;
        }
        if (triangles.size() > Fluid::kMatterGrainMaxColliderFaces) {
            error = "grain collider faces exceed the 30-bit contact patch id: " +
                std::to_string(triangles.size());
            return false;
        }
    }
    // Held ice: static, so its velocity is the analytic zero twist (its face
    // set changes as water freezes; differencing vertices would invent speed).
    std::size_t ice_faces = 0;
    {
        ColliderRange range;
        range.key = "held_ice";
        range.first = triangles.size();
        range.analytic = true;
        ice_faces = Fluid::appendMatterIceColliderFaces(state.particles, state.grid, triangles);
        if (ice_faces > 0) {
            ranges.push_back(range);
        }
        if (triangles.size() > Fluid::kMatterGrainMaxColliderFaces) {
            error = "grain collider faces (colliders + held ice) exceed the 30-bit contact "
                "patch id: " + std::to_string(triangles.size());
            return false;
        }
    }
    // Bone-driven kinematic proxies (feet, hands): the same capsules/spheres/
    // boxes the liquid and MPM stamp, coarse (8 x 4) since a character has
    // tens of them; only the ones that reach the domain.
    for (const auto& proxy : kinematic) {
        if (isolated) {
            break;
        }
        if (!proxy.resolved || !(proxy.consumer_mask & KinematicConsumerGranular)) {
            continue;
        }
        Vec3 proxy_low, proxy_high;
        if (proxy.shape == KinematicProxyShape::Box) {
            const float reach = proxy.half_extents.length();
            const Vec3 centre = proxy.world_transform.transform_point(Vec3(0.0f));
            proxy_low = centre - Vec3(reach);
            proxy_high = centre + Vec3(reach);
        } else {
            const Vec3 a = proxy.shape == KinematicProxyShape::Sphere ? proxy.center : proxy.capsule_start;
            const Vec3 b = proxy.shape == KinematicProxyShape::Sphere ? proxy.center : proxy.capsule_end;
            proxy_low = Vec3::min(a, b) - Vec3(proxy.radius);
            proxy_high = Vec3::max(a, b) + Vec3(proxy.radius);
        }
        // A proxy that moves this frame may enter: pad by its travel.
        const Vec3 pad(proxy.linear_velocity.length() * dt + Fluid::matterGrainMaximumRadius(params.grain));
        if (proxy_high.x < low.x - pad.x || proxy_low.x > high.x + pad.x ||
            proxy_high.y < low.y - pad.y || proxy_low.y > high.y + pad.y ||
            proxy_high.z < low.z - pad.z || proxy_low.z > high.z + pad.z) {
            continue;
        }
        ColliderRange range;
        range.key = "proxy:" + std::to_string(proxy.set_id) + ":" + std::to_string(proxy.proxy_id);
        range.first = triangles.size();
        range.analytic = proxy.velocity_valid;
        range.linear = proxy.linear_velocity;
        range.angular = proxy.angular_velocity;
        range.centre = proxy.shape == KinematicProxyShape::Sphere ? proxy.center
            : proxy.shape == KinematicProxyShape::Capsule
                ? (proxy.capsule_start + proxy.capsule_end) * .5f
                : proxy.world_transform.transform_point(Vec3(0.0f));
        ranges.push_back(range);
        if (proxy.shape == KinematicProxyShape::Sphere) {
            appendGrainSphereCollider(proxy.center, proxy.radius, triangles, 8, 4);
        } else if (proxy.shape == KinematicProxyShape::Capsule) {
            appendGrainCapsuleCollider(proxy.capsule_start, proxy.capsule_end, proxy.radius,
                triangles, 8, 4);
        } else {
            appendGrainBoxCollider(proxy.half_extents * -1.0f, proxy.half_extents, triangles,
                &proxy.world_transform);
        }
        if (triangles.size() > Fluid::kMatterGrainMaxColliderFaces) {
            error = "grain collider faces (colliders + kinematic proxies) exceed the 30-bit "
                "contact patch id: " + std::to_string(triangles.size());
            return false;
        }
    }
    // Vertex velocities. Previous vertices are valid only one frame back in
    // time; a scrub/reset/first frame uses the collider's own velocity (or the
    // proxy's twist), never the jump.
    Fluid::MatterGrainMotion motion;
    float moving_speed_max = 0.0f;
    const auto motion_start = std::chrono::steady_clock::now();
    {
        if (!buffers.matter_runtime) {
            buffers.matter_runtime = std::make_shared<Fluid::MatterGpuRuntime>();
        }
        auto& runtime = buffers.matter_runtime->grain;
        const bool continuous = runtime.collider_previous_time >= 0.0 && dt > 0.0f &&
            std::abs(double(time_seconds) - runtime.collider_previous_time - dt) < .25 * dt;
        std::map<std::string, std::vector<Vec3>> current;
        motion.triangle_velocity.assign(3 * triangles.size(), Vec3(0.0f));
        bool moving = false;
        for (std::size_t r = 0; r < ranges.size(); ++r) {
            const auto& range = ranges[r];
            const std::size_t end = r + 1 < ranges.size() ? ranges[r + 1].first : triangles.size();
            if (range.first < end) {
                motion.collider_starts.push_back(static_cast<uint32_t>(range.first));
                motion.collider_keys.push_back(range.key);
            }
            auto& now = current[range.key];
            now.reserve(3 * (end - range.first));
            for (std::size_t t = range.first; t < end; ++t) {
                now.insert(now.end(), {triangles[t].p0, triangles[t].p1, triangles[t].p2});
            }
            const auto before = runtime.collider_previous_vertices.find(range.key);
            const bool differenced = continuous && before != runtime.collider_previous_vertices.end() &&
                before->second.size() == now.size();
            for (std::size_t k = 0; k < now.size(); ++k) {
                Vec3 v = range.fallback;
                if (range.analytic) {
                    v = range.linear + Vec3::cross(range.angular, now[k] - range.centre);
                } else if (differenced) {
                    v = (now[k] - before->second[k]) * (1.0f / dt);
                }
                motion.triangle_velocity[3 * range.first + k] = v;
                moving = moving || v.x != 0.0f || v.y != 0.0f || v.z != 0.0f;
            }
        }
        for (const auto& v : motion.triangle_velocity) {
            moving_speed_max = std::max(moving_speed_max, v.length());
        }
        runtime.collider_previous_vertices = std::move(current);
        runtime.collider_previous_time = time_seconds;
        if (!moving) {
            motion.triangle_velocity.clear();  // static set: no sweep, no velocity reads
        }
    }

    const auto order_start = std::chrono::steady_clock::now();
    const auto ms_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    std::vector<std::size_t> liquid_order, grain_order, held_order;
    if (!Fluid::partitionMatterGrainOwners(state.particles, params, legacy_granular,
            params.grain.wet_grains, liquid_order, grain_order, held_order, error)) {
        return false;
    }
    // A translating cloud crosses Morton cell boundaries even while neighbours
    // stay together. Keep the published device order for a stable dry population.
    // The GPU rebuilds its spatial hash independently on every frame.
    const auto& published_ids = buffers.matter_runtime->grain.published_ids;
    bool same_population = published_ids.size() == grain_order.size();
    for (std::size_t k = 0; same_population && k < grain_order.size(); ++k) {
        same_population = published_ids[k] == state.particles.particle_id[grain_order[k]];
    }
    const bool keep_device_order = same_population && liquid_order.empty() &&
        held_order.empty() && !params.grain.wet_grains &&
        !buffers.matter_runtime->grain.history_fresh;
    // Measure disorder for diagnostics even when no permutation is needed.
    const float tolerance = keep_device_order ? 1.0f : Fluid::kMatterGrainResortDisorder;
    bool resorted = false;
    const float disorder = Fluid::orderMatterGrainsByCell(state.particles, state.grid.origin,
        2.0f * Fluid::matterGrainMaximumRadius(params.grain), grain_order, !same_population,
        tolerance, resorted);
    auto liquid = Fluid::selectMatterParticles(state.particles, liquid_order);
    // With a single unchanged owner the canonical arrays already are the
    // grain subset. No continuum reaction or bond publication can fail after
    // the solver commits its validated output. Preserve the merge path for
    // reordered, wet, frozen, bonded and multi-owner populations.
    const auto& network = state.particles.dem_bonds;
    const bool direct_grains = keep_device_order && !resorted && !grain_order.empty() &&
        grain_order.size() == state.particles.size() && network.nodes.empty() &&
        network.edges.empty() && state.particles.particle_id == published_ids;
    Fluid::FluidParticles grain_subset;
    if (direct_grains) {
        Fluid::MatterParticleIdIndex identity;
        if (!identity.build(state.particles.particle_id)) {
            error = "grain/liquid merge: identity set changed";
            return false;
        }
    } else {
        grain_subset = Fluid::selectMatterParticles(state.particles, grain_order);
        grain_subset.dem_bonds = network;
        Fluid::DemBond::retain(grain_subset.dem_bonds, grain_subset.particle_id);
    }
    auto& grains = direct_grains ? state.particles : grain_subset;
    const auto domain_uvw_step = state.particles.uvw_step;
    // Frozen liquid: pinned ice, outside both lanes (the liquid sees it as the
    // solid-phase overlay). Grains meet it as the held-ice triangles above.
    const auto held = Fluid::selectMatterParticles(state.particles, held_order);
    Fluid::APICSolverStats stats;
    Fluid::MatterGrainStepReport report;
    report.host_order_ms = ms_since(order_start);
    report.cell_order_disorder = disorder;
    report.cell_resorted = resorted;
    report.host_motion_ms = std::chrono::duration<float, std::milli>(order_start - motion_start).count();
    report.collider_faces = triangles.size();
    report.ice_faces = ice_faces;
    report.collider_speed_max = moving_speed_max;
    if (!liquid.empty()) {
        std::vector<float> speeds(liquid.size());
        for (std::size_t p = 0; p < liquid.size(); ++p) {
            speeds[p] = liquid.velocity[p].length();
        }
        const auto p99 = speeds.begin() + static_cast<std::ptrdiff_t>(.99 * (speeds.size() - 1));
        std::nth_element(speeds.begin(), p99, speeds.end());
        report.liquid_speed_p99 = *p99;
        report.liquid_speed_max = *std::max_element(p99, speeds.end());
    }
    const auto owners = Fluid::inspectMatterOwners(liquid, params);
    report.liquid_parcels = owners.particles[
        static_cast<std::size_t>(Fluid::MatterTransportOwner::Fluid)];
    report.mpm_parcels = owners.particles[
        static_cast<std::size_t>(Fluid::MatterTransportOwner::Mpm)];
    const auto budget = params.mixed_working_set_budget_bytes;
    const bool coupled = report.liquid_parcels > 0 && !grains.empty() &&
        params.grain.fluid_coupling;
    // B5: the liquid projection sees the grains' volume; the grains then take
    // the force the liquid's own acceleration implies, rho V (Du/Dt - g),
    // instead of hydrostatic buoyancy.
    // Until porous weights have separate per-owner views, only the fluid-only
    // continuum can use them. MPM/grain contact has exactly one impulse path.
    const bool exclude = coupled && params.grain.volume_exclusion && report.mpm_parcels == 0;
    // Each parcel's velocity before the liquid step (after last frame's grain
    // reaction): Du/Dt is measured per parcel, Lagrangian, by identity.
    const auto liquid_start_velocity = exclude ? liquid.velocity : std::vector<Vec3>{};
    const auto liquid_start_id = exclude ? liquid.particle_id : std::vector<uint64_t>{};

    // 1. Liquid owner. The mixed driver steps state.particles, so the liquid
    // subset is swapped in for the call and swapped back on every path.
    const auto step_continuum = [&](const Fluid::MatterCommonClockHooks* clock) {
        if (liquid.empty()) {
            return true;
        }
        const auto continuum_budget = params.mixed_working_set_budget_bytes;
        struct SwapBack {
            Fluid::FluidParticles& canonical;
            Fluid::FluidParticles& subset;
            ~SwapBack() { std::swap(canonical, subset); }
        };
        std::swap(state.particles, liquid);
        SwapBack swap_back{state.particles, liquid};
        if (!ensure(buffers)) {
            error = "grain domain: liquid lane GPU buffers could not be allocated";
            return false;
        }
        // The porous weights and grain velocities live in the grid only for
        // this liquid step; the collider weight cache sees its own values back.
        struct RestorePorosity {
            FluidSim::FluidGrid& grid;
            Fluid::MatterGrainPorosityBackup backup;
            SimulationGridDomainComputeBuffers& buffers;
            ~RestorePorosity() {
                Fluid::restoreMatterGrainPorosity(grid, backup);
                buffers.porous_solid_velocity = false;
            }
        } porosity{state.grid, {}, buffers};
        // Grains meet colliders as spheres; liquid parcels still need the
        // solid-cell recovery the plain liquid path runs before P2G.
        Fluid::recoverParticlesFromSolidCells(state.particles, state.grid);
        auto liquid_params = params;
        if (clock && continuum_budget) {
            if (report.working_set_bytes >= continuum_budget) {
                error = "shared Matter clock: DEM used the authored domain resource budget";
                return false;
            }
            liquid_params.mixed_working_set_budget_bytes -= report.working_set_bytes;
        }
        liquid_params.granular_enabled = false;
        if (exclude) {
            // Pore fraction never below .3: a packed bed is ~.36-.4, and a
            // face closed further would stall the projection's CG.
            Fluid::applyMatterGrainPorosity(state.grid, grains, params.grain.radius_m,
                params.variational_solids, .3f, porosity.backup, report, &params.grain);
            buffers.sparse_mac_transfer.solid_weight_source_valid = false;
            buffers.porous_solid_velocity = true;
            liquid_params.variational_solids = true;
        }
        // Force fields reach the liquid exactly as in a grain-free domain:
        // packed fields in the GPU pass, CPU-only ones (noise, wind surface
        // drag) on the host followed by the upload.
        const bool fields = forces && !forces->empty();
        if (fields && !(force_buffer && force_buffer->valid())) {
            Fluid::applyExternalForces(state.particles, state.grid, liquid_params, forces,
                time_seconds, dt);
            if (!ensureGpuFluidParticleBuffers(state, compute, buffers)) {
                error = "grain domain: liquid upload after CPU force fields failed";
                return false;
            }
        } else if (!clock && !runGpuFluidParticleIntegrateForces(state, liquid_params,
                Vec3(0.0f, 0.0f, 0.0f), dt, time_seconds, fields ? force_buffer : nullptr,
                compute, buffers)) {
            error = "grain domain: liquid force integration failed";
            return false;
        }
        liquid_params.external_forces_preintegrated = true;
        if (!runMatterGpuStep(state, liquid_params, legacy_granular, dt, compute, buffers,
                ensure, ledger, error, clock)) {
            error = "grain domain liquid lane: " + error;
            return false;
        }
        stats = state.fluid_stats;
        report.liquid_substeps = stats.granular_solver_substeps;
        return true;
    };
    const bool shared_clock = !grains.empty() && report.mpm_parcels > 0;
    if (!shared_clock && !step_continuum(nullptr)) {
        return false;
    }

    // 2-4. Grain owner with the liquid coupling.
    if (!grains.empty()) {
        if (!buffers.matter_runtime) {
            buffers.matter_runtime = std::make_shared<Fluid::MatterGpuRuntime>();
        }
        const auto coupling_start = std::chrono::steady_clock::now();
        Fluid::MatterGrainCouplingFrame frame;
        // The liquid field keeps its grid-sized arrays between frames and
        // clears only the cells it wrote (one step runs on one thread).
        static thread_local Fluid::MatterGrainLiquidField field_cache;
        frame.field = std::move(field_cache);
        struct KeepField {
            Fluid::MatterGrainLiquidField& cache;
            Fluid::MatterGrainLiquidField& field;
            ~KeepField() { cache = std::move(field); }
        } keep_field{field_cache, frame.field};
        if (!coupled) {
            // Not rebuilt this frame: no parcel may map to last frame's cells.
            frame.field.parcel_cell.clear();
        }
        if (coupled) {
            if (!Fluid::buildMatterGrainLiquidField(liquid, grains, params.grain.radius_m,
                    Fluid::domainSubstance(params), state.grid.origin, state.grid.nx, state.grid.ny,
                    state.grid.nz, state.grid.voxel_size, frame.field, error, &params.grain)) {
                return false;
            }
            Fluid::prepareMatterGrainCoupling(grains, params.grain, params.gravity, dt,
                frame, report);
            if (exclude && !Fluid::applyMatterGrainLiquidAccelerationForce(liquid,
                    liquid_start_velocity, liquid_start_id, grains, params.grain.radius_m,
                    params.gravity, dt, frame, report, error, &params.grain)) {
                return false;
            }
            report.volume_exclusion = exclude;
        }
        // Force fields on grains: evaluated once per frame at the grain (the
        // same fields and mask as the liquid), held as an acceleration over
        // the DEM substeps.
        if (forces && !forces->empty()) {
            const auto field_start = std::chrono::steady_clock::now();
            motion.external_acceleration.resize(grains.size());
            const auto count = static_cast<int64_t>(grains.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(count > 4096)
#endif
            for (int64_t g = 0; g < count; ++g) {
                motion.external_acceleration[g] = forces->evaluateAt(grains.position[g],
                    time_seconds, grains.velocity[g], SimulationSystemKind::Fluid);
            }
            for (const auto& a : motion.external_acceleration) {
                report.field_acceleration_max = std::max(report.field_acceleration_max, a.length());
            }
            report.host_motion_ms += ms_since(field_start);
        }
        // The domain's own gas lane drags the grains and takes the reaction
        // (T5). Only a Matter domain carries one; its host grid is current
        // because the gas step ends with a host sync and runs after this.
        // ★ Gated on a gas lane that stepped last frame AND moves: still or
        // idle air would add drag to every grain scene and shift every
        // vacuum-calibrated acceptance (free fall, repose, CPU reference)
        // without anyone having asked for air. "Air exists where the domain
        // simulates it" - an authored domain without gas stays a vacuum.
        if (simulationDomainHasGas(state) && state.gas_stats.stepped &&
            state.gas_stats.max_speed > 1.0e-4f) {
            Fluid::exchangeMatterGrainGasDrag(grains, params.grain.radius_m,
                Fluid::gasGrid(state), gas_air, dt, motion.external_acceleration, report, &params.grain);
            if (report.gas_coupled_grains == 0 && !(forces && !forces->empty())) {
                // Nothing to carry: an empty row keeps the no-field fast path.
                motion.external_acceleration.clear();
            }
        }
        float coupling_ms = ms_since(coupling_start);
        std::vector<Fluid::MatterGrainCouplingOutput> drag;
        const auto continuum_working = shared_clock
            ? matterGpuWorkingSetBytes(state.grid, params, liquid.size())
            : stats.mixed_working_set_bytes;
        const std::size_t grain_budget = budget > continuum_working
            ? budget - continuum_working : budget;
        if (budget && continuum_working >= budget) {
            error = "grain domain: liquid lane used the whole resource budget";
            return false;
        }
        Fluid::MatterGrainMpmContact mpm_contact(*compute);
        if (!coupled) {
            Fluid::releaseMatterGrainFluidGpuStorage(
                *compute, buffers.matter_runtime->liquid_coupling);
        }
        Fluid::MatterGrainFluidGpuCoupling liquid_contact(
            *compute, coupled ? &buffers.matter_runtime->liquid_coupling : nullptr);
        Fluid::MatterGrainCommonDriver common_driver;
        if (shared_clock) {
            common_driver.run = [&](uint32_t minimum, const Fluid::MatterCommonStep& grain_step,
                                    std::string&) {
                Fluid::MatterCommonClockHooks clock;
                // D2-2: the continuum clock runs at its own CFL and elastic
                // wave bound only; the DEM subcycles inside each of its
                // substeps (clock.contact). It used to take the DEM's count as
                // its own minimum, so every liquid/MPM parcel was integrated
                // and advected at the grain contact rate: 322 substeps in the
                // 4-source scene for a continuum that asked for a handful.
                // No liquid travel minimum either. It asked the liquid to move
                // under 10% of a grain radius per refresh (2.5 mm for 25 mm
                // grains): ~7 m/s falling water forced ~154 continuum substeps
                // and, past the ceiling, held the domain (2026-10-27). The
                // grains sample the liquid on its voxel grid (5.8 cm there),
                // so the continuum's own CFL already bounds how stale that
                // field gets, and the DEM's travel bound counts the liquid
                // lump speed inside its own substeps (drag is implicit).
                clock.authored_max_substeps = static_cast<uint32_t>(params.grain.max_substeps);
                clock.contact_substeps = minimum;
                clock.begin = [&](std::size_t continuum_bytes, std::string&) {
                    const auto used = continuum_bytes + report.working_set_bytes;
                    if (budget && used >= budget) {
                        error = "shared Matter clock: no authored budget remains for coupling";
                        return false;
                    }
                    const auto remaining = budget ? budget - used : 0;
                    if (!mpm_contact.prepare(state.particles, buffers, grains.size(),
                            Fluid::matterGrainMaximumRadius(params.grain),
                            params.grain.friction, dt, remaining, error)) {
                        return false;
                    }
                    if (coupled) {
                        const auto coupling_budget = remaining
                            ? remaining - mpm_contact.workingSetBytes() : 0;
                        if (!liquid_contact.prepare(state.particles, frame, buffers,
                                buffers.matter_runtime->grain, coupling_budget, error,
                                params, motion)) {
                            return false;
                        }
                    }
                    return true;
                };
                clock.forces = [&](uint32_t index, uint32_t, float step_dt, std::string&) {
                    const bool fields = forces && !forces->empty();
                    if (fields && !(force_buffer && force_buffer->valid())) {
                        // Existing CPU-only force fallback is frozen once per frame.
                        return true;
                    }
                    auto force_params = params;
                    force_params.granular_enabled = false;
                    if (!runGpuFluidParticleIntegrateForces(state, force_params, Vec3(0.0f),
                            step_dt, time_seconds - dt + index * step_dt,
                            fields ? force_buffer : nullptr, compute, buffers, false)) {
                        error = "shared Matter clock resident force integration failed";
                        return false;
                    }
                    return true;
                };
                clock.contact = [&](uint32_t index, uint32_t total, float step_dt,
                                    std::string&) {
                    // `per` DEM substeps inside this continuum substep: the
                    // DEM's own request spread over the continuum count. The
                    // continuum count is even, so the DEM total ends in its
                    // canonical bank. The liquid coupling sees the DEM index
                    // of its first substep: its grain bank parity, and 0 only
                    // for the frame's first refresh/react (accumulator reset).
                    // Drag accumulates over the inner substeps and is returned
                    // to the liquid once, with its buoyancy over step_dt.
                    const uint32_t per = std::max(1u, (minimum + total - 1u) / total);
                    report.common_continuum_substeps = total;
                    report.dem_substeps_per_continuum = per;
                    const uint32_t first = index * per;
                    const float grain_dt = step_dt / static_cast<float>(per);
                    if (coupled && !liquid_contact.refresh(first, step_dt, error)) {
                        return false;
                    }
                    for (uint32_t inner = 0; inner < per; ++inner) {
                        if (!grain_step(first + inner, total * per, grain_dt, error)) {
                            return false;
                        }
                    }
                    return !coupled || liquid_contact.react(first, step_dt, error);
                };
                return step_continuum(&clock);
            };
        } else if (!mpm_contact.prepare(liquid, buffers, grains.size(),
                Fluid::matterGrainMaximumRadius(params.grain),
                params.grain.friction, dt, grain_budget, error)) {
            return false;
        }
        const auto dem_budget = grain_budget
            ? grain_budget - mpm_contact.workingSetBytes() : 0;
        motion.domain_wall = Fluid::domainWallContact(params);
        if (!Fluid::stepMatterGrainGpu(grains, low, high, params.grain, dt, params.gravity,
                dem_budget, *compute, buffers.matter_runtime->grain, triangles,
                coupled ? &frame.inputs : nullptr, coupled ? &drag : nullptr, report, error,
                &motion, &mpm_contact, shared_clock ? &common_driver : nullptr) ||
            !mpm_contact.publish(report, error, !shared_clock)) {
            return false;
        }
        report.coupling_enabled = coupled;
        const auto reaction_start = std::chrono::steady_clock::now();
        if (coupled) {
            if (shared_clock) {
                if (!liquid_contact.publish(drag, report, error)) {
                    return false;
                }
            } else {
                Fluid::applyMatterGrainLiquidReaction(liquid, frame, drag, report);
            }
        }
        // B6: after the reaction, so the reaction used the masses it was
        // computed with. Without liquid (or coupling) only drying runs.
        if (shared_clock && params.grain.wet_grains && coupled &&
            !Fluid::buildMatterGrainLiquidField(liquid, grains, params.grain.radius_m,
                Fluid::domainSubstance(params), state.grid.origin, state.grid.nx, state.grid.ny,
                state.grid.nz, state.grid.voxel_size, frame.field, error, &params.grain)) {
            return false;
        }
        Fluid::exchangeMatterGrainWater(liquid, grains, frame, params.grain, dt, report,
            &params);
        report.host_coupling_ms = coupling_ms + ms_since(reaction_start);
    }

    const auto merge_start = std::chrono::steady_clock::now();
    if (direct_grains) {
        // copyRangeFrom publishes both UVW columns but leaves the domain
        // schedule untouched. Match that contract on the direct path.
        state.particles.uvw_step = domain_uvw_step;
    } else {
        if (!Fluid::mergeMatterGrainOwners(state.particles, liquid, grains, held, error)) {
            return false;
        }
        state.particles.dem_bonds = std::move(grains.dem_bonds);
    }
    report.host_merge_ms = ms_since(merge_start);
    report.grains = grains.size();
    report.host_step_ms = ms_since(step_start);
    stats.particle_count = state.particles.size();
    stats.grain_report = report;
    stats.mixed_model_step = true;
    stats.mixed_step_held = false;
    stats.mixed_common_substeps = std::max(stats.mixed_common_substeps, report.substeps);
    stats.mixed_working_set_bytes += report.working_set_bytes;
    if (liquid.empty()) {
        stats.mixed_contact_pairs = report.contacts;
        stats.pressure_on_gpu = stats.g2p_on_gpu = stats.p2g_on_gpu = false;
    }
    stats.mixed_contact_pairs += report.mpm_contact_events;
    stats.gpu_status = liquid.empty()
        ? "Dry grain Vulkan DEM candidate: fused hash/contact/history/spin"
        : grains.empty() ? "Grain domain: liquid lane only (Vulkan indexed transfer)"
        : std::string("Grain + liquid: DEM grains, Vulkan liquid lane, ") +
            (!report.coupling_enabled ? "coupling OFF (pass-through)"
             : report.volume_exclusion ? "porous projection + pressure force + implicit drag"
                                       : "implicit drag + hydrostatic buoyancy");
    if (report.mpm_parcels > 0 && !grains.empty()) {
        stats.gpu_status = "MPM + grain Vulkan: shared geometry/contact clock, CFL grid refresh";
        if (report.liquid_parcels > 0) {
            stats.gpu_status += "; fluid reaction on GPU (porous owner weights pending)";
        }
    }
    state.fluid_stats = stats;
    return true;
}
