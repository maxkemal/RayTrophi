// Included in ImpactResidency. Queue work in mesh-local coordinates. Hits
// outrank prefetch, which must never evict a resident or start a swap loop.
void sampleDistance(Page& p, const SceneData& scene) {
    const auto mesh = p.mesh.lock();
    if (!scene.camera || !mesh || !mesh->transform) {
        return;
    }
    const auto world = mesh->transform->getFinal().transform_point(p.local);
    p.distance2 = (world - scene.camera->lookfrom).length_squared();
    if (p.distance2 > 45.f * 45.f) {
        p.outside = true;
    }
}

void report(WetPaintGpu& owner) {
    uint32_t active = 0, frozen = 0, pending = 0;
    uint64_t bytes = 0;
    combined = owner.stats_;
    for (auto& ptr : pages) {
        const Page& p = *ptr;
        const auto& stats = p.gpu.stats_;
        ++combined.surfaces;
        combined.dabs_applied += stats.dabs_applied;
        combined.device_rebuilds += stats.device_rebuilds;
        combined.publish_device_copies += stats.publish_device_copies;
        combined.publish_host_downloads += stats.publish_host_downloads;
        combined.publish_bytes_downloaded += stats.publish_bytes_downloaded;
        combined.stats_readbacks_lost += stats.stats_readbacks_lost;
        combined.stats_delayed += stats.stats_delayed;
        combined.ticks += stats.ticks;
        combined.pbr_device_copies += stats.pbr_device_copies;
        combined.pbr_dispatches += stats.pbr_dispatches;
        combined.pbr_texture_bytes += stats.pbr_texture_bytes;
        pending += static_cast<uint32_t>(p.gpu.pending_dabs_.size());
        if (p.frozen) {
            ++frozen;
        }
        if (!p.active()) {
            continue;
        }
        ++active;
        bytes += p.bytes();
        combined.device_ready |= stats.device_ready;
        combined.pbr_buffer_bytes += stats.pbr_buffer_bytes;
        combined.tiles += stats.tiles;
        combined.active_tiles += stats.active_tiles;
        combined.ticked_tiles += stats.ticked_tiles;
        combined.stamped_texels += stats.stamped_texels;
        combined.compute_context = stats.compute_context;
        combined.publish_mode = stats.publish_mode;
        combined.status = stats.status;
    }
    ImpactPaintPool::instance().reportResidency(active, frozen, pending, bytes,
                                                restored, deferred);
}

bool tick(WetPaintGpu& owner, SceneData& scene, float dt) {
    const auto begin = std::chrono::steady_clock::now();
    if (!AppRuntime::PerfToggles::surfacePaintCompute()) {
        for (auto& p : pages) {
            p->gpu.pending_dabs_.clear();
        }
        report(owner);
        combined.status = "perf_toggle_off";
        return true;
    }
    const auto limits = ImpactPaintPool::instance().stats();
    const uint64_t budget = uint64_t(limits.budget_mb) << 20;
    clock += std::clamp(dt, 0.f, 0.25f);
    const bool sample = clock >= nextSample;
    if (sample) {
        nextSample = clock + 0.25;
    }
    uint64_t bytes = 0;
    uint32_t active = 0;
    Page* request = nullptr;
    Page* prefetch = nullptr;
    Page* retiring = nullptr;
    Page* victim = nullptr;
    for (auto& ptr : pages) {
        auto& p = *ptr;
        auto& gpu = p.gpu;
        gpu.stats_.ticked_tiles = gpu.stats_.stamped_texels = 0;
        if (sample && (p.active() || p.frozen)) {
            sampleDistance(p, scene);
        }
        if (!p.active()) {
            // A runtime budget change may temporarily put a queued page
            // above the limit. Keep the accepted mark until it fits again.
            if (!gpu.pending_dabs_.empty() && p.bytes() > budget) {
                ++deferred;
                continue;
            }
            if (!gpu.pending_dabs_.empty() &&
                (!request || p.sequence < request->sequence)) {
                request = &p;
            } else if (p.frozen && p.outside && p.distance2 < 30.f * 30.f &&
                       (!prefetch || p.distance2 < prefetch->distance2)) {
                prefetch = &p;
            }
            continue;
        }
        ++active;
        bytes += p.bytes();
        if (p.retiring) {
            retiring = &p;
            continue;
        }
        p.elapsed = (std::min)(0.25f, p.elapsed + dt);
        drainStats(p);
        if (!gpu.pending_dabs_.empty() || gpu.reset_requested_ ||
            !gpu.device_->stats_pending.empty() || gpu.layout_dirty_) {
            continue;
        }
        const auto priority = [](const Page& page) {
            return std::make_tuple(page.distance2 > 45.f * 45.f,
                                   page.distance2 > 30.f * 30.f,
                                   page.gpu.stats_.active_tiles == 0, -page.touched);
        };
        if (!victim || priority(p) > priority(*victim)) {
            victim = &p;
        }
    }
    const auto fits = [&](const Page& p) {
        return active < limits.capacity && bytes + p.bytes() <= budget;
    };
    const bool pressure = active > limits.capacity || bytes > budget ||
                          (request && !fits(*request));
    bool ok = true;
    const bool shrinking = active > limits.capacity || bytes > budget;
    const bool distant = victim && victim->distance2 > 45.f * 45.f &&
                         clock - victim->touched > 1.0;
    if (!retiring && victim && (shrinking || (limits.lru_recycle && (pressure || distant)))) {
        // Coverage is cached when unchanged. Capture it before releasing this
        // page so queries never need to reactivate an entire room.
        if (victim->gpu.atlasCoverage(scene, victim->saved, false)) {
            victim->retiring = true;
            retiring = victim;
        }
    }
    if (retiring && !retireStep(*retiring)) {
        retiring->cancelRetirement();
        ok = false;
    }
    if (request && !fits(*request)) {
        ++deferred;
    }
    if (!request && !pressure && !retiring && prefetch && fits(*prefetch)) {
        request = prefetch;
    }

    // One first-use bake/upload per frame. Limit dispatches as well because
    // all pages share the simulation backend's four delayed readback slots.
    unsigned work = 0;
    const auto step = [&](Page& p) {
        auto& gpu = p.gpu;
        const auto texture = p.surface().texture.lock();
        if (!texture) {
            return false;
        }
        if (p.frozen) {
            Planes decoded;
            if (!prepareRestore(p, decoded)) {
                return true;
            }
            if (!restore(p, scene, decoded)) {
                if (gpu.device_) {
                    gpu.device_->release();
                    gpu.device_.reset();
                }
                gpu.layout_dirty_ = gpu.channels_dirty_ = gpu.settings_dirty_ = true;
                return false;
            }
            ++restored;
        }
        ++work;
        const float elapsed = (std::max)(p.elapsed, dt);
        p.elapsed = 0;
        const bool stepped = gpu.tickAtlas(scene, elapsed);
        if (!stepped && gpu.device_ && gpu.layout_dirty_) {
            gpu.device_->release();
            gpu.device_.reset();
        }
        return stepped;
    };
    if (request && fits(*request)) {
        ok &= step(*request);
        if (request->active()) {
            request->outside = false;
            request->touched = clock;
            sampleDistance(*request, scene);
        }
    }

    // Round robin among wet pages. Drain stats for all pages above, even if
    // a page is not due to step this frame.
    const size_t count = pages.size();
    for (size_t i = 0; i < count && work < 2; ++i) {
        auto& p = *pages[cursor++ % count];
        auto& gpu = p.gpu;
        if (!p.active() || p.retiring || &p == request ||
            !gpu.device_->stats_pending.empty()) {
            continue;
        }
        if (gpu.pending_dabs_.empty() && !gpu.reset_requested_ &&
            !gpu.settings_dirty_ && !gpu.layout_dirty_ &&
            !gpu.coverage_requested_ && gpu.stats_.active_tiles == 0) {
            continue;
        }
        ok &= step(p);
    }
    report(owner);
    combined.last_tick_ms += msSince(begin);
    if (!ok) {
        combined.status = "impact_page_transfer_or_tick_failed";
    }
    return ok;
}
