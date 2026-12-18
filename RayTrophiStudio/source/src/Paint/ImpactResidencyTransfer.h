// Included in ImpactResidency. Retain the exact pigment, wet state, active
// tiles and renderer output. Scratch and indirect lists are transient.
static ComputeBufferHandle buffer(Device& d, unsigned plane) {
    switch (plane) {
    case 0: return d.color;
    case 1: return d.state;
    case 2: return d.tile_flags;
    default: return d.output;
    }
}

static size_t planeBytes(const Device& d, unsigned plane) {
    const size_t n = d.texel_count;
    switch (plane) {
    case 0: return n * 4;
    case 1: return n * 16;
    // rebuildDevice zeros the entire flags buffer. Restore only [active,next].
    // Indirect counts, changed lists and stamp bounds must start empty.
    case 2: return size_t(d.tile_count) * 8;
    default: return n * (d.reveal_allocated ? 20 : d.channels_allocated ? 16 : 4);
    }
}

static void writePixels(Surface& s, unsigned channel, const void* data, bool dirty) {
    auto tex = channel ? s.channel_textures[channel - 1].lock() : s.texture.lock();
    const size_t n = size_t(s.width) * s.height;
    if (!tex || tex->pixels.size() != n) {
        return;
    }
    static_assert(sizeof(CompactVec4) == 4);
    if (data) {
        std::memcpy(tex->pixels.data(), data, n * 4);
    } else {
        std::fill(tex->pixels.begin(), tex->pixels.end(), CompactVec4(0, 0, 0, 0));
    }
    if (dirty) {
        tex->markVulkanDirtyFull();
        s.material_pending = true;
    }
}

static void resetTextures(Surface& s) {
    writePixels(s, 0, s.overlay ? nullptr : s.base.data(), true);
    for (unsigned i = 0; i < 4; ++i) {
        if (s.channel_base[i].size() == s.base.size()) {
            writePixels(s, i + 1, s.channel_base[i].data(), true);
        }
    }
    s.last = {};
}

static void drainStats(Page& p) {
    auto& gpu = p.gpu;
    auto& d = *gpu.device_;
    while (!d.stats_pending.empty()) {
        const auto record = d.stats_pending.front();
        d.stats_prev_scratch.resize(kStatsStride);
        if (!d.compute->collectReadback(record.ticket, d.stats_prev_scratch.data(),
                                        kStatsStride * 4, false)) {
            if (++p.missed < 4) {
                break;
            }
            // Another consumer reused the completed readback slot. Publish
            // conservatively and keep stepping until fresh counters arrive.
            d.stats_pending.pop_front();
            ++gpu.stats_.stats_readbacks_lost;
            gpu.stats_.active_tiles = 1;
            auto& s = p.surface();
            const Surface::Rect whole{true, 0, 0, int(s.width) - 1, int(s.height) - 1};
            for (int backend = 0; backend < 2; ++backend) {
                s.pending[backend] = whole;
                for (int i = 0; i < 4; ++i) {
                    if (!s.channel_textures[i].expired()) {
                        s.channel_pending[backend][i] = whole;
                    }
                }
            }
            p.missed = 0;
            continue;
        }
        p.missed = 0;
        d.stats_pending.pop_front();
        gpu.applyStats(d.stats_prev_scratch, record.force, record.coverage, record.serial);
    }
}

bool finishRetirement(Page& p) {
    auto& gpu = p.gpu;
    auto& d = *gpu.device_;
    // The final output ticket has completed, including all preceding dispatches.
    d.release();
    gpu.device_.reset();
    gpu.layout_dirty_ = gpu.settings_dirty_ = gpu.channels_dirty_ = true;
    gpu.stats_.active_tiles = 0;
    gpu.stats_.device_ready = false;
    gpu.stats_.pbr_buffer_bytes = 0;
    p.snapshotId = ++nextSnapshotId;
    p.frozen = true;
    p.retiring = false;
    p.plane = 0;
    ImpactPaintPool::instance().noteRecycled();
    return true;
}

bool retireStep(Page& p) {
    if (compression.valid()) {
        if (compression.wait_for(std::chrono::seconds(0)) == std::future_status::timeout) {
            return true;
        }
        Block block;
        try {
            block = compression.get();
        } catch (const std::exception&) {
            // Preserve the live device page if the snapshot could not fit in RAM.
            return false;
        }
        // A new local mark can cancel a retirement while its CPU job runs.
        if (p.compressing) {
            p.compressing = false;
            if (block.packed.empty()) {
                return false;
            }
            p.snapshot[p.plane] = std::move(block);
            if (++p.plane == p.snapshot.size()) {
                return finishRetirement(p);
            }
        }
    }
    auto& gpu = p.gpu;
    auto& d = *gpu.device_;
    auto& c = *d.compute;
    auto& s = p.surface();
    const auto handle = buffer(d, p.plane);
    const auto count = planeBytes(d, p.plane);
    if (!sameCompute(handle, c) || !count) {
        return false;
    }
    if (!p.ticket) {
        p.ticket = c.submitWithReadback(handle, count, 0);
        if (p.ticket) {
            return true;
        }
    }
    std::vector<unsigned char> bytes(count);
    if (!p.ticket || !c.collectReadback(p.ticket, bytes.data(), count, false)) {
        if (++p.attempts < 5) {
            return true;
        }
        // Busy or unsupported readback ring. Never drop a page on transfer failure.
        c.synchronize();
        if (!c.downloadBuffer(handle, bytes.data(), count)) {
            return false;
        }
    }
    p.ticket = 0;
    p.attempts = 0;
    if (p.plane == 3) {
        // A direct device copy may have left the host texture stale.
        const size_t stride = size_t(d.texel_count) * 4;
        for (unsigned i = 0; i < count / stride; ++i) {
            const bool dirty = i ? s.channel_pending[1][i - 1].any : s.pending[1].any;
            writePixels(s, i, bytes.data() + i * stride, dirty);
        }
    }
    compression = std::async(std::launch::async | std::launch::deferred,
                             [owned = std::move(bytes)] {
        Block result;
        if (!result.encode(owned)) {
            return Block{};
        }
        return result;
    });
    p.compressing = true;
    return true;
}

// Keep a single decode in flight. A reset, removed page or superseding hit
// can invalidate the result. The worker owns its input and never touches a
// live surface, a graphics context or the simulation queue.
bool prepareRestore(const Page& page, Planes& decoded) {
    if (decoding.valid()) {
        if (decoding.wait_for(std::chrono::seconds(0)) == std::future_status::timeout) {
            return false;
        }
        try {
            auto ready = decoding.get();
            if (decodingId == page.snapshotId) {
                decoded = std::move(ready);
                return true;
            }
        } catch (const std::exception&) {
            // Retain the original data for the synchronous fallback.
            return true;
        }
    }
    try {
        decodingId = page.snapshotId;
        decoding = std::async(std::launch::async, [snapshot = page.snapshot] {
            Planes result;
            for (size_t i = 0; i < snapshot.size(); ++i) {
                if (!snapshot[i].decode(result[i])) {
                    return Planes{};
                }
            }
            return result;
        });
        return false;
    } catch (const std::exception&) {
        // Platforms without an available worker retain the old restore path.
        return true;
    }
}

static bool restore(Page& p, SceneData& scene, const Planes& decoded) {
    auto& gpu = p.gpu;
    RTPERF_SCOPE("simulation.impact.restore_device");
    if (!gpu.ensureCompute(scene) || !gpu.rebuildDevice(scene) || !gpu.prepareChannels(scene)) {
        return false;
    }
    auto& d = *gpu.device_;
    auto& c = *d.compute;
    std::vector<unsigned char> fallback;
    for (unsigned i = 0; i < p.snapshot.size(); ++i) {
        const size_t expected = planeBytes(d, i);
        if (p.snapshot[i].size != expected) {
            return false;
        }
        if (decoded[i].empty() && !p.snapshot[i].decode(fallback)) {
            return false;
        }
        const auto& bytes = decoded[i].empty() ? fallback : decoded[i];
        if (bytes.size() != expected || !c.uploadBuffer(buffer(d, i), bytes.data(), expected)) {
            return false;
        }
        if (i < 2 && !c.uploadBuffer(i ? d.state_scratch : d.color_scratch,
                                     bytes.data(), bytes.size())) {
            return false;
        }
    }
    d.zero_init_needed = false;
    d.channels_force = true;
    gpu.stats_.active_tiles = p.surface().last.active_tiles;
    p.snapshot = {};
    p.frozen = false;
    return true;
}
