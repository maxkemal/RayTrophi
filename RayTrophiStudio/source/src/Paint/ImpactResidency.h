// Private implementation included after WetPaintGpu::Device in namespace Paint.
// Individual impact pages have independent lifetimes. A page swap must never
// rebuild the canvas atlas or invalidate a neighbouring character's wet state.
struct ImpactResidency {
    using Surface = WetPaintGpu::Surface;
    using Device = WetPaintGpu::Device;

    struct Block {
        std::vector<unsigned char> packed;
        size_t size = 0;

        bool encode(const std::vector<unsigned char>& bytes) {
            const auto count = static_cast<mz_ulong>(bytes.size());
            mz_ulong limit = mz_compressBound(count);
            std::vector<unsigned char> tmp(limit);
            if (mz_compress2(tmp.data(), &limit, bytes.data(), count, 1) != MZ_OK) {
                return false;
            }
            packed.assign(tmp.begin(), tmp.begin() + limit);
            size = count;
            return true;
        }

        bool decode(std::vector<unsigned char>& bytes) const {
            bytes.resize(size);
            mz_ulong count = static_cast<mz_ulong>(size);
            return mz_uncompress(bytes.data(), &count, packed.data(),
                                 static_cast<mz_ulong>(packed.size())) == MZ_OK && count == size;
        }
    };

    struct Page {
        WetPaintGpu gpu;
        std::weak_ptr<TriangleMesh> mesh;
        Vec3 local = Vec3(0.f);
        float distance2 = 0.f;
        float elapsed = 0.f;
        double touched = 0;
        uint64_t sequence = 0;
        bool frozen = false;
        uint64_t snapshotId = 0;
        bool outside = false;
        unsigned missed = 0;
        bool retiring = false;
        bool compressing = false;
        unsigned plane = 0;
        uint64_t ticket = 0;
        unsigned attempts = 0;
        std::array<Block, 4> snapshot;
        WetPaintCoverage saved;

        Surface& surface() const {
            return *gpu.surfaces_.front();
        }

        bool active() const {
            return gpu.device_ != nullptr;
        }

        uint64_t bytes() const {
            const auto& s = surface();
            // 72 B/texel for geometry and double-buffered pigment/state.
            // Reserve the largest source/output layout plus metadata and dabs.
            return uint64_t(s.width) * s.height * 120u + s.tiles.size() * 64ull + 65536ull;
        }

        void cancelRetirement() {
            retiring = false;
            compressing = false;
            plane = attempts = 0;
            ticket = 0;
            snapshot = {};
        }
    };

    // One bounded CPU job. The worker only touches its own readback copy.
    std::future<Block> compression;
    using Planes = std::array<std::vector<unsigned char>, 4>;
    std::future<Planes> decoding;
    uint64_t decodingId = 0;
    uint64_t nextSnapshotId = 0;
    std::vector<std::unique_ptr<Page>> pages;
    WetPaintStats combined;
    uint64_t restored = 0;
    uint64_t deferred = 0;
    uint64_t serial = 0;
    double clock = 0;
    double nextSample = 0;
    size_t cursor = 0;

    static bool attach(WetPaintGpu& owner, SceneData& scene,
                       std::unique_ptr<Surface> surface, std::string& error) {
        if (!owner.impacts_) {
            owner.impacts_ = std::make_unique<ImpactResidency>();
        }
        auto page = std::make_unique<Page>();
        for (const auto& item : scene.world.objects) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(item);
            if (mesh && mesh->nodeName == surface->object && mesh->geometry) {
                const auto& g = *mesh->geometry;
                const auto* slots = g.get_attribute_data<uint16_t>("materialID");
                if (slots && std::find(slots, slots + g.get_vertex_count(),
                                       surface->material_id) != slots + g.get_vertex_count()) {
                    page->mesh = mesh;
                    break;
                }
            }
        }
        if (page->mesh.expired()) {
            error = "impact_paint_surface_missing";
            return false;
        }
        page->gpu.splat_.consume_particles = false;
        page->gpu.surfaces_.push_back(std::move(surface));
        owner.impacts_->pages.push_back(std::move(page));
        ImpactPaintPool::instance().setRegistered(
            static_cast<uint32_t>(owner.impacts_->pages.size()));
        return true;
    }

    static void clear(WetPaintGpu& owner) {
        if (!owner.impacts_) {
            return;
        }
        std::vector<SimulationComputeContext*> drained;
        for (auto& p : owner.impacts_->pages) {
            if (p->active()) {
                auto* context = p->gpu.device_->compute;
                if (context && std::find(drained.begin(), drained.end(), context) == drained.end()) {
                    context->synchronize();
                    drained.push_back(context);
                }
            }
            p->gpu.clear();
        }
        owner.impacts_.reset();
        ImpactLayerDemand::instance().publish({});
        ImpactPaintPool::instance().clear();
    }

    // addSurface and resolveSurface reject any shared material before binding.
    Page* lookup(int id) const {
        for (auto& p : pages) {
            if (p->surface().material_id == id) {
                return p.get();
            }
        }
        return nullptr;
    }

    bool containsMaterial(int id) const {
        return lookup(id) != nullptr;
    }

    bool contains(const std::string& object, int id) const {
        auto* p = lookup(id);
        return p && p->gpu.hasImpactSurface(object, id);
    }

    std::shared_ptr<Texture> clean(int id) const {
        return lookup(id)->gpu.cleanBaseTextureForSave(static_cast<uint16_t>(id));
    }

    bool remove(const std::string& object, int id, SceneData* scene) {
        bool removed = false;
        for (auto it = pages.begin(); it != pages.end();) {
            auto& p = **it;
            const int slot = p.surface().material_id;
            if (p.surface().object != object || (id >= 0 && id != slot)) {
                ++it;
                continue;
            }
            if (p.active() && p.gpu.device_->compute) {
                p.gpu.device_->compute->synchronize();
            }
            p.gpu.removeSurface(object, slot, scene);
            p.gpu.clear();
            it = pages.erase(it);
            ImpactPaintPool::instance().setRegistered(static_cast<uint32_t>(pages.size()));
            removed = true;
        }
        if (removed) {
            publishLayerDemand();
        }
        return removed;
    }

    void publishLayerDemand() const {
        ImpactLayerDemand::Counts counts;
        for (const auto& page : pages) {
            const auto& s = page->surface();
            const auto& settings = s.settings;
            // The mask plane is compute-only. Only sampled channels need slots.
            const uint32_t layers = uint32_t(settings.roughness_channel) +
                                    uint32_t(settings.height_normal_channel) +
                                    uint32_t(settings.reveal_opacity);
            if (layers) {
                counts[{s.width, s.height}] += layers;
            }
        }
        ImpactLayerDemand::instance().publish(std::move(counts));
    }

    bool settings(const std::string& object, int id, const WetPaintSurfaceSettings& s) {
        bool updated = false;
        for (auto& p : pages) {
            if (p->surface().object == object && (id < 0 || p->surface().material_id == id)) {
                updated |= p->gpu.setSurfaceSettings(object, id, s);
            }
        }
        if (updated) {
            publishLayerDemand();
        }
        return updated;
    }

    bool queue(const WetPaintDab& dab) {
        auto* p = lookup(dab.impact_material_id);
        if (!p || p->surface().object != dab.impact_object ||
            p->gpu.pending_dabs_.size() >= 128) {
            return false;
        }
        if (p->retiring) {
            p->cancelRetirement();
        }
        if (p->gpu.pending_dabs_.empty()) {
            p->sequence = ++serial;
        }
        p->local = Vec3(dab.position[0], dab.position[1], dab.position[2]);
        p->touched = clock;
        p->outside = false;
        p->gpu.queueDab(dab);
        return true;
    }

    bool reset() {
        for (auto& p : pages) {
            p->cancelRetirement();
            p->saved = {};
            p->gpu.pending_dabs_.clear();
            if (p->active()) {
                p->gpu.resetPaint();
            } else if (p->frozen) {
                resetTextures(p->surface());
            }
            p->frozen = false;
        }
        return !pages.empty();
    }

    void append(std::vector<WetPaintSurfaceInfo>& out) const {
        for (auto& p : pages) {
            out.push_back(p->gpu.surfaces().front());
        }
    }

    void* publicationDevice() const {
        for (auto& p : pages) {
            if (auto* device = p->gpu.publicationDevice()) {
                return device;
            }
        }
        return nullptr;
    }

    #include "ImpactResidencyTransfer.h"
    #include "ImpactResidencySchedule.h"
};

bool WetPaintGpu::queueImpact(const WetPaintDab& dab, std::string& error) {
    auto* page = impacts_ ? impacts_->lookup(dab.impact_material_id) : nullptr;
    if (!page || page->surface().object != dab.impact_object) {
        error = "impact_paint_surface_not_live";
        return false;
    }
    auto& pool = ImpactPaintPool::instance();
    const auto limits = pool.stats();
    const uint64_t budget = uint64_t(limits.budget_mb) << 20;
    if (page->bytes() > budget) {
        error = "impact_paint_page_exceeds_budget";
        return false;
    }
    if (!limits.lru_recycle && !page->active() && page->gpu.pending_dabs_.empty()) {
        uint64_t reserved = page->bytes();
        uint32_t count = 1;
        for (const auto& p : impacts_->pages) {
            if (p->active() || !p->gpu.pending_dabs_.empty()) {
                reserved += p->bytes();
                ++count;
            }
        }
        if (count > limits.capacity || reserved > budget) {
            error = "impact_paint_pool_full";
            return false;
        }
    }
    if (page->gpu.pending_dabs_.size() >= 128) {
        error = "impact_paint_queue_full";
        return false;
    }
    pool.noteHit();
    return impacts_->queue(dab);
}

bool WetPaintGpu::empty() const {
    return surfaces_.empty() && (!impacts_ || impacts_->pages.empty());
}

const WetPaintStats& WetPaintGpu::stats() const {
    return impacts_ ? impacts_->combined : stats_;
}

bool WetPaintGpu::tick(SceneData& scene, float dt) {
    if (!impacts_) {
        return tickAtlas(scene, dt);
    }
    if (surfaces_.empty()) {
        // Untargeted canvas dabs have no destination in an impact-only scene.
        pending_dabs_.clear();
    }
    const bool ok = surfaces_.empty() || tickAtlas(scene, dt);
    return impacts_->tick(*this, scene, dt) && ok;
}

int WetPaintGpu::publish(Backend::IBackend* render, Backend::IBackend* viewport, bool host) {
    int result = publishAtlas(render, viewport, host);
    // Material bindings may change before the first atlas readback, or while
    // a frozen surface has no compute device. Publish independently of pixels.
    const auto collectBindings = [&](WetPaintGpu& gpu) {
        if (!render && !viewport) {
            return;
        }
        for (auto& surface : gpu.surfaces_) {
            if (!surface->material_pending) {
                continue;
            }
            host_materials_.push_back(static_cast<uint16_t>(surface->material_id));
            surface->material_pending = false;
            result |= kWetPaintPublishedHost;
        }
    };
    collectBindings(*this);
    if (impacts_) {
        for (const auto& p : impacts_->pages) {
            if (p->active()) {
                result |= p->gpu.publishAtlas(render, viewport, host);
                const auto& ids = p->gpu.host_materials_;
                host_materials_.insert(host_materials_.end(), ids.begin(), ids.end());
            }
            collectBindings(p->gpu);
        }
    }
    if (host_materials_.size() > 1) {
        std::sort(host_materials_.begin(), host_materials_.end());
        const auto tail = std::unique(host_materials_.begin(), host_materials_.end());
        host_materials_.erase(tail, host_materials_.end());
    }
    return result;
}

bool WetPaintGpu::coverage(SceneData& scene, WetPaintCoverage& out, bool stale) {
    if (!impacts_) {
        return atlasCoverage(scene, out, stale);
    }
    out = {};
    if (!surfaces_.empty() && !atlasCoverage(scene, out, stale)) {
        return false;
    }
    for (auto& p : impacts_->pages) {
        if (p->active() && !p->retiring && !p->gpu.layout_dirty_ &&
            !p->gpu.atlasCoverage(scene, p->saved, stale)) {
            return false;
        }
        WetPaintCoverage::Surface row;
        if (!p->saved.surfaces.empty()) {
            row = p->saved.surfaces.front();
        } else {
            row.object = p->surface().object;
            row.material_id = p->surface().material_id;
            row.valid_texels = p->surface().valid_texels;
        }
        out.valid_texels += row.valid_texels;
        out.covered_texels += row.covered_texels;
        out.surfaces.push_back(row);
    }
    out.ratio = out.valid_texels ? float(out.covered_texels) / float(out.valid_texels) : 0.f;
    return !out.surfaces.empty();
}
