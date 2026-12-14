#include "Viewport/TextureMipStreamer.h"

#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "Texture.h"
#include "TriangleMesh.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace Backend {

namespace {

uint32_t nextPow2(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < 16384u) {
        p <<= 1u;
    }
    return p;
}

uint64_t estimateTextureVramBytes(uint32_t w, uint32_t h, uint32_t maxDimCap) {
    if (w == 0u || h == 0u) return 0u;
    const uint32_t maxDim = (std::max)(w, h);
    uint32_t rw = w;
    uint32_t rh = h;
    if (maxDimCap > 0u && maxDim > maxDimCap) {
        const float scale = static_cast<float>(maxDimCap) / static_cast<float>(maxDim);
        rw = (std::max)(1u, static_cast<uint32_t>(std::lround(static_cast<float>(w) * scale)));
        rh = (std::max)(1u, static_cast<uint32_t>(std::lround(static_cast<float>(h) * scale)));
    }
    // RGBA8 + ~33% mip chain footprint (4 bytes * 4/3 ~= 5.33 B/px).
    return (static_cast<uint64_t>(rw) * static_cast<uint64_t>(rh) * 4ull * 4ull) / 3ull;
}

} // namespace

struct TextureMipStreamer::Impl {
    struct Entry {
        uint64_t    key = 0u;
        std::string name;
        uint32_t    fullWidth = 0u;
        uint32_t    fullHeight = 0u;
        uint32_t    fullMaxDim = 0u;
        uint32_t    residentDim = 0u;
        uint32_t    targetDim = 0u;
        uint64_t    fullBytes = 0u;
        uint64_t    baseBytes = 0u;
        uint64_t    residentBytes = 0u;
        uint64_t    lastUsedFrame = 0u;
        float       maxScreenPx = 0.0f;
        bool        pinned = false;
        bool        seenThisPass = false;
    };

    mutable std::mutex mutex;
    TextureMipStreamConfig cfg{};
    std::unordered_map<uint64_t, Entry> entries;
    uint64_t promotions = 0u;
    uint64_t demotions = 0u;
    uint32_t pendingPromotions = 0u;
};

TextureMipStreamer::TextureMipStreamer() : impl_(std::make_unique<Impl>()) {}
TextureMipStreamer::~TextureMipStreamer() = default;

TextureMipStreamer& TextureMipStreamer::instance() {
    static TextureMipStreamer inst;
    return inst;
}

void TextureMipStreamer::configure(const TextureMipStreamConfig& cfg) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    TextureMipStreamConfig clamped = cfg;
    clamped.vram_budget_mb = (std::max)(32u, (std::min)(16384u, clamped.vram_budget_mb));
    clamped.base_mip_size = (std::max)(32u, (std::min)(256u, nextPow2(clamped.base_mip_size)));
    clamped.high_watermark_pct = (std::max)(50.0f, (std::min)(100.0f, clamped.high_watermark_pct));
    clamped.low_watermark_pct =
        (std::max)(30.0f, (std::min)(clamped.high_watermark_pct, clamped.low_watermark_pct));
    clamped.max_upload_mb_per_frame =
        (std::max)(1u, (std::min)(128u, clamped.max_upload_mb_per_frame));
    if (clamped.lod_pixel_scale < 64.0f) clamped.lod_pixel_scale = 480.0f;
    impl_->cfg = clamped;
}

TextureMipStreamConfig TextureMipStreamer::config() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->cfg;
}

std::vector<TextureMipAction> TextureMipStreamer::evaluate(const SceneData& scene,
                                                           const float cameraPos[3],
                                                           float lodPixelScale,
                                                           uint64_t frameIndex) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<TextureMipAction> actions;

    const uint32_t baseDim = impl_->cfg.base_mip_size;
    const float pixelScale = lodPixelScale > 1.0f ? lodPixelScale : impl_->cfg.lod_pixel_scale;

    for (auto& kv : impl_->entries) {
        kv.second.seenThisPass = false;
        kv.second.maxScreenPx = 0.0f;
    }

    // 1. Estimate max projected screen size per material ID from canonical flat meshes.
    std::unordered_map<uint16_t, float> matScreenPx;
    for (const auto& obj : scene.world.objects) {
        const auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!tm || !tm->visible || !tm->geometry) continue;
        const size_t vCount = tm->geometry->get_positions_orig_count();
        const Vec3* pos = tm->geometry->get_positions_orig();
        if (!pos || vCount == 0) continue;

        // Fast strided bounding sphere estimate in local space.
        Vec3 bmin = pos[0];
        Vec3 bmax = pos[0];
        const size_t stride = (std::max)(size_t(1), vCount / 64u);
        for (size_t i = 0; i < vCount; i += stride) {
            bmin.x = (std::min)(bmin.x, pos[i].x);
            bmin.y = (std::min)(bmin.y, pos[i].y);
            bmin.z = (std::min)(bmin.z, pos[i].z);
            bmax.x = (std::max)(bmax.x, pos[i].x);
            bmax.y = (std::max)(bmax.y, pos[i].y);
            bmax.z = (std::max)(bmax.z, pos[i].z);
        }
        Vec3 center = (bmin + bmax) * 0.5f;
        float radius = (bmax - bmin).length() * 0.5f;
        if (tm->transform) {
            const Matrix4x4 world = tm->transform->getFinal();
            center = world.transform_point(center);
            const float sx = Vec3(world.m[0][0], world.m[1][0], world.m[2][0]).length();
            const float sy = Vec3(world.m[0][1], world.m[1][1], world.m[2][1]).length();
            const float sz = Vec3(world.m[0][2], world.m[1][2], world.m[2][2]).length();
            radius *= (std::max)(sx, (std::max)(sy, sz));
        }
        const float dx = center.x - cameraPos[0];
        const float dy = center.y - cameraPos[1];
        const float dz = center.z - cameraPos[2];
        const float dist = (std::max)(0.25f, std::sqrt(dx * dx + dy * dy + dz * dz) - radius);
        const float screenPx = (std::max)(radius * 2.0f, 0.25f) * pixelScale / dist;

        const uint16_t* matIds = tm->geometry->get_attribute_data<uint16_t>("materialID");
        if (matIds && vCount > 0) {
            // Sample representative material IDs on this mesh.
            const size_t mStride = (std::max)(size_t(1), vCount / 32u);
            for (size_t i = 0; i < vCount; i += mStride) {
                float& cur = matScreenPx[matIds[i]];
                if (screenPx > cur) cur = screenPx;
            }
        }
    }

    // 2. Inventory all loaded textures from MaterialManager.
    auto& mm = MaterialManager::getInstance();
    const auto& materials = mm.getAllMaterials();
    auto trackTex = [&](const std::shared_ptr<Texture>& tex, float screenPx) {
        if (!tex || !tex->is_loaded() || tex->width <= 0 || tex->height <= 0) return;
        const uint64_t key = reinterpret_cast<uintptr_t>(tex.get());
        auto& e = impl_->entries[key];
        const uint32_t w = static_cast<uint32_t>(tex->width);
        const uint32_t h = static_cast<uint32_t>(tex->height);
        const uint32_t fullMax = (std::max)(w, h);
        const bool isGenerated = tex->name.rfind("generated/", 0) == 0;
        const bool pinned = isGenerated || fullMax <= baseDim;

        if (e.key == 0u) {
            e.key = key;
            e.name = tex->name;
            e.fullWidth = w;
            e.fullHeight = h;
            e.fullMaxDim = fullMax;
            e.fullBytes = estimateTextureVramBytes(w, h, fullMax);
            e.baseBytes = estimateTextureVramBytes(w, h, baseDim);
            // When streaming is disabled, all textures are tracked at full loaded res.
            e.residentDim = (impl_->cfg.enabled && !pinned) ? baseDim : fullMax;
            e.residentBytes = estimateTextureVramBytes(w, h, e.residentDim);
            e.pinned = pinned;
            e.lastUsedFrame = frameIndex;
        } else {
            e.baseBytes = estimateTextureVramBytes(w, h, baseDim);
            e.pinned = pinned;
        }
        e.seenThisPass = true;
        if (screenPx > e.maxScreenPx) {
            e.maxScreenPx = screenPx;
            if (screenPx >= static_cast<float>(baseDim) * 0.5f) {
                e.lastUsedFrame = frameIndex;
            }
        }
    };

    for (size_t matId = 0; matId < materials.size(); ++matId) {
        const auto* pbr = dynamic_cast<const PrincipledBSDF*>(materials[matId].get());
        if (!pbr) continue;
        const auto sit = matScreenPx.find(static_cast<uint16_t>(matId));
        const float screenPx = (sit != matScreenPx.end()) ? sit->second : 0.0f;
        trackTex(pbr->albedoProperty.texture, screenPx);
        trackTex(pbr->roughnessProperty.texture, screenPx);
        trackTex(pbr->metallicProperty.texture, screenPx);
        trackTex(pbr->normalProperty.texture, screenPx);
        trackTex(pbr->heightProperty.texture, screenPx);
        trackTex(pbr->opacityProperty.texture, screenPx);
        trackTex(pbr->emissionProperty.texture, screenPx);
        trackTex(pbr->paintBaseTexture, screenPx);
    }

    // Remove stale textures no longer referenced by MaterialManager.
    for (auto it = impl_->entries.begin(); it != impl_->entries.end(); ) {
        if (!it->second.seenThisPass) {
            it = impl_->entries.erase(it);
        } else {
            ++it;
        }
    }

    // Compute target mip dimensions and total resident VRAM.
    uint64_t totalResidentBytes = 0u;
    for (auto& kv : impl_->entries) {
        auto& e = kv.second;
        if (e.pinned || !impl_->cfg.enabled) {
            e.targetDim = e.fullMaxDim;
        } else {
            const uint32_t desired = nextPow2(static_cast<uint32_t>((std::max)(
                static_cast<float>(baseDim), e.maxScreenPx)));
            e.targetDim = (std::max)(baseDim, (std::min)(e.fullMaxDim, desired));
        }
        totalResidentBytes += e.residentBytes;
    }

    impl_->pendingPromotions = 0u;
    if (!impl_->cfg.enabled) {
        return actions;
    }

    const uint64_t budgetBytes =
        static_cast<uint64_t>(impl_->cfg.vram_budget_mb) * 1024ull * 1024ull;
    const uint64_t highWatermark =
        static_cast<uint64_t>(static_cast<double>(budgetBytes) *
                              (impl_->cfg.high_watermark_pct / 100.0));
    const uint64_t lowWatermark =
        static_cast<uint64_t>(static_cast<double>(budgetBytes) *
                              (impl_->cfg.low_watermark_pct / 100.0));

    // 3. Headroom / Watermark LRU Eviction: ONLY evict when > highWatermark.
    if (totalResidentBytes > highWatermark) {
        std::vector<Impl::Entry*> candidates;
        candidates.reserve(impl_->entries.size());
        for (auto& kv : impl_->entries) {
            auto& e = kv.second;
            if (!e.pinned && e.residentDim > baseDim) {
                candidates.push_back(&e);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Impl::Entry* a, const Impl::Entry* b) {
                      if (a->lastUsedFrame != b->lastUsedFrame) {
                          return a->lastUsedFrame < b->lastUsedFrame;
                      }
                      return a->maxScreenPx < b->maxScreenPx;
                  });
        for (auto* e : candidates) {
            if (totalResidentBytes <= lowWatermark) break;
            const uint32_t oldDim = e->residentDim;
            const uint64_t oldBytes = e->residentBytes;
            e->residentDim = baseDim;
            e->residentBytes = e->baseBytes;
            if (oldBytes > e->residentBytes) {
                totalResidentBytes -= (oldBytes - e->residentBytes);
            }
            ++impl_->demotions;
            actions.push_back({e->key, e->name, oldDim, baseDim, false});
        }
    }

    // 4. Rate-limited Promotion for visible textures that want higher mips.
    std::vector<Impl::Entry*> promoteQueue;
    for (auto& kv : impl_->entries) {
        auto& e = kv.second;
        if (!e.pinned && e.targetDim > e.residentDim) {
            promoteQueue.push_back(&e);
        }
    }
    std::sort(promoteQueue.begin(), promoteQueue.end(),
              [](const Impl::Entry* a, const Impl::Entry* b) {
                  return a->maxScreenPx > b->maxScreenPx;
              });

    const uint64_t frameUploadCap =
        static_cast<uint64_t>(impl_->cfg.max_upload_mb_per_frame) * 1024ull * 1024ull;
    uint64_t uploadedThisFrame = 0u;
    for (auto* e : promoteQueue) {
        const uint64_t newBytes = estimateTextureVramBytes(e->fullWidth, e->fullHeight, e->targetDim);
        const uint64_t delta = newBytes > e->residentBytes ? (newBytes - e->residentBytes) : 0u;
        if (totalResidentBytes + delta > budgetBytes) {
            ++impl_->pendingPromotions;
            continue;
        }
        if (uploadedThisFrame + delta > frameUploadCap && uploadedThisFrame > 0u) {
            ++impl_->pendingPromotions;
            continue;
        }
        const uint32_t oldDim = e->residentDim;
        e->residentDim = e->targetDim;
        e->residentBytes = newBytes;
        totalResidentBytes += delta;
        uploadedThisFrame += delta;
        ++impl_->promotions;
        actions.push_back({e->key, e->name, oldDim, e->residentDim, true});
    }

    return actions;
}

TextureMipStreamStats TextureMipStreamer::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    TextureMipStreamStats s;
    s.enabled = impl_->cfg.enabled;
    s.vram_budget_mb = impl_->cfg.vram_budget_mb;
    s.base_mip_size = impl_->cfg.base_mip_size;
    s.total_textures = static_cast<uint32_t>(impl_->entries.size());
    s.promotions = impl_->promotions;
    s.demotions = impl_->demotions;
    s.pending_promotions = impl_->pendingPromotions;

    uint64_t resBytes = 0u;
    uint64_t fullBytes = 0u;
    uint64_t baseBytes = 0u;
    for (const auto& kv : impl_->entries) {
        const auto& e = kv.second;
        resBytes += e.residentBytes;
        fullBytes += e.fullBytes;
        baseBytes += e.pinned ? e.fullBytes : e.baseBytes;
        if (e.pinned) {
            ++s.pinned_textures;
        } else if (e.residentDim <= impl_->cfg.base_mip_size) {
            ++s.base_mip_textures;
        } else {
            ++s.full_res_textures;
        }
    }
    constexpr float kToMb = 1.0f / (1024.0f * 1024.0f);
    s.resident_vram_mb = static_cast<float>(resBytes) * kToMb;
    s.full_vram_mb = static_cast<float>(fullBytes) * kToMb;
    s.base_only_vram_mb = static_cast<float>(baseBytes) * kToMb;
    s.saved_vram_mb = (fullBytes > resBytes)
                          ? static_cast<float>(fullBytes - resBytes) * kToMb
                          : 0.0f;
    return s;
}

void TextureMipStreamer::clear() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->entries.clear();
    impl_->promotions = 0u;
    impl_->demotions = 0u;
    impl_->pendingPromotions = 0u;
}

} // namespace Backend
