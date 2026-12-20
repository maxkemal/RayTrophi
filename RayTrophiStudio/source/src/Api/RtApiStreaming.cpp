// Streaming residency & Meshlet DAG canonical API operations
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 2A + Faz 3A).

#include "RtApiInternal.h"
#include "ScatterPageControls.inl"

#include "Core/ResidencyManager.h"
#include "FoliageWindSystem.h"
#include "Backend/IBackend.h"
#include "Backend/ObjectRayVisibility.h"
#include "InstanceGroup.h"
#include "InstanceManager.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include "Viewport/MeshletBuilder.h"
#include "Viewport/MeshletCache.h"
#include "Viewport/TextureMipStreamer.h"
#include "Paint/ImpactPaintPool.h"
#include "Viewport/LowPowerGpuPolicy.h"
#include "Viewport/MeshletMegaBuffer.h"
#include "scene_data.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>
#include "Api/RtApiViewport.h"

// Player main thread, after loading and before rendering. The ordinary
// streaming status call owns scene indexing for both IPC and Python.
void Streaming::Pages::refreshSceneIndex() {
    if (!controlState().supported || !config().enabled) return;
    auto& manager = Streaming::ResidencyManager::instance();
    const auto gen = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (manager.indexedGeneration() != (gen ? gen : 1ull)) {
        rtapi::StreamingStatusInfo info{};
        (void)rtapi::getStreamingStatus(info);
    }
}

namespace rtapi {

Result getStreamingStatus(StreamingStatusInfo& out) {
    if (!g_ctx) return notBound();
    auto& mgr = Streaming::ResidencyManager::instance();
    const std::uint64_t gen = g_scene_geometry_generation.load(std::memory_order_acquire);
    if (mgr.indexedGeneration() != gen) {
        mgr.rebuildIndex(g_ctx->scene, gen);
    }
    const Streaming::ResidencyStatus st = mgr.status();
    out = StreamingStatusInfo{};
    out.enabled = st.enabled;
    out.index_generation = st.index_generation;
    out.last_update_frame = st.last_update_frame;
    out.total_cells = st.total_cells;
    out.fine_cells = st.fine_cells;
    out.coarse_cells = st.coarse_cells;
    out.unloaded_cells = st.unloaded_cells;
    out.total_mesh_objects = st.total_mesh_objects;
    out.total_scatter_instances = st.total_scatter_instances;
    out.lru_evictions_total = st.lru_evictions_total;
    out.estimated_vram_mb = st.estimated_vram_mb;
    out.estimated_ram_mb = st.estimated_ram_mb;
    out.cell_size_m = st.config.cell_size_m;
    out.fine_radius_m = st.config.fine_radius_m;
    out.coarse_radius_m = st.config.coarse_radius_m;
    out.evict_radius_m = st.config.evict_radius_m;
    out.forward_bias_m = st.config.forward_bias_m;
    out.vram_budget_mb = st.config.vram_budget_mb;
    out.ram_budget_mb = st.config.ram_budget_mb;
    return Result::success();
}

Result configureStreaming(const StreamingConfigPatch& patch) {
    if (!g_ctx) return notBound();
    auto& mgr = Streaming::ResidencyManager::instance();
    Streaming::ResidencyConfig cfg = mgr.config();
    if (patch.enabled) cfg.enabled = *patch.enabled;
    if (patch.cell_size_m) {
        if (!std::isfinite(*patch.cell_size_m) || *patch.cell_size_m < 8.0f || *patch.cell_size_m > 1024.0f)
            return Result::fail("cell_size_m must be in [8, 1024]");
        cfg.cell_size_m = *patch.cell_size_m;
    }
    if (patch.fine_radius_m) {
        if (!std::isfinite(*patch.fine_radius_m) || *patch.fine_radius_m < 10.0f)
            return Result::fail("fine_radius_m must be >= 10");
        cfg.fine_radius_m = *patch.fine_radius_m;
    }
    if (patch.coarse_radius_m) {
        if (!std::isfinite(*patch.coarse_radius_m) || *patch.coarse_radius_m < 10.0f)
            return Result::fail("coarse_radius_m must be >= 10");
        cfg.coarse_radius_m = *patch.coarse_radius_m;
    }
    if (patch.evict_radius_m) {
        if (!std::isfinite(*patch.evict_radius_m) || *patch.evict_radius_m < 10.0f)
            return Result::fail("evict_radius_m must be >= 10");
        cfg.evict_radius_m = *patch.evict_radius_m;
    }
    if (patch.forward_bias_m) {
        if (!std::isfinite(*patch.forward_bias_m) || *patch.forward_bias_m < 0.0f)
            return Result::fail("forward_bias_m must be >= 0");
        cfg.forward_bias_m = *patch.forward_bias_m;
    }
    if (patch.vram_budget_mb) {
        if (*patch.vram_budget_mb < 64u)
            return Result::fail("vram_budget_mb must be >= 64");
        cfg.vram_budget_mb = *patch.vram_budget_mb;
    }
    if (patch.ram_budget_mb) {
        if (*patch.ram_budget_mb < 128u)
            return Result::fail("ram_budget_mb must be >= 128");
        cfg.ram_budget_mb = *patch.ram_budget_mb;
    }
    mgr.configure(cfg);
    if (mgr.indexedGeneration() == 0) {
        mgr.rebuildIndex(g_ctx->scene, g_scene_geometry_generation.load(std::memory_order_acquire));
    }
    return Result::success();
}

Result buildMeshletStats(const std::string& object_name, MeshletStatsInfo& out) {
    if (!g_ctx) return notBound();
    if (object_name.empty()) return Result::fail("object name is required");

    TriangleMesh* tm = g_ctx->scene.getFlatNodeMesh(object_name);
    if (!tm || !tm->geometry) {
        return Result::fail("flat TriangleMesh object not found: " + object_name);
    }
    const auto& geo = *tm->geometry;
    const std::size_t vCount = geo.get_vertex_count();
    const Vec3* pAttr = geo.get_attribute_data<Vec3>("P");
    if (vCount == 0 || !pAttr) {
        return Result::fail("mesh has no vertex positions: " + object_name);
    }

    std::vector<float> positions(vCount * 3u);
    for (std::size_t i = 0; i < vCount; ++i) {
        positions[i * 3u + 0] = pAttr[i].x;
        positions[i * 3u + 1] = pAttr[i].y;
        positions[i * 3u + 2] = pAttr[i].z;
    }
    std::vector<float> normals;
    if (const Vec3* nAttr = geo.get_attribute_data<Vec3>("N")) {
        normals.resize(vCount * 3u);
        for (std::size_t i = 0; i < vCount; ++i) {
            normals[i * 3u + 0] = nAttr[i].x;
            normals[i * 3u + 1] = nAttr[i].y;
            normals[i * 3u + 2] = nAttr[i].z;
        }
    }
    std::vector<float> uvs;
    if (const Vec2* uvAttr = geo.get_attribute_data<Vec2>("uv")) {
        uvs.resize(vCount * 2u);
        for (std::size_t i = 0; i < vCount; ++i) {
            uvs[i * 2u + 0] = uvAttr[i].u;
            uvs[i * 2u + 1] = uvAttr[i].v;
        }
    }
    std::vector<std::uint32_t> matIds;
    if (const std::uint16_t* mAttr = geo.get_attribute_data<std::uint16_t>("materialID")) {
        matIds.resize(vCount);
        for (std::size_t i = 0; i < vCount; ++i) {
            matIds[i] = static_cast<std::uint32_t>(mAttr[i]);
        }
    }

    ScatterLodBuilder::Input in;
    in.positions = positions.data();
    in.normals = normals.empty() ? nullptr : normals.data();
    in.uvs = uvs.empty() ? nullptr : uvs.data();
    in.matIds = matIds.empty() ? nullptr : matIds.data();
    in.vertexCount = vCount;
    in.indices = geo.indices.empty() ? nullptr : geo.indices.data();
    in.indexCount = geo.indices.size();

    const std::uint64_t key = MeshletCache::computeKey(in);
    MeshletBuilder::DagOutput dag;
    bool cacheHit = MeshletCache::load(key, dag);
    if (!cacheHit) {
        std::string why;
        if (!MeshletBuilder::buildDag(in, dag, &why)) {
            return Result::fail("meshlet DAG build failed: " + why);
        }
        MeshletCache::save(key, dag);
    }

    out = MeshletStatsInfo{};
    out.object = object_name;
    out.source_triangles = dag.sourceTriangles;
    out.lod0_meshlets = dag.lod0Meshlets;
    out.lod1_meshlets = dag.lod1Meshlets;
    for (std::size_t i = 0; i < dag.meshlets.size(); ++i) {
        const auto& meshlet = dag.meshlets[i];
        const auto level = meshlet.lodLevel;
        if (out.meshlets_per_level.size() <= level) {
            out.meshlets_per_level.resize(level + 1u);
            out.triangles_per_level.resize(level + 1u);
        }
        ++out.meshlets_per_level[level];
        out.triangles_per_level[level] += meshlet.triangleCount;
        if (meshlet.groupAnchor == i && meshlet.parentError < 1.0e20f) {
            ++out.lod_regions;
        }
    }
    out.total_meshlets = static_cast<std::uint32_t>(dag.meshlets.size());
    out.cache_hit = cacheHit;
    out.cache_dir = MeshletCache::cacheDirectory();
    return Result::success();
}

Result setRasterGpuWind(bool enabled) {
    FoliageWindSystem::setRasterGpuWindEnabled(enabled);
    SCENE_LOG_INFO(enabled ? "[Viewport] GPU foliage wind enabled."
                           : "[Viewport] Raster wind disabled. Foliage remains static.");
    return Result::success();
}

bool rasterGpuWind() {
    return FoliageWindSystem::isRasterGpuWindEnabled();
}

Result setHierarchicalWindMinHeight(float min_height_m) {
    if (!std::isfinite(min_height_m) || min_height_m < 0.0f) {
        return Result::fail("min_hierarchical_height must be a finite number >= 0.0");
    }
    FoliageWindSystem::setHierarchicalWindMinHeight(min_height_m);
    SCENE_LOG_INFO("[Viewport] Hierarchical GPU wind min height = " +
                   std::to_string(min_height_m) + " m.");
    return Result::success();
}

float hierarchicalWindMinHeight() {
    return FoliageWindSystem::hierarchicalWindMinHeight();
}

namespace {

MegaBufferStatsInfo toApiStats(const Backend::MegaBufferStats& s) {
    MegaBufferStatsInfo out;
    out.ready = s.ready;
    out.mdi_count_supported = s.mdi_count_supported;
    out.live_draw_enabled = s.live_draw_enabled;
    out.live_draw_active = s.live_draw_active;
    out.pool_budget_mb = s.pool_budget_mb;
    out.used_vram_mb = s.used_vram_mb;
    out.resident_meshes = s.resident_meshes;
    out.resident_meshlets = s.resident_meshlets;
    out.visible_meshlets = s.visible_meshlets;
    out.lod0_drawn = s.lod0_drawn;
    out.lod1_drawn = s.lod1_drawn;
    const auto firstTwo = s.lod0_drawn + s.lod1_drawn;
    out.lod2_plus_drawn = s.visible_meshlets > firstTwo ? s.visible_meshlets - firstTwo : 0u;
    out.lod_skipped = s.lod_skipped;
    out.frustum_culled = s.frustum_culled;
    out.cone_culled = s.cone_culled;
    out.hiz_culled = s.hiz_culled;
    out.legacy_meshes_skipped = s.legacy_meshes_skipped;
    out.lru_evictions = s.lru_evictions;
    return out;
}

} // namespace

Result getMegaBufferStats(MegaBufferStatsInfo& out) {
    if (!g_ctx) return notBound();
    out = MegaBufferStatsInfo{};
    if (g_ctx->backend_ptr) {
        out = toApiStats(g_ctx->backend_ptr->meshletMegaBufferStats());
    }
    return Result::success();
}

namespace {

Result uploadTriangleMeshToMegaBuffer(const TriangleMesh& tm,
                                      const std::string& meshKey,
                                      MegaBufferStatsInfo& out) {
    if (!g_ctx || !g_ctx->backend_ptr) return notBound();
    if (!tm.geometry) {
        return Result::fail("flat TriangleMesh has no geometry: " + meshKey);
    }
    const auto& geo = *tm.geometry;
    const std::size_t vCount = geo.get_vertex_count();
    const Vec3* pOrig = geo.get_positions_orig();
    const bool hasOrig = (pOrig != nullptr);
    const Vec3* pAttr = hasOrig ? pOrig : geo.get_positions();
    if (vCount == 0 || !pAttr) {
        return Result::fail("mesh has no vertex positions: " + meshKey);
    }

    std::vector<float> positions(vCount * 3u);
    for (std::size_t i = 0; i < vCount; ++i) {
        positions[i * 3u + 0] = pAttr[i].x;
        positions[i * 3u + 1] = pAttr[i].y;
        positions[i * 3u + 2] = pAttr[i].z;
    }
    std::vector<float> normals;
    const Vec3* nAttr = geo.get_normals_orig();
    if (!nAttr) nAttr = geo.get_normals();
    if (nAttr) {
        normals.resize(vCount * 3u);
        for (std::size_t i = 0; i < vCount; ++i) {
            normals[i * 3u + 0] = nAttr[i].x;
            normals[i * 3u + 1] = nAttr[i].y;
            normals[i * 3u + 2] = nAttr[i].z;
        }
    }
    std::vector<float> uvs;
    if (const Vec2* uvAttr = geo.get_uvs()) {
        uvs.resize(vCount * 2u);
        for (std::size_t i = 0; i < vCount; ++i) {
            uvs[i * 2u + 0] = uvAttr[i].u;
            uvs[i * 2u + 1] = uvAttr[i].v;
        }
    }
    std::vector<std::uint32_t> matIds(vCount, 0u);
    if (const std::uint16_t* mAttr = geo.get_material_ids()) {
        for (std::size_t i = 0; i < vCount; ++i) {
            matIds[i] = static_cast<std::uint32_t>(mAttr[i]);
        }
    }

    ScatterLodBuilder::Input in;
    in.positions = positions.data();
    in.normals = normals.empty() ? nullptr : normals.data();
    in.uvs = uvs.empty() ? nullptr : uvs.data();
    in.matIds = matIds.data();
    in.vertexCount = vCount;
    in.indices = geo.indices.empty() ? nullptr : geo.indices.data();
    in.indexCount = geo.indices.size();

    const std::uint64_t key = MeshletCache::computeKey(in);
    MeshletBuilder::DagOutput dag;
    if (!MeshletCache::load(key, dag)) {
        std::string why;
        if (!MeshletBuilder::buildDag(in, dag, &why)) {
            return Result::fail("meshlet DAG build failed: " + why);
        }
        MeshletCache::save(key, dag);
    }

    // Column-major world matrix matching VulkanViewportBackend::buildRasterGeometry:
    // only apply tm.transform when vertices came from local P_orig (never double-transform P).
    float matGL[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    if (hasOrig && tm.transform) {
        const Matrix4x4 m = tm.transform->getFinal();
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                matGL[col * 4 + row] = m.m[row][col];
            }
        }
    }
    if (!g_ctx->backend_ptr->uploadMeshletToMegaBuffer(meshKey, dag, matGL)) {
        return Result::fail("mega-buffer upload failed (backend not ready or pool full)");
    }
    out = toApiStats(g_ctx->backend_ptr->meshletMegaBufferStats());
    return Result::success();
}

} // namespace

Result uploadObjectToMegaBuffer(const std::string& object_name, MegaBufferStatsInfo& out) {
    if (!g_ctx || !g_ctx->backend_ptr) return notBound();
    if (object_name.empty()) return Result::fail("object name is required");

    TriangleMesh* tm = g_ctx->scene.getFlatNodeMesh(object_name);
    if (!tm || !tm->geometry) {
        return Result::fail("flat TriangleMesh object not found: " + object_name);
    }
    return uploadTriangleMeshToMegaBuffer(*tm, object_name, out);
}

Result setMegaBufferLive(bool enabled, MegaBufferStatsInfo& out) {
    if (!g_ctx || !g_ctx->backend_ptr) return notBound();
    if (!g_ctx->backend_ptr->setMeshletMegaBufferLive(enabled)) {
        return Result::fail("failed to toggle mega-buffer live draw");
    }
    out = toApiStats(g_ctx->backend_ptr->meshletMegaBufferStats());
    return Result::success();
}

Result syncSceneToMegaBuffer(uint32_t min_triangles,
                             uint32_t max_meshes,
                             bool enable_live,
                             uint32_t& out_uploaded,
                             MegaBufferStatsInfo& out_stats) {
    if (!g_ctx || !g_ctx->backend_ptr) return notBound();
    out_uploaded = 0u;
    const uint32_t cap = max_meshes == 0u ? 64u : (std::min)(max_meshes, 1024u);

    // Exclude scatter source prototypes: they are rendered via InstanceGroup instancing,
    // not as standalone world-origin static meshes.
    std::unordered_set<const TriangleMesh*> scatterSources;
    for (const auto& grp : InstanceManager::getInstance().getGroups()) {
        for (const auto& src : grp.sources) {
            for (const auto& fm : src.flat_meshes) {
                if (fm) scatterSources.insert(fm.get());
            }
        }
    }

    for (const auto& obj : g_ctx->scene.world.objects) {
        if (out_uploaded >= cap) break;
        const auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!tm || !tm->visible || !tm->geometry || tm->geometry->indices.empty() ||
            tm->nodeName.empty() || tm->hasSkinWeights()) {
            continue;
        }
        if (scatterSources.count(tm.get()) != 0u) {
            continue;
        }
        if (!RayVisibility::get(tm->nodeName).camera) {
            continue;
        }
        const size_t triCount = tm->geometry->indices.size() / 3u;
        if (triCount < min_triangles) continue;
        const std::string meshKey =
            tm->nodeName + "#mesh=" +
            std::to_string(reinterpret_cast<uintptr_t>(tm.get()));
        MegaBufferStatsInfo tmp;
        if (uploadTriangleMeshToMegaBuffer(*tm, meshKey, tmp).ok) {
            ++out_uploaded;
        }
    }
    if (enable_live) {
        g_ctx->backend_ptr->setMeshletMegaBufferLive(true);
    }
    out_stats = toApiStats(g_ctx->backend_ptr->meshletMegaBufferStats());
    return Result::success();
}

namespace {

constexpr uint32_t kImpactPoolMinCapacity = 8u;
constexpr uint32_t kImpactPoolMaxCapacity = 128u;
constexpr uint32_t kImpactPoolMinBudgetMb = 32u;
constexpr uint32_t kImpactPoolMaxBudgetMb = 2048u;

Result validateImpactPoolPatch(const TextureStreamingConfigPatch& patch) {
    if (patch.impact_pool_capacity.has_value() &&
        (*patch.impact_pool_capacity < kImpactPoolMinCapacity ||
         *patch.impact_pool_capacity > kImpactPoolMaxCapacity)) {
        return Result::fail("impact_pool_capacity must be in range 8..128");
    }
    if (patch.impact_pool_budget_mb.has_value() &&
        (*patch.impact_pool_budget_mb < kImpactPoolMinBudgetMb ||
         *patch.impact_pool_budget_mb > kImpactPoolMaxBudgetMb)) {
        return Result::fail("impact_pool_budget_mb must be in range 32..2048 MiB");
    }
    return Result::success();
}

TextureStreamingStatusInfo buildTextureStreamingStatus() {
    static uint64_t s_evalFrame = 0u;
    float camPos[3] = {0.0f, 0.0f, 0.0f};
    if (g_ctx && g_ctx->scene.camera) {
        camPos[0] = g_ctx->scene.camera->lookfrom.x;
        camPos[1] = g_ctx->scene.camera->lookfrom.y;
        camPos[2] = g_ctx->scene.camera->lookfrom.z;
    }
    auto& streamer = Backend::TextureMipStreamer::instance();
    if (g_ctx) {
        streamer.evaluate(g_ctx->scene, camPos, 480.0f, ++s_evalFrame);
    }
    const auto ts = streamer.stats();
    const auto ps = Paint::ImpactPaintPool::instance().stats();
    TextureStreamingStatusInfo out;
    out.enabled = ts.enabled;
    out.vram_budget_mb = ts.vram_budget_mb;
    out.base_mip_size = ts.base_mip_size;
    out.total_textures = ts.total_textures;
    out.full_res_textures = ts.full_res_textures;
    out.base_mip_textures = ts.base_mip_textures;
    out.pinned_textures = ts.pinned_textures;
    out.resident_vram_mb = ts.resident_vram_mb;
    out.full_vram_mb = ts.full_vram_mb;
    out.base_only_vram_mb = ts.base_only_vram_mb;
    out.saved_vram_mb = ts.saved_vram_mb;
    out.promotions = ts.promotions;
    out.demotions = ts.demotions;
    out.pending_promotions = ts.pending_promotions;
    out.impact_pool_capacity = ps.capacity;
    out.impact_pool_budget_mb = ps.budget_mb;
    out.impact_pool_active = ps.active_slots;
    out.impact_pool_pinned = ps.pinned_slots;
    out.impact_pool_recycled = ps.recycled_count;
    out.impact_pool_hits = ps.total_hits;
    out.impact_pool_vram_mb = ps.estimated_vram_mb;
    out.impact_pool_lru_recycle = ps.lru_recycle;
    out.impact_pool_registered = ps.registered_slots;
    out.impact_pool_frozen = ps.frozen_slots;
    out.impact_pool_pending_hits = ps.pending_hits;
    out.impact_pool_restored = ps.restored_count;
    out.impact_pool_deferred = ps.deferred_count;
    return out;
}

} // namespace

Result getTextureStreamingStatus(TextureStreamingStatusInfo& out) {
    if (!g_ctx) return notBound();
    out = buildTextureStreamingStatus();
    return Result::success();
}

Result configureTextureStreaming(const TextureStreamingConfigPatch& patch,
                                 TextureStreamingStatusInfo& out) {
    if (!g_ctx) return notBound();
    const Result poolValidation = validateImpactPoolPatch(patch);
    if (!poolValidation.ok) return poolValidation;
    auto& streamer = Backend::TextureMipStreamer::instance();
    auto cfg = streamer.config();
    if (patch.enabled.has_value()) cfg.enabled = *patch.enabled;
    if (patch.vram_budget_mb.has_value()) cfg.vram_budget_mb = *patch.vram_budget_mb;
    if (patch.base_mip_size.has_value()) cfg.base_mip_size = *patch.base_mip_size;
    if (patch.high_watermark_pct.has_value()) cfg.high_watermark_pct = *patch.high_watermark_pct;
    if (patch.low_watermark_pct.has_value()) cfg.low_watermark_pct = *patch.low_watermark_pct;
    if (patch.max_upload_mb_per_frame.has_value()) {
        cfg.max_upload_mb_per_frame = *patch.max_upload_mb_per_frame;
    }
    streamer.configure(cfg);

    if (patch.impact_pool_capacity.has_value() || patch.impact_pool_budget_mb.has_value() ||
        patch.impact_pool_lru_recycle.has_value()) {
        const auto ps = Paint::ImpactPaintPool::instance().stats();
        const uint32_t cap = patch.impact_pool_capacity.value_or(ps.capacity);
        const bool lru = patch.impact_pool_lru_recycle.value_or(ps.lru_recycle);
        const uint32_t budget = patch.impact_pool_budget_mb.value_or(ps.budget_mb);
        Paint::ImpactPaintPool::instance().configure(cap, lru, budget);
    }
    out = buildTextureStreamingStatus();
    return Result::success();
}

namespace {

VisBufferStatsInfo toApiVisStats(const Backend::VisBufferStats& s) {
    VisBufferStatsInfo out;
    out.ready         = s.ready;
    out.active        = s.active;
    out.mode          = s.mode;
    out.width         = s.width;
    out.height        = s.height;
    out.pixels_shaded = s.pixels_shaded;
    out.lod0_pixels   = s.lod0_pixels;
    out.lod1_pixels   = s.lod1_pixels;
    const auto firstTwo = s.lod0_pixels + s.lod1_pixels;
    out.lod2_plus_pixels = s.pixels_shaded > firstTwo ? s.pixels_shaded - firstTwo : 0u;
    out.coverage_pct  = s.coverage_pct;
    return out;
}

} // namespace

Result getVisBufferStats(VisBufferStatsInfo& out) {
    if (!g_ctx || !g_ctx->backend_ptr) return notBound();
    out = toApiVisStats(g_ctx->backend_ptr->meshletVisBufferStats());
    return Result::success();
}

Result setVisBufferMode(const std::string& mode, VisBufferStatsInfo& out) {
    if (!g_ctx || !g_ctx->backend_ptr) return notBound();
    if (!g_ctx->backend_ptr->setMeshletVisBufferMode(mode)) {
        return Result::fail("invalid visibility buffer mode (expected off|shaded|meshlets|triangles|lod): " + mode);
    }
    out = toApiVisStats(g_ctx->backend_ptr->meshletVisBufferStats());
    return Result::success();
}

namespace {

LowPowerCompatInfo toApiLowPowerStatus(const Backend::LowPowerCompatStatus& s) {
    LowPowerCompatInfo out;
    out.mode                   = s.mode;
    out.low_power_gpu          = s.low_power_gpu;
    out.max_push_constants     = s.max_push_constants;
    out.compat_active          = s.compat_active;
    out.hiz_min_instances      = s.hiz_min_instances;
    out.hiz_skipped_last_frame = s.hiz_skipped_last_frame;
    return out;
}

} // namespace

Result getLowPowerCompatStatus(LowPowerCompatInfo& out) {
    out = toApiLowPowerStatus(Backend::LowPowerGpuPolicy::instance().status());
    return Result::success();
}

Result setLowPowerCompat(const std::optional<std::string>& mode,
                         const std::optional<uint32_t>& hiz_min_instances,
                         LowPowerCompatInfo& out) {
    auto& policy = Backend::LowPowerGpuPolicy::instance();
    if (mode.has_value()) {
        bool ok = false;
        const auto parsed = Backend::LowPowerGpuPolicy::parseMode(*mode, &ok);
        if (!ok) {
            return Result::fail("invalid low_power_compat mode (expected auto|off|force): " + *mode);
        }
        policy.setMode(parsed);
    }
    if (hiz_min_instances.has_value()) {
        policy.setHiZMinInstances(*hiz_min_instances);
    }
    out = toApiLowPowerStatus(policy.status());
    return Result::success();
}

} // namespace rtapi
