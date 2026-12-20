#include "RtIpcStreaming.h"
#include "ScatterPageApi.h"

#include "Api/RtApiViewport.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using json = nlohmann::json;

bool reqBool(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_boolean()) {
        throw std::runtime_error(std::string("missing or invalid boolean param: ") + key);
    }
    return params[key].get<bool>();
}

float reqFloat(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_number()) {
        throw std::runtime_error(std::string("missing or invalid number param: ") + key);
    }
    return params[key].get<float>();
}

int reqInt(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_number_integer()) {
        throw std::runtime_error(std::string("missing or invalid integer param: ") + key);
    }
    return params[key].get<int>();
}

std::string reqString(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_string()) {
        throw std::runtime_error(std::string("missing or invalid string param: ") + key);
    }
    return params[key].get<std::string>();
}

json visStatsJson(const rtapi::VisBufferStatsInfo& s) {
    return json{{"ready", s.ready},
                {"active", s.active},
                {"mode", s.mode},
                {"width", s.width},
                {"height", s.height},
                {"pixels_shaded", s.pixels_shaded},
                {"lod0_pixels", s.lod0_pixels},
                {"lod1_pixels", s.lod1_pixels},
                {"lod2_plus_pixels", s.lod2_plus_pixels},
                {"coverage_pct", s.coverage_pct}};
}

} // namespace

bool dispatchStreamingIpc(const std::string& method,
                          const nlohmann::json& params,
                          const RtIpcStreamingEnqueueQuery& enqueueQuery,
                          const RtIpcStreamingEnqueueResult& enqueueResult,
                          nlohmann::json& output) {
    if (method == "streaming.geometry.status") {
        output = enqueueQuery([](UIContext&) {
            json data;
            const auto result = Streaming::Pages::status(data);
            if (!result.ok) return json{{"__error", result.error}};
            return data;
        });
        return true;
    }
    if (method == "streaming.geometry.configure") {
        // List accepted keys at the dispatch boundary for descriptor extraction.
        // Forward the full patch so mixed valid/unknown requests fail atomically.
        if (!params.contains("enabled") && !params.contains("page_kib") &&
            !params.contains("vram_mib") && !params.contains("ram_mib") &&
            !params.contains("reads") && !params.contains("uploads")) {
            output = json{{"__error", "expected at least one geometry setting"}};
            return true;
        }
        output = enqueueQuery([params](UIContext&) {
            json data;
            const auto result = Streaming::Pages::configure(params, data);
            if (!result.ok) return json{{"__error", result.error}};
            return data;
        });
        return true;
    }
    if (method == "viewport.streaming_status") {
        output = enqueueQuery([](UIContext&) {
            rtapi::StreamingStatusInfo s;
            rtapi::Result r = rtapi::getStreamingStatus(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"enabled", s.enabled},
                        {"index_generation", s.index_generation},
                        {"last_update_frame", s.last_update_frame},
                        {"total_cells", s.total_cells},
                        {"fine_cells", s.fine_cells},
                        {"coarse_cells", s.coarse_cells},
                        {"unloaded_cells", s.unloaded_cells},
                        {"total_mesh_objects", s.total_mesh_objects},
                        {"total_scatter_instances", s.total_scatter_instances},
                        {"lru_evictions_total", s.lru_evictions_total},
                        {"estimated_vram_mb", s.estimated_vram_mb},
                        {"estimated_ram_mb", s.estimated_ram_mb},
                        {"cell_size_m", s.cell_size_m},
                        {"fine_radius_m", s.fine_radius_m},
                        {"coarse_radius_m", s.coarse_radius_m},
                        {"evict_radius_m", s.evict_radius_m},
                        {"forward_bias_m", s.forward_bias_m},
                        {"vram_budget_mb", s.vram_budget_mb},
                        {"ram_budget_mb", s.ram_budget_mb}};
        });
        return true;
    }
    if (method == "viewport.configure_streaming") {
        rtapi::StreamingConfigPatch patch;
        if (params.contains("enabled"))         patch.enabled = reqBool(params, "enabled");
        if (params.contains("cell_size_m"))     patch.cell_size_m = reqFloat(params, "cell_size_m");
        if (params.contains("fine_radius_m"))   patch.fine_radius_m = reqFloat(params, "fine_radius_m");
        if (params.contains("coarse_radius_m")) patch.coarse_radius_m = reqFloat(params, "coarse_radius_m");
        if (params.contains("evict_radius_m"))  patch.evict_radius_m = reqFloat(params, "evict_radius_m");
        if (params.contains("forward_bias_m"))  patch.forward_bias_m = reqFloat(params, "forward_bias_m");
        if (params.contains("vram_budget_mb"))  patch.vram_budget_mb = static_cast<uint32_t>(reqInt(params, "vram_budget_mb"));
        if (params.contains("ram_budget_mb"))   patch.ram_budget_mb = static_cast<uint32_t>(reqInt(params, "ram_budget_mb"));
        output = enqueueResult([patch](UIContext&) {
            return rtapi::configureStreaming(patch);
        });
        return true;
    }
    if (method == "viewport.meshlet_stats") {
        std::string obj = reqString(params, "object");
        output = enqueueQuery([obj](UIContext&) {
            rtapi::MeshletStatsInfo m;
            rtapi::Result r = rtapi::buildMeshletStats(obj, m);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"object", m.object},
                        {"source_triangles", m.source_triangles},
                        {"lod0_meshlets", m.lod0_meshlets},
                        {"lod1_meshlets", m.lod1_meshlets},
                        {"total_meshlets", m.total_meshlets},
                        {"meshlets_per_level", m.meshlets_per_level},
                        {"triangles_per_level", m.triangles_per_level},
                        {"lod_regions", m.lod_regions},
                        {"cache_hit", m.cache_hit},
                        {"cache_dir", m.cache_dir}};
        });
        return true;
    }
    if (method == "viewport.set_gpu_wind") {
        std::optional<bool> enabled;
        std::optional<float> minHeight;
        if (params.contains("enabled")) {
            if (!params["enabled"].is_boolean()) {
                throw std::runtime_error("invalid boolean param: enabled");
            }
            enabled = params["enabled"].get<bool>();
        }
        if (params.contains("min_hierarchical_height")) {
            if (!params["min_hierarchical_height"].is_number()) {
                throw std::runtime_error("invalid number param: min_hierarchical_height");
            }
            minHeight = params["min_hierarchical_height"].get<float>();
        }
        if (!enabled.has_value() && !minHeight.has_value()) {
            throw std::runtime_error("missing param: enabled or min_hierarchical_height");
        }
        output = enqueueResult([enabled, minHeight](UIContext&) {
            if (enabled.has_value()) {
                rtapi::Result r = rtapi::setRasterGpuWind(*enabled);
                if (!r.ok) {
                    return r;
                }
            }
            if (minHeight.has_value()) {
                rtapi::Result r = rtapi::setHierarchicalWindMinHeight(*minHeight);
                if (!r.ok) {
                    return r;
                }
            }
            return rtapi::Result::success();
        });
        return true;
    }
    if (method == "viewport.gpu_wind") {
        output = enqueueQuery([](UIContext&) {
            return json{{"enabled", rtapi::rasterGpuWind()},
                        {"min_hierarchical_height", rtapi::hierarchicalWindMinHeight()}};
        });
        return true;
    }
    if (method == "viewport.mega_buffer_stats") {
        output = enqueueQuery([](UIContext&) {
            rtapi::MegaBufferStatsInfo s;
            rtapi::Result r = rtapi::getMegaBufferStats(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ready", s.ready},
                        {"mdi_count_supported", s.mdi_count_supported},
                        {"live_draw_enabled", s.live_draw_enabled},
                        {"live_draw_active", s.live_draw_active},
                        {"pool_budget_mb", s.pool_budget_mb},
                        {"used_vram_mb", s.used_vram_mb},
                        {"resident_meshes", s.resident_meshes},
                        {"resident_meshlets", s.resident_meshlets},
                        {"visible_meshlets", s.visible_meshlets},
                        {"lod0_drawn", s.lod0_drawn},
                        {"lod1_drawn", s.lod1_drawn},
                        {"lod2_plus_drawn", s.lod2_plus_drawn},
                        {"lod_skipped", s.lod_skipped},
                        {"frustum_culled", s.frustum_culled},
                        {"cone_culled", s.cone_culled},
                        {"hiz_culled", s.hiz_culled},
                        {"legacy_meshes_skipped", s.legacy_meshes_skipped},
                        {"lru_evictions", s.lru_evictions}};
        });
        return true;
    }
    if (method == "viewport.mega_buffer_upload") {
        std::string obj = reqString(params, "object");
        output = enqueueQuery([obj](UIContext&) {
            rtapi::MegaBufferStatsInfo s;
            rtapi::Result r = rtapi::uploadObjectToMegaBuffer(obj, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ready", s.ready},
                        {"mdi_count_supported", s.mdi_count_supported},
                        {"live_draw_enabled", s.live_draw_enabled},
                        {"pool_budget_mb", s.pool_budget_mb},
                        {"used_vram_mb", s.used_vram_mb},
                        {"resident_meshes", s.resident_meshes},
                        {"resident_meshlets", s.resident_meshlets},
                        {"visible_meshlets", s.visible_meshlets}};
        });
        return true;
    }
    if (method == "viewport.set_mega_buffer_live") {
        bool enabled = params.value("enabled", true);
        output = enqueueQuery([enabled](UIContext&) {
            rtapi::MegaBufferStatsInfo s;
            rtapi::Result r = rtapi::setMegaBufferLive(enabled, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ready", s.ready},
                        {"live_draw_enabled", s.live_draw_enabled},
                        {"live_draw_active", s.live_draw_active},
                        {"resident_meshes", s.resident_meshes},
                        {"resident_meshlets", s.resident_meshlets},
                        {"legacy_meshes_skipped", s.legacy_meshes_skipped}};
        });
        return true;
    }
    if (method == "viewport.mega_buffer_sync_scene") {
        uint32_t minTris = params.value("min_triangles", 2000u);
        uint32_t maxMeshes = params.value("max_meshes", 64u);
        bool enableLive = params.value("enable_live", true);
        output = enqueueQuery([minTris, maxMeshes, enableLive](UIContext&) {
            uint32_t uploaded = 0u;
            rtapi::MegaBufferStatsInfo s;
            rtapi::Result r = rtapi::syncSceneToMegaBuffer(minTris, maxMeshes, enableLive, uploaded, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"uploaded_meshes", uploaded},
                        {"ready", s.ready},
                        {"live_draw_enabled", s.live_draw_enabled},
                        {"live_draw_active", s.live_draw_active},
                        {"used_vram_mb", s.used_vram_mb},
                        {"resident_meshes", s.resident_meshes},
                        {"resident_meshlets", s.resident_meshlets}};
        });
        return true;
    }
    if (method == "viewport.texture_streaming_status") {
        output = enqueueQuery([](UIContext&) {
            rtapi::TextureStreamingStatusInfo s;
            rtapi::Result r = rtapi::getTextureStreamingStatus(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"enabled", s.enabled},
                        {"vram_budget_mb", s.vram_budget_mb},
                        {"base_mip_size", s.base_mip_size},
                        {"total_textures", s.total_textures},
                        {"full_res_textures", s.full_res_textures},
                        {"base_mip_textures", s.base_mip_textures},
                        {"pinned_textures", s.pinned_textures},
                        {"resident_vram_mb", s.resident_vram_mb},
                        {"full_vram_mb", s.full_vram_mb},
                        {"base_only_vram_mb", s.base_only_vram_mb},
                        {"saved_vram_mb", s.saved_vram_mb},
                        {"promotions", s.promotions},
                        {"demotions", s.demotions},
                        {"pending_promotions", s.pending_promotions},
                        {"impact_paint_pool", {
                            {"capacity", s.impact_pool_capacity},
                            {"budget_mb", s.impact_pool_budget_mb},
                            {"active_slots", s.impact_pool_active},
                            {"pinned_slots", s.impact_pool_pinned},
                            {"recycled_count", s.impact_pool_recycled},
                            {"total_hits", s.impact_pool_hits},
                            {"estimated_vram_mb", s.impact_pool_vram_mb},
                            {"lru_recycle", s.impact_pool_lru_recycle},
                            {"registered_slots", s.impact_pool_registered},
                            {"frozen_slots", s.impact_pool_frozen},
                            {"pending_hits", s.impact_pool_pending_hits},
                            {"restored_count", s.impact_pool_restored},
                            {"deferred_count", s.impact_pool_deferred}
                        }}};
        });
        return true;
    }
    if (method == "viewport.configure_texture_streaming") {
        rtapi::TextureStreamingConfigPatch patch;
        if (params.contains("enabled")) patch.enabled = params["enabled"].get<bool>();
        if (params.contains("vram_budget_mb")) patch.vram_budget_mb = params["vram_budget_mb"].get<uint32_t>();
        if (params.contains("base_mip_size")) patch.base_mip_size = params["base_mip_size"].get<uint32_t>();
        if (params.contains("high_watermark_pct")) patch.high_watermark_pct = params["high_watermark_pct"].get<float>();
        if (params.contains("low_watermark_pct")) patch.low_watermark_pct = params["low_watermark_pct"].get<float>();
        if (params.contains("max_upload_mb_per_frame")) {
            patch.max_upload_mb_per_frame = params["max_upload_mb_per_frame"].get<uint32_t>();
        }
        if (params.contains("impact_pool_capacity")) {
            patch.impact_pool_capacity = params["impact_pool_capacity"].get<uint32_t>();
        }
        if (params.contains("impact_pool_budget_mb")) {
            patch.impact_pool_budget_mb = params["impact_pool_budget_mb"].get<uint32_t>();
        }
        if (params.contains("impact_pool_lru_recycle")) {
            patch.impact_pool_lru_recycle = params["impact_pool_lru_recycle"].get<bool>();
        }
        output = enqueueQuery([patch](UIContext&) {
            rtapi::TextureStreamingStatusInfo s;
            rtapi::Result r = rtapi::configureTextureStreaming(patch, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"enabled", s.enabled},
                        {"vram_budget_mb", s.vram_budget_mb},
                        {"base_mip_size", s.base_mip_size},
                        {"total_textures", s.total_textures},
                        {"full_res_textures", s.full_res_textures},
                        {"base_mip_textures", s.base_mip_textures},
                        {"resident_vram_mb", s.resident_vram_mb},
                        {"full_vram_mb", s.full_vram_mb},
                        {"saved_vram_mb", s.saved_vram_mb},
                        {"promotions", s.promotions},
                        {"demotions", s.demotions},
                        {"impact_pool_capacity", s.impact_pool_capacity},
                        {"impact_pool_budget_mb", s.impact_pool_budget_mb},
                        {"impact_pool_lru_recycle", s.impact_pool_lru_recycle}};
        });
        return true;
    }
    if (method == "viewport.vis_buffer_stats") {
        output = enqueueQuery([](UIContext&) {
            rtapi::VisBufferStatsInfo s;
            rtapi::Result r = rtapi::getVisBufferStats(s);
            if (!r.ok) return json{{"__error", r.error}};
            return visStatsJson(s);
        });
        return true;
    }
    if (method == "viewport.set_vis_buffer") {
        std::string mode = params.value("mode", std::string("shaded"));
        output = enqueueQuery([mode](UIContext&) {
            rtapi::VisBufferStatsInfo s;
            rtapi::Result r = rtapi::setVisBufferMode(mode, s);
            if (!r.ok) return json{{"__error", r.error}};
            return visStatsJson(s);
        });
        return true;
    }
    if (method == "viewport.low_power_compat") {
        output = enqueueQuery([](UIContext&) {
            rtapi::LowPowerCompatInfo s;
            rtapi::Result r = rtapi::getLowPowerCompatStatus(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"mode", s.mode},
                        {"low_power_gpu", s.low_power_gpu},
                        {"max_push_constants", s.max_push_constants},
                        {"compat_active", s.compat_active},
                        {"hiz_min_instances", s.hiz_min_instances},
                        {"hiz_skipped_last_frame", s.hiz_skipped_last_frame}};
        });
        return true;
    }
    if (method == "viewport.set_low_power_compat") {
        std::optional<std::string> mode;
        std::optional<uint32_t> hizMin;
        if (params.contains("mode")) mode = reqString(params, "mode");
        if (params.contains("hiz_min_instances")) {
            hizMin = static_cast<uint32_t>(reqInt(params, "hiz_min_instances"));
        }
        output = enqueueQuery([mode, hizMin](UIContext&) {
            rtapi::LowPowerCompatInfo s;
            rtapi::Result r = rtapi::setLowPowerCompat(mode, hizMin, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"mode", s.mode},
                        {"low_power_gpu", s.low_power_gpu},
                        {"max_push_constants", s.max_push_constants},
                        {"compat_active", s.compat_active},
                        {"hiz_min_instances", s.hiz_min_instances},
                        {"hiz_skipped_last_frame", s.hiz_skipped_last_frame}};
        });
        return true;
    }
    return false;
}
