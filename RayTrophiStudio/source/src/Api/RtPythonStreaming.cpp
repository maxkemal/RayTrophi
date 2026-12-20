#include "RtPythonStreaming.h"
#include "ScatterPageApi.h"

#include "Api/RtApiViewport.h"
#include "RtPyCommon.h"

#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <string>

namespace py = pybind11;

namespace rtpy {

void registerStreamingBindings(py::module_& module, py::module_& viewport) {
    auto streaming = module.def_submodule("streaming", "Resource streaming");
    auto geometry = streaming.def_submodule("geometry", "Paged scatter geometry");
    geometry.def("status", []() {
        nlohmann::json data;
        requireResult(Streaming::Pages::status(data));
        return py::module_::import("json").attr("loads")(data.dump());
    }, "Requested and bound page settings, fallback reason and main-pass counters.");
    geometry.def("configure", [](const py::kwargs& kwargs) {
        auto patch = nlohmann::json::object();
        for (auto item : kwargs) {
            const auto key = py::cast<std::string>(item.first);
            if (py::isinstance<py::bool_>(item.second)) {
                patch[key] = py::cast<bool>(item.second);
            } else if (py::isinstance<py::int_>(item.second)) {
                patch[key] = py::cast<int64_t>(item.second);
            } else {
                // Preserve strict type rejection in the common validator.
                patch[key] = nullptr;
            }
        }
        nlohmann::json data;
        const auto result = Streaming::Pages::configure(patch, data);
        if (!result.ok) throw py::value_error(result.error);
        return py::module_::import("json").attr("loads")(data.dump());
    }, "Set enabled, page_kib, vram_mib, ram_mib, reads and uploads. Only quotas apply live.");

    viewport.def("streaming_status", []() {
        rtapi::StreamingStatusInfo s;
        requireResult(rtapi::getStreamingStatus(s));
        py::dict d;
        d["enabled"] = s.enabled;
        d["index_generation"] = s.index_generation;
        d["last_update_frame"] = s.last_update_frame;
        d["total_cells"] = s.total_cells;
        d["fine_cells"] = s.fine_cells;
        d["coarse_cells"] = s.coarse_cells;
        d["unloaded_cells"] = s.unloaded_cells;
        d["total_mesh_objects"] = s.total_mesh_objects;
        d["total_scatter_instances"] = s.total_scatter_instances;
        d["lru_evictions_total"] = s.lru_evictions_total;
        d["estimated_vram_mb"] = s.estimated_vram_mb;
        d["estimated_ram_mb"] = s.estimated_ram_mb;
        d["cell_size_m"] = s.cell_size_m;
        d["fine_radius_m"] = s.fine_radius_m;
        d["coarse_radius_m"] = s.coarse_radius_m;
        d["evict_radius_m"] = s.evict_radius_m;
        d["forward_bias_m"] = s.forward_bias_m;
        d["vram_budget_mb"] = s.vram_budget_mb;
        d["ram_budget_mb"] = s.ram_budget_mb;
        return d;
    }, "Two-tier spatial streaming and RAM/VRAM residency status.");

    viewport.def("configure_streaming", [](const py::kwargs& kwargs) {
        rtapi::StreamingConfigPatch patch;
        if (kwargs.contains("enabled")) patch.enabled = py::cast<bool>(kwargs["enabled"]);
        if (kwargs.contains("cell_size_m")) patch.cell_size_m = py::cast<float>(kwargs["cell_size_m"]);
        if (kwargs.contains("fine_radius_m")) patch.fine_radius_m = py::cast<float>(kwargs["fine_radius_m"]);
        if (kwargs.contains("coarse_radius_m")) patch.coarse_radius_m = py::cast<float>(kwargs["coarse_radius_m"]);
        if (kwargs.contains("evict_radius_m")) patch.evict_radius_m = py::cast<float>(kwargs["evict_radius_m"]);
        if (kwargs.contains("forward_bias_m")) patch.forward_bias_m = py::cast<float>(kwargs["forward_bias_m"]);
        if (kwargs.contains("vram_budget_mb")) patch.vram_budget_mb = py::cast<uint32_t>(kwargs["vram_budget_mb"]);
        if (kwargs.contains("ram_budget_mb")) patch.ram_budget_mb = py::cast<uint32_t>(kwargs["ram_budget_mb"]);
        requireResult(rtapi::configureStreaming(patch));
    }, "Configure spatial streaming radii and RAM/VRAM LRU budgets.");

    viewport.def("meshlet_stats", [](const std::string& object) {
        rtapi::MeshletStatsInfo m;
        requireResult(rtapi::buildMeshletStats(object, m));
        py::dict d;
        d["object"] = m.object;
        d["source_triangles"] = m.source_triangles;
        d["lod0_meshlets"] = m.lod0_meshlets;
        d["lod1_meshlets"] = m.lod1_meshlets;
        d["total_meshlets"] = m.total_meshlets;
        d["meshlets_per_level"] = m.meshlets_per_level;
        d["triangles_per_level"] = m.triangles_per_level;
        d["lod_regions"] = m.lod_regions;
        d["cache_hit"] = m.cache_hit;
        d["cache_dir"] = m.cache_dir;
        return d;
    }, py::arg("object"), "Build/load cached 64v/124t Meshlet DAG (.rtmlt) stats for a flat mesh.");

    viewport.def("set_gpu_wind", [](std::optional<bool> enabled,
                                    std::optional<float> min_hierarchical_height) {
        if (!enabled.has_value() && !min_hierarchical_height.has_value()) {
            requireResult(rtapi::Result::fail(
                "Provide enabled and/or min_hierarchical_height."));
        }
        if (enabled.has_value()) {
            requireResult(rtapi::setRasterGpuWind(*enabled));
        }
        if (min_hierarchical_height.has_value()) {
            requireResult(rtapi::setHierarchicalWindMinHeight(*min_hierarchical_height));
        }
    }, py::arg("enabled") = std::nullopt,
       py::arg("min_hierarchical_height") = std::nullopt,
       "Configure GPU compute foliage wind and hierarchical plant height gate (meters).");

    viewport.def("gpu_wind", []() {
        py::dict d;
        d["enabled"] = rtapi::rasterGpuWind();
        d["min_hierarchical_height"] = rtapi::hierarchicalWindMinHeight();
        return d;
    }, "Return GPU compute foliage wind state and hierarchical plant height gate.");

    viewport.def("mega_buffer_stats", []() {
        rtapi::MegaBufferStatsInfo s;
        requireResult(rtapi::getMegaBufferStats(s));
        py::dict d;
        d["ready"] = s.ready;
        d["mdi_count_supported"] = s.mdi_count_supported;
        d["live_draw_enabled"] = s.live_draw_enabled;
        d["live_draw_active"] = s.live_draw_active;
        d["pool_budget_mb"] = s.pool_budget_mb;
        d["used_vram_mb"] = s.used_vram_mb;
        d["resident_meshes"] = s.resident_meshes;
        d["resident_meshlets"] = s.resident_meshlets;
        d["visible_meshlets"] = s.visible_meshlets;
        d["lod0_drawn"] = s.lod0_drawn;
        d["lod1_drawn"] = s.lod1_drawn;
        d["lod2_plus_drawn"] = s.lod2_plus_drawn;
        d["lod_skipped"] = s.lod_skipped;
        d["frustum_culled"] = s.frustum_culled;
        d["cone_culled"] = s.cone_culled;
        d["hiz_culled"] = s.hiz_culled;
        d["legacy_meshes_skipped"] = s.legacy_meshes_skipped;
        d["lru_evictions"] = s.lru_evictions;
        return d;
    }, "Fixed-VRAM Meshlet Mega-Buffer pool and GPU DAG culling counters.");

    viewport.def("mega_buffer_upload", [](const std::string& object) {
        rtapi::MegaBufferStatsInfo s;
        requireResult(rtapi::uploadObjectToMegaBuffer(object, s));
        py::dict d;
        d["ready"] = s.ready;
        d["mdi_count_supported"] = s.mdi_count_supported;
        d["live_draw_enabled"] = s.live_draw_enabled;
        d["pool_budget_mb"] = s.pool_budget_mb;
        d["used_vram_mb"] = s.used_vram_mb;
        d["resident_meshes"] = s.resident_meshes;
        d["resident_meshlets"] = s.resident_meshlets;
        d["visible_meshlets"] = s.visible_meshlets;
        return d;
    }, py::arg("object"), "Upload a flat mesh DAG into the fixed-VRAM Meshlet Mega-Buffer.");

    viewport.def("set_mega_buffer_live", [](bool enabled) {
        rtapi::MegaBufferStatsInfo s;
        requireResult(rtapi::setMegaBufferLive(enabled, s));
        py::dict d;
        d["ready"] = s.ready;
        d["live_draw_enabled"] = s.live_draw_enabled;
        d["live_draw_active"] = s.live_draw_active;
        d["resident_meshes"] = s.resident_meshes;
        d["resident_meshlets"] = s.resident_meshlets;
        d["legacy_meshes_skipped"] = s.legacy_meshes_skipped;
        return d;
    }, py::arg("enabled"), "Enable/disable live MDI rendering from the Meshlet Mega-Buffer.");

    viewport.def("mega_buffer_sync_scene",
                 [](uint32_t min_triangles, uint32_t max_meshes, bool enable_live) {
        uint32_t uploaded = 0u;
        rtapi::MegaBufferStatsInfo s;
        requireResult(rtapi::syncSceneToMegaBuffer(min_triangles, max_meshes, enable_live, uploaded, s));
        py::dict d;
        d["uploaded_meshes"] = uploaded;
        d["ready"] = s.ready;
        d["live_draw_enabled"] = s.live_draw_enabled;
        d["used_vram_mb"] = s.used_vram_mb;
        d["resident_meshes"] = s.resident_meshes;
        d["resident_meshlets"] = s.resident_meshlets;
        return d;
    }, py::arg("min_triangles") = 2000u, py::arg("max_meshes") = 64u, py::arg("enable_live") = true,
       "Batch-upload eligible opaque static flat meshes into the Meshlet Mega-Buffer.");

    viewport.def("texture_streaming_status", []() {
        rtapi::TextureStreamingStatusInfo s;
        requireResult(rtapi::getTextureStreamingStatus(s));
        py::dict d;
        d["enabled"] = s.enabled;
        d["vram_budget_mb"] = s.vram_budget_mb;
        d["base_mip_size"] = s.base_mip_size;
        d["total_textures"] = s.total_textures;
        d["full_res_textures"] = s.full_res_textures;
        d["base_mip_textures"] = s.base_mip_textures;
        d["pinned_textures"] = s.pinned_textures;
        d["resident_vram_mb"] = s.resident_vram_mb;
        d["full_vram_mb"] = s.full_vram_mb;
        d["base_only_vram_mb"] = s.base_only_vram_mb;
        d["saved_vram_mb"] = s.saved_vram_mb;
        d["promotions"] = s.promotions;
        d["demotions"] = s.demotions;
        d["pending_promotions"] = s.pending_promotions;
        py::dict pool;
        pool["capacity"] = s.impact_pool_capacity;
        pool["budget_mb"] = s.impact_pool_budget_mb;
        pool["active_slots"] = s.impact_pool_active;
        pool["pinned_slots"] = s.impact_pool_pinned;
        pool["recycled_count"] = s.impact_pool_recycled;
        pool["total_hits"] = s.impact_pool_hits;
        pool["estimated_vram_mb"] = s.impact_pool_vram_mb;
        pool["lru_recycle"] = s.impact_pool_lru_recycle;
        pool["registered_slots"] = s.impact_pool_registered;
        pool["frozen_slots"] = s.impact_pool_frozen;
        pool["pending_hits"] = s.impact_pool_pending_hits;
        pool["restored_count"] = s.impact_pool_restored;
        pool["deferred_count"] = s.impact_pool_deferred;
        d["impact_paint_pool"] = pool;
        return d;
    }, "Return Faz 4A texture mip streaming and impact paint pool telemetry.");

    viewport.def("configure_texture_streaming",
                 [](std::optional<bool> enabled,
                    std::optional<uint32_t> vram_budget_mb,
                    std::optional<uint32_t> base_mip_size,
                    std::optional<uint32_t> impact_pool_capacity,
                    std::optional<bool> impact_pool_lru_recycle,
                    std::optional<uint32_t> impact_pool_budget_mb) {
        rtapi::TextureStreamingConfigPatch patch;
        patch.enabled = enabled;
        patch.vram_budget_mb = vram_budget_mb;
        patch.base_mip_size = base_mip_size;
        patch.impact_pool_capacity = impact_pool_capacity;
        patch.impact_pool_budget_mb = impact_pool_budget_mb;
        patch.impact_pool_lru_recycle = impact_pool_lru_recycle;
        rtapi::TextureStreamingStatusInfo s;
        requireResult(rtapi::configureTextureStreaming(patch, s));
        py::dict d;
        d["enabled"] = s.enabled;
        d["vram_budget_mb"] = s.vram_budget_mb;
        d["base_mip_size"] = s.base_mip_size;
        d["resident_vram_mb"] = s.resident_vram_mb;
        d["full_vram_mb"] = s.full_vram_mb;
        d["saved_vram_mb"] = s.saved_vram_mb;
        d["demotions"] = s.demotions;
        d["promotions"] = s.promotions;
        d["impact_pool_capacity"] = s.impact_pool_capacity;
        d["impact_pool_budget_mb"] = s.impact_pool_budget_mb;
        d["impact_pool_active"] = s.impact_pool_active;
        d["impact_pool_registered"] = s.impact_pool_registered;
        d["impact_pool_frozen"] = s.impact_pool_frozen;
        d["impact_pool_pending_hits"] = s.impact_pool_pending_hits;
        return d;
    }, py::arg("enabled") = py::none(), py::arg("vram_budget_mb") = py::none(),
       py::arg("base_mip_size") = py::none(), py::arg("impact_pool_capacity") = py::none(),
       py::arg("impact_pool_lru_recycle") = py::none(),
       py::arg("impact_pool_budget_mb") = py::none(),
       "Configure Faz 4A texture mip streaming and impact paint LRU pool.");

    viewport.def("vis_buffer_stats", []() {
        rtapi::VisBufferStatsInfo s;
        requireResult(rtapi::getVisBufferStats(s));
        py::dict d;
        d["ready"] = s.ready;
        d["active"] = s.active;
        d["mode"] = s.mode;
        d["width"] = s.width;
        d["height"] = s.height;
        d["pixels_shaded"] = s.pixels_shaded;
        d["lod0_pixels"] = s.lod0_pixels;
        d["lod1_pixels"] = s.lod1_pixels;
        d["lod2_plus_pixels"] = s.lod2_plus_pixels;
        d["coverage_pct"] = s.coverage_pct;
        return d;
    }, "Return Faz 4B 64-bit Visibility Buffer status and telemetry.");

    viewport.def("set_vis_buffer", [](const std::string& mode) {
        rtapi::VisBufferStatsInfo s;
        requireResult(rtapi::setVisBufferMode(mode, s));
        py::dict d;
        d["ready"] = s.ready;
        d["active"] = s.active;
        d["mode"] = s.mode;
        d["pixels_shaded"] = s.pixels_shaded;
        d["coverage_pct"] = s.coverage_pct;
        return d;
    }, py::arg("mode") = "shaded",
       "Set Faz 4B Visibility Buffer mode (off|shaded|meshlets|triangles|lod).");

    viewport.def("low_power_compat", []() {
        rtapi::LowPowerCompatInfo s;
        requireResult(rtapi::getLowPowerCompatStatus(s));
        py::dict d;
        d["mode"] = s.mode;
        d["low_power_gpu"] = s.low_power_gpu;
        d["max_push_constants"] = s.max_push_constants;
        d["compat_active"] = s.compat_active;
        d["hiz_min_instances"] = s.hiz_min_instances;
        d["hiz_skipped_last_frame"] = s.hiz_skipped_last_frame;
        return d;
    }, "Return legacy/low-power GPU compatibility gate and small-scene Hi-Z status.");

    viewport.def("set_low_power_compat",
                 [](std::optional<std::string> mode, std::optional<uint32_t> hiz_min_instances) {
        rtapi::LowPowerCompatInfo s;
        requireResult(rtapi::setLowPowerCompat(mode, hiz_min_instances, s));
        py::dict d;
        d["mode"] = s.mode;
        d["low_power_gpu"] = s.low_power_gpu;
        d["max_push_constants"] = s.max_push_constants;
        d["compat_active"] = s.compat_active;
        d["hiz_min_instances"] = s.hiz_min_instances;
        d["hiz_skipped_last_frame"] = s.hiz_skipped_last_frame;
        return d;
    }, py::arg("mode") = py::none(), py::arg("hiz_min_instances") = py::none(),
       "Configure legacy/low-power GPU compatibility gate (auto|off|force) and Hi-Z min instances.");
}

} // namespace rtpy
