#include "RtIpcRayFusion.h"
#include "RtIpcScreenGi.h"
#include "RtIpcReflection.h"
#include "Api/RtApiResult.h"
#include "Api/RtApiRayFusion.h"
#include "Api/RtApiPresentationTier.h"
#include "Backend/PreviewBakeCounters.h"
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace {
nlohmann::json rasterControlsJson(rtapi::RasterControls settings) {
    return {{"gpu_timing", settings.gpu_timing}, {"diagnostics", settings.diagnostics},
            {"bands", settings.bands}};
}

bool requireBool(const nlohmann::json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_boolean())
        throw std::invalid_argument(std::string("required boolean parameter: ") + key);
    return params[key].get<bool>();
}
}

bool dispatchRayFusionIpc(const std::string& method, const nlohmann::json& params,
                         const RtIpcTemplateEnqueue& enqueue, nlohmann::json& result) {
    using json = nlohmann::json;
    if (method == "viewport.get_presentation_status") {
        result = enqueue([](UIContext&) {
            json status;
            const auto response = rtapi::getPresentationStatus(status);
            return response.ok ? status : json{{"__error", response.error}};
        });
        return true;
    }
    if (method == "viewport.set_presentation_tier") {
        const auto tier = params.at("tier").get<std::string>();
        result = enqueue([tier](UIContext&) {
            json status;
            const auto response = rtapi::setPresentationTier(tier, status);
            return response.ok ? status : json{{"__error", response.error}};
        });
        return true;
    }
    if (method == "viewport.set_skinned_as_policy") {
        // Partial: omitted keys keep their value. Unknown keys and wrong types
        // are rejected here, before any get<>() (a bad type would abort()).
        for (const auto& item : params.items())
            if (item.key() != "min_screen_px" && item.key() != "max_defer_frames")
                throw std::invalid_argument("unknown parameter: " + item.key());
        std::optional<double> minScreenPx;
        std::optional<int64_t> maxDeferFrames;
        if (params.contains("min_screen_px")) {
            if (!params["min_screen_px"].is_number())
                throw std::invalid_argument("min_screen_px must be a number");
            minScreenPx = params["min_screen_px"].get<double>();
        }
        if (params.contains("max_defer_frames")) {
            if (!params["max_defer_frames"].is_number_integer())
                throw std::invalid_argument("max_defer_frames must be an integer");
            maxDeferFrames = params["max_defer_frames"].get<int64_t>();
        }
        result = enqueue([minScreenPx, maxDeferFrames](UIContext&) {
            json status;
            const auto response = rtapi::setSkinnedAsPolicy(minScreenPx, maxDeferFrames, status);
            return response.ok ? status : json{{"__error", response.error}};
        });
        return true;
    }
    if (dispatchScreenGiIpc(method,params,enqueue,result)) return true;
    if (dispatchReflectionIpc(method,params,enqueue,result)) return true;
    if (method == "rayfusion.set_probe_overlay") {
        if (params.size() != 1) throw std::invalid_argument("requires only boolean 'enabled'");
        const bool enabled = requireBool(params, "enabled");
        result = enqueue([enabled](UIContext&) {
            const bool applied = rtapi::setRayFusionProbeOverlay(enabled);
            const auto p = rtapi::rayFusionProbeFieldStatus();
            return json{{"applied", applied}, {"requested", p.overlay_requested},
                {"ready", p.overlay_ready}, {"reason", p.overlay_reason}};
        });
        return true;
    }
    if (method == "rayfusion.set_probe_follow_camera") {
        if (params.size() != 1) throw std::invalid_argument("requires only boolean 'enabled'");
        const bool enabled = requireBool(params, "enabled");
        result = enqueue([enabled](UIContext&) {
            const bool applied = rtapi::setRayFusionProbeFollowCamera(enabled);
            return json{{"applied", applied}, {"enabled", rtapi::rayFusionProbeFieldStatus().follow_camera}};
        });
        return true;
    }
    if (method == "rayfusion.set_probe_grid") {
        // Partial by design: a caller moving the window must not have to restate
        // its shape. Unknown keys are still rejected -- a typo that is silently
        // ignored reads as "the grid did not move", which is the same symptom
        // as the field being broken.
        for (const auto& item : params.items())
            if (item.key() != "counts" && item.key() != "spacing" &&
                item.key() != "minimum" && item.key() != "center" &&
                item.key() != "auto_fit")
                throw std::invalid_argument("unknown parameter: " + item.key());
        RayFusion::GridRequest request;
        // is_number(), not is_number_float(): JSON 3 and 3.0 are the same
        // spacing, and rejecting the whole number sends the caller hunting for
        // a syntax problem that does not exist.
        if (params.contains("spacing")) {
            if (!params["spacing"].is_number())
                throw std::invalid_argument("'spacing' must be a number in world units");
            request.hasSpacing = true;
            request.spacing = params["spacing"].get<float>();
        }
        if (params.contains("counts")) {
            const auto& counts = params["counts"];
            if (!counts.is_array() || counts.size() != 3)
                throw std::invalid_argument("'counts' must be three cell counts [x,y,z]");
            for (size_t axis = 0; axis < 3; ++axis) {
                if (!counts[axis].is_number_unsigned())
                    throw std::invalid_argument("'counts' entries must be positive integers");
                request.counts[axis] = counts[axis].get<uint32_t>();
            }
            request.hasCounts = true;
        }
        if (params.contains("minimum")) {
            const auto& minimum = params["minimum"];
            if (!minimum.is_array() || minimum.size() != 3)
                throw std::invalid_argument("'minimum' must be three cell indices [x,y,z]");
            for (size_t axis = 0; axis < 3; ++axis) {
                if (!minimum[axis].is_number_integer())
                    throw std::invalid_argument("'minimum' entries are CELLS, so integers");
                request.minimum[axis] = minimum[axis].get<int32_t>();
            }
            request.hasMinimum = true;
        }
        if (params.contains("center")) {
            const auto& center = params["center"];
            if (!center.is_array() || center.size() != 3)
                throw std::invalid_argument("'center' must be three world coordinates [x,y,z]");
            for (size_t axis = 0; axis < 3; ++axis) {
                if (!center[axis].is_number())
                    throw std::invalid_argument("'center' entries must be numbers");
                request.center[axis] = center[axis].get<float>();
            }
            request.hasCenter = true;
        }
        if (params.contains("auto_fit")) {
            if (!params["auto_fit"].is_boolean())
                throw std::invalid_argument("'auto_fit' must be a boolean");
            request.hasAutoFit = true;
            request.autoFit = params["auto_fit"].get<bool>();
        }
        if (!request.hasCounts && !request.hasSpacing && !request.hasMinimum &&
            !request.hasCenter && !request.hasAutoFit)
            throw std::invalid_argument(
                "send at least one of 'counts', 'spacing', 'minimum', 'center' or 'auto_fit'");
        result = enqueue([request](UIContext&) {
            std::string error;
            const bool applied = rtapi::setRayFusionProbeGrid(request, error);
            const auto p = rtapi::rayFusionProbeFieldStatus();
            // The reported window is the APPLIED one, and it is still the OLD
            // one until a viewport frame services the field. Read it back after
            // a frame, exactly as with the producer and bounce toggles.
            return json{{"applied", applied}, {"error", error},
                {"counts", {p.counts[0], p.counts[1], p.counts[2]}},
                {"minimum", {p.minimum[0], p.minimum[1], p.minimum[2]}},
                {"minimum_cell", {p.minimum[0], p.minimum[1], p.minimum[2]}},
                {"minimum_world", {p.minimum_world[0], p.minimum_world[1], p.minimum_world[2]}},
                {"spacing", p.spacing}, {"max_slots", p.max_slots},
                {"follow_camera", p.follow_camera}};
        });
        return true;
    }
    if (method == "rayfusion.core_status") {
        if (!params.empty()) throw std::invalid_argument("rayfusion.core_status takes no parameters");
        result = enqueue([](UIContext&) {
            const auto s = rtapi::rayFusionCoreStatus();
            return json{{"stage", s.stage}, {"core_available", s.core_available},
                {"renderer_available", s.renderer_available}, {"gi_active", s.gi_active},
                {"inactive_reason", s.inactive_reason}, {"quality", s.quality},
                {"probe_abi_version", s.probe_abi_version},
                {"directional_texels_per_probe", s.directional_texels_per_probe},
                {"payload_bytes_per_probe", s.payload_bytes_per_probe},
                {"planned_rays_per_probe", s.planned_rays_per_probe},
                {"planned_probes_per_update", s.planned_probes_per_update},
                {"planned_rays_per_update", s.planned_rays_per_update}};
        });
        return true;
    }
    if (method == "rayfusion.bake_counters") {
        if (!params.empty()) throw std::invalid_argument("rayfusion.bake_counters takes no parameters");
        // Plain atomics, no UI-thread hop needed; still enqueued so the numbers
        // are read between frames, not mid-frame.
        result = enqueue([](UIContext&) {
            auto& c = Backend::previewBakeCounters();
            return json{{"sky_captures", c.sky_captures.load()},
                {"ibl_regenerations", c.ibl_regenerations.load()},
                {"probe_source_changes", c.probe_source_changes.load()},
                {"probe_invalidations", c.probe_invalidations.load()},
                {"probe_reconfigures", c.probe_reconfigures.load()},
                {"probe_soft_refreshes", c.probe_soft_refreshes.load()},
                {"probe_light_changes", c.probe_light_changes.load()},
                {"probe_light_marked", c.probe_light_marked.load()},
                {"trace_deferred", c.trace_deferred.load()},
                {"cause_sky", c.cause_sky.load()},
                {"cause_geometry", c.cause_geometry.load()},
                {"cause_instances", c.cause_instances.load()},
                {"cause_bounce", c.cause_bounce.load()},
                {"cause_bounce_hits", c.cause_bounce_hits.load()},
                {"cause_bounce_materials", c.cause_bounce_materials.load()},
                {"cause_bounce_lights", c.cause_bounce_lights.load()},
                {"cause_bounce_emissives", c.cause_bounce_emissives.load()},
                {"cause_bounce_sun", c.cause_bounce_sun.load()},
                {"cause_producer_switch", c.cause_producer_switch.load()},
                {"last_traced", c.last_traced.load()}};
        });
        return true;
    }
    if (method == "rayfusion.raster_controls") {
        if (!params.empty()) {
            throw std::invalid_argument("rayfusion.raster_controls takes no parameters");
        }
        result = enqueue([](UIContext&) {
            return rasterControlsJson(rtapi::rasterControls());
        });
        return true;
    }
    if (method == "rayfusion.set_raster_controls") {
        const bool timing = requireBool(params, "gpu_timing");
        const bool diagnostics = requireBool(params, "diagnostics");
        const bool bands = requireBool(params, "bands");
        if (params.size() != 3) {
            throw std::invalid_argument("expected only gpu_timing, diagnostics and bands");
        }
        result = enqueue([=](UIContext&) {
            return rasterControlsJson(rtapi::setRasterControls({timing, diagnostics, bands}));
        });
        return true;
    }
    if (method == "rayfusion.scene_as") {
        if (!params.empty()) throw std::invalid_argument("rayfusion.scene_as takes no parameters");
        result = enqueue([](UIContext&) {
            const auto a = rtapi::rayFusionSceneASStatus();
            return json{{"hardware_rt", a.hardware_rt}, {"ready", a.ready},
                {"blas_count", a.blas_count}, {"instance_count", a.instance_count},
                {"instances_skipped", a.instances_skipped},
                {"instances_dropped_cap", a.instances_dropped_cap},
                {"groups_dropped_cap", a.groups_dropped_cap},
                {"meshes_skipped", a.meshes_skipped},
                {"as_bytes", a.as_bytes}, {"last_build_ms", a.last_build_ms},
                {"builds", a.builds},
                {"built_geometry_generation", a.built_geometry_generation},
                {"geometry_signature", a.geometry_signature},
                {"instance_signature", a.instance_signature},
                {"signature_ms", a.signature_ms},
                {"tlas_only_refreshes", a.tlas_only_refreshes},
                {"tlas_recorded_refreshes", a.tlas_recorded_refreshes},
                {"tlas_sync_rebuilds", a.tlas_sync_rebuilds},
                {"shadow_source_instances", a.shadow_source_instances},
                {"shadow_selected_instances", a.shadow_selected_instances},
                {"shadow_excluded_instances", a.shadow_excluded_instances},
                {"shadow_fallback_instances", a.shadow_fallback_instances},
                {"shadow_receiver_radius", a.shadow_receiver_radius},
                {"shadow_receiver_regions", a.shadow_receiver_regions},
                {"shadow_receiver_samples", a.shadow_receiver_samples},
                {"shadow_overflow_samples", a.shadow_overflow_samples},
                {"tlas_patched_instances", a.tlas_patched_instances},
                {"tlas_reused_instances", a.tlas_reused_instances},
                {"scatter_band_triangles_skipped", a.scatter_band_triangles_skipped},
                {"scatter_bands_skipped", a.scatter_bands_skipped},
                {"scatter_lod1_instances", a.scatter_lod1_instances},
                {"scatter_lod2_instances", a.scatter_lod2_instances},
                {"shadow_wind_instances", a.shadow_wind_instances},
                {"shadow_lod1_instances", a.shadow_lod1_instances},
                {"shadow_private_bytes", a.shadow_private_bytes},
                {"shadow_triangles_saved", a.shadow_triangles_saved},
                {"shadow_group_width", a.shadow_group_width},
                {"shadow_extra_instances", a.shadow_extra_instances},
                {"shadow_grouped_instances", a.shadow_grouped_instances},
                {"shadow_group_box_pairs", a.shadow_group_box_pairs},
                {"shadow_group_box_overlaps", a.shadow_group_box_overlaps},
                {"shadow_blas_bytes", a.shadow_blas_bytes},
                {"shadow_blas_builds", a.shadow_blas_builds},
                {"shadow_blas_failures", a.shadow_blas_failures},
                {"shadow_group_publications", a.shadow_group_publications},
                {"shadow_group_pending", a.shadow_group_pending},
                {"shadow_transfer_mode", a.shadow_transfer_mode},
                {"shadow_plan_reserved_bytes", a.shadow_plan_reserved_bytes},
                {"instances_hidden", a.instances_hidden},
                {"blas_indexed", a.blas_indexed},
                {"blas_flat", a.blas_flat},
                // blas_skinned says the refit is POSSIBLE; skin_refits says it
                // is HAPPENING. An animated scene must show skin_refits climb
                // while the timeline plays; stuck at 0 with blas_skinned > 0 is
                // the frozen-shadow bug back. WRITE-THEN-MEASURE: put a frame
                // between stepping the timeline and reading this.
                {"blas_skinned", a.blas_skinned},
                {"skin_refits", a.skin_refits},
                {"skin_refit_failures", a.skin_refit_failures},
                {"last_skin_refit_ms", a.last_skin_refit_ms},
                // Read the PARTS, not the total: drain is the GPU still owing a
                // frame, blas is one submit + fence around the refits, tlas is a
                // full top-level rebuild that drains again. Different fixes.
                {"last_skin_drain_ms", a.last_skin_drain_ms},
                {"last_skin_blas_ms", a.last_skin_blas_ms},
                {"last_skin_tlas_ms", a.last_skin_tlas_ms},
                {"yielded", a.yielded}, {"yields", a.yields},
                {"vram_measured", a.vram_measured},
                {"vram_usage_bytes", a.vram_usage_bytes},
                {"vram_budget_bytes", a.vram_budget_bytes},
                {"inactive_reason", a.inactive_reason}};
        });
        return true;
    }
    if (method == "rayfusion.probe_field") {
        if (!params.empty()) throw std::invalid_argument("rayfusion.probe_field takes no parameters");
        result = enqueue([](UIContext&) {
            const auto p = rtapi::rayFusionProbeFieldStatus();
            return json{{"overlay_requested", p.overlay_requested}, {"overlay_ready", p.overlay_ready},
                {"overlay_markers", p.overlay_markers}, {"overlay_reason", p.overlay_reason},
                {"follow_camera", p.follow_camera},
                {"supported", p.supported}, {"configured", p.configured},
                {"uploaded", p.uploaded}, {"bound", p.bound},
                {"producer", p.producer},
                {"bounce_requested", p.bounce.requested}, {"bounce_ready", p.bounce.ready},
                {"bounce_active", p.bounce.active}, {"bounce_reason", p.bounce.reason},
                {"shadow_fill", rtapi::rayFusionProbeShadowFill()},
                {"bounce_signature", p.bounce.signature},
                {"bounce_instances", p.bounce.instances}, {"bounce_materials", p.bounce.materials},
                {"bounce_lights", p.bounce.lights},
                {"bounce_supported_materials", p.bounce.supportedMaterials},
                {"bounce_unsupported_materials", p.bounce.unsupportedMaterials},
                {"bounce_rejected_textured", p.bounce.rejectedTextured},
                {"bounce_rejected_transparent", p.bounce.rejectedTransparent},
                {"bounce_rejected_layered", p.bounce.rejectedLayered},
                {"bounce_rejected_flagged", p.bounce.rejectedFlagged},
                {"bounce_rejected_flag_bits", p.bounce.rejectedFlagBits},
                {"bounce_unsupported_lights", p.bounce.unsupportedLights},
                {"bounce_hits", p.bounce.hits},
                {"bounce_shaded_hits", p.bounce.shadedHits},
                // ★★★★★ Elenme sebepleri. `bounce_shaded_hits == 0` tek basina
                //   "bounce goruntuyu degistirmedi" der ama NEDEN'i soylemez ve
                //   bes ayri yol ayni sifiri uretir. Bunlarin toplami +
                //   shaded_hits == hits olmali.
                {"bounce_backface_shaded", p.bounce.backFaceShaded},
                {"bounce_skipped_disabled", p.bounce.skippedBounceDisabled},
                {"bounce_rejected_unresolved", p.bounce.rejectedUnresolved},
                {"bounce_rejected_unsupported_hit", p.bounce.rejectedUnsupported},
                {"bounce_rejected_degenerate", p.bounce.rejectedDegenerate},
                // ★★★ Emissive NEE olcusu. `emissive_triangles` kac ucgenin ISIK
                //   olarak orneklenebilir oldugunu soyler; digerleri KLOZU
                //   adlandirir. Tek bir "yok" sayisi, emissive bir arazinin cap
                //   yuzunden mi, welded mesh oldugu icin mi, yoksa transparan
                //   oldugu icin mi disarida kaldigini asla soyleyemez.
                {"emissive_triangles", p.bounce.emissiveTriangles},
                {"emissive_dropped", p.bounce.emissiveDropped},
                {"emissive_skipped_indexed", p.bounce.emissiveSkippedIndexed},
                {"emissive_rejected_transparent", p.bounce.emissiveRejectedTransparent},
                {"emissive_area", p.bounce.emissiveArea},
                {"bounce_alpha_tested", p.bounce.alphaTested},
                {"bounce_alpha_occluded", p.bounce.alphaOccluded},
                // CPU cost of rebuilding the hit/material/light tables, EVERY
                // raster frame. Read it next to scene_as signature_ms: together
                // they are what RayFusion spends before a single ray is cast.
                {"bounce_prepare_ms", p.bounce.prepareMs},
                // Toplamin FAZLARI: hangi fazin kapiya ihtiyaci oldugu
                // tahminle degil olcuyle secilsin.
                {"bounce_prepare_instances_ms", p.bounce.prepareInstancesMs},
                {"bounce_prepare_emissive_ms", p.bounce.prepareEmissiveMs},
                {"bounce_prepare_materials_ms", p.bounce.prepareMaterialsMs},
                {"bounce_prepare_upload_ms", p.bounce.prepareUploadMs},
                {"bounce_upload_skipped", p.bounce.uploadSkipped},
                {"bounce_emissive_cached", p.bounce.emissiveCached},
                {"producer_traced_requested", p.producer_traced_requested},
                {"producer_reason", p.producer_reason},
                {"hit_fraction", p.hit_fraction},
                {"rejected_inside", p.rejected_inside},
                {"auto_fit", p.auto_fit},
                {"auto_fit_mode", p.auto_fit_mode},
                {"auto_fit_reason", p.auto_fit_reason},
                {"backface_enclosed", p.backface_enclosed},
                {"mean_hit_distance", p.mean_hit_distance},
                {"trace_ms", p.trace_ms},
                {"traced_publishes", p.traced_publishes},
                {"budget_preset", p.budget_preset},
                {"producer_signature", p.producer_signature},
                {"total", p.total}, {"valid", p.valid}, {"pending", p.pending},
                {"in_flight", p.in_flight}, {"accepted", p.accepted},
                {"rejected", p.rejected},
                {"counts", {p.counts[0], p.counts[1], p.counts[2]}},
                {"minimum", {p.minimum[0], p.minimum[1], p.minimum[2]}},
                {"minimum_cell", {p.minimum[0], p.minimum[1], p.minimum[2]}},
                {"minimum_world", {p.minimum_world[0], p.minimum_world[1], p.minimum_world[2]}},
                {"spacing", p.spacing}, {"max_slots", p.max_slots},
                {"cascade_request", p.cascade_request},
                {"cascade_count", p.cascade_count},
                {"cascade_reason", p.cascade_reason},
                {"batch_probes", p.batch_probes},
                {"cascades", [&p] {
                    json rows = json::array();
                    for (const auto& c : p.cascades)
                        rows.push_back({{"index", c.index}, {"spacing", c.spacing},
                            {"counts", {c.counts[0], c.counts[1], c.counts[2]}},
                            {"extent_m", {c.extent_m[0], c.extent_m[1], c.extent_m[2]}},
                            {"valid", c.valid}, {"total", c.total}, {"pending", c.pending},
                            {"fill_seconds", c.fill_seconds}, {"filling", c.filling}});
                    return rows;
                }()}};
        });
        return true;
    }
    if (method == "rayfusion.set_probe_bounce") {
        if (params.size() != 1)
            throw std::invalid_argument("rayfusion.set_probe_bounce requires only boolean 'enabled'");
        const bool enabled = requireBool(params, "enabled");
        result = enqueue([enabled](UIContext&) {
            const bool applied = rtapi::setRayFusionProbeBounce(enabled);
            const auto p = rtapi::rayFusionProbeFieldStatus();
            return json{{"applied", applied}, {"requested", p.bounce.requested},
                {"active", p.bounce.active}, {"reason", p.bounce.reason}};
        });
        return true;
    }
    if (method == "rayfusion.set_probe_shadow_fill") {
        if (params.size() != 1 || !params.contains("fill") || !params["fill"].is_number())
            throw std::invalid_argument("rayfusion.set_probe_shadow_fill requires only number 'fill' (0..1)");
        const float fill = params["fill"].get<float>();
        if (!(fill >= 0.0f && fill <= 1.0f))
            throw std::invalid_argument("'fill' must be between 0 and 1");
        result = enqueue([fill](UIContext&) {
            const bool applied = rtapi::setRayFusionProbeShadowFill(fill);
            return json{{"applied", applied}, {"shadow_fill", rtapi::rayFusionProbeShadowFill()}};
        });
        return true;
    }
    if (method == "rayfusion.set_probe_cascades") {
        if (params.size() != 1 || !params.contains("count") || !params["count"].is_number_integer())
            throw std::invalid_argument(
                "rayfusion.set_probe_cascades requires only integer 'count' (0 = auto, 1..3)");
        const int64_t count = params["count"].get<int64_t>();
        if (count < 0 || count > 3)
            throw std::invalid_argument("'count' must be 0 (auto) or 1..3");
        result = enqueue([count](UIContext&) {
            const bool applied = rtapi::setRayFusionProbeCascades(static_cast<int>(count));
            const auto p = rtapi::rayFusionProbeFieldStatus();
            // cascade_count is what ran in the last frame, not the new request.
            return json{{"applied", applied}, {"cascade_request", p.cascade_request},
                {"cascade_count", p.cascade_count}, {"cascade_reason", p.cascade_reason}};
        });
        return true;
    }
    if (method == "rayfusion.set_probe_producer") {
        if (!params.contains("traced") || !params["traced"].is_boolean())
            throw std::invalid_argument("rayfusion.set_probe_producer needs boolean 'traced'");
        const bool traced = params["traced"].get<bool>();
        result = enqueue([traced](UIContext&) {
            const bool applied = rtapi::setRayFusionProbeProducer(traced);
            const auto p = rtapi::rayFusionProbeFieldStatus();
            // Report what the field ACTUALLY runs after the change, not the
            // request that was just made: this method exists to measure a
            // producer swap, and echoing the input would measure nothing.
            return json{{"applied", applied}, {"requested_traced", traced},
                {"producer", p.producer}, {"producer_reason", p.producer_reason}};
        });
        return true;
    }
    if (method == "rayfusion.validate_core") {
        if (!params.empty()) throw std::invalid_argument("rayfusion.validate_core takes no parameters");
        result = enqueue([](UIContext&) {
            const auto r = rtapi::validateRayFusionCore();
            json checks = json::array();
            for (const auto& c : r.checks)
                checks.push_back({{"name", c.name}, {"passed", c.passed}, {"detail", c.detail}});
            return json{{"passed", r.passed}, {"gpu_tested", r.gpu_tested}, {"checks", checks}};
        });
        return true;
    }
    return false;
}
