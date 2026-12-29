#include "RayFusion/ProbeCascade.h"
#include "RayFusion/ProbeSettings.h"
#include "RayFusion/RasterQualityState.h"
#include "ProjectManager.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiScreenGi.h"
#include "Api/RtApiRayFusion.h"
#include "Viewport/RasterControls.h"
#include "Backend/IBackend.h"
#include "RayFusion/ProbeField.h"
#include "RayFusion/ShadowDiagnostics.h"
#include <exception>
#include <functional>

namespace rtapi {
void forEachViewportBackend(const std::function<void(Backend::IBackend&)>& fn);

RasterControls rasterControls() {
    namespace rc = Backend::RasterControls;
    const auto flags = rc::read();
    return {(flags & rc::timing) != 0, (flags & rc::diagnostics) != 0,
            (flags & rc::bands) != 0};
}

RasterControls setRasterControls(RasterControls settings) {
    namespace rc = Backend::RasterControls;
    const uint32_t next = (settings.gpu_timing ? rc::timing : 0u) |
                          (settings.diagnostics ? rc::diagnostics : 0u) |
                          (settings.bands ? rc::bands : 0u);
    if (rc::requested.exchange(next, std::memory_order_relaxed) != next) {
        forEachViewportBackend([](Backend::IBackend& backend) {
            backend.resetRasterStageTimings();
        });
    }
    return settings;
}


// ★★★★★ RAYFUSION SETTER'LARI VIEWPORT'U BACKEND ICINDE DIRTY EDER, burada
//   DEGIL. Bu dosyada bir kez `g_ctx->start_render = true` yazan bir yardimci
//   vardi ve OLCULDU ki hicbir sey yapmiyor: o bayrak yol izleyiciyi surer,
//   raster viewport'un kapisi ise `needsViewportRender()` ve orasi yalnizca
//   `m_interactiveViewport.dirty` / `pump` bakar.
//
// ★★★★ Belirtisi bir no-op'tan beterdi: `set_probe_bounce` "applied: True,
//   requested: True" donuyor, `traced_publishes` 1201'de duruyor ve
//   `bounce_active` False kaliyordu. Yani duzeltme UYGULANMIS GORUNUYOR,
//   olcum ise eski kareyi okuyordu.
//
// ★★★ Yanlis kol BIRAKILMADI, SOKULDU. Iki farkli "yeniden ciz" kavramini
//   ayni isimle yan yana yasatmak, bu depoda tekrar tekrar sessiz arizaya
//   dondu: dogru olani eklenince yanlis olani zararsiz gorunur ve bir
//   sonraki setter yine ona baglanir.

RayFusionProbeFieldInfo rayFusionProbeFieldStatus() {
    RayFusionProbeFieldInfo out;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (!backend.getRayFusionProbeStatus(probe)) return;
        // First backend that actually owns a field wins. Merging two fields
        // would report a grid that neither of them has.
        if (out.configured || !probe.supported) return;
        out.supported = probe.supported;
        out.overlay_requested = probe.overlay_requested;
        out.overlay_ready = probe.overlay_ready;
        out.overlay_markers = probe.overlay_markers;
        out.overlay_reason = probe.overlay_reason;
        out.follow_camera = probe.follow_camera;
        out.bounce = probe.bounce;
        out.configured = probe.configured;
        out.uploaded = probe.uploaded;
        out.bound = probe.bound;
        out.producer = probe.producer;
        out.producer_traced_requested = probe.producer_traced_requested;
        out.producer_reason = probe.producer_reason;
        out.hit_fraction = probe.hit_fraction;
        out.rejected_inside = probe.rejected_inside;
        out.auto_fit = probe.auto_fit;
        out.auto_fit_mode = probe.auto_fit_mode;
        out.auto_fit_reason = probe.auto_fit_reason;
        out.backface_enclosed = probe.backface_enclosed;
        out.mean_hit_distance = probe.mean_hit_distance;
        out.trace_ms = probe.trace_ms;
        out.traced_publishes = probe.traced_publishes;
        out.budget_preset = probe.budget_preset;
        out.producer_signature = probe.producer_signature;
        out.total = probe.total;
        out.valid = probe.valid;
        out.pending = probe.pending;
        out.in_flight = probe.in_flight;
        out.accepted = probe.accepted;
        out.rejected = probe.rejected;
        for (int i = 0; i < 3; ++i) {
            out.counts[i] = probe.counts[i];
            out.minimum[i] = probe.minimum[i];
            out.minimum_world[i] = double(probe.minimum[i]) * double(probe.spacing);
        }
        out.spacing = probe.spacing;
        out.max_slots = probe.max_slots;
    });
    out.cascade_request = RayFusion::probeCascadeRequest().load();
    if (out.configured) {
        const auto status = RayFusion::probeCascadeStatus();
        out.cascade_count = status.active;
        out.cascade_reason = status.reason;
        out.batch_probes = status.batchProbes;
        for (const auto& c : status.cascades) {
            RayFusionProbeFieldInfo::Cascade row;
            row.index = c.index;
            row.spacing = c.spacing;
            for (int i = 0; i < 3; ++i) {
                row.counts[i] = c.counts[i];
                row.extent_m[i] = c.extentM[i];
            }
            row.valid = c.valid;
            row.total = c.total;
            row.pending = c.pending;
            row.fill_seconds = c.fillSeconds;
            row.filling = c.filling;
            out.cascades.push_back(row);
        }
    }
    return out;
}

RayFusionSceneASInfo rayFusionSceneASStatus() {
    RayFusionSceneASInfo out;
    bool found = false;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionSceneASStatus as{};
        const bool answered = backend.getRayFusionSceneASStatus(as);
        // hardware_rt is a device fact, so take it from any backend that knows.
        // A backend that has never been asked to build reports the capability
        // but not a grid -- and that distinction is the whole point of the UI
        // gate: "cannot" and "has not yet" are different sentences.
        if (as.hardware_rt) out.hardware_rt = true;
        // Yield state and the VRAM reading are valid without a built AS --
        // "released" is exactly the state in which nothing is built.
        if (as.yielded) out.yielded = true;
        out.yields += as.yields;
        if (as.vram_measured && !out.vram_measured) {
            out.vram_measured = true;
            out.vram_usage_bytes = as.vram_usage_bytes;
            out.vram_budget_bytes = as.vram_budget_bytes;
        }
        // Fast Raster can own scatter results without ever having built a TLAS.
        const auto shadow = RayFusion::ShadowSnapshots::instance().read(&backend);
        if ((Backend::RasterControls::read() & Backend::RasterControls::diagnostics) &&
            (answered || shadow.scatterLod1Instances || shadow.scatterLod2Instances)) {
            out.scatter_band_triangles_skipped = shadow.scatterBandTrianglesSkipped;
            out.scatter_bands_skipped = shadow.scatterBandsSkipped;
            out.scatter_lod1_instances = shadow.scatterLod1Instances;
            out.scatter_lod2_instances = shadow.scatterLod2Instances;
        }
        if (!answered || found) return;
        found = true;
        out.ready = as.ready;
        out.blas_count = as.blas_count;
        out.instance_count = as.instance_count;
        out.instances_skipped = as.instances_skipped;
        out.instances_dropped_cap = as.instances_dropped_cap;
        out.groups_dropped_cap = as.groups_dropped_cap;
        out.meshes_skipped = as.meshes_skipped;
        out.as_bytes = as.as_bytes;
        out.last_build_ms = as.last_build_ms;
        out.builds = as.builds;
        out.built_geometry_generation = as.built_geometry_generation;
        out.geometry_signature = as.geometry_signature;
        out.instance_signature = as.instance_signature;
        out.signature_ms = as.signature_ms;
        out.tlas_only_refreshes = as.tlas_only_refreshes;
        out.tlas_recorded_refreshes = as.tlas_recorded_refreshes;
        out.tlas_sync_rebuilds = as.tlas_sync_rebuilds;
        out.shadow_source_instances = shadow.sourceInstances;
        out.shadow_selected_instances = shadow.selectedInstances;
        out.shadow_excluded_instances = shadow.excludedInstances;
        out.shadow_fallback_instances = shadow.fallbackInstances;
        out.shadow_receiver_radius = shadow.receiverRadius;
        out.shadow_receiver_regions = shadow.shadowReceiverRegions;
        out.shadow_receiver_samples = shadow.shadowReceiverSamples;
        out.shadow_overflow_samples = shadow.shadowOverflowSamples;
        out.tlas_patched_instances = shadow.tlasPatchedInstances;
        out.tlas_reused_instances = shadow.tlasReusedInstances;
        out.shadow_wind_instances = shadow.windInstances;
        out.shadow_lod1_instances = shadow.reducedInstances;
        out.shadow_private_bytes = shadow.privateBytes;
        out.shadow_triangles_saved = shadow.trianglesSaved;
        out.shadow_group_width = shadow.groupWidth;
        out.shadow_extra_instances = shadow.extraInstances;
        out.shadow_grouped_instances = shadow.groupedInstances;
        out.shadow_group_box_pairs = shadow.groupBoxPairs;
        out.shadow_group_box_overlaps = shadow.groupBoxOverlaps;
        out.shadow_blas_bytes = shadow.blasBytes;
        out.shadow_blas_builds = shadow.blasBuilds;
        out.shadow_blas_failures = shadow.blasFailures;
        out.shadow_group_publications = shadow.groupPublications;
        out.shadow_group_pending = shadow.groupPending;
        out.shadow_transfer_mode = shadow.transferMode;
        out.shadow_plan_reserved_bytes = shadow.planReservedBytes;
        out.instances_hidden = as.instances_hidden;
        out.blas_indexed = as.blas_indexed;
        out.blas_flat = as.blas_flat;
        out.blas_skinned = as.blas_skinned;
        out.skin_refits = as.skin_refits;
        out.skin_refit_failures = as.skin_refit_failures;
        out.last_skin_refit_ms = as.last_skin_refit_ms;
        out.last_skin_drain_ms = as.last_skin_drain_ms;
        out.last_skin_blas_ms = as.last_skin_blas_ms;
        out.last_skin_tlas_ms = as.last_skin_tlas_ms;
        out.inactive_reason = as.inactive_reason;
    });
    if (!found && out.inactive_reason.empty()) {
        out.inactive_reason = out.hardware_rt
            ? "no viewport backend has built a scene acceleration structure yet"
            : "this GPU or driver reports no hardware ray tracing support";
    }
    return out;
}

bool setRayFusionProbeProducer(bool traced) {
    bool applied = false;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        // Only a backend that actually owns a probe field can honour this. A
        // silent success on a backend with no field would report a producer
        // change that never happened.
        if (!backend.getRayFusionProbeStatus(probe) || !probe.supported) return;
        backend.setRayFusionProbeProducer(traced);
        applied = true;
    });
    if (applied) ProjectManager::getInstance().markModified();
    return applied;
}

bool setRayFusionProbeBounce(bool enabled) {
    bool applied = false;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (backend.getRayFusionProbeStatus(probe) && probe.supported)
            applied = backend.setRayFusionProbeBounce(enabled) || applied;
    });
    if (applied) {
        RayFusion::recordRasterQuality([enabled](RayFusion::RasterQuality& q) { q.probeBounce = enabled; });
        ProjectManager::getInstance().markModified();
    }
    return applied;
}

bool setRayFusionProbeShadowFill(float fill) {
    if (!(fill >= 0.0f && fill <= 1.0f)) return false;
    RayFusion::probeShadowFill().store(fill);
    ProjectManager::getInstance().markModified();
    // Re-sending the current bounce request changes nothing but marks the raster
    // viewport dirty, which is what makes an idle Studio pick the value up.
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (backend.getRayFusionProbeStatus(probe) && probe.supported)
            backend.setRayFusionProbeBounce(probe.bounce.requested);
    });
    return true;
}

float rayFusionProbeShadowFill() { return RayFusion::probeShadowFill().load(); }

bool setRayFusionProbeCascades(int count) {
    if (count < 0 || count > static_cast<int>(RayFusion::kMaxCascades)) return false;
    RayFusion::probeCascadeRequest().store(count);
    RayFusion::recordRasterQuality([count](RayFusion::RasterQuality& q) {
        if (count > 0) q.probeCascades = static_cast<uint32_t>(count);
        else q.probeCascades.reset();
    });
    ProjectManager::getInstance().markModified();
    // Marks the raster viewport dirty so an idle Studio applies it (see above).
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (backend.getRayFusionProbeStatus(probe) && probe.supported)
            backend.setRayFusionProbeBounce(probe.bounce.requested);
    });
    return true;
}

bool setRayFusionProbeOverlay(bool enabled) {
    bool applied = false;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (!backend.getRayFusionProbeStatus(probe) || !probe.supported) return;
        applied = backend.setRayFusionProbeOverlay(enabled) || applied;
    });
    return applied;
}

bool setRayFusionProbeFollowCamera(bool enabled) {
    bool applied = false;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (!backend.getRayFusionProbeStatus(probe) || !probe.supported) return;
        applied = backend.setRayFusionProbeFollowCamera(enabled) || applied;
    });
    if (applied) {
        RayFusion::recordRasterQuality([enabled](RayFusion::RasterQuality& q) { q.probeFollowCamera = enabled; });
        ProjectManager::getInstance().markModified();
    }
    return applied;
}

bool setRayFusionProbeGrid(const RayFusion::GridRequest& request, std::string& error) {
    bool applied = false;
    error.clear();
    forEachViewportBackend([&](Backend::IBackend& backend) {
        Backend::RayFusionProbeStatus probe{};
        if (!backend.getRayFusionProbeStatus(probe) || !probe.supported) return;
        std::string backendError;
        // Report the FIRST refusal rather than the last: a second backend that
        // simply has no field would otherwise overwrite the real reason with
        // "no viewport backend owns a probe field".
        if (backend.setRayFusionProbeGrid(request, backendError)) applied = true;
        else if (error.empty()) error = backendError;
    });
    if (applied) {
        RayFusion::recordRasterQuality([&](RayFusion::RasterQuality& q) { RayFusion::mergeProbeGrid(q, request); });
        ProjectManager::getInstance().markModified();
    }
    if (!applied && error.empty()) error = "no viewport backend owns a probe field";
    return applied;
}

RayFusionCoreInfo rayFusionCoreStatus() {
    RayFusionCoreInfo out;
    const auto field = rayFusionProbeFieldStatus();
    const auto screen = screenGiStatus();
    const auto shading = viewportShading();
    const bool sceneLighting = viewportPreviewLighting().preset == "scene";
    out.stage = screen.settings.enabled ? "raster_screen_gi" : "raster_probe_gi";
    out.renderer_available = field.supported || screen.supported;
    out.gi_active = shading.mode == "material" && sceneLighting && field.configured &&
        field.uploaded && field.bound && field.valid > 0 && field.producer == "traced";
    out.gi_active = out.gi_active || (screen.ready && shading.mode == "material" && sceneLighting);
    if (out.gi_active) out.inactive_reason.clear();
    else if (!field.supported) out.inactive_reason = "no available probe field renderer";
    else if (shading.mode != "material") out.inactive_reason = "material viewport is not active";
    else if (!sceneLighting) out.inactive_reason = "scene lighting is not active";
    else if (!field.configured || !field.uploaded || !field.bound || field.valid == 0)
        out.inactive_reason = "no valid probe field is published and bound";
    else out.inactive_reason = "published producer is sky bake, not traced GI";
    out.quality = viewportQuality().preset;
    const auto budget = RayFusion::budgetForQuality(out.quality);
    out.probe_abi_version = RayFusion::kProbeAbiVersion;
    out.directional_texels_per_probe = RayFusion::kProbeTexels;
    out.payload_bytes_per_probe = static_cast<uint32_t>(sizeof(RayFusion::ProbePacket));
    out.planned_rays_per_probe = budget.raysPerProbe;
    out.planned_probes_per_update = budget.maxProbes;
    out.planned_rays_per_update = budget.maxRays;
    return out;
}
RayFusionCoreValidation validateRayFusionCore() {
    RayFusionCoreValidation out;
    try {
        const auto checks = RayFusion::validateProbeCore();
        out.passed = !checks.empty();
        for (const auto& check : checks) {
            out.checks.push_back({check.name, check.passed, check.detail});
            out.passed = out.passed && check.passed;
        }
    } catch (const std::exception& error) {
        out.passed = false;
        out.checks.push_back({"core_exception", false, error.what()});
    } catch (...) {
        out.passed = false;
        out.checks.push_back({"core_exception", false, "unknown failure"});
    }
    return out;
}
} // namespace rtapi
