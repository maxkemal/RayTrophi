#pragma once
#include "Api/RtApiScreenGi.h"
template<class Dict> Dict screenGiDictionary(const RayFusion::ScreenGiStatus& s=rtapi::screenGiStatus()) {
    Dict out;
    out["enabled"]=s.settings.enabled;
    out["samples"]=s.settings.samples;
    out["filter_radius"]=s.settings.filterRadius;
    out["max_distance"]=s.settings.maxDistance;
    out["near_distance"]=s.settings.nearDistance;
    out["resolution_scale"]=s.settings.resolutionScale;
    out["supported"]=s.supported;out["ready"]=s.ready;
    out["width"]=s.width;out["height"]=s.height;
    out["trace_width"]=s.traceWidth;out["trace_height"]=s.traceHeight;
    out["primary_ray_budget"]=s.primaryRayBudget;
    out["temporal_accumulation"]=true; // own reprojected history, up to 32 frames
    out["temporal_seed_rotation"]="raster_frame_counter";
    out["normal_source"]="depth_geometric";
    out["ready_scope"]="last_recorded_raster_frame";
    out["reason"]=s.reason;
    // ── OLCUM (bir kare gecikmeli, piksellerin 1/64'unden) ──────────────────
    out["measured"]=s.measurement.measured;
    out["stats_pixels"]=s.measurement.stats_pixels;
    out["mean_sky_visibility"]=s.measurement.mean_sky_visibility;
    // ★★ Ortalamanin YANINDA okunmak zorunda: kapsama dusukse ortalama dogru
    //   ama tuketiciye ulasmiyor demektir.
    out["visibility_coverage"]=s.measurement.visibility_coverage;
    out["visibility_filled_fraction"]=s.measurement.visibility_filled_fraction;
    // ★★★★★ AYIRICI ALAN. Yuksekse tuketici fallback blogunu hic calistirmiyor,
    //   yani gorunurluk terimi o piksellere DOKUNMUYOR ve fazla parlaklik ekran
    //   GI'nin kendi radyansindadir. Dusukse fazlalik fallback kolundadir.
    out["full_confidence_fraction"]=s.measurement.full_confidence_fraction;
    out["any_confidence_fraction"]=s.measurement.any_confidence_fraction;
    out["mean_gi_luminance"]=s.measurement.mean_gi_luminance;
    out["mean_history_length"]=s.measurement.mean_history_length;
    out["rejected_fraction"]=s.measurement.rejected_fraction;
    out["probe_ray_fraction"]=s.measurement.probe_ray_fraction;
    out["far_ray_fraction"]=s.measurement.far_ray_fraction;
    return out;
}
