#pragma once
#include "Api/RtApiRasterDiagnostics.h"

template<class Dict> Dict rasterPathDictionary() {
    const auto state = rtapi::rasterPath();
    Dict result;
    result["mode"] = state.mode;
    result["active"] = state.active;
    result["meshes"] = state.meshes;
    result["cutout_meshes"] = state.cutoutMeshes;
    result["forward_meshes"] = state.forwardMeshes;
    result["draws"] = state.draws;
    result["build_ms"] = state.buildMs;
    result["reason"] = state.reason;
    result["skip_hidden"] = state.skipHidden;
    return result;
}

template<class Dict> Dict rasterDepthPrepassDictionary() {
    const auto status = rtapi::rasterDepthPrepassStatus();
    Dict result;
    result["enabled"] = status.enabled;
    result["forced_by_rt_shadow"] = status.forced_by_rt_shadow;
    result["effective"] = status.effective;
    result["observed"] = status.observed;
    result["effective_scope"] = "last_recorded_raster_frame";
    return result;
}
