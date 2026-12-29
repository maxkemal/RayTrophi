#pragma once

#include "Api/RtApiRestirGi.h"

template<class Dict>
Dict restirGiDictionary(bool synchronize = true) {
    const auto settings = rtapi::restirGiSettings();
    const auto s = rtapi::restirGiStats(synchronize);
    Dict out;
    out["enabled"] = settings.enabled;
    out["temporal_m_max"] = settings.temporal_m_max;
    out["spatial_samples"] = settings.spatial_samples;
    out["visibility_ray"] = settings.visibility_ray;
    out["available"] = s.available;
    out["active"] = s.active;
    out["gpu_timing_available"] = s.gpu_timing_available;
    out["dispatches"] = s.dispatches;
    out["resets"] = s.resets;
    out["epoch"] = s.epoch;
    out["sample"] = s.sample;
    out["temporal_ms"] = s.temporal_ms;
    out["spatial_ms"] = s.spatial_ms;
    out["total_ms"] = s.total_ms;
    out["accept_rate"] = s.accept_rate;
    out["rejected_samples"] = s.rejected_samples;
    out["vram_bytes"] = s.vram_bytes;
    out["reason"] = s.reason;
    return out;
}

namespace pybind11 { class module_; }
void bindRestirGi(pybind11::module_& render);
