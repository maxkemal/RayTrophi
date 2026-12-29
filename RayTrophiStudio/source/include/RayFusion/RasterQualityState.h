#pragma once
#include "RayFusion/ProbeField.h"
#include "RayFusion/Reflection.h"
#include "RayFusion/ScreenGi.h"
#include <atomic>
#include <mutex>
#include <optional>

// Raster quality choices that belong to the project (.rtp "raster_quality").
// The rtapi setters write here; project load / new replace it and bump the
// revision. A viewport backend applies it on its next frame, so a backend that
// does not exist yet (or is recreated) receives the same values.
namespace RayFusion {

struct RasterQuality {
    bool rtShadow = false;
    ReflectionSettings reflection;
    ScreenGiSettings screenGi;
    // Probe choices not covered by the .rtp "rayfusion_probe" block
    // (traced / shadow_fill live in RayFusion/ProbeSettings.h).
    bool probeBounce = false;
    // Empty = never set by the user: auto-fit owns placement.
    std::optional<bool> probeFollowCamera;
    std::optional<GridRequest> probeGrid;
    // Cascade count 1..3; empty = auto.
    std::optional<uint32_t> probeCascades;
};

// Player operator session choices: they win over the project, never saved.
struct RasterQualityOperator {
    std::optional<bool> rtShadow;
    std::optional<bool> screenGi; // enabled only; the rest stays the project's
    std::optional<bool> probeBounce;
    std::optional<bool> probeFollowCamera;
    std::optional<float> probeShadowFill;
};

struct RasterQualityStore {
    std::mutex mutex;
    RasterQuality project;
    RasterQualityOperator playerOperator;
    std::atomic<uint64_t> revision{1};
};

inline RasterQualityStore& rasterQualityStore() {
    static RasterQualityStore store;
    return store;
}

inline RasterQuality projectRasterQuality() {
    auto& s = rasterQualityStore();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.project;
}

// Project values with the operator overrides applied: what a backend should run.
inline RasterQuality effectiveRasterQuality() {
    auto& s = rasterQualityStore();
    std::lock_guard<std::mutex> lock(s.mutex);
    RasterQuality out = s.project;
    out.rtShadow = s.playerOperator.rtShadow.value_or(out.rtShadow);
    out.screenGi.enabled = s.playerOperator.screenGi.value_or(out.screenGi.enabled);
    out.probeBounce = s.playerOperator.probeBounce.value_or(out.probeBounce);
    if (s.playerOperator.probeFollowCamera) out.probeFollowCamera = s.playerOperator.probeFollowCamera;
    return out;
}

// Records a change the caller has already applied to the live backends.
template <class Fn>
inline void recordRasterQuality(Fn&& change) {
    auto& s = rasterQualityStore();
    std::lock_guard<std::mutex> lock(s.mutex);
    change(s.project);
}

// Project load / new: backends must pick the values up.
inline void replaceProjectRasterQuality(const RasterQuality& value) {
    auto& s = rasterQualityStore();
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.project = value;
    }
    ++s.revision;
}

inline RasterQualityOperator rasterQualityOperator() {
    auto& s = rasterQualityStore();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.playerOperator;
}

template <class Fn>
inline void changeRasterQualityOperator(Fn&& change) {
    auto& s = rasterQualityStore();
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        change(s.playerOperator);
    }
    ++s.revision;
}

// Accumulates a grid request the backend has accepted. auto_fit=true hands
// placement back to auto-fit, so nothing explicit is left to store.
inline void mergeProbeGrid(RasterQuality& q, const GridRequest& r) {
    if (r.hasAutoFit && r.autoFit) {
        q.probeGrid.reset();
        q.probeFollowCamera.reset();
        return;
    }
    GridRequest g = q.probeGrid.value_or(GridRequest{});
    if (r.hasCounts) { g.hasCounts = true; g.counts = r.counts; }
    if (r.hasSpacing) { g.hasSpacing = true; g.spacing = r.spacing; }
    if (r.hasMinimum) { g.hasMinimum = true; g.minimum = r.minimum; g.hasCenter = false; }
    if (r.hasCenter) { g.hasCenter = true; g.center = r.center; g.hasMinimum = false; }
    if (r.hasAutoFit) { g.hasAutoFit = true; g.autoFit = false; }
    // The backend drops camera following when a placement is given.
    if (r.hasMinimum || r.hasCenter) q.probeFollowCamera = false;
    q.probeGrid = g;
}

} // namespace RayFusion
