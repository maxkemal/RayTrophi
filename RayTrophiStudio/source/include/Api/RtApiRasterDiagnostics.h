#pragma once
#include "Api/RtApiResult.h"
#include <cstdint>
#include <string>

namespace rtapi {
// How covered meshes are shaded: "forward" (prepass + main pass) or
// "visibility" (drawn once into ids, shaded by one fullscreen pass).
struct RasterPathState {
    std::string mode;            // the request
    bool active = false;         // the last recorded frame really used ids
    uint32_t meshes = 0, cutoutMeshes = 0, forwardMeshes = 0, draws = 0;
    double buildMs = 0.0;
    std::string reason;
    // Scatter instances that owned no pixel lately are drawn every few frames.
    bool skipHidden = true;
};
Result setRasterPath(const std::string& mode, int skipHidden = -1);  // -1 = keep
RasterPathState rasterPath();

struct RasterDepthPrepassInfo {
    bool enabled = false; // current request
    bool forced_by_rt_shadow = false; // last recorded raster frame
    bool effective = false; // last recorded raster frame, not a prediction
    bool observed = false; // false after reset, before a new timing sample
};
RasterDepthPrepassInfo rasterDepthPrepassStatus();
}
