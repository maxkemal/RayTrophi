#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"
#include <cstdint>
#include <optional>
#include <string>

namespace rtapi {

Result getPresentationStatus(nlohmann::json& output);
Result setPresentationTier(const std::string& name, nlohmann::json& output);
// Skinned RayFusion refit priority (process-wide). Omitted values keep their
// current setting. min_screen_px: 0..4096 (0 = no size gate); max_defer_frames:
// 0..600 starvation bound in raster frames (0 = no deferral). Out of range is
// rejected, not clamped. Output is the presentation status.
Result setSkinnedAsPolicy(std::optional<double> minScreenPx,
                          std::optional<int64_t> maxDeferFrames,
                          nlohmann::json& output);

} // namespace rtapi
