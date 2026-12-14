#pragma once

#include "Api/RtApiResult.h"
#include <optional>
#include "json.hpp"

namespace rtapi {
Result setRayGpuTimingCapture(bool enabled);
nlohmann::json rayGpuTimingCaptureStats();
bool rayGpuTimingCaptureEnabled();
Result setDirectRtSamplesPerFrame(std::optional<int> samples);
nlohmann::json directRtSamplingStatus();
}

// Existing Volume Performance panel integration; no automatic result readback.
void drawRayGpuTimingCapture();
