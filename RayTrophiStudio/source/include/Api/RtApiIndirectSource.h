#pragma once

#include "Api/RtApiResult.h"
#include <string>

namespace rtapi {

enum class IndirectSource : int {
    Path = 0,  // Default: full path tracing (bit-for-bit unchanged)
    Probe = 1, // Game mode: single bounce + RayFusion probe irradiance
};

IndirectSource indirectSource();
const char* indirectSourceName();
Result setIndirectSource(const std::string& mode);
void applyIndirectSource(const std::string& mode);
void drawIndirectSourceControls();

} // namespace rtapi
