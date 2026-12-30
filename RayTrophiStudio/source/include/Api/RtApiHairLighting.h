#pragma once
#include "Api/RtApiResult.h"
#include <string>
namespace rtapi {
// Vulkan RT only. Zero means existing direct-only hair path; 1..16 counts
// hair continuations (global path bounce budget still applies).
Result getHairCinematicBounces(const std::string& name,unsigned& count);
Result setHairCinematicBounces(const std::string& name,int count);
}
