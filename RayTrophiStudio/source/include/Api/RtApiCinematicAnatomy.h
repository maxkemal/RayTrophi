#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
#include <string>

namespace rtapi {
// Runtime anatomy display, not the authored skeletal rig.get_anatomy profile.
Result getCinematicAnatomy(const std::string& character, nlohmann::json& report,
                           bool samples = false);
// Partial settings object; missing/mismatched assets fail without replacing
// the character or changing its existing settings.
Result setCinematicAnatomy(const std::string& character, const nlohmann::json& settings,
                           nlohmann::json& report);
}
