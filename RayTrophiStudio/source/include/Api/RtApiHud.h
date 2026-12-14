#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"
#include <string>

namespace rtapi {


// Manage data-driven HUDCanvas widgets (status | configure | set_widget | remove_widget | clear).
Result hudCommand(const std::string &operation, const nlohmann::json &config,
                  nlohmann::json &output);

// Push a formatted toast notification to the active HUDCanvas (Studio Playtest & Player).
Result hudToast(const std::string &text, double duration_s, nlohmann::json &output);

} // namespace rtapi
