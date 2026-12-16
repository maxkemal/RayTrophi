#pragma once

#include "json.hpp"

namespace PlayerConsole {

void drawVisualScreenResolution(const nlohmann::json &status);
void drawVisualColorPresets(const nlohmann::json &render);

} // namespace PlayerConsole
