#pragma once

#ifndef RT_PLAYER
#include "Api/RtApiResult.h"
#include "json.hpp"

struct UIContext;

namespace AppRuntime {
void invalidateStudioAtmosphere();
float studioAtmosphereFrame(UIContext& ctx, float timeline, float dt, bool allowPreview,
                            bool& redraw);
float studioWindTime();
nlohmann::json studioAtmosphereCommand(UIContext& ctx, const std::string& operation,
                                        const nlohmann::json& patch);
}

namespace rtapi {
Result studioAtmosphere(const std::string& operation, const nlohmann::json& config,
                        nlohmann::json& out);
}

namespace PlayerConsole {
void studioAtmospherePanel();
}
#endif
