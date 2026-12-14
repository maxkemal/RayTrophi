#pragma once

#include "json.hpp"
#include <string>
#include <functional>

struct UIContext;

namespace AppRuntime {
void openPlayerAtmosphere(UIContext& context, const nlohmann::json& preference);
void tickPlayerAtmosphere(UIContext& context, float dt);
bool stepPlayerWind(float dt);
nlohmann::json playerAtmosphereCommand(UIContext& context, const std::string& operation,
                                       const nlohmann::json& patch, nlohmann::json& preference,
                                       const std::function<void()>& save);
void loadOperatorAtmosphere(UIContext& context);
}
