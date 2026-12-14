#pragma once

#include "json.hpp"

#include <cstdint>
#include <string>

struct SceneData;
namespace Game { class ModuleRegistry; }

namespace Paint {

// Material flags 27..29 encode ImpactPaintProfile. Bits 25..26 belong to alpha coverage.
uint32_t impactMaterialFlags(int material_id);

bool prepareImpactPaint(SceneData& scene, const nlohmann::json& config, std::string& error);
bool stampImpactPaint(SceneData& scene, const nlohmann::json& config, std::string& error);
void registerSurfaceImpactPaint(Game::ModuleRegistry& registry);

} // namespace Paint
