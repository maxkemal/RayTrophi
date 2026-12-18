#pragma once

#include "json.hpp"
#include <string>

struct SceneData;

namespace Game::TransientVfx {
bool launch(const SceneData& scene, const nlohmann::json& config, std::string& error);
}
