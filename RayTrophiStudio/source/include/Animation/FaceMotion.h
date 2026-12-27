#pragma once
#include "json.hpp"
#include <string>
struct SceneData;

namespace PhysicalAnimation {
bool faceCommand(SceneData& scene, const std::string& operation, const nlohmann::json& params,
                 nlohmann::json& output, std::string& error);
nlohmann::json serializeFace(const std::string& characterName);
void deserializeFace(const std::string& characterName, const nlohmann::json& data);
}
