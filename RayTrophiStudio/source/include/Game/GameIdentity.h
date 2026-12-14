#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"

#include <string>

namespace Game {

const nlohmann::json &authoredGameIdentity();
bool setAuthoredGameIdentity(const nlohmann::json &identity, std::string &error);
void bindOpenedGameIdentity(const std::string &scenePath);
std::string progressGameId();
std::string progressSceneId();
std::string progressScenePath(const std::string &sceneId);

} // namespace Game

namespace rtapi {
Result gameIdentityCommand(const std::string &operation, const nlohmann::json &config,
                           nlohmann::json &output);
} // namespace rtapi
