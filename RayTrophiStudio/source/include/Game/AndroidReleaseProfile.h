#pragma once

#include "json.hpp"
#include <string>

namespace Game {

const nlohmann::json &authoredAndroidReleaseProfile();
bool validateAndroidReleaseProfile(const nlohmann::json &profile, nlohmann::json &normalized,
                                   std::string &error);
bool setAuthoredAndroidReleaseProfile(const nlohmann::json &profile, std::string &error);

} // namespace Game
