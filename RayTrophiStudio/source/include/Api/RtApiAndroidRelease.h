#pragma once

#include "json.hpp"
#include <string>

namespace rtapi {

struct Result;
Result androidReleaseCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output);

} // namespace rtapi
