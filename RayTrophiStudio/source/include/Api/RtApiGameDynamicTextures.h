#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

namespace rtapi {

Result gameDynamicTexturesCommand(const std::string &operation, const nlohmann::json &config,
                                  nlohmann::json &output);

} // namespace rtapi
