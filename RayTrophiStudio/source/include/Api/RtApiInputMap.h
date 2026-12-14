#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

namespace rtapi {

Result gameInputMap(const std::string &operation, const nlohmann::json &config,
                    nlohmann::json &output);

} // namespace rtapi
