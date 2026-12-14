#pragma once

#include <string>

#include "Api/RtApiResult.h"
#include "json.hpp"

namespace rtapi {

Result applyGraphJson(const std::string& graphType, const std::string& graphName,
                      const std::string& scope, const nlohmann::json& document,
                      nlohmann::json& output);
Result createUnifiedDomain(const nlohmann::json& options, nlohmann::json& output);

} // namespace rtapi
