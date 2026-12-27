#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
#include <string>

namespace rtapi {
Result mechCommand(const std::string& operation, const nlohmann::json& params,
                   nlohmann::json& output);
}
