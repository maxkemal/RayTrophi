#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
namespace rtapi {
Result worldNightGet(nlohmann::json&);
Result worldNightSet(const nlohmann::json&, nlohmann::json&);
}
