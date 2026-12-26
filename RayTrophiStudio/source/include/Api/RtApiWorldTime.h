#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
namespace rtapi {
Result worldTimeGet(nlohmann::json&);
Result worldTimeSet(const nlohmann::json&,nlohmann::json&);
}
