#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"

namespace rtapi {


Result createSceneMesh(const nlohmann::json& mesh, nlohmann::json& output);
Result placeObjectOnSurface(const nlohmann::json& options, nlohmann::json& output);

} // namespace rtapi
