#pragma once

#include "json.hpp"

namespace rtapi {

struct Result;

Result createSceneMesh(const nlohmann::json& mesh, nlohmann::json& output);
Result placeObjectOnSurface(const nlohmann::json& options, nlohmann::json& output);

} // namespace rtapi
