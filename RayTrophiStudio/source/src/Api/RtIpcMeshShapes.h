#pragma once

#include "json.hpp"

#include <string>

bool dispatchMeshShapesIpc(const std::string& method, const nlohmann::json& params,
                           nlohmann::json& out_result);
