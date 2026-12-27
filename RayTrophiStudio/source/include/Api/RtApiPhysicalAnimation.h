#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

namespace rtapi {

// Shared facade used by both the IPC and embedded-Python surfaces.
Result physicalAnimationCommand(const std::string& operation,
                                 const nlohmann::json& params,
                                 nlohmann::json& output);

// Shared face-motion facade used by rig.face IPC and Python bindings.
Result faceMotionCommand(const std::string& operation,
                         const nlohmann::json& params,
                         nlohmann::json& output);

} // namespace rtapi
