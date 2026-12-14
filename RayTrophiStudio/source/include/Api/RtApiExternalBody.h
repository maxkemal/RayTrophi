#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
namespace rtapi {
Result setExternalBodyPose(const nlohmann::json &request);
Result getExternalBodyPoses(nlohmann::json &output);
Result clearExternalBodyPose(const nlohmann::json &request);
} // namespace rtapi
