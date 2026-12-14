#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"
#include <string>

namespace rtapi {
Result setBodyPoses(const nlohmann::json &packet);
Result getBodyPoses(nlohmann::json &output);
Result clearBodyPoses();
// Body proxy (Input/BodyProxy.h): capsules derived from the live poses, and their filter
// settings (partial update; an empty object only reads).
Result getBodyProxies(nlohmann::json &output);
Result setBodyProxyConfig(const nlohmann::json &input, nlohmann::json &output);
// Multi-camera perception stream and representation state (Input/PerceptionState.h).
Result getPerceptionStatus(nlohmann::json &output);
Result setPerceptionStreams(const nlohmann::json &input, nlohmann::json &output);
} // namespace rtapi
