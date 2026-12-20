#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"

namespace Streaming::Pages {
rtapi::Result status(nlohmann::json& out);
rtapi::Result configure(const nlohmann::json& patch, nlohmann::json& out);
} // namespace Streaming::Pages
