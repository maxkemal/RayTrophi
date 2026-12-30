#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
namespace rtapi {
// Per-groom, partial material override. Physical keys match the native RTP
// material object; generation roughness is a different, top-level property.
Result getHairMaterialParams(const std::string& groom, nlohmann::json& out);
Result updateHairMaterialParams(const std::string& groom, const nlohmann::json& patch);
}
