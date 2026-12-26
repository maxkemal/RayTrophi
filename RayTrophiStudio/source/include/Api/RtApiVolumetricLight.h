#pragma once
// Realtime light volume: light shafts, shadowed fog and dust
// (docs/dev/VOLUMETRIC_LIGHT.md). Settings plus what the last frame did.
#include "Api/RtApiResult.h"
#include "json.hpp"
namespace rtapi {
Result worldLightVolumeGet(nlohmann::json& out);
Result worldLightVolumeSet(const nlohmann::json& patch, nlohmann::json& out);
}
