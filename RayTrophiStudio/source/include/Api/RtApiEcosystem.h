#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
namespace rtapi {
// Main thread. {group_id: int, at: [x,y,z], species: "grass"|"oak"|"pine"}.
// Apply changes the next procedural fill count in a single scene command.
Result ecosystemPreview(const nlohmann::json&,nlohmann::json&);
Result ecosystemApply(const nlohmann::json&,nlohmann::json&);
Result ecosystemWhy(const nlohmann::json&,nlohmann::json&);
}
