#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"
#include <string>

namespace rtapi {

struct GameFurRequest {
    std::string character;
    std::string quality = "light"; // "light" | "cinematic_light"
    int resolution = 2048;         // 2048 default, 4096 optional
    bool lods = true;
    bool hide_groom = true;
};

Result bakeGameFur(const GameFurRequest& request, nlohmann::json& out);

} // namespace rtapi
