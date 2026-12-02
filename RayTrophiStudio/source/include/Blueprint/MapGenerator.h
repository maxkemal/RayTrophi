#pragma once

#include "json.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace Blueprint {

struct MapGenParams {
    std::string preset = "arena"; // arena, dungeon, village, obstacle_course
    std::uint32_t seed = 42;
    float width = 36.0f;
    float depth = 36.0f;
    float wall_height = 3.2f;
    int density = 10;
    int npc_count = 2;
    std::string prefix = "map";
    // Optional terrain height & water callback for open-world terrain-conformed placement.
    std::function<bool(float x, float z, float& out_y, bool& out_water)> surface_sampler;
};

struct MapGenResult {
    nlohmann::json blueprint;
    nlohmann::json metadata;
};

bool generateMapBlueprint(const MapGenParams& params, MapGenResult& out, std::string& error);

} // namespace Blueprint
