#pragma once

#include "json.hpp"

#include <string>

namespace rtapi {

// sim.probe {position:[x,y,z], radius?:m, probe?:id} -> aggregated values of the
// unified simulation domains inside that sphere (liquid occupancy/depth, gas
// temperature/flame, hottest MSF surface) plus the game bridge's last values and
// the melt state of meltable objects. Every channel carries a status string:
// "measured" | "pending" | "no_sources" | "no_data:<reason>" - a value without
// status "measured" is NOT a measurement. The gas channel answers 1-2 frames
// after the probe id was first sampled (GPU reduction + delayed readback), so a
// test calls twice with the same id.
bool simProbe(const nlohmann::json& params, nlohmann::json& out, std::string& error);

} // namespace rtapi
