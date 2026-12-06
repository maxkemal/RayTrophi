#pragma once

#include "json.hpp"
#include <string>

namespace rtapi {
nlohmann::json timelineTransport();
nlohmann::json setTimelinePlaying(bool playing);
nlohmann::json setSimulationMode(const std::string& mode);
// Live-sim rate policy (fixed-rate stepping + render interpolation, G1b).
// An empty/null patch only reads. Settable: sim_hz (0 = automatic by quality
// tier, else 1..1000), max_steps_per_tick (1..16), interpolate (bool). Always
// returns {config, status}; status reports steps_last_tick, dropped_seconds_total,
// alpha, interpolated_domains. Throws std::invalid_argument on a bad field and
// changes nothing in that case.
nlohmann::json simRuntimeConfig(const nlohmann::json& patch);
}
