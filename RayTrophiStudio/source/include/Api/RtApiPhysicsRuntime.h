#pragma once
#include "Api/RtApiResult.h"
// Runtime physics surface: joints, velocity/impulse, and world queries against the
// live Jolt world owned by SceneData::rigid_body_system. One JSON-in/JSON-out entry
// point so IPC and Python share the exact same validation (unknown keys are errors).
//
// operations:
//   add_constraint, remove_constraint, set_constraint_motor, list_constraints,
//   apply_impulse, set_velocity, raycast, overlap_sphere
//
// Triggers are NOT part of this surface: a trigger volume is the TriggerVolume
// component (game.components), optionally with detect_bodies=true.
#include "json.hpp"
#include <string>

namespace rtapi {
Result physicsRuntimeCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output);
} // namespace rtapi
