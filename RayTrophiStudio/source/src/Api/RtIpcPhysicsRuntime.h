#pragma once

#include "RtIpcPaintWet.h"

// physics.add_constraint / remove_constraint / set_constraint_motor / list_constraints /
// apply_impulse / set_velocity / raycast / overlap_sphere. Returns false when `method`
// is not one of them so the caller keeps dispatching.
bool dispatchPhysicsRuntimeIpc(const std::string &method, const nlohmann::json &params,
                               const RtIpcPaintWetEnqueue &enqueue, nlohmann::json &output);
