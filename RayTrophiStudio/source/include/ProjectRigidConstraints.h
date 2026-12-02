#pragma once
// Project (.rtp) persistence for the name-based rigid joint definitions
// (RigidConstraintSpec). Kept out of ProjectManager.cpp on purpose.

#include <string>
#include <vector>
#include "json.hpp"

namespace RayTrophiSim {
class RigidBodySystem;

// Serialises RigidBodySystem::constraints() to a JSON array ("rigid_constraints").
nlohmann::json saveRigidConstraints(const RigidBodySystem& system);

// Replaces the system's joint definitions with the ones in `j`. Existing
// definitions are removed first so an old project's joints never leak into the
// loaded one. Malformed entries are skipped with a message appended to `warnings`.
// A null / non-array `j` just leaves the system without joints.
void loadRigidConstraints(RigidBodySystem& system, const nlohmann::json& j,
                          std::vector<std::string>& warnings);
}
