#pragma once
#include <string>

struct SceneData;
namespace RayTrophiSim { class RigidBodySystem; }

namespace RigidConstraintsUI {

// Lists / edits the joints that reference `selected_body` (as body_a or body_b).
// The panel keeps no joint data of its own: every frame it reads
// RigidBodySystem::constraints() and writes changes back through the system.
// Call inside an ImGui tab / section of the rigid body inspector.
void drawJointsPanel(SceneData& scene, RayTrophiSim::RigidBodySystem& system,
                     const std::string& selected_body);

} // namespace RigidConstraintsUI
