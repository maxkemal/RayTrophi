#pragma once

// "Scene camera = real camera" (docs/dev/PLAYER_CAMERA_MATCH.md): while body tracking runs,
// the Player's scene camera takes the pose and field of view of the webcam, estimated from
// the saved floor calibration and moved into the scene by the room placement. The camera
// cut-out then has exactly the perspective it was filmed with. The game's authored camera
// is remembered and restored when tracking stops or matching is turned off.

#include "Core/FloorCameraPose.h"
#include "json.hpp"

#include <string>

struct UIContext;

namespace AppRuntime {

// Pose from a saved floor calibration document (version 2). coverage = share of the
// picture height the rectangle spans.
CoreCamera::FloorCameraPose cameraPoseFromCalibration(const nlohmann::json &document,
                                                      double vfov_override_degrees,
                                                      double &coverage);

// Moves the scene camera (and the bounded camera's home) to the matched pose. placement =
// the resolved room placement {center, yaw_degrees, mirror, step_scale}; room_size [w, d].
bool applyCameraMatch(UIContext &context, const CoreCamera::FloorCameraPose &pose,
                      const nlohmann::json &placement, const nlohmann::json &room_size,
                      std::string &error);
// Restores the authored camera (no-op when nothing is matched).
void restoreCameraMatch(UIContext &context);
// The project changed under a match: drop the snapshot, never restore it onto a new scene.
void forgetCameraMatch();
bool cameraMatchActive();
// While matched, the AUTHORED camera's home: auto room placement must keep following the
// game's camera, not the matched one (it would chase itself).
bool cameraMatchAuthoredHome(Vec3 &from, Vec3 &forward, float &focus);

} // namespace AppRuntime
