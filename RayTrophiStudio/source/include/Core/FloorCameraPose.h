#pragma once

// Real camera pose and focal length from four floor points (a metric floor rectangle seen
// by the camera). Generic: no game, no operator state.
//
// Room frame: x right (0..width), y up, z from the back edge (0) to the front edge nearest
// the camera (depth); floor y = 0. Pixels: u right, v down, principal point = image centre,
// square pixels. One floor homography H = K [r1 r2 t] gives the focal length from the
// orthogonality / equal-norm constraints of r1, r2, then R and t.
// Reference + synthetic round trip: docs/dev/PLAYER_CAMERA_MATCH.md.

#include "Vec3.h"
#include "json.hpp"

#include <array>
#include <string>
#include <vector>

namespace CoreCamera {

struct FloorPoint {
    double x = 0.0, z = 0.0; // room metres
    double u = 0.0, v = 0.0; // pixels in the (upright, unmirrored) camera picture
};

struct FloorCameraPose {
    bool valid = false;
    std::string error;
    std::string focal_source;   // "estimated" | "manual"
    double focal_px = 0.0;
    double vfov_degrees = 0.0;  // vertical, of the camera picture
    Vec3 position = Vec3(0.0f); // room frame (y = height above the floor)
    Vec3 forward = Vec3(0.0f);  // unit, room frame
    Vec3 up = Vec3(0.0f);       // unit, room frame (camera picture up)
    double height_m = 0.0;
    double pitch_degrees = 0.0; // negative = looking down
    double roll_degrees = 0.0;
    // Floor depth per picture row at the back / front edge centre (cm per pixel): how much a
    // one-pixel ankle error moves a player. ~1-2 is good, > 3 is shaky.
    double depth_cm_per_px_back = 0.0;
    double depth_cm_per_px_front = 0.0;
};

// vfov_override_degrees > 0 replaces the focal estimate (lens known or estimate unstable).
FloorCameraPose estimateFloorCameraPose(const std::array<FloorPoint, 4> &points, double image_w,
                                        double image_h, double room_w, double room_d,
                                        double vfov_override_degrees);

// Plausibility verdicts an installer can act on (codes; the panel translates them).
std::vector<std::string> floorCalibrationIssues(const FloorCameraPose &pose, double coverage);

nlohmann::json floorCameraPoseJson(const FloorCameraPose &pose);

} // namespace CoreCamera
