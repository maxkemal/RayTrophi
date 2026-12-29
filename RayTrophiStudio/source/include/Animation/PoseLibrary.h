#pragma once

#include "Quaternion.h"
#include "json.hpp"
#include <map>
#include <set>
#include <string>
#include <vector>

namespace PoseLibrary {
// Local rest-relative deltas in anatomical axes (+X left, +Y up, +Z forward).
using Rotations = std::map<std::string, Quaternion>;
struct Pose {
    std::string name;
    Rotations roles;
    nlohmann::json source = nlohmann::json::object();
    float root_height_delta_m = 0.0f;
    float reference_hip_height_m = 0.0f;
};

struct Options {
    std::set<std::string> selected; // Destination roles after mirroring, empty means all.
    float weight = 1;
    bool mirror = false;
};

struct Report {
    std::vector<std::string> missing, limited;
    float root_height_delta_m = 0.0f;
};

// Version 1 stores unit quaternions as [w,x,y,z]. Invalid data leaves outputs intact.
bool read(const nlohmann::json& document, Pose& result);
bool write(const Pose& pose, nlohmann::json& document);

// Populate target with current deltas, including identity for unposed roles.
// Optional target rig document supplies anatomical hinge limits from limits_deg.
bool apply(const Pose& pose, const Options& options, Rotations& target, Report& report,
           const nlohmann::json* rig = nullptr);
}
