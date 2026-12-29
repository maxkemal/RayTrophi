#pragma once
#include "Matrix4x4.h"
#include "Animation/RigPoseAuthoringState.h"
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace RigAuthoring {
using JointGlobals = std::unordered_map<std::string, Matrix4x4>;

struct ViewState {
    PoseAuthoringState pose;
    // Per-character saved poses so multiple characters remain posed simultaneously.
    std::unordered_map<std::string, PoseAuthoringState> character_poses;
    bool weight_map_visible = false; // Transient display; never a sculpt protection mask.
    std::vector<std::string> selected_bones;
    std::string selection_character, selection_anchor;
    std::string selection_pivot = "active";
    bool visible = false;
    bool joint_limits_visible=true,joint_limits_edit=false;
    bool envelope_overlay_visible = false;
    std::string envelope_overlay_character;
    float envelope_overlay_torso_radius = .16f;
    float envelope_overlay_limb_radius = .065f;
    float envelope_overlay_extremity_radius = .05f;
    float envelope_overlay_falloff = 2.f;
    std::unordered_map<std::string,std::string> pose_views;
    std::unordered_set<std::string> pose_view_dirty;
    bool edit_mode = false;
    std::string edit_character;
    std::string character;
    std::string bone;
};
} // namespace RigAuthoring
