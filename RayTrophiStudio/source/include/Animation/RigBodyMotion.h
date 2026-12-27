#pragma once
// Puts the solver in RigMotionSolver.h onto a rig in the scene: reads rig and motion definitions
// from assets/characters, matches joints by anatomy role, scales to the character and writes a clip.
#include "json.hpp"
#include <string>
#include <vector>

struct AnimationData;
namespace RayTrophi {
class NodeHierarchy;
}

namespace RigAuthoring {
float lungeBiteSeconds();
struct RigAnatomy;

struct BodyMotionSettings {
    std::string motion = "walk";
    std::string definition;  // Rig definition id; empty takes the first one of the rig's family.
    float fps = 30.f;
    float variation = 0.f;
    int seed = 0;
    bool mirror = false;
    float slopeDegrees = 0.f;
    float turnRadius = 0.f;
    std::string transition;
    int cycles = 1;          // Gaits only.
    bool travel = false;     // Gaits only: the root moves forward instead of walking in place.
};

// Every raytrophi.rig document found on disk, sorted by file name.
const std::vector<nlohmann::json> &characterRigDefinitions();
// Motions one rig definition can play; empty lists the shared sets, null means an unknown definition.
nlohmann::json listBodyMotions(const std::string &definition = {});
// poseSeconds >= 0 adds the joint positions at that time, in metres of the reference size.
bool inspectBodyMotion(const RayTrophi::NodeHierarchy &, const RigAnatomy &, const BodyMotionSettings &,
                       double poseSeconds, nlohmann::json &output, std::string &error);
bool buildBodyMotionClip(const RayTrophi::NodeHierarchy &, const RigAnatomy &, const BodyMotionSettings &,
                         AnimationData &output, std::string &error);
} // namespace RigAuthoring
