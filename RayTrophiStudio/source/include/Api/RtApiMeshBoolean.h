#pragma once

#include "Api/RtApiResult.h"

#include <cstddef>
#include <string>
#include <vector>

// mesh.boolean: union, difference or intersection of two scene objects. Studio only (Manifold is
// not part of the Player). Core: MeshEdit/MeshBoolean.h.
namespace rtapi {

struct MeshBooleanRequest {
    std::string target;                   // keeps its name, transform and materials
    std::string cutter;                   // read in world space
    std::string operation = "difference"; // union, difference, intersection
    std::string cutter_after = "hide";    // hide, keep, delete
};

struct MeshBooleanInfo {
    std::string target;
    std::string cutter;
    std::string operation;
    std::string cutter_after;
    size_t vertices = 0;
    size_t triangles = 0;
    size_t surfaces = 0;
    double volume_before = 0; // world units
    double volume_after = 0;
    double milliseconds = 0;
    std::vector<std::string> warnings;
};

// One undo step covers the new geometry and what happens to the cutter. A refusal changes nothing.
Result meshBoolean(const MeshBooleanRequest& request, MeshBooleanInfo& out);

// Empty when the object may be used; otherwise the reason. Cheap: whether the mesh is closed is
// only known when the operation runs.
std::string meshBooleanTargetProblem(const std::string& name);
// Objects that can cut `target`, sorted by name.
std::vector<std::string> meshBooleanCutters(const std::string& target);

} // namespace rtapi
