#pragma once
// Builds a character body from section data (assets/characters/bodies): one connected quad cage,
// Catmull-Clark subdivided together with its bone weights. Same method and vertex order as
// scripts/character/body_cage.py. Knows nothing about the scene.
#include "Animation/RigMotionSolver.h"
#include "json.hpp"
#include <string>
#include <utility>
#include <vector>

namespace RigBody {
struct Part {
    std::string name; // "Body", "Mouth", "Nose", "Eyes", "Pupils", "Claws", "Teeth" or "Tongue"
    std::vector<RigMotion::V3> points, normals;
    std::vector<std::pair<double, double>> uvs;
    std::vector<unsigned> triangles;
    // At most four {rig joint, weight} pairs per point, largest first, summing to one.
    std::vector<std::vector<std::pair<int, float>>> weights;
    // Body only: hair length in metres, direction along the skin from root to tip, coat colour (linear).
    std::vector<float> furLength;
    std::vector<RigMotion::V3> furDirection, coatColor;
};

// Every raytrophi.body document found on disk, sorted by file name.
const std::vector<nlohmann::json> &definitions();
// Metres of the reference size, in the space of the rig's rest pose. levels is 1..3.
bool build(const nlohmann::json &body, const RigMotion::Rig &rig, int levels, std::vector<Part> &output,
           std::string &error);
} // namespace RigBody
