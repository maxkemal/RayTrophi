#pragma once
// Leaf blades, canopy shading and the two texture sets.
// Ported from ProcThreeTree src/{grow,maps,bark,foliage,leaf-design,autumn}.js, commit
// 3f0e5cf63ac037567bad71b8d886efa21f92c377 (MIT, Copyright (c) 2026 SamG-Coder and contributors).
// Texts: assets/licenses/procthreetree.

#include "Vegetation/PttGrow.h"
#include "Vegetation/VegetationBuild.h"

namespace Vegetation::Ptt {

// Blade shape shared by the leaf mesh and the leaf texture.
struct LeafProfile {
    double width = 0.0, depth = 0.0, ribs = 0.0, lobes = 0.0, teeth = 0.0, bend = 0.0, petiole = 0.0;
    double youth = 0.0; // 1 - leafAge
};

struct LeafMesh {
    std::vector<float> position, normal, color, uv;
    std::vector<uint32_t> indices;
    std::vector<StreamUse> streams;
    std::vector<uint32_t> leafOwners;
    uint32_t leaves = 0;
};

inline constexpr uint32_t kBladeVertices = 6; // two rows of three

// Empty when leaves and textures of the recipe are ported, otherwise "field: reason".
std::string unportedLeafFeature(const Recipe& recipe);

LeafProfile leafProfile(const Recipe& recipe);

// The recipe must pass both unported checks. False when cancelled.
bool meshLeaves(const Recipe& recipe, const GrowthTopology& tree, LeafMesh& out,
                const std::atomic<bool>* cancel = nullptr);
// Darkens the inside of the crown on both meshes, then exposes heartwood on cut tips.
void shadeCanopy(const Recipe& recipe, const GrowthTopology& tree, WoodMesh& wood, LeafMesh& leaves);
bool paintMaterial(const Recipe& recipe, Slot slot, Material& out, const std::atomic<bool>* cancel = nullptr);

} // namespace Vegetation::Ptt
