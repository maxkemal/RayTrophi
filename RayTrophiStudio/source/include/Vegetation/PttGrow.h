#pragma once
// Tree growth in two stages: growTree() makes every random branching decision and returns a
// flat topology; meshWood() expands it into bark geometry without touching the growth stream.
// Ported from ProcThreeTree src/{grow,junction,surface-roots,height}.js, commit
// 3f0e5cf63ac037567bad71b8d886efa21f92c377 (MIT, Copyright (c) 2026 SamG-Coder and contributors).
// Texts: assets/licenses/procthreetree.

#include "Vegetation/PttMath.h"
#include "Vegetation/Recipe.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace Vegetation::Ptt {

enum class LimbKind : uint8_t { Trunk, Root, Branch, Fork, Shoot };

struct GrowthLimb {
    LimbKind kind = LimbKind::Trunk;
    int32_t level = 0;   // 0 trunk, 1 branch or root, 2 fork, 3 shoot
    int32_t parent = -1; // index into GrowthTopology::limbs
    double attach = 0.0; // position along the parent axis, 0..1
    std::string id;      // production path, for example "t/b3/f2/s5"; see growTree()
    double radius = 0.0;
    double phase = 0.0;
    int32_t segments = 0; // axis samples - 1
    int32_t sides = 0;
    uint32_t firstPoint = 0; // into GrowthTopology::points, segments + 1 entries
    uint32_t draws = 0;
    double tip = -1.0; // drawn taper, otherwise species default
    double end = 1.0; // uncut axis coordinates keep sockets stable after pruning
};

// Where leaves grow, in production order. Leaves use their own random stream.
struct ShootSite {
    int32_t limb = 0;
    Vec3 cluster;       // centre the leaf normals point away from
    double light = 0.0;
    bool ownStream = false; // added for a tall tree: restart the leaf stream at leafSeed
    double leafSeed = 0.0;
    double density = 1.0;
    double first = -1.0;
};

struct StreamUse {
    double seed = 0.0;
    uint64_t draws = 0;
};

struct GrowthTopology {
    std::vector<std::string> inactiveEdits;
    std::vector<int> reattachedStrokes;
    std::vector<GrowthLimb> limbs; // parents come before children
    std::vector<Vec3> points;
    std::vector<ShootSite> shoots;
    std::vector<StreamUse> streams;
    double leafScale = 1.0;   // height response, applied to leafSize
    double leafSpacing = 1.0; // height response, applied to the leaf count
    double spread = 0.0;      // recipe spread after the height response
};

inline int woodSegments(const Recipe& recipe, const GrowthLimb& limb) {
    return recipe.curveRes == 1 ? limb.segments :
        (std::max)(2, int(jsRound(limb.segments * recipe.curveRes)));
}

std::vector<Vec3> woodAxis(const Recipe& recipe, const GrowthTopology& tree,
                           const GrowthLimb& limb);

// A limb, or a root fork, is one grid of (segments + extra + 1) rows of (sides + 1) vertices.
struct WoodGrid {
    int32_t segments = 0, sides = 0, level = 0;
    int32_t parent = -1; // grid index; -1 for roots
    double attach = 0.0;
    int32_t extra = 0;   // junction collar rows before the limb
};

struct WoodMesh {
    std::vector<float> position, normal, color, uv, joint, youngSkin;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> firstGrid;
    std::vector<WoodGrid> grids;
    std::vector<uint32_t> limbFirstVertex, limbVertices, limbDraws; // per GrowthLimb
    std::vector<StreamUse> streams;
    // Cut tip faces are the last vertices. They still need upstream's heartwood blend,
    // which comes after the canopy shading.
    uint32_t capVertices = 0;

    uint32_t vertexCount() const { return static_cast<uint32_t>(position.size() / 3u); }
};

// Empty when the recipe only uses ported wood features, otherwise "field: reason".
std::string unportedWoodFeature(const Recipe& recipe);

// Limb ids name the production slot: t trunk, r root, b branch, f fork, s shoot, x extra shoot of a
// tall tree. They are unique, independent of the seed, and keep their meaning when counts change.
// Both stages return false when cancelled. The recipe must pass unportedWoodFeature().
bool growTree(const Recipe& recipe, GrowthTopology& out, const std::atomic<bool>* cancel = nullptr);
bool meshWood(const Recipe& recipe, const GrowthTopology& tree, WoodMesh& out,
              const std::atomic<bool>* cancel = nullptr);

} // namespace Vegetation::Ptt
