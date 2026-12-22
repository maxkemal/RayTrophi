#pragma once

// ===========================================================================
// Hierarchical foliage wind -- offline pivot bake (pure CPU, no Vulkan).
//
// Why: the analytic wind (foliage_wind.glsl) only knew a vertex's height and
// distance from the trunk axis. A "branch" was a radial mask, so branches
// sheared instead of rotating about their attachment, and the trunk bend was
// a separate curve that never felt the canopy's load. This module recovers
// the plant's hierarchy ONCE per scatter source and encodes it per vertex:
//
//   trunk  : base pivot + up axis + height H   (bent by a per-plant GPU spring)
//   branch : attachment pivot + axis + length  (rotates about its pivot)
//   leaf   : island attachment + flutter phase (flutters about its stem)
//
// Branch extraction is TOPOLOGICAL: the welded mesh is split into islands;
// on wood islands the vertices outside the trunk core form connected
// components, and each component that reaches far enough is one branch (a
// branch touches the trunk only through the core, so removing the core cuts
// it free). Leaf islands (small islands: cards, needles, leaf clusters) are
// attached to the nearest branch. A plant with no wood branches (card bush,
// leaf mesh separate from a bare trunk) gets SYNTHETIC branches from the leaf
// clusters, so every plant still moves branch-by-branch.
//
// The skeleton is built in PLANT space (the scatter source space, +Y up) over
// ALL meshes of the source -- bark and leaves are usually separate meshes and
// must share one skeleton -- and then re-expressed in each raster mesh's own
// vertex space, because that is the space the vertex shader works in.
//
// GPU record layout (uint words; mirrored in shaders/foliage_wind.glsl):
//   header [kHeaderWords]
//     0 vertexCount     1 branchCount
//     2..4 base pivot   5..7 up (unit)   8 H   9 trunk radius   10 flags
//   branches [branchCount * kBranchWords]
//     0..2 pivot   3 length   4..6 axis (unit)   7 packed (phase8 | k2<<8 | flex8<<10)
//   vertex words [vertexCount]
//     bits 0-1 level (0 trunk, 1 wood branch, 2 leaf, 3 pinned surface root)
//     bits 2-13 branch id (kNoBranch = none)   bits 14-19 t along branch
//     bits 20-25 leaf weight   bits 26-31 leaf flutter phase
// ===========================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace FoliageWindBake {

constexpr uint32_t kHeaderWords = 16;
constexpr uint32_t kBranchWords = 8;
constexpr uint32_t kNoBranch = 4095;
constexpr uint32_t kMaxBranches = 4000;
constexpr uint32_t kFlagTopology = 1u;   // at least one wood branch found
constexpr uint32_t kFlagSynthetic = 2u;  // synthetic branches from leaf clusters
constexpr uint32_t kFlagHeaderOnly = 4u; // no per-vertex data: trunk-only motion

struct F3 {
    float x = 0, y = 0, z = 0;
};

// Row-major 3x4 affine: plant = M * (local, 1).
struct Affine {
    float m[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
};

struct MeshIn {
    const float* positions = nullptr;  // vertex-local xyz
    size_t vertexCount = 0;
    const uint32_t* indices = nullptr; // optional; null = sequential triangles
    size_t indexCount = 0;
    Affine toPlant;                    // vertex-local -> plant space
    bool assetOrigin = false;          // shared authored root in plant space
};

struct Branch {
    F3 pivot;          // plant space
    F3 axis;           // unit, pivot -> tip
    float length = 0;
    uint32_t phase8 = 0;
    uint32_t k = 1;    // oscillation multiple of the plant phase (1 or 2)
    uint32_t flex8 = 128;
    bool synthetic = false;
};

struct Report {
    std::string mode = "none";   // topology | synthetic | mixed | trunk_only
    size_t meshes = 0;
    size_t vertices = 0;
    size_t islands = 0;
    size_t leafIslands = 0;
    size_t woodIslands = 0;
    size_t branches = 0;
    size_t syntheticBranches = 0;
    size_t trunkVertices = 0;
    size_t branchVertices = 0;
    size_t leafVertices = 0;
    float height = 0;
    float trunkRadius = 0;
    float canopyFactor = 1;
    double buildMs = 0;
};

struct Skeleton {
    bool valid = false;
    F3 base;
    float height = 0;
    float trunkRadius = 0;
    float canopyFactor = 1;
    uint32_t flags = 0;
    std::vector<Branch> branches;
    // Per input mesh: topology-derived vertex words, in that mesh's vertex order.
    std::vector<std::vector<uint32_t>> vertexWords;
    Report report;
};

// Builds the plant skeleton from all meshes of one scatter source.
Skeleton build(const std::vector<MeshIn>& meshes);

// Vertex words for ANY mesh in the same plant (LOD levels): islands are
// recomputed, wood is assigned to the nearest branch segment, leaf islands to
// the branch nearest their centroid -- the same rule the source used.
std::vector<uint32_t> encodeNearest(const Skeleton& skel, const MeshIn& mesh);

// Header + branch table re-expressed in the mesh's vertex space, followed by
// vertexWords (may be empty: header-only record, trunk motion only).
std::vector<uint32_t> makeRecord(const Skeleton& skel, const Affine& toPlant,
                                 const std::vector<uint32_t>& vertexWords);

// Header-only record for a mesh without a skeleton: +Y up in vertex space,
// base at the bbox bottom centre. Used for proxy cards and legacy sources.
std::vector<uint32_t> makeHeaderOnlyRecord(const float bboxMin[3], const float bboxMax[3]);

inline uint32_t packVertex(uint32_t level, uint32_t branch, float t, float leafW,
                           uint32_t leafPhase) {
    const auto q6 = [](float v) {
        v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        return static_cast<uint32_t>(v * 63.0f + 0.5f) & 63u;
    };
    return (level & 3u) | ((branch & 4095u) << 2) | (q6(t) << 14) | (q6(leafW) << 20) |
           ((leafPhase & 63u) << 26);
}

} // namespace FoliageWindBake
