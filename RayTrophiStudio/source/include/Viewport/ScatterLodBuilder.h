#pragma once

// ===========================================================================
// Scatter LOD mesh builder: COMPONENT THINNING, not surface simplification.
//
// Foliage is made of many small disconnected pieces (blade cards, leaf cards,
// petals). Collapsing edges on such a mesh destroys the silhouette and the
// alpha-tested cards long before it saves anything; dropping whole pieces is
// what reads correctly at distance (the same idea as leaf-card reduction in
// SpeedTree-style LODs).
//
//   1. Weld vertices by POSITION (indices are never trusted as connectivity:
//      UV/normal seams split vertices, sequential meshes share nothing).
//   2. Connected components over welded triangles.
//   3. Large components (>= kAnchorAreaShare of the area: trunk, stem, rock
//      body) are always kept. The rest are ranked by a stable hash and kept
//      until `keep` of their area is reached. A smaller keep keeps a PREFIX of
//      the same ranking, so LOD2's pieces are a subset of LOD1's.
//   4. Kept thinnable pieces are widened horizontally about their own
//      centroid to give back part of the lost coverage -- otherwise a distant
//      meadow reads sparse, which is the insidious failure here (it looks
//      plausible, nobody files it as a bug).
//
// Pure CPU, no Vulkan: testable on its own.
// ===========================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ScatterLodBuilder {

inline constexpr std::size_t kMinSourceTriangles = 32;
inline constexpr std::size_t kMinComponents = 6;
inline constexpr float kAnchorAreaShare = 0.08f;
// A level must cut at least this share of the source triangles, or it is not
// worth a draw slot and a dissolve band.
inline constexpr float kMaxTriangleRatio = 0.85f;
// Coverage compensation: widen = min(kMaxWiden, (1 / keptShare)^kWidenExponent).
inline constexpr float kWidenExponent = 0.75f;
inline constexpr float kMaxWiden = 2.5f;

struct Input {
    const float* positions = nullptr;   // xyz per vertex
    const float* normals = nullptr;     // xyz per vertex, optional
    const float* uvs = nullptr;         // uv per vertex, optional
    const std::uint32_t* matIds = nullptr; // per vertex, optional
    std::size_t vertexCount = 0;
    const std::uint32_t* indices = nullptr; // null => sequential triangles
    std::size_t indexCount = 0;
    // Only authored vegetation may drop disconnected pieces. A rigid mesh
    // with multiple islands (e.g. windows or gravel) keeps them all.
    bool foliage = false;
    bool tree = false; // explicit tree staging only, never a grass/flower heuristic
};

struct Output {
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<std::uint32_t> matIds;
    std::vector<std::uint32_t> indices;
    std::size_t sourceTriangles = 0;
    std::size_t triangles = 0;
    std::size_t components = 0;
    std::size_t keptComponents = 0;
    float keptAreaShare = 1.0f;  // of the thinnable area
    float widen = 1.0f;
    bool usedSimplifier = false; // true => QEM edge collapse, false => component thinning
};

// false => no LOD for this keep fraction; `why` says which gate refused.
bool build(const Input& in, float keep, std::uint32_t seed, Output& out, std::string* why);

} // namespace ScatterLodBuilder
