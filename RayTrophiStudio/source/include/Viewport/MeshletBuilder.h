#pragma once

// ===========================================================================
// MeshletBuilder: 64-vertex / 124-triangle Meshlet & adaptive Cluster DAG
// generator (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 3A).
//
// Zero external dependencies (portable Windows x64 + Android NDK), built on
// top of ScatterLodSimplifier (QEM). Outputs compact meshlet descriptors with
// per-cluster bounding spheres, normal cones (for backface cone culling), and
// monotonic screen-space error bounds ready for Mega-Buffer MDI streaming.
// ===========================================================================

#include "Viewport/ScatterLodBuilder.h"
#include "Viewport/ScatterCutData.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace MeshletBuilder {

inline constexpr std::uint32_t kMaxMeshletVertices  = 64u;
inline constexpr std::uint32_t kMaxMeshletTriangles = 124u;

struct MeshletDesc {
    std::uint32_t vertexOffset   = 0;
    std::uint32_t vertexCount    = 0;
    std::uint32_t triangleOffset = 0; // byte offset in localTriangleIndices (3 bytes per tri)
    std::uint32_t triangleCount  = 0;
    float         boundCenter[3] = {0.0f, 0.0f, 0.0f};
    float         boundRadius    = 0.0f;
    float         coneAxis[3]    = {0.0f, 1.0f, 0.0f};
    float         coneCutoff     = 1.0f; // >= 1.0 => cannot backface-cone cull
    std::uint32_t lodLevel       = 0;    // 0 = leaf, higher levels share a regional cut
    std::uint32_t groupAnchor    = 0;    // LOD0 representative in this DAG
    float         error          = 0.0f;
    float         parentError    = 1.0e30f;
    std::uint32_t matId          = 0;
};

struct DagOutput {
    std::vector<float>         positions;
    std::vector<float>         normals;
    std::vector<float>         uvs;
    std::vector<std::uint32_t> matIds;
    std::vector<std::uint32_t> uniqueVertexIndices;
    std::vector<std::uint8_t>  localTriangleIndices;
    std::vector<MeshletDesc>   meshlets;

    std::size_t   sourceTriangles = 0;
    std::uint32_t lod0Meshlets    = 0;
    std::uint32_t lod1Meshlets    = 0;
};

// Partitions `in` into spatially coherent LOD0 meshlets and builds a simplified
// chain per region. Regions unable to preserve their borders stay at LOD0.
inline constexpr std::uint32_t kMaxLevels = 6u;
bool buildDag(const ScatterLodBuilder::Input& in,
              DagOutput& out,
              std::string* why = nullptr);

// Scatter experiment uses narrower regions without changing existing cache entries.
bool buildScatterDag(const ScatterLodBuilder::Input& in, DagOutput& out, std::string* why);

// Preorder table with optional draw streams. Temporary geometry never enters the v2 cache.
bool buildScatterHierarchy(const ScatterLodBuilder::Input& in,
                           Backend::ScatterCutData& result, bool retainDraw, bool exact, std::string* why);

} // namespace MeshletBuilder
