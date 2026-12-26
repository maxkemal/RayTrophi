#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_set>

// Meshes that got a new set of triangles in place (wear, boolean, model rebuild, mesh editing).
// The GPU copy of such a mesh cannot be refit, and it must not be: with an equal vertex count and
// other indices a refit would draw wrong without an error. The refit functions look here and
// build that one mesh anew, so the rest of the scene stays as it is. Main thread only.
namespace Backend::MeshTopologyEdits {

inline std::unordered_set<std::string> raster;  // node names: viewport raster copy is old
inline std::unordered_set<std::string> rt;      // node names: Vulkan RT copy is old
inline std::unordered_set<std::string> sceneAs; // raster mesh keys: RayFusion BLAS is old

// Among sceneAs: the raster copy was built from nothing, so no BLAS can be told to be current.
inline constexpr const char* kEveryMesh = "*";

// The raster copy at generation `from` plus `raster` gives generation `to`. Any other change of
// the scene in between breaks the chain, and the raster copy is then built in full.
struct Chain {
    bool active = false;
    uint64_t from = 0, to = 0;
};
inline Chain rasterChain;

// The CPU ray structure covers the whole scene: a row of edits waits and shares one rebuild.
inline std::chrono::steady_clock::time_point bvhHold{};

inline void record(const std::string& node, uint64_t from, uint64_t to) {
    raster.insert(node);
    if (rasterChain.active && rasterChain.to == from) rasterChain.to = to;
    else rasterChain = {true, from, to};
    bvhHold = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
}

inline void rasterRebuilt() {
    raster.clear();
    rasterChain = {};
}

} // namespace Backend::MeshTopologyEdits
