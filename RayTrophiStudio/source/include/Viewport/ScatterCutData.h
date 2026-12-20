#pragma once
#include <cstdint>
#include <vector>
#include <memory>
namespace Streaming::Pages { struct Manifest; }

namespace Backend {
// Transient prototype only. No changes to the persistent meshlet format.
struct ScatterCutData {
    std::vector<uint32_t> words; // preorder nodes, 8 words each
    // Planar position.xyz, normal.xyz, material, uv.xy, then uint32 indices.
    // Leaves come first in DFS order, so even an overflowing command list
    // can cover the entire original mesh with one indexed draw.
    std::vector<uint32_t> geometry;
    std::shared_ptr<const Streaming::Pages::Manifest> pages;
    bool exact = false;
    bool drawable() const { return pages || !geometry.empty(); }
    uint32_t vertices = 0;
    uint32_t material = UINT32_MAX;
};
} // namespace Backend
