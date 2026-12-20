#pragma once

// ===========================================================================
// Self-contained Garland-Heckbert QEM (Quadric Error Metric) mesh simplifier
// for closed / single-piece scatter sources (rocks, stones, moss, tree
// trunks, small one-piece herbs) where component thinning cannot reduce
// triangle count.
//
// Features:
//   * Zero external dependencies (portable across Windows x64 and Android NDK).
//   * Position welding so UV/normal seams do not tear the topology, with high
//     boundary-plane penalties on open edges and material/UV seam preservation.
//   * Normal-flip guard and material-ID preservation per collapse.
//   * Pure CPU, no Vulkan: testable standalone.
// ===========================================================================

#include "Viewport/ScatterLodBuilder.h"

#include <string>

namespace ScatterLodSimplifier {

// Simplifies `in` down to roughly `keep` * sourceTriangles using iterative
// QEM edge collapse. Returns false if the mesh cannot be reduced below
// ScatterLodBuilder::kMaxTriangleRatio of its source triangles.
// With regionError, preserve the input indexing and lock all open edges.
// The returned value is the peak square-root QEM residual for this step.
bool simplify(const ScatterLodBuilder::Input& in,
              float keep,
              ScatterLodBuilder::Output& out,
              std::string* why = nullptr,
              float* regionError = nullptr,
              std::vector<std::uint32_t>* boundaryIds = nullptr);

} // namespace ScatterLodSimplifier
