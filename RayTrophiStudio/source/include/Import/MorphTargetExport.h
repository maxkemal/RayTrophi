#pragma once

#include <cstddef>
#include <vector>

#include "DNA/MeshShapes.h"

namespace rtimport {

inline void densifyMorphTarget(const DNA::MeshShape& shape, std::size_t vertexCount,
                               std::vector<Vec3>& positions, std::vector<Vec3>& normals,
                               bool& hasNormals) {
    positions.assign(vertexCount, Vec3(0.0f));
    normals.assign(vertexCount, Vec3(0.0f));
    hasNormals = false;
    for (const DNA::ShapeDelta& delta : shape.deltas) {
        if (delta.vertex >= vertexCount) continue;
        positions[delta.vertex] += delta.position;
        normals[delta.vertex] += delta.normal;
        hasNormals = hasNormals || delta.normal.length() > 1e-12f;
    }
}

inline bool matchingShapeChannels(const std::vector<DNA::MeshShape>& a,
                                  const std::vector<DNA::MeshShape>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].name != b[i].name || a[i].weight != b[i].weight) return false;
    }
    return true;
}
} // namespace rtimport
