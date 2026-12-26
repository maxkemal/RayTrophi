#include "SpawnBodies.h"
#include "DNA/GeometryDetail.h"
#include "TriangleMesh.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <map>

namespace LiveWorld {

bool copyRest(DNA::GeometryDetail& clone, std::span<const Vec3> positions,
              std::span<const Vec3> normals) {
    if (positions.empty() || positions.size() != clone.get_vertex_count()) return false;
    if (!clone.has_attribute("P_orig")) clone.add_attribute<Vec3>("P_orig");
    std::copy(positions.begin(), positions.end(), clone.get_attribute_data_mut<Vec3>("P_orig"));
    if (normals.size() == positions.size()) {
        if (!clone.has_attribute("N_orig")) clone.add_attribute<Vec3>("N_orig");
        std::copy(normals.begin(), normals.end(), clone.get_attribute_data_mut<Vec3>("N_orig"));
    }
    return true;
}

// One body per node, including nodes split into several material meshes.
// P already includes the requested transform. The body starts at identity.
bool spawnShape(const SpawnBirth& birth, bool dynamic,
                RayTrophiSim::JoltIntegration::JoltBodyDesc& shape) {
    using namespace RayTrophiSim::JoltIntegration;
    shape = {};
    shape.shape = JoltShapeType::Mesh;
    shape.dynamic = dynamic;
    shape.motion_type = dynamic ? JoltMotionType::Dynamic : JoltMotionType::Static;
    for (const auto& mesh : birth.meshes) {
        if (!mesh || !mesh->geometry) return false;
        const auto& g = *mesh->geometry;
        const auto n = g.get_vertex_count();
        const auto offset = shape.mesh_vertices.size();
        if (!n || n > UINT32_MAX - offset || g.indices.empty() || g.indices.size() % 3) {
            return false;
        }
        const auto* points = g.get_attribute_data<Vec3>("P");
        if (!points) return false;
        for (size_t i = 0; i < n; ++i) {
            const auto& p = points[i];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
            shape.mesh_vertices.push_back(p);
        }
        for (const auto index : g.indices) {
            if (index >= n) return false;
            shape.mesh_indices.push_back(static_cast<uint32_t>(offset + index));
        }
    }
    // Moving Mesh builds one hull per connected component. Render seams split
    // the vertices of a closed solid into planar faces with singular inertia.
    // Match the rigid mesh resolver's 0.1 mm weld, across material boundaries.
    if (dynamic) {
        std::map<std::array<int64_t, 3>, uint32_t> ids;
        std::vector<Vec3> welded;
        auto quantize = [](float x) { return std::llround(double(x) * 10000.0); };
        for (auto& index : shape.mesh_indices) {
            const auto& p = shape.mesh_vertices[index];
            if (std::abs(p.x) > 9e14 || std::abs(p.y) > 9e14 || std::abs(p.z) > 9e14) return false;
            const std::array<int64_t, 3> key{quantize(p.x), quantize(p.y), quantize(p.z)};
            auto [it, added] = ids.try_emplace(key, static_cast<uint32_t>(welded.size()));
            if (added) welded.push_back(p);
            index = it->second;
        }
        if (welded.size() < 4) return false;
        shape.mesh_vertices.swap(welded);
    }
    return !shape.mesh_indices.empty();
}

} // namespace LiveWorld
