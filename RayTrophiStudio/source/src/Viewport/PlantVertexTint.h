#pragma once

#include "Vegetation/PlantCard.h"
#include "PlantTintWord.h"
#include "RasterMeshKeep.h"
#include "Vec3.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace PlantVertexTint {

template<class Geometry>
void stage(const PlantCard::Mesh& mesh, const Geometry& geometry, size_t start,
           const std::vector<uint32_t>& ids, std::vector<uint32_t>& packed) {
    if (PlantCard::lookup(mesh).empty()) {
        return;
    }
    const auto* colors = geometry.template get_attribute_data<Vec3>("Cd");
    if (!colors || start + geometry.get_vertex_count() != ids.size()) {
        return;
    }
    if (packed.size() != start) {
        packed.assign(ids.begin(), ids.begin() + start);
    }
    packed.reserve(ids.size());
    for (size_t i = start; i < ids.size(); ++i) {
        const auto& c = colors[i - start];
        packed.push_back(pack(ids[i], c.x, c.y, c.z));
    }
}

// What stage() reads besides the material ids. 0: the mesh has no tint stream.
template<class Geometry>
uint64_t stamp(const PlantCard::Mesh& mesh, const Geometry& geometry) {
    const auto* colors = geometry.template get_attribute_data<Vec3>("Cd");
    if (!colors || PlantCard::lookup(mesh).empty()) {
        return 0;
    }
    return Backend::RasterKeep::hash(colors, geometry.get_vertex_count() * sizeof(Vec3)) | 1u;
}

// The indexed upload and both LOD levels borrow the same flat mesh. Match
// its exact index storage, even when several species have the same size.
template<class Group>
std::vector<uint32_t> lodStream(const Group& group, const uint32_t* indices,
                                const std::vector<uint32_t>& ids) {
    std::vector<uint32_t> packed;
    if (indices && !ids.empty()) {
        for (const auto& source : group.sources) {
            for (const auto& mesh : source.flat_meshes) {
                if (mesh && mesh->geometry && mesh->geometry->indices.data() == indices) {
                    stage(mesh, *mesh->geometry, 0, ids, packed);
                    return packed;
                }
            }
        }
    }
    return packed;
}

} // namespace PlantVertexTint
