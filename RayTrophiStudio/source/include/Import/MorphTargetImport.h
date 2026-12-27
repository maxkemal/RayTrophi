#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "DNA/GeometryDetail.h"
#include "DNA/MeshShapes.h"
#include "cgltf.h"

namespace rtimport {

// Appends all glTF morph targets, including targets with no non-zero deltas.
inline void appendGltfMorphTargets(const cgltf_node* node, const cgltf_primitive& primitive,
                                   std::size_t vertexCount, DNA::GeometryDetail& geometry) {
    for (cgltf_size targetIndex = 0; targetIndex < primitive.targets_count; ++targetIndex) {
        const cgltf_morph_target& target = primitive.targets[targetIndex];
        const cgltf_accessor* positionTarget = nullptr;
        const cgltf_accessor* normalTarget = nullptr;
        for (cgltf_size a = 0; a < target.attributes_count; ++a) {
            const cgltf_attribute& attr = target.attributes[a];
            if (attr.type == cgltf_attribute_type_position) positionTarget = attr.data;
            else if (attr.type == cgltf_attribute_type_normal) normalTarget = attr.data;
        }
        if (!positionTarget && !normalTarget) continue;
        if ((positionTarget && positionTarget->count != vertexCount) ||
            (normalTarget && normalTarget->count != vertexCount)) continue;
        std::vector<float> positions(positionTarget ? vertexCount * 3 : 0);
        std::vector<float> normals(normalTarget ? vertexCount * 3 : 0);
        if (positionTarget) cgltf_accessor_unpack_floats(positionTarget, positions.data(), positions.size());
        if (normalTarget) cgltf_accessor_unpack_floats(normalTarget, normals.data(), normals.size());
        DNA::MeshShape shape;
        if (node && node->mesh && node->mesh->target_names &&
            targetIndex < node->mesh->target_names_count && node->mesh->target_names[targetIndex]) {
            shape.name = node->mesh->target_names[targetIndex];
        } else {
            shape.name = "target_" + std::to_string(targetIndex);
        }
        shape.kind = "expression";
        shape.weight = (node && node->weights && targetIndex < node->weights_count)
            ? node->weights[targetIndex]
            : ((node && node->mesh && node->mesh->weights && targetIndex < node->mesh->weights_count)
                ? node->mesh->weights[targetIndex] : 0.0f);
        for (std::size_t vertex = 0; vertex < vertexCount; ++vertex) {
            const Vec3 position = positionTarget
                ? Vec3(positions[vertex * 3], positions[vertex * 3 + 1], positions[vertex * 3 + 2])
                : Vec3(0.0f);
            const Vec3 normal = normalTarget
                ? Vec3(normals[vertex * 3], normals[vertex * 3 + 1], normals[vertex * 3 + 2])
                : Vec3(0.0f);
            if (position.length() <= 1e-12f && normal.length() <= 1e-12f) continue;
            shape.deltas.push_back({static_cast<uint32_t>(vertex), position, normal});
        }
        geometry.shapes.push_back(std::move(shape));
    }
}

} // namespace rtimport
