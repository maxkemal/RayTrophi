#include "DNA/GeometryDetail.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include "scene_data.h"
#include "TriangleMesh.h"

namespace DNA {
bool driveCorrectives(SceneData& scene, size_t modelIndex, const std::vector<Matrix4x4>& palette) {
    bool changed = false;
    const auto& model = scene.importedModelContexts[modelIndex];
    const auto& bones = scene.boneData.boneNameToIndex;
    for (const auto& member : model.members) {
        auto* mesh = dynamic_cast<TriangleMesh*>(member.get());
        if (!mesh || !mesh->geometry) continue;
        for (auto& shape : mesh->geometry->shapes) {
            if (shape.kind != "corrective" || shape.joint.empty()) continue;
            std::string joint = shape.joint;
            for (const auto& role : model.rigAnatomy.roles) {
                if (role.role == shape.joint) {
                    joint = role.bone;
                    break;
                }
            }
            auto it = bones.find(model.importName + "_" + joint);
            if (it == bones.end()) it = bones.find(joint);
            if (it == bones.end() || it->second >= palette.size()) continue;
            Matrix4x4 rotation = palette[it->second];
            // Remove inherited motion when local joint and parent globals are available.
            const auto current = model.rigJointGlobals.find(it->first);
            if (current != model.rigJointGlobals.end()) {
                for (const auto& node : model.skeletonNodes) {
                    if (node.name != it->first) continue;
                    const auto parent = model.rigJointGlobals.find(node.parentName);
                    if (parent != model.rigJointGlobals.end()) {
                        rotation = node.localBindTransform.inverse() *
                                   parent->second.inverse() * current->second;
                    }
                    break;
                }
            }
            const auto& m = rotation.m;
            const Vec3 a = shape.axis.normalize();
            const float sine = a.x * (m[2][1] - m[1][2]) + a.y * (m[0][2] - m[2][0]) +
                               a.z * (m[1][0] - m[0][1]);
            const float cosine = m[0][0] + m[1][1] + m[2][2] - 1.f;
            const float angle = std::atan2(sine, cosine) * 57.2957795f;
            const float span = shape.end_degrees - shape.start_degrees;
            if (std::abs(span) < 1e-6f) continue;
            const float weight = std::clamp((angle - shape.start_degrees) / span, 0.f, 1.f);
            if (std::isfinite(weight) && weight != shape.weight) {
                shape.weight = weight;
                changed = true;
            }
        }
    }
    return changed;
}

uint64_t shapeHash(const GeometryDetail& geometry, uint64_t seed) {
    for (const auto& shape : geometry.shapes) {
        uint32_t bits = 0;
        std::memcpy(&bits, &shape.weight, sizeof(bits));
        seed = (seed ^ bits) * 1099511628211ull;
        seed = (seed ^ shape.deltas.size()) * 1099511628211ull;
    }
    return seed;
}

void ShapeBase::evaluate(const GeometryDetail& geometry, const Vec3*& p, const Vec3*& n) {
    const size_t count = geometry.get_vertex_count();
    if (geometry.shapes.empty() || !p || !count) return;
    if (p == geometry.get_positions_orig() && geometry.get_positions_orig_count() < count) {
        p = nullptr;
        return;
    }
    positions.assign(p, p + count);
    if (n && n == geometry.get_normals_orig() &&
        geometry.get_core_attribute_count(Attr::N_orig) < count) {
        n = nullptr;
    }
    if (n) normals.assign(n, n + count);
    for (const auto& shape : geometry.shapes) {
        if (shape.weight == 0) continue;
        for (const auto& d : shape.deltas) {
            if (d.vertex >= count) continue;
            positions[d.vertex] += d.position * shape.weight;
            if (n) normals[d.vertex] += d.normal * shape.weight;
        }
    }
    p = positions.data();
    if (n) {
        #pragma omp parallel for schedule(static) if(normals.size()>=8192)
        for (int i=0;i<int(normals.size());++i) {
            normals[i] = normals[i].normalize();
        }
        n = normals.data();
    }
}
}
