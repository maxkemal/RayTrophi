#pragma once

#include "RigidBodySystem.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_data.h"

#include <array>
#include <cmath>
#include <memory>

namespace SkinnedImpact {

inline bool impactFrame(const SceneData& scene, const TriangleMesh& mesh,
                        Matrix4x4& world, float& scale, std::string& error) {
    world = mesh.transform->getFinal();
    for (const auto& body : scene.rigid_bodies) {
        if (body.source_name == mesh.nodeName && body.has_written &&
            body.render_writeback == RayTrophiSim::RigidRenderWriteback::Bake) {
            world = body.last_rigid_delta * world;
            break;
        }
    }
    const Vec3 x = world.transform_vector(Vec3(1.f, 0.f, 0.f));
    const Vec3 y = world.transform_vector(Vec3(0.f, 1.f, 0.f));
    const Vec3 z = world.transform_vector(Vec3(0.f, 0.f, 1.f));
    scale = x.length();
    const float tolerance = scale * 1.e-3f;
    if (!std::isfinite(scale) || scale < 1.e-5f ||
        std::abs(y.length() - scale) > tolerance ||
        std::abs(z.length() - scale) > tolerance ||
        std::abs(x.dot(y)) > tolerance * scale ||
        std::abs(x.dot(z)) > tolerance * scale ||
        std::abs(y.dot(z)) > tolerance * scale || x.cross(y).dot(z) <= 0.f) {
        error = "impact_paint_requires_uniform_rigid_transform";
        return false;
    }
    return true;
}

// The GPU impact atlas stores bind-space positions. Project onto the current
// local pose and carry the barycentric coordinates back to the same bind face.
struct ImpactProjection {
    const TriangleMesh* mesh = nullptr;
    int slot = -1;
    std::array<uint32_t, 3> vertices{};
    Vec2 weights{0.f, 0.f};
    Vec3 worldPoint;
    Vec3 worldNormal;
    Vec3 point;
    Vec3 normal;
    float scale = 1.f;
    float distance2 = 0.f;
    bool projected = false;
};

inline Vec2 closestWeights(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& p) {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const float d1 = ab.dot(p - a);
    const float d2 = ac.dot(p - a);
    if (d1 <= 0.f && d2 <= 0.f) {
        return Vec2(0.f, 0.f);
    }
    const float d3 = ab.dot(p - b);
    const float d4 = ac.dot(p - b);
    if (d3 >= 0.f && d4 <= d3) {
        return Vec2(1.f, 0.f);
    }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        return Vec2(d1 / (d1 - d3), 0.f);
    }
    const float d5 = ab.dot(p - c);
    const float d6 = ac.dot(p - c);
    if (d6 >= 0.f && d5 <= d6) {
        return Vec2(0.f, 1.f);
    }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        return Vec2(0.f, d2 / (d2 - d6));
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && d4 >= d3 && d5 >= d6) {
        const float v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Vec2(1.f - v, v);
    }
    return Vec2(vb / (va + vb + vc), vc / (va + vb + vc));
}

inline bool projectSkin(const TriangleMesh& mesh, int material, const Vec3& point,
                        const Vec3& normal, float scale, float depth,
                        const Matrix4x4& world, ImpactProjection& best) {
    const auto& g = *mesh.geometry;
    const auto* pose = g.get_positions();
    const auto* bind = g.get_positions_orig();
    const auto* slots = g.get_attribute_data<uint16_t>("materialID");
    const auto count = g.get_vertex_count();
    if (!pose || !bind || count != g.get_positions_orig_count() ||
        count != g.get_core_attribute_count(DNA::Attr::P)) {
        return false;
    }
    for (std::size_t i = 0; i + 2 < g.indices.size(); i += 3) {
        const auto a = g.indices[i];
        const auto b = g.indices[i + 1];
        const auto c = g.indices[i + 2];
        if (a >= count || b >= count || c >= count) {
            return false;
        }
        if (material >= 0 && (slots ? slots[a] : 0) != material) {
            continue;
        }
        const Vec3 ab = pose[b] - pose[a];
        const Vec3 ac = pose[c] - pose[a];
        const Vec3 face = ab.cross(ac);
        if (face.length_squared() < 1.e-18f) {
            continue;
        }
        // Physics may report a point on a coarse collision shell. Search inward
        // along its normal before falling back to the nearest local face.
        Vec2 w(0.f, 0.f);
        bool projected = false;
        const float denom = face.dot(normal);
        if (depth > 0.f && std::abs(denom) > 1.e-10f) {
            const Vec3 offset = point - pose[a];
            const float t = face.dot(offset) / denom;
            if (t * scale >= -1.e-4f && t * scale <= depth) {
                w = Vec2(offset.cross(ac).dot(normal) / denom,
                         ab.cross(offset).dot(normal) / denom);
                projected = w.u >= 0.f && w.v >= 0.f && w.u + w.v <= 1.f;
            }
        }
        if (!projected) {
            // A ray match already wins unless this face contains the contact itself.
            const float plane = face.dot(point - pose[a]) * scale;
            if (best.projected && plane * plane > 1.e-8f * face.length_squared()) {
                continue;
            }
            w = closestWeights(pose[a], pose[b], pose[c], point);
        }
        const Vec3 delta = pose[a] + ab * w.u + ac * w.v - point;
        // A previously refined point on a shared edge must win over a deeper panel.
        projected = projected || (depth > 0.f && delta.length_squared() * scale * scale < 1.e-8f);
        const float distance2 = delta.length_squared() * scale * scale;
        if ((!projected && best.projected) || !std::isfinite(distance2) ||
            (projected == best.projected && distance2 > best.distance2)) {
            continue;
        }
        const Vec3 u = bind[b] - bind[a];
        const Vec3 v = bind[c] - bind[a];
        const Vec3 axis = u.cross(v);
        const float axis2 = axis.length_squared();
        if (!std::isfinite(axis2) || axis2 < 1.e-18f) {
            continue;
        }
        best.mesh = &mesh;
        best.slot = slots ? slots[a] : 0;
        best.vertices = {a, b, c};
        best.weights = w;
        best.worldPoint = world.transform_point(pose[a] + ab * w.u + ac * w.v);
        best.point = bind[a] + u * w.u + v * w.v;
        const float sign = face.dot(normal) < 0.f ? -1.f : 1.f;
        // Vec3::normalize treats small bevel face areas as zero. Normalize before
        // transforming so even millimetre-scale triangles have a valid hit normal.
        const Vec3 unit = face * (sign / std::sqrt(face.length_squared()));
        best.worldNormal = world.transform_vector(unit) * (1.f / scale);
        best.normal = axis * (sign / std::sqrt(axis2));
        // Match the authored atlas normals even on reversed or two-sided panels.
        const auto* normals = g.get_normals_orig();
        if (normals && g.get_core_attribute_count(DNA::Attr::N_orig) == count) {
            const Vec3 n = normals[a] + (normals[b] - normals[a]) * w.u +
                           (normals[c] - normals[a]) * w.v;
            if (n.length_squared() > 1.e-10f) {
                best.normal = n * (1.f / std::sqrt(n.length_squared()));
            }
        }
        best.scale = scale;
        best.distance2 = distance2;
        best.projected = projected;
        if (distance2 < 1.e-12f) {
            return true;
        }
    }
    return true;
}

// Only refine a confirmed physics hit. A gap between panels keeps the original hit
// semantics, with a bounded nearest-face fallback for the visual contact.
inline std::shared_ptr<TriangleMesh> locate(const SceneData& scene, const std::string& name,
                                           const Vec3& position, const Vec3& normal,
                                           float depth, ImpactProjection& hit) {
    std::shared_ptr<TriangleMesh> result;
    hit.distance2 = depth * depth;
    for (const auto& item : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(item);
        if (!mesh || mesh->nodeName != name || !mesh->geometry || !mesh->transform ||
            !mesh->hasSkinWeights()) {
            continue;
        }
        Matrix4x4 world;
        float scale = 1.f;
        std::string error;
        if (!impactFrame(scene, *mesh, world, scale, error)) {
            continue;
        }
        const Vec3 point = world.inverse().transform_point(position);
        const Vec3 axis = world.transpose().transform_vector(normal);
        if (axis.length_squared() < 1.e-12f ||
            !projectSkin(*mesh, -1, point, axis * (1.f / std::sqrt(axis.length_squared())),
                         scale, depth, world, hit)) {
            return {};
        }
        if (hit.mesh == mesh.get()) {
            result = mesh;
        }
    }
    return result;
}

inline void refine(const SceneData* scene, const std::string& name, const Vec3& origin,
                   const Vec3& direction, Vec3& position, Vec3& normal, float& distance) {
    ImpactProjection hit;
    if (scene && !name.empty() && locate(*scene, name, position, direction * -1.f, .9f, hit)) {
        position = hit.worldPoint;
        normal = hit.worldNormal;
        distance = (position - origin).length();
    }
}

} // namespace SkinnedImpact
