#include "Api/RtApiMeshShapes.h"
#include "DNA/ShapeStaticRevision.h"

#include "RtApiInternal.h"
#include "TriangleMesh.h"
#include "Renderer.h"

#include <algorithm>
#include <cmath>

namespace rtapi {
namespace {

TriangleMesh* findMesh(const std::string& name) {
    if (!g_ctx) return nullptr;
    for (auto& object : g_ctx->scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (mesh && mesh->nodeName == name) return mesh.get();
    }
    return nullptr;
}

Result mutableMesh(const std::string& name, TriangleMesh*& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    out = findMesh(name);
    if (!out || !out->geometry) return Result::fail("object not found: " + name);
    const auto count = out->geometry->get_vertex_count();
    if (!count || out->geometry->get_core_attribute_count(DNA::Attr::P_orig) < count ||
        out->geometry->get_core_attribute_count(DNA::Attr::N_orig) < count ||
        out->geometry->get_core_attribute_count(DNA::Attr::P) < count ||
        out->geometry->get_core_attribute_count(DNA::Attr::N) < count)
        return Result::fail("mesh requires P_orig and N_orig buffers");
    return Result::success();
}

void refreshGeometry(TriangleMesh* changed_mesh) {
    // Re-evaluate the flat CPU position/normal buffers before publishing the
    // same geometry generation to BVH, raster and ray tracing consumers.
    // The renderer owns the authoritative pose palette.
    if (changed_mesh) changed_mesh->applySkinning(g_ctx->renderer.finalBoneMatrices);
    scheduleSceneMutationRebuilds(*g_ctx, true);
}

Result validateShape(const DNA::MeshShape& shape) {
    if (shape.kind != "expression" && shape.kind != "corrective" && shape.kind != "body")
        return Result::fail("shape kind must be expression, corrective or body");
    if (!std::isfinite(shape.weight) || shape.weight < 0.0f || shape.weight > 1.0f)
        return Result::fail("shape weight must be finite and in [0,1]");
    const float axis_length = shape.axis.x * shape.axis.x + shape.axis.y * shape.axis.y +
                              shape.axis.z * shape.axis.z;
    if (!std::isfinite(shape.axis.x) || !std::isfinite(shape.axis.y) ||
        !std::isfinite(shape.axis.z) || !std::isfinite(shape.start_degrees) ||
        !std::isfinite(shape.end_degrees))
        return Result::fail("shape driver contains a non-finite value");
    if (shape.kind == "corrective" &&
        (shape.joint.empty() || axis_length < 1.0e-12f ||
         shape.end_degrees <= shape.start_degrees))
        return Result::fail("corrective shape requires joint, non-zero axis and increasing angle range");
    return Result::success();
}

} // namespace

Result listMeshShapes(const std::string& object, std::vector<MeshShapeInfo>& out) {
    TriangleMesh* mesh = findMesh(object);
    if (!mesh || !mesh->geometry) return Result::fail("object not found: " + object);

    out.clear();
    out.reserve(mesh->geometry->shapes.size());
    for (const DNA::MeshShape& shape : mesh->geometry->shapes) {
        MeshShapeInfo info;
        info.name = shape.name;
        info.kind = shape.kind;
        info.weight = shape.weight;
        info.delta_count = shape.deltas.size();
        info.joint = shape.joint;
        info.axis = shape.axis;
        info.start_degrees = shape.start_degrees;
        info.end_degrees = shape.end_degrees;
        out.push_back(std::move(info));
    }
    return Result::success();
}

Result addMeshShape(const std::string& object, const DNA::MeshShape& shape,
                    std::size_t& out_index) {
    TriangleMesh* mesh = nullptr;
    Result result = mutableMesh(object, mesh);
    if (!result.ok) return result;
    if (shape.name.empty()) return Result::fail("shape name must not be empty");
    Result shape_result = validateShape(shape);
    if (!shape_result.ok) return shape_result;
    const std::size_t vertex_count = mesh->geometry->get_vertex_count();
    for (const DNA::ShapeDelta& delta : shape.deltas) {
        if (delta.vertex >= vertex_count)
            return Result::fail("shape delta vertex is outside the mesh");
        if (!std::isfinite(delta.position.x) || !std::isfinite(delta.position.y) ||
            !std::isfinite(delta.position.z) || !std::isfinite(delta.normal.x) ||
            !std::isfinite(delta.normal.y) || !std::isfinite(delta.normal.z))
            return Result::fail("shape delta contains a non-finite value");
    }
    const auto duplicate = std::find_if(mesh->geometry->shapes.begin(),
                                        mesh->geometry->shapes.end(),
                                        [&](const DNA::MeshShape& current) {
                                            return current.name == shape.name;
                                        });
    if (duplicate != mesh->geometry->shapes.end())
        return Result::fail("shape already exists: " + shape.name);
    mesh->geometry->shapes.push_back(shape);
    DNA::markShapeStaticChanged();
    out_index = mesh->geometry->shapes.size() - 1;
    refreshGeometry(mesh);
    return Result::success();
}

Result setMeshShapeWeight(const std::string& object, const std::string& shape_name,
                          float weight) {
    TriangleMesh* mesh = nullptr;
    Result result = mutableMesh(object, mesh);
    if (!result.ok) return result;
    if (shape_name.empty()) return Result::fail("shape name must not be empty");
    if (!std::isfinite(weight) || weight < 0.0f || weight > 1.0f)
        return Result::fail("shape weight must be finite and in [0,1]");
    const auto it = std::find_if(mesh->geometry->shapes.begin(),
                                 mesh->geometry->shapes.end(),
                                 [&](const DNA::MeshShape& current) {
                                     return current.name == shape_name;
                                 });
    if (it == mesh->geometry->shapes.end())
        return Result::fail("shape not found: " + shape_name);
    // Multi-material glTF nodes have one flat part per primitive and shared channel names.
    for (const auto& objectPart : g_ctx->scene.world.objects) {
        auto* part = dynamic_cast<TriangleMesh*>(objectPart.get());
        if (!part || !part->geometry || part->nodeName != object ||
            part->transform != mesh->transform) continue;
        for (auto& shape : part->geometry->shapes) {
            if (shape.name != shape_name) continue;
            shape.weight = weight;
            part->applySkinning(g_ctx->renderer.finalBoneMatrices);
        }
    }
    scheduleSceneMutationRebuilds(*g_ctx, true);
    return Result::success();
}

} // namespace rtapi
