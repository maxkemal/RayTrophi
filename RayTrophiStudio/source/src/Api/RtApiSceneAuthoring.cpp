#include "Api/RtApiSceneAuthoring.h"
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiInternal.h"
#include "Blueprint/WorldBlueprint.h"
#include "MeshEdit/SplineObject.h"
#include "MeshEdit/SplineSurfaceAuthoring.h"
#include "Quaternion.h"
#include "Transform.h"
#include "TriangleMesh.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include "Api/RtApiNodes.h"
#include "Api/RtApiScene.h"

namespace {

using json = nlohmann::json;
using MeshEdit::SurfaceHitKind;

bool finite(const Vec3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

bool finite(const Matrix4x4& value) {
    for (const auto& row : value.m) {
        for (const float component : row) {
            if (!std::isfinite(component)) {
                return false;
            }
        }
    }
    return true;
}

bool isIdentity(const Matrix4x4& value) {
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            if (value.m[row][col] != (row == col ? 1.0f : 0.0f)) {
                return false;
            }
        }
    }
    return true;
}

Vec3 readVector(const json& options, const char* field) {
    const auto& value = options.at(field);
    if (!value.is_array() || value.size() != 3 ||
        !value[0].is_number() || !value[1].is_number() || !value[2].is_number()) {
        throw std::invalid_argument(std::string(field) + " must be a finite 3D vector");
    }
    const Vec3 vector(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    if (!finite(vector)) {
        throw std::invalid_argument(std::string(field) + " must be a finite 3D vector");
    }
    return vector;
}

const char* hitLabel(SurfaceHitKind kind) {
    switch (kind) {
    case SurfaceHitKind::Mesh:
        return "mesh";
    case SurfaceHitKind::Terrain:
        return "terrain";
    case SurfaceHitKind::GroundPlane:
        return "ground_plane";
    case SurfaceHitKind::None:
        return "none";
    }
    return "none";
}

const TriangleMesh* findPlacementTarget(SceneData& scene, const std::string& name) {
    const TriangleMesh* target = nullptr;
    if (scene.isEditorPendingDeleteObjectName(name)) {
        return nullptr;
    }
    for (const auto& object : scene.world.objects) {
        const auto spline = std::dynamic_pointer_cast<MeshEdit::SplineObject>(object);
        if (spline && spline->nodeName == name) {
            throw std::invalid_argument("name belongs to a spline: " + name);
        }
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (mesh && mesh->nodeName == name) {
            if (target && target != mesh.get()) {
                throw std::invalid_argument("ambiguous mesh name: " + name);
            }
            target = mesh.get();
        }
    }
    return target;
}

void validatePlacementTarget(const SceneData& scene, const TriangleMesh& mesh) {
    if (mesh.transient || mesh.terrain_id >= 0 || !mesh.geometry || !mesh.transform ||
        mesh.hasSkinWeights()) {
        throw std::invalid_argument("placement requires an authored, unskinned flat mesh");
    }
    if (!isIdentity(mesh.transform->current)) {
        throw std::invalid_argument("placement requires a mesh without an active animation pose");
    }
    const auto rigid = std::any_of(scene.rigid_bodies.begin(), scene.rigid_bodies.end(),
                                  [&](const auto& body) {
        return body.source_name == mesh.nodeName;
    });
    if (rigid) {
        throw std::invalid_argument("placement is unavailable for a physics-driven mesh");
    }
    for (const auto& object : scene.world.objects) {
        const auto other = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (other && other.get() != &mesh && other->transform == mesh.transform) {
            throw std::invalid_argument("placement is unavailable for a shared mesh transform");
        }
    }
}

} // namespace

namespace rtapi {

Result createSceneMesh(const json& mesh, json& output) {
    json result;
    const auto status = applyBlueprint({{"version", 1}, {"meshes", json::array({mesh})}}, result);
    if (status.ok) {
        output = {{"name", std::move(result["created"][0])}};
    }
    return status;
}

Result placeObjectOnSurface(const json& options, json& output) {
    if (!g_ctx || !g_history) {
        return Result::fail("rtapi is not bound to SceneHistory");
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        const auto name = options.at("name").get<std::string>();
        if (!Blueprint::validMeshName(name)) {
            return Result::fail("mesh name is empty or invalid");
        }
        const auto* mesh = findPlacementTarget(g_ctx->scene, name);
        if (!mesh) {
            return Result::fail("mesh not found: " + name);
        }
        validatePlacementTarget(g_ctx->scene, *mesh);

        const Vec3 origin = readVector(options, "origin");
        const Vec3 direction = readVector(options, "direction");
        const float length = direction.length();
        if (options.contains("offset") && !options["offset"].is_number()) {
            return Result::fail("placement offset must be numeric");
        }
        const float offset = options.value("offset", 0.0f);
        if (options.contains("align_to_normal") && !options["align_to_normal"].is_boolean()) {
            return Result::fail("align_to_normal must be boolean");
        }
        const bool align = options.value("align_to_normal", true);
        if (!std::isfinite(length) || length <= 1e-6f || !std::isfinite(offset)) {
            return Result::fail("placement requires a nonzero ray direction and finite offset");
        }
        MeshEdit::SurfaceFilter filter;
        if (!MeshEdit::parseSurfaceFilter(options.value("filter", std::string{}), filter)) {
            return Result::fail("unknown surface filter");
        }
        MeshEdit::SurfaceSnapResult hit;
        if (!MeshEdit::raycastSurface(g_ctx->scene, Ray(origin, direction / length),
                                      filter, hit, mesh)) {
            return Result::fail("placement ray did not hit a surface");
        }

        const float normalLength = hit.normal.length();
        if (!std::isfinite(normalLength) || normalLength <= 1e-6f ||
            !std::isfinite(hit.distance)) {
            return Result::fail("placement surface has an invalid normal or distance");
        }
        const Vec3 normal = hit.normal / normalLength;
        const Vec3 destination = hit.position + normal * offset;
        const auto& transform = *mesh->transform;
        const auto& before = transform.base;
        const float determinant = before.determinant();
        if (!finite(before) || !std::isfinite(determinant) || determinant == 0.0f) {
            return Result::fail("placement requires an invertible mesh transform");
        }
        const Vec3 oldPivot = before.transform_point(transform.pivot_offset);
        auto rotation = Matrix4x4::identity();
        if (align) {
            const Vec3 up = before.transform_vector(Vec3(0.0f, 1.0f, 0.0f));
            const float upLength = up.length();
            if (!std::isfinite(upLength) || upLength <= 1e-6f) {
                return Result::fail("mesh local up axis is invalid");
            }
            rotation = Quaternion::rotationBetween(up / upLength, normal).toMatrix();
        }
        const auto after = Matrix4x4::translation(destination) * rotation *
            Matrix4x4::translation(-oldPivot) * before;
        if (!finite(destination) || !finite(after)) {
            return Result::fail("placement produced a non-finite transform");
        }

        json result = {
            {"name", name},
            {"kind", hitLabel(hit.kind)},
            {"object", hit.object_name},
            {"position", {destination.x, destination.y, destination.z}},
            {"normal", {normal.x, normal.y, normal.z}},
            {"distance", hit.distance},
        };
        const auto status = setObjectTransform(name, after);
        if (status.ok) {
            output = std::move(result);
        }
        return status;
    } catch (const json::exception& error) {
        return Result::fail(std::string("invalid surface placement: ") + error.what());
    } catch (const std::invalid_argument& error) {
        return Result::fail(error.what());
    }
}

} // namespace rtapi
