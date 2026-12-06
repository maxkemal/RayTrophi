#include "Blueprint/WorldBlueprint.h"

#include "MeshEdit/FlatMeshValidator.h"
#include "TriangleMesh.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace Blueprint {
namespace {

using json = nlohmann::json;

bool finite(const Vec3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

bool finite(const Vec2& value) {
    return std::isfinite(value.x) && std::isfinite(value.y);
}

json vec3Json(const Vec3& value) {
    return json::array({value.x, value.y, value.z});
}

json vec2Json(const Vec2& value) {
    return json::array({value.x, value.y});
}

} // namespace

static nlohmann::json exportMeshSpace(const MeshList& meshes, bool restSpace) {
    if (meshes.size() > MaxMeshes) {
        throw std::invalid_argument("WorldBlueprint mesh limit exceeded");
    }

    json output = { {"version", 1}, {"meshes", json::array()} };
    auto& specs = output["meshes"];
    std::unordered_set<std::string> names;
    size_t totalVertices = 0;
    size_t totalIndices = 0;

    for (const auto& mesh : meshes) {
        if (!mesh || !mesh->geometry) {
            throw std::invalid_argument("cannot export a null or uninitialized mesh");
        }
        if (!validMeshName(mesh->nodeName)) {
            throw std::invalid_argument("mesh name is empty or invalid");
        }
        if (!names.insert(mesh->nodeName).second) {
            throw std::invalid_argument("mesh name is duplicated: " + mesh->nodeName);
        }

        const auto validation = MeshEdit::validateFlatMesh(*mesh);
        if (!validation.valid) {
            throw std::invalid_argument("flat mesh validation failed for: " + mesh->nodeName);
        }

        const auto vertexCount = mesh->geometry->get_vertex_count();
        const auto indexCount = mesh->geometry->indices.size();
        if (vertexCount < 3 || vertexCount > MaxVertices || indexCount == 0 ||
            indexCount > MaxIndices || indexCount % 3 != 0 ||
            totalVertices > MaxVertices - vertexCount ||
            totalIndices > MaxIndices - indexCount) {
            throw std::invalid_argument("WorldBlueprint geometry limit exceeded");
        }
        totalVertices += vertexCount;
        totalIndices += indexCount;

        const auto* positions = mesh->geometry->get_attribute_data<Vec3>(restSpace ? "P_orig" : "P");
        if (!positions) {
            throw std::invalid_argument("mesh has no current position attribute: " +
                                        mesh->nodeName);
        }
        for (size_t i = 0; i < indexCount; ++i) {
            if (mesh->geometry->indices[i] >= vertexCount) {
                throw std::invalid_argument("mesh has an out-of-range index: " +
                                            mesh->nodeName);
            }
        }
        for (size_t i = 0; i < indexCount; i += 3) {
            const auto a = mesh->geometry->indices[i + 0];
            const auto b = mesh->geometry->indices[i + 1];
            const auto c = mesh->geometry->indices[i + 2];
            const float areaSquared = (positions[b] - positions[a])
                .cross(positions[c] - positions[a]).length_squared();
            if (!std::isfinite(areaSquared) || areaSquared <= 1.0e-14f) {
                throw std::invalid_argument("mesh has a degenerate current triangle: " +
                                            mesh->nodeName);
            }
        }

        json spec = { {"name", mesh->nodeName}, {"positions", json::array()},
                      {"indices", json::array()} };
        auto& positionsJson = spec["positions"];
        for (size_t i = 0; i < vertexCount; ++i) {
            if (!finite(positions[i])) {
                throw std::invalid_argument("mesh contains non-finite current positions: " +
                                            mesh->nodeName);
            }
            positionsJson.push_back(vec3Json(positions[i]));
        }

        auto& indicesJson = spec["indices"];
        for (const uint32_t index : mesh->geometry->indices) {
            indicesJson.push_back(index);
        }

        const auto* normals = mesh->geometry->get_attribute_data<Vec3>(restSpace ? "N_orig" : "N");
        bool emitNormals = normals != nullptr;
        if (emitNormals) {
            for (size_t i = 0; i < vertexCount; ++i) {
                const float lengthSquared = normals[i].length_squared();
                if (!finite(normals[i]) || !std::isfinite(lengthSquared)) {
                    throw std::invalid_argument("mesh contains non-finite current normals: " +
                                                mesh->nodeName);
                }
                if (lengthSquared <= 0.0f) {
                    emitNormals = false;
                }
            }
        }
        if (emitNormals) {
            auto& normalsJson = spec["normals"] = json::array();
            for (size_t i = 0; i < vertexCount; ++i) {
                normalsJson.push_back(vec3Json(normals[i]));
            }
        }

        const auto* uvs = mesh->geometry->get_attribute_data<Vec2>("uv");
        if (uvs) {
            auto& uvsJson = spec["uvs"] = json::array();
            for (size_t i = 0; i < vertexCount; ++i) {
                if (!finite(uvs[i])) {
                    throw std::invalid_argument("mesh contains non-finite UVs: " +
                                                mesh->nodeName);
                }
                uvsJson.push_back(vec2Json(uvs[i]));
            }
        }
        specs.push_back(std::move(spec));
    }
    return output;
}

nlohmann::json exportMeshes(const MeshList& meshes) {
    return exportMeshSpace(meshes, false);
}

nlohmann::json exportRestMeshes(const MeshList& meshes) {
    return exportMeshSpace(meshes, true);
}

} // namespace Blueprint
