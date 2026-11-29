#pragma once

#include "json.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class TriangleMesh;

namespace Blueprint {

using MeshList = std::vector<std::shared_ptr<TriangleMesh>>;

inline constexpr std::size_t MaxMeshes = 512;
inline constexpr std::size_t MaxVertices = 1000000;
inline constexpr std::size_t MaxIndices = 3000000;

bool validMeshName(const std::string& name);
struct CompiledDocument {
    MeshList meshes;
    nlohmann::json components;
};
// Builds detached flat meshes and normalized components keyed by mesh name.
// The caller owns publication and undo.
CompiledDocument compileDocument(const nlohmann::json& document);
nlohmann::json patchDocument(const nlohmann::json& document,
                             const nlohmann::json& operations);
nlohmann::json exportMeshes(const MeshList& meshes);

} // namespace Blueprint
