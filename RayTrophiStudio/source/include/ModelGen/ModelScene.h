#pragma once

#include "json.hpp"

#include <cstddef>

class TriangleMesh;

// Keeps the text of model.* objects in the project file. Called by ProjectManager only; Studio only.
namespace ModelScene {

void clear(); // a new or another project starts without remembered texts
void saveMesh(nlohmann::json& records, std::size_t ordinal, const TriangleMesh& mesh);
void loadMesh(const nlohmann::json& records, std::size_t ordinal, const TriangleMesh& mesh);

} // namespace ModelScene
