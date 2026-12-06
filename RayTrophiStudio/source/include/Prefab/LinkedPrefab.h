#pragma once

#include "json.hpp"
#include <cstddef>
#include <memory>

class TriangleMesh;

namespace Prefab {

void resetLinkedPrefabs();
nlohmann::json saveLinkedSources();
void loadLinkedSources(nlohmann::json sources);
void saveLinkedMesh(nlohmann::json &records, std::size_t ordinal, const TriangleMesh &mesh);
void loadLinkedMesh(const nlohmann::json &records, std::size_t ordinal,
                    const std::shared_ptr<TriangleMesh> &mesh);

} // namespace Prefab
