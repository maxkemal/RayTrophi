#pragma once

#include "json.hpp"
#include <memory>
#include <mutex>

class TriangleMesh;
struct UIContext;

namespace Vegetation {
std::shared_ptr<TriangleMesh> windTarget(UIContext& ctx, const std::string& key);
// The asynchronous CPU builder copies object handles, not their geometry.
std::mutex& topologyMutex();
void saveSceneMesh(nlohmann::json& records, size_t ordinal,
                   const std::shared_ptr<TriangleMesh>& mesh);
void loadSceneMesh(const nlohmann::json& records, size_t ordinal,
                   const std::shared_ptr<TriangleMesh>& mesh);
void duplicateSceneMesh(const std::shared_ptr<TriangleMesh>& source,
                        const std::shared_ptr<TriangleMesh>& copy);
}
