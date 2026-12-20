#pragma once

#include "json.hpp"
#include <memory>
#include <string>
#include <vector>

class TriangleMesh;
struct ScatterSource;
struct UIContext;

namespace Vegetation {
using MeshHandle = std::shared_ptr<TriangleMesh>;
nlohmann::json readBinding(const MeshHandle& mesh);
void copyBinding(const MeshHandle& source, const MeshHandle& target);
void appendDetached(std::vector<MeshHandle>& meshes);
void linkSource(ScatterSource& source);
void refreshLinked(UIContext& ctx, const MeshHandle& mesh);
MeshHandle resolveSource(UIContext& ctx, const std::string& key);
nlohmann::json linkedGroups(const std::string& uuid);
}

namespace VegetationUI {
void sourceActions(int group, int slot, const ScatterSource& source);
}
