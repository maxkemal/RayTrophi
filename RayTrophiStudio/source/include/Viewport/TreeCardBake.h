#pragma once
#include <memory>
#include <vector>

class TriangleMesh;
struct ScatterSource;
struct InstanceGroup;
namespace TreeCard {
void prepareGroups();
std::vector<std::shared_ptr<TriangleMesh>> rasterParts(const ScatterSource&, const InstanceGroup&);
}
