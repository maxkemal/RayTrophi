#pragma once
/*
* TerrainFrozenNodes.h - keeps the computed outputs of an erosion node with the project.
* GPU droplet erosion is not repeatable, so every project open gave a slightly
* different ground under the props and plants. A frozen node serves its stored
* outputs and never pulls its inputs. The state lives on the node; the maps are
* written next to the project file.
*/
#include "NodeSystem/NodeCore.h"
#include "json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace NodeSystem {
class NodeBase;
class EvaluationContext;
}

namespace TerrainNodesV2 {

class TerrainNodeGraphV2;
class TerrainNodeBase;

namespace Frozen {

struct State {
    std::vector<NodeSystem::Image2DData> images; // one per output; empty until captured
    std::string contentId;                       // names the file, so an unchanged map is not rewritten
    uint64_t recipe = 0;                         // node and upstream settings at capture time
    bool suspended = false;                      // field resolution changed; the node runs live
    std::string file;

    bool active() const { return !images.empty() && !suspended; }
    uint64_t bytes() const;
};

// Only the erosion solvers: their single side effect on the terrain can be rebuilt.
bool supports(const NodeSystem::NodeBase& node);

// "live", "pending" (captured by the next evaluation), "frozen" or "suspended".
const char* stateName(const TerrainNodeBase& node);

// The node or something above it was edited after the capture. Contents of image
// files read by input nodes are not part of the comparison.
bool recipeChanged(const TerrainNodeGraphV2& graph, const TerrainNodeBase& node);

// Main thread, no evaluation running. Freezing a node that is already frozen
// captures it again from a fresh run. Follow with an evaluation.
bool freeze(TerrainNodeGraphV2& graph, uint32_t nodeId, std::string& error);
bool thaw(TerrainNodeGraphV2& graph, uint32_t nodeId, std::string& error);

void fieldResolutionChanged(TerrainNodeGraphV2& graph, int width, int height);

nlohmann::json save(TerrainNodeGraphV2& graph, const std::string& directory,
                    const std::string& filePrefix);
void load(TerrainNodeGraphV2& graph, const nlohmann::json& saved, const std::string& directory);

} // namespace Frozen
} // namespace TerrainNodesV2
