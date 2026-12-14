#pragma once

#include "Api/RtApiResult.h"
#include "NodeSystem/SimulationNodes.h"

#include <cstdint>
#include <string>

namespace rtapi {

Result validateSimGraphOwner(NodeSystem::Sim::GraphScope scope, const std::string& owner);
Result setSimGraphNodeText(NodeSystem::Sim::SimulationNodeGraph& graph, uint32_t nodeId,
                           const std::string& key, const std::string& value);
Result setSimGraphNodeValue(NodeSystem::Sim::SimulationNodeGraph& graph, uint32_t nodeId,
                            const std::string& key, float value);

} // namespace rtapi
