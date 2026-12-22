#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcMeshBooleanEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

// mesh.boolean; false when the method is another one.
bool dispatchMeshBooleanIpc(const std::string& method, const nlohmann::json& params,
                            const RtIpcMeshBooleanEnqueue& enqueue, nlohmann::json& output);
