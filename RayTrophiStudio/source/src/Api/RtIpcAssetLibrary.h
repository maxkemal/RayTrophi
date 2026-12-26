#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcAssetLibraryEnqueue =
    std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

bool dispatchAssetLibraryIpc(const std::string& method,
                             const nlohmann::json& params,
                             const RtIpcAssetLibraryEnqueue& enqueue,
                             nlohmann::json& output);
