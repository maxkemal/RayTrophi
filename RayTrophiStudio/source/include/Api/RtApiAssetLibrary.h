#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>

struct UIContext;

// Online and local asset library (SimReady + local Megascans folder).
// Studio only. The UI panel, IPC (asset.*) and Python (rt.asset.*) all call these functions.
namespace rtapi {

Result assetSources(nlohmann::json& out);
Result assetSearch(const nlohmann::json& request, nlohmann::json& out);
Result assetInfo(const nlohmann::json& request, nlohmann::json& out);
Result assetFetch(const nlohmann::json& request, nlohmann::json& out);
Result assetJobs(nlohmann::json& out);
Result assetCancel(const nlohmann::json& request, nlohmann::json& out);
Result assetAdd(UIContext& ctx, const nlohmann::json& request, nlohmann::json& out);
Result assetSettings(const nlohmann::json& request, nlohmann::json& out);
Result assetCredits(nlohmann::json& out);

// Main-thread tick: advances completed downloads into StudioUsd/FBX imports, updates credits,
// and evicts LRU cache entries while protecting active scene assets.
void assetPoll(UIContext& ctx);

// UI-only helpers (not exposed to IPC): resolve or queue a 160px cached thumbnail file path.
std::string assetResolvePreviewFile(const std::string& source, const std::string& id);
void assetRequestThumbnail(const std::string& source, const std::string& id);
// UI-only helper returning catalog categories for the selected source.
Result assetCategories(const std::string& source, nlohmann::json& out);

} // namespace rtapi
