#pragma once

#include "Api/RtApiResult.h"
#include "Blueprint/WorldBlueprint.h"
#include <functional>
#include <string_view>

namespace Blueprint {
nlohmann::json exportRestMeshes(const MeshList &meshes);
}

namespace rtapi {

Result linkedPrefabCommand(const std::string &operation, const nlohmann::json &config,
                           nlohmann::json &output);
Result applyLinkedBlueprint(const nlohmann::json &document, std::string_view source,
                            const std::function<void(const Blueprint::MeshList &)> &prepare,
                            nlohmann::json &output);

} // namespace rtapi
