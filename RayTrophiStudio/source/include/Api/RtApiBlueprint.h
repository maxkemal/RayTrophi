#pragma once
#include "Api/RtApiResult.h"

#include "json.hpp"

#include <string>

namespace rtapi {


// Converts the documented YAML subset to the JSON document the rest of the
// pipeline consumes. Pure; no scene access.
Result blueprintFromYaml(const std::string& yaml, nlohmann::json& output);
// Picks the document from an object parameter or a YAML string parameter
// (null = absent). Exactly one must be present unless allowAbsent, in which
// case both absent yields null. The YAML result must be a mapping.
Result resolveAuthoringDocument(const nlohmann::json& object, const nlohmann::json& yaml,
                                const char* objectName, const char* yamlName,
                                bool allowAbsent, nlohmann::json& output);

Result applyBlueprint(const nlohmann::json& document, nlohmann::json& output);
Result patchBlueprint(const nlohmann::json& document, const nlohmann::json& operations,
                      nlohmann::json& output);
Result exportBlueprint(const nlohmann::json& names, nlohmann::json& output);
Result listPrefabs(nlohmann::json& output);
Result instantiatePrefab(const nlohmann::json& prefab, const nlohmann::json& arguments,
                         nlohmann::json& output);
Result instantiatePrefab(const nlohmann::json& prefab, const nlohmann::json& id,
                         const nlohmann::json& arguments, nlohmann::json& output);
Result generateMap(const nlohmann::json& config, nlohmann::json& output);

} // namespace rtapi
