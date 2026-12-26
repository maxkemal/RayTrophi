#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

namespace rtapi {
Result faunaAuthorFamilies(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorBuild(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorPreview(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorSave(const nlohmann::json& request, nlohmann::json& out);
// Studio only. The imported character lives in the scene, independent of its recipe.
Result faunaAuthorAddCharacter(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorAddEditable(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorCaptureEdits(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorApplyEdits(const nlohmann::json& request, nlohmann::json& out);
Result faunaAuthorExport(const nlohmann::json& request, nlohmann::json& out);
}
