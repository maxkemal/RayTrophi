#pragma once

#include "Api/RtApiModelGen.h"
#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>
#include <vector>

// Ready-made text models: assets/models/<category>/<id>.model. The files are ordinary model texts
// whose "#:" lines are the settings, so a new model needs no code. The panel, IPC (model.library,
// model.add, model.set, model.save) and Python all use these functions.
namespace rtapi {

struct ModelLibraryItem {
    std::string id, category, title, about, tags, unit;
    std::string source;
};

inline constexpr const char* kUserModelCategory = "my_models";

// Reads the folder. Files that cannot be read are named in `rejected` with the reason.
// Changes when a model file is added, removed or edited, so a panel can notice files written while it is open.
unsigned long long modelLibraryStamp();
std::vector<ModelLibraryItem> modelLibraryScan(std::vector<std::string>& rejected);
bool modelLibraryMatches(const ModelLibraryItem& item, const std::string& search);

// request: search, category, or model for one model with its settings.
Result modelLibrary(const nlohmann::json& request, nlohmann::json& out);
// request: model, set (values), name (object name, default the model id). Fills draft.source.
Result modelLibraryDraft(const nlohmann::json& request, ModelDraft& draft, nlohmann::json& out);
// Settings of a text: {"d": {"label","value","min","max","int"}}.
Result modelParameters(const std::string& source, nlohmann::json& out);
// Stores a text among the user's own models. request: id, title, about, overwrite.
Result modelLibrarySave(const nlohmann::json& request, const std::string& source, nlohmann::json& out);

} // namespace rtapi
