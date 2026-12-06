#pragma once

#include "json.hpp"

#include <functional>
#include <string>
#include <vector>

struct SceneData;

namespace Game {

struct ModuleInspectorToggle {
    std::string id;
    std::string label;
    std::string description;
};

// A module exposes its authored values through its existing project storage.
// The Inspector owns discovery and validates patches before invoking the writer.
struct ModuleInspector {
    std::string id;
    std::string label;
    std::vector<ModuleInspectorToggle> fields;
    std::function<bool(const SceneData &, nlohmann::json &, std::string &)> read;
    std::function<bool(SceneData &, const nlohmann::json &, std::string &)> apply;
};

bool registerModuleInspector(ModuleInspector inspector, std::string &error);
nlohmann::json moduleInspectorStatus(const SceneData &scene);
bool editModuleInspector(SceneData &scene, const std::string &module,
                         const nlohmann::json &patch, nlohmann::json &before,
                         nlohmann::json &after, std::string &error);
bool restoreModuleInspector(SceneData &scene, const std::string &module,
                            const nlohmann::json &patch, std::string &error);

} // namespace Game
