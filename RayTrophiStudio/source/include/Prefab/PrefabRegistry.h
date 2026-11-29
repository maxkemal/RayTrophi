#pragma once

#include "json.hpp"

#include <filesystem>
#include <string>

namespace Blueprint {

// Expands an inline mesh prefab using the supplied argument values.
//
// A prefab is an object with a `parameters` object and a version-1 `blueprint`
// object. An object of the form {"$param": "name"} is replaced with the
// corresponding scalar argument or declared default.
// Invalid prefab or argument documents throw std::invalid_argument.
nlohmann::json expandPrefab(const nlohmann::json& prefab,
                            const nlohmann::json& arguments);

// Enumerates trusted bundled asset IDs and loads one JSON prefab by ID.
nlohmann::json listLibraryPrefabIds(const std::filesystem::path& root);
nlohmann::json loadLibraryPrefab(const std::filesystem::path& root, const std::string& id);

} // namespace Blueprint
