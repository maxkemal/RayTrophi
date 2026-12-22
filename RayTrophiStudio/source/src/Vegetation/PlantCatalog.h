#pragma once

#include "Vegetation/VegetationBuild.h"
#include "json.hpp"

namespace Vegetation {

const std::vector<std::string>& catalogNames();
const char* nativeForm(const std::string& species);
const nlohmann::json* nativeMetadata(const std::string& species);
const char* generatorFor(const std::string& species);
bool compatiblePreset(const std::string& species, const std::string& version);

// Resolve a native preset and optionally describe its controls in the same pass.
// Returns an empty message on success, otherwise identifies the rejected field.
std::string resolveNative(const std::string& species, const nlohmann::json& parameters,
                          Recipe& recipe, std::string& field, nlohmann::json* schema = nullptr);

} // namespace Vegetation
