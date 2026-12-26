#pragma once

#include "Fauna/CreatureRecipe.h"

namespace Fauna::Authoring {
bool writeRecipeLevel(const CreatureSource& source, unsigned level, const std::string& path,
                      const nlohmann::json& provenance, std::string& error);
bool measureSlip(const CreatureSource& source, float& metres, std::string& error);
bool checkStructure(const CreatureSource& source, std::string& error);
}
