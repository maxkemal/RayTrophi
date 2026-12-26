#pragma once

#include "Fauna/CreatureRecipe.h"

namespace Fauna::Authoring {

bool appendManeCards(CreatureSource& source, const nlohmann::json& params, uint32_t seed,
                     std::string& error);
void tintManeCards(CreatureSource& source, const nlohmann::json& params);

} // namespace Fauna::Authoring
