#pragma once

#include "Fauna/CreatureRecipe.h"

namespace Fauna::Authoring {
// X6 inspection model. Kept out of families() until the folded wing passes three views.
bool birdRest(const std::string& preset, uint64_t seed, CreatureSource& out, std::string& error);
}
