#pragma once
#include "CreatureModelBake.h"

namespace Fauna::Render {

bool isBirdBodySpec(const ModelSpec& spec, CreatureKind kind);
bool bakeBirdBodyAsset(const ModelSpec& spec, ModelBake& out);

} // namespace Fauna::Render
