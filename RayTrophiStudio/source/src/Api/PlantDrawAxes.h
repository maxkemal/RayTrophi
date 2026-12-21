#pragma once

#include "Api/RtApiVegetation.h"
#include "../Vegetation/PlantDrawSurface.h"

namespace rtapi {
// Private native output for Draw. Never copy mesh buffers into IPC responses.
Result vegetationDraftWithSurface(const nlohmann::json& request, nlohmann::json& out,
                                  Vegetation::PlantDrawSurface* surface);
}
