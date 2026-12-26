#pragma once
#include <span>
#include "Vegetation/FloweringState.h"
struct InstanceGroup;
namespace Vegetation {
// Rebuild on placement/species changes, including scene reset (empty span).
void bindPlantSeasons(std::span<const InstanceGroup> groups);
}
