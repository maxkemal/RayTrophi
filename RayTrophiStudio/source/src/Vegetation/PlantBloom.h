#pragma once

#include "Vegetation/FlowerGenerator.h"
#include "Vegetation/GrassTuft.h"
#include "Vegetation/ShrubGenerator.h"

namespace Vegetation {
inline constexpr const char* kLilacVersion = "shrub-lilac-v2";
inline constexpr const char* kLavenderVersion = "flower-lavender-v2";
inline constexpr const char* kHydrangeaVersion = "shrub-hydrangea-v1";
inline constexpr const char* kRosemaryVersion = "shrub-rosemary-v1";
inline constexpr const char* kPoppyVersion = "flower-poppy-v2";
inline constexpr const char* kDaisyVersion = "flower-daisy-v2";
inline constexpr const char* kPlumeVersion = "grass-plume-v2";

BuildResult buildLilac(const ShrubParams& params);
BuildResult buildLavender(const FlowerParams& params);
BuildResult buildHydrangea(const ShrubParams& params);
BuildResult buildRosemary(const ShrubParams& params);
BuildResult buildPoppy(const FlowerParams& params);
BuildResult buildDaisy(const FlowerParams& params);
BuildResult buildFountainGrass(const GrassTuftParams& params);
BuildResult buildSilverGrass(const GrassTuftParams& params);
BuildResult buildMuhly(const GrassTuftParams& params);
BuildResult buildReed(const GrassTuftParams& params);
BuildResult buildPampas(const GrassTuftParams& params);
} // namespace Vegetation
