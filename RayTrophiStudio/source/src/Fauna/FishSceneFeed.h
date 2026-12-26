#pragma once
#include "Fauna/FishWorld.h"
#include "Api/RtApiResult.h"
#include "json.hpp"
struct SceneData;
namespace Fauna {
void tickFishForScene(SceneData&, double);
void resetFish();
void saveFish(nlohmann::json&);
bool loadFish(const nlohmann::json&, std::string&);
std::span<const FishPose> fishPoses();
std::span<const FishSpeciesInfo> fishSpecies();
rtapi::Result fishGet(nlohmann::json&);
rtapi::Result fishStatus(nlohmann::json&);
rtapi::Result fishSet(const nlohmann::json&, nlohmann::json&);
rtapi::Result fishAround(const nlohmann::json&, nlohmann::json&);
}
