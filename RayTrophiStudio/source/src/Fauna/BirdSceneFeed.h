#pragma once
#include "Fauna/BirdWorld.h"
#include "Api/RtApiResult.h"
#include "json.hpp"
struct SceneData;
namespace Fauna {
void tickBirdsForScene(SceneData&, double);
void resetBirds();
void saveBirds(nlohmann::json&);
bool loadBirds(const nlohmann::json&, std::string&);
std::span<const BirdPose> birdPoses();
std::span<const BirdSpeciesInfo> birdSpecies();
rtapi::Result birdGet(nlohmann::json&);
rtapi::Result birdStatus(nlohmann::json&);
rtapi::Result birdSet(const nlohmann::json&, nlohmann::json&);
rtapi::Result birdAround(const nlohmann::json&, nlohmann::json&);
}
