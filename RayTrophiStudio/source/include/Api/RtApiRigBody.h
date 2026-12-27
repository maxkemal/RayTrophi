#pragma once
#include "Api/RtApiResult.h"
#include "json.hpp"
#include <string>
namespace rtapi {
// Bodies described by section data in assets/characters/bodies.
Result listRigBodies(nlohmann::json& output);
// Creates the rig the body belongs to, generates its meshes and binds them with their own weights;
// one undo step. height 0 keeps the size in the data file.
Result createRigBody(const std::string& character, const std::string& body, float height,
                     nlohmann::json& report);
}
