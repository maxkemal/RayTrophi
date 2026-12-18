#pragma once

#include "scene_data.h"
#include <string>

namespace Game {

bool npcSegmentClear(SceneData &scene, const std::string &actor, const std::string &target,
                     const Vec3 &start, const Vec3 &end);

} // namespace Game
