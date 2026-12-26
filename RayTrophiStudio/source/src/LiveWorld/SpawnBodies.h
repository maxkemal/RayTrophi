#pragma once

#include "LiveWorld/SceneSpawns.h"
#include "../Physics/Jolt/JoltWorld.h"

namespace LiveWorld {

bool spawnShape(const SpawnBirth& birth, bool dynamic,
                RayTrophiSim::JoltIntegration::JoltBodyDesc& shape);
bool copyRest(DNA::GeometryDetail& clone, std::span<const Vec3> positions,
              std::span<const Vec3> normals);

} // namespace LiveWorld
