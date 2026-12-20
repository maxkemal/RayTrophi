#pragma once

namespace atmosphere::surface {

// Game thread only. The caller has already applied stride and distance LOD.
void npcFootstep(float x, float y, float z, float fx, float fz, bool left);

} // namespace atmosphere::surface
