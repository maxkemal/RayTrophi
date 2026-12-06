#pragma once
// Player presence on the floor (tracked bodies, camera/depth card). Light
// header: viewport and input translation units include it without pulling the
// whole module registry. Implemented in src/Game/GameModule.cpp over every
// enabled module's ModuleHooks::constrain_player_anchor.

#include "Vec3.h"

#include <string>

namespace Game {

// Returns the accepted floor anchor (== desired when no module objects).
// `owner` is stable per player: "video_card", "depth_card", "body:<id>".
Vec3 constrainPlayerAnchor(const std::string &owner, const Vec3 &desired, float radius,
                           float height);
// Body tracking restarted: every module drops its per-owner anchor history.
void resetPlayerAnchors();

} // namespace Game
