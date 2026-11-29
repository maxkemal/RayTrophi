#pragma once
// The balloon paint room's game module ("paint"): registers its event type
// (balloon.pop) and rule actions (paint.dab, paint.reset, room.reset,
// balloon.burst) into the game module registry. Only the app composition root
// (Core/AppGameModules.cpp) includes this header.

namespace Game {
class ModuleRegistry;
}

namespace Paint {
void registerGameModule(Game::ModuleRegistry& registry);
}
