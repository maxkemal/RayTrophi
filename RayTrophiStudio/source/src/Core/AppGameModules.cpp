#include "Game/GameModule.h"
#include "Paint/LocalBalloonModule.h"
#if RT_HAS_BALLOON_GAME_MODULE
#include "Paint/PaintGameModule.h"
#endif

// Composition root: the only place that names concrete game modules. Engine
// core files (Game/*) never include a module header; they reach modules only
// through Game::registry().
namespace Game {
void registerAppGameModules(ModuleRegistry& registry) {
#if RT_HAS_BALLOON_GAME_MODULE
    Paint::registerGameModule(registry);
#else
    (void)registry;
#endif
}
} // namespace Game
