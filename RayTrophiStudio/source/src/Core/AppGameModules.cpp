#include "Game/GameModule.h"
#include "Paint/PaintGameModule.h"

// Composition root: the only place that names concrete game modules. Engine
// core files (Game/*) never include a module header; they reach modules only
// through Game::registry().
namespace Game {
void registerAppGameModules(ModuleRegistry& registry) {
    Paint::registerGameModule(registry);
}
} // namespace Game
