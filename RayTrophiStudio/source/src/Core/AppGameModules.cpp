#include "Game/GameModule.h"
#include "Game/InventoryHost.h"
#include "Api/RtApiInventory.h"
#include "../LiveWorld/WorldEventModule.h"
#include "Paint/LocalBalloonModule.h"
#include "Paint/SurfaceImpactPaint.h"
#if RT_HAS_BALLOON_GAME_MODULE
#include "Paint/PaintGameModule.h"
#endif

#if defined(RT_PLAYER) && defined(_WIN32) && !RT_HAS_BALLOON_GAME_MODULE && defined(__has_include)
// The public packager checks the PE export without executing the Player.
#if !__has_include("Paint/PaintGameModule.h") && !__has_include("Paint/BalloonPaintDemo.h") && \
    !__has_include("Paint/HiddenGameObjects.h")
extern "C" __declspec(dllexport) int RayTrophiPublicPlayerV1() {
    return 1;
}
#endif
#endif

// Composition root: the only place that names concrete game modules. Engine
// core files (Game/*) never include a module header; they reach modules only
// through Game::registry().
namespace Game {
void registerAppGameModules(ModuleRegistry& registry) {
    LiveWorld::registerWorldEvents(registry);
    registerInventoryGameModule(registry);
    rtapi::bindInventoryWorldCallbacks();
    Paint::registerSurfaceImpactPaint(registry);
#if RT_HAS_BALLOON_GAME_MODULE
    Paint::registerGameModule(registry);
#endif
}
} // namespace Game
