#pragma once

#include "json.hpp"

#include <string>
#include <string_view>

namespace Game {

class HudCanvas;

// Builds the modern, aesthetic default Player HUD menu template (main, pause, settings pages
// plus gameplay Pause trigger). Authors can apply this template in Studio's HUD Editor and
// customize every card, button, color, position and action manually.
nlohmann::json buildDefaultPlayerMenuTemplate();

// Executes runtime HUD menu actions that control the game lifecycle or host views:
//   restart | stop | select_game | open_display | open_atmosphere | quit
// Returns true if the action was recognized and handled.
bool executeHudMenuRuntimeAction(std::string_view action, std::string &error);

// Keeps Game::setRuntimePaused / stopped state synchronized with HudCanvas menu transitions.
void syncHudMenuRuntimeState(std::string_view new_page, std::string_view action);

// Injects the default Player HUD menu in-memory when a project has no authored menu pages,
// keeping the game immediately playable (menu closed at launch) while making Esc / Start
// open the modern Pause / Restart / Stop / Selection HUD menu out of the box.
void ensureDefaultPlayerMenu(HudCanvas &canvas);

} // namespace Game
