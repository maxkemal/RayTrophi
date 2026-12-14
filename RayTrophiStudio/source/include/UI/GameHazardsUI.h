#pragma once

#include <string>

namespace GameHazardsUI {

// "Hazards" card of the Game Design panel: list/add/remove/edit authored hazard zones through
// game.hazards configure (same validated, undoable path scripts use). Holds no zone state.
void draw(const std::string &selected_object);

} // namespace GameHazardsUI
