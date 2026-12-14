#pragma once

namespace GameStateUI {

// Draws the "Game State" card of the Game Design panel: the authored game_state section
// (edit, apply with undo through rtapi::gameStateCommand "configure") and, during Playtest,
// live status plus pause / resume / win / lose / restart buttons. The buttons call the same
// rtapi::gameStateCommand operations as IPC game.state; the panel keeps no game state.
void draw();

} // namespace GameStateUI
