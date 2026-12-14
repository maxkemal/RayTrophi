#pragma once

// Studio "Game Debug" window: playtest trace (events, fired and rejected rules), rule counters,
// NPC states, hazard zones, Blackboard watch and the viewport overlay switches. Everything it
// shows or changes goes through the same rtapi calls scripts use (game.trace, game.rules_v2,
// game.npc, game.hazards, game.blackboard, game.debug_overlay); the only UI-local data is a
// view cache of already-read trace records.
namespace GameDebugUI {
void draw();
}
