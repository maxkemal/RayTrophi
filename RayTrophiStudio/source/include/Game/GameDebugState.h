#pragma once

// Game debug state (Studio): the viewport gameplay overlay's master switch, its layer set and the
// Game Debug window's Blackboard watch list. These are VALUES that scripts and the panel share;
// the drawing itself is Studio-only (UI/GameDebugOverlay.cpp). Engine-generic: no game names.
//
// Scripting: IPC game.debug_overlay (config keys enabled, layers, watch) /
// rt.game.debug_overlay(...), applied by rtapi::gameDebugOverlay.

#include "json.hpp"

#include <string>
#include <vector>

namespace Game {

// Layers drawn by the overlay: hazards, interactions, npcs, checkpoints, triggers, nav.
bool debugOverlayEnabled();
bool debugLayerEnabled(const char *layer);
std::vector<std::string> debugWatchList();

// {enabled, layers:{name:bool}, watch:[ "scope:name" ]}
nlohmann::json debugStateStatus();

// Applies the keys this module owns: enabled (bool), layers (array of names = replace the set,
// or object name->bool = partial update), watch (array of "scope:name" = replace). Atomic: on
// error nothing changes. Unknown layer names are errors (a typo must not silently do nothing).
bool debugStateApply(const nlohmann::json &config, std::string &error);

} // namespace Game
