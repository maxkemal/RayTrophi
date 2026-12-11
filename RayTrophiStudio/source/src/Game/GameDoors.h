#pragma once
// Internal seam between GameRuntime.cpp (owns the authored door state) and
// registerCoreGameModule (GameModule.cpp), which exposes doors as the
// "door" interaction provider of module "game.core". Not a public header.

#include "Game/GameModule.h"
#include "Game/GameRuntime.h"

#include <functional>

namespace Game::detail {
// Refreshes the door table when the authored targets changed, then reports one
// candidate per visible door (index = door slot, position = world-space center).
void visitDoors(SceneData &scene,
                const std::function<void(const InteractionCandidate &)> &visit);
// Toggles the door `target` points at; false for stale or invalid targets.
bool activateDoor(SceneData &scene, const InteractionTarget &target);
// Rule-driven door state and lock control (returns false with error if missing).
bool setDoorState(SceneData &scene, const std::string &object, bool open, std::string &error);
bool toggleDoorState(SceneData &scene, const std::string &object, std::string &error);
bool setDoorLocked(SceneData &scene, const std::string &object, bool locked, std::string &error);
} // namespace Game::detail
