#pragma once

struct UIContext;

// Studio viewport gameplay overlay (hazard zones, interaction targets/doors, NPC markers and view
// cones, checkpoint label). Draw-only: every value comes from the core status functions and the
// switches live in Game/GameDebugState.h (IPC game.debug_overlay).
namespace GameDebugOverlay {
void draw(const UIContext &context);
}
