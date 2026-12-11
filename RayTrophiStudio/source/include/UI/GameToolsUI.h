#pragma once

struct UIContext;

namespace GameToolsUI {
void drawViewportDebug(const UIContext& context);
void drawPlaytestHud(unsigned int dockspaceId, float left, float top, float bottom);
void drawViewMenu();
// Compact launchers used by Game Design and other authoring surfaces. Each
// button routes to the canonical editor tab/panel, preserving one editor path.
void drawGameplayAuthoringLinks();
void draw(unsigned int bottomDockId, unsigned int rightDockId,
          unsigned int dockspaceId, bool gameWorkspace);
}
