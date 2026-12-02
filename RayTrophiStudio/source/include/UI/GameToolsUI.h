#pragma once

struct UIContext;

namespace GameToolsUI {
void drawViewportDebug(const UIContext& context);
void drawPlaytestHud(unsigned int dockspaceId, float left, float top, float bottom);
void drawViewMenu();
void draw(unsigned int bottomDockId, unsigned int rightDockId,
          unsigned int dockspaceId, bool gameWorkspace);
}
