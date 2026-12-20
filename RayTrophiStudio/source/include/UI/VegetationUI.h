#pragma once

struct ImVec2;

namespace VegetationUI {
inline constexpr int tab = 17;

// Menu, source pickers and IPC request activation at the next safe panel boundary.
void open();
bool takeOpenRequest();
void drawIcon(const ImVec2& pos, float size, unsigned color, float thickness);
void drawRail();
void draw(bool active, unsigned rightDock, unsigned dockspace);
} // namespace VegetationUI
