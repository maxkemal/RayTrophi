#pragma once

struct ImVec2;
class Camera;

namespace VegetationUI {
inline constexpr int tab = 17;

// Menu, source pickers and IPC request activation at the next safe panel boundary.
void open(bool checkLibrary = true);
bool takeOpenRequest();
void drawIcon(const ImVec2& pos, float size, unsigned color, float thickness);
void drawRail();
bool branchTools(bool active, const Camera* camera, unsigned dockspace);
void draw(bool active, unsigned rightDock, unsigned dockspace);
} // namespace VegetationUI
