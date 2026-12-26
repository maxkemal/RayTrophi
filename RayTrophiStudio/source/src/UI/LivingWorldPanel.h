#pragma once

#include "imgui.h"

class Camera;

namespace LivingWorldUI {
inline constexpr int tab = 18;
void draw(const Camera* camera, int scatterGroup);
void drawIcon(ImVec2 origin, float size, ImU32 tint);
}
