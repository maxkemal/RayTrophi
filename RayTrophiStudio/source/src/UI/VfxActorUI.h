#pragma once

#include <string>
struct UIContext;
class Vec3;
class Camera;
struct ImVec2;

namespace VfxActorUI {
using Project = bool (*)(const Camera&, bool, float, float, float, const Vec3&, ImVec2&);
using Raycast = bool (*)(void*, UIContext&, const ImVec2&, Vec3&, Vec3&);
bool active();
void shortcuts(UIContext& ctx);
bool pick(UIContext& ctx, bool visible);
void drawIcons(UIContext& ctx, Project project, bool ortho, float aspect);
bool manipulate(UIContext& ctx, float* view, float* projection, bool blocked);
void drop(UIContext& ctx, unsigned dock, float left, float top, float right, float bottom,
          void* owner, Raycast cast);
void outliner(const std::string& filter);
} // namespace VfxActorUI
