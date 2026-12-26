#pragma once

#include <string>

struct UIContext;
struct ImVec2;
class Vec3;

// Online and local asset library panel (SimReady + Megascans) in the Modeling tab.
// All state, searches, downloads and placement go through rtapi::asset*.
namespace AssetLibraryUI {

void drawBrowser(UIContext& ctx, int sourceIdx);
void drawLibrary(UIContext& ctx);
void poll(UIContext& ctx);

using Raycast = bool (*)(void* owner, UIContext& ctx, const ImVec2& mouse, Vec3& hit, Vec3& normal);
using Outline = void (*)(void* owner, UIContext& ctx, const std::string& name,
                         const Vec3& hit, const Vec3& min, const Vec3& max);
void drop(UIContext& ctx, unsigned dock, float left, float top, float right, float bottom,
          void* owner, Raycast cast, Outline outline);

} // namespace AssetLibraryUI
