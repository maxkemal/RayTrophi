#pragma once

#include <string>

struct UIContext;
struct ImVec2;
class Vec3;

// Ready-made solid models in the Modeling tab. Everything it does goes through rtapi::model*, the
// same functions as IPC model.library, model.add, model.set and model.save.
namespace ModelLibraryUI {

void open(); // selects the Models tab the next time the Asset Browser is drawn
bool consumeOpenRequest();
void drawBrowser(UIContext& ctx);
void drawLibrary(UIContext& ctx);
// Sizes of the selected object, when it was built from a text with settings.
void drawSettings(UIContext& ctx);

// Viewport side of dragging a card into the scene. The viewport lends its placement ray and its
// drag outline, so the library drops exactly like the asset browser.
using Raycast = bool (*)(void* owner, UIContext& ctx, const ImVec2& mouse, Vec3& hit, Vec3& normal);
using Outline = void (*)(void* owner, UIContext& ctx, const std::string& name, const Vec3& hit, const Vec3& min, const Vec3& max);
void drop(UIContext& ctx, unsigned dock, float left, float top, float right, float bottom, void* owner, Raycast cast, Outline outline);

} // namespace ModelLibraryUI
