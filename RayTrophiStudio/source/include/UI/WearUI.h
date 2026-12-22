#pragma once

struct UIContext;

// "Wear" in the Modeling tab: ages the selected object. Everything it does goes through
// rtapi::wear*, the same functions as IPC wear.apply, wear.get and wear.clear.
namespace WearUI {
void draw(UIContext& ctx);
}
