#pragma once

#include "json.hpp"

#include <functional>
#include <string>

namespace HudCanvasEditorUI {

// Inspector sections for the icon / icon_counter widget types and the `anim` block. They
// edit the widget draft in place and return true when it changed; HudCanvasEditorUI.cpp owns
// the draft, the Apply/Revert flow and the colour / binding pickers handed in here.
struct IconAnimRows {
    // Colour row editing obj[key] (an RGBA array); marks the editor draft dirty itself.
    std::function<bool(nlohmann::json &obj, const char *id, const char *label, const char *key)> color;
    // Text row + variable picker bound to draft[key] (value_var / max_var).
    std::function<void(const char *id, const char *label, const char *key)> binding;
};

bool drawIconCard(nlohmann::json &draft, const std::string &type, const IconAnimRows &rows);
bool drawCounterCard(nlohmann::json &draft, const IconAnimRows &rows);
// preview_kind receives pulse | flash | blink | enter | exit when a preview button is pressed.
bool drawAnimationCard(nlohmann::json &draft, const std::string &type, const IconAnimRows &rows,
                       std::string &preview_kind);

} // namespace HudCanvasEditorUI
