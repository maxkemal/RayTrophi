#pragma once

#include <string>
#include <vector>

struct UIContext;

namespace UI {
namespace ObjectRenamePopup {

// Opens the modal rename dialog pre-populated with object_name.
void open(const std::string &object_name);

// Opens the modal batch-rename dialog for multiple objects (e.g. multi-select or import group).
void openBatch(const std::vector<std::string> &object_names);

// Draws the single or batch rename modal dialog if active.
void draw(const UIContext &ctx);

// Convenience F2 hotkey helper for panels hosting object selection.
void handleHotkey(const UIContext &ctx);

} // namespace ObjectRenamePopup
} // namespace UI
