#pragma once

#include <string>

struct UIContext;

namespace MeshEditUI {

// The Boolean section of the Edit Mesh panel. Works on the selected object; calls
// rtapi::meshBoolean and holds only the choices of its own form.
void drawMeshBoolean(UIContext& ctx, const std::string& target);
// Preselects a cutter for the next time this target is shown.
void suggestCutter(const std::string& target, const std::string& cutter);

} // namespace MeshEditUI
