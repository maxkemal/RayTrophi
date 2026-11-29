#pragma once

namespace OutlinerPanel {

// Draw the bounded scene outliner. The caller owns the surrounding layout;
// selection is routed through the existing SceneSelection service.
void draw();

}  // namespace OutlinerPanel
