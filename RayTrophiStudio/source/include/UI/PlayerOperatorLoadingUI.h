#pragma once

namespace AppRuntime {

// Draws a smooth 60 FPS live loading overlay whenever PlayerSceneLoad is active
// and the full operator console is not already showing an inline progress card.
void drawPlayerLoadingOverlay();

} // namespace AppRuntime
