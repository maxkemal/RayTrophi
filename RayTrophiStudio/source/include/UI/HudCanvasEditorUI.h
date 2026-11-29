#pragma once

// Compact authoring surface for the shared Game::HudCanvas service.
// The caller owns the surrounding dock/window; draw() emits contents only.
namespace HudCanvasEditorUI {

void draw();

} // namespace HudCanvasEditorUI
