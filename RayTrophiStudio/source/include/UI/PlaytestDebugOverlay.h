#pragma once

struct UIContext;

namespace PlaytestDebugOverlay {
void draw(const UIContext& context, bool colliders, bool triggers, bool domains, bool paths);
}
