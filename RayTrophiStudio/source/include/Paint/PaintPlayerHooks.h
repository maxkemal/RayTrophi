#pragma once
// Player-facing hooks of the "paint" game module: pointer input, the attendant
// reset key and the operator-console game settings. Installed into the module's
// single ModuleHooks record by Paint::registerGameModule.

namespace Game {
struct ModuleHooks;
}

namespace Paint {
// route_input, flush_input, cancel_input, input_captured, attendant_reset.
void installPlayerInputHooks(Game::ModuleHooks& hooks);
// settings_* hooks and the clear_paint / renew_balloons actions.
void installPlayerSettingsHooks(Game::ModuleHooks& hooks);
} // namespace Paint
