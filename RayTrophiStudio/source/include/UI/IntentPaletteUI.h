#pragma once

// Small, in-process intent palette.  The palette deliberately routes only to
// operations already exposed by rtapi; it does not create an agent workflow or
// send anything over the network.
namespace IntentPaletteUI {

// Draws the Ctrl+K palette when open.  The bound rtapi context supplies the
// current selection summary and the existing command implementations.
void draw();

}  // namespace IntentPaletteUI
