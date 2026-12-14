#pragma once

namespace GameInputRecordUI {

// "Input Rec" menu of the Playtest transport bar: Record / Stop / Save / Load / Replay with
// the recording and last-divergence status. Calls rtapi::gameInputRecordCommand only; holds no
// recording state (the path text is the single piece of UI-owned data).
void drawMenu();

} // namespace GameInputRecordUI
