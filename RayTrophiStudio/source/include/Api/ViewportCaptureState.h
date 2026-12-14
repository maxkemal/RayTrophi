#pragma once

namespace rtapi {

// Safe to query from the runtime frame scheduler without querying the host.
bool viewportCaptureNeedsFrame();

} // namespace rtapi
