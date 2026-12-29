#pragma once
// Scheduling hints for ProbeField. Separate from ProbeField.h on purpose: that
// header reaches IBackend.h, and touching it rebuilds most of the engine.
#include "RayFusion/ProbeField.h"

namespace RayFusion {
// Trace the probes within radius (world units) of center next, nearest first,
// without history, `passes` times (the second pass clears the multi-bounce
// feedback of the first). Uses the normal per-frame budget. Returns the count.
uint32_t prioritizeProbes(const ProbeField& field, const float center[3], float radius,
                          uint32_t passes);
// The caller has no batch outstanding: the next schedule() frees slots whose
// tickets were dropped (probes switched off mid-batch). A soft refresh used to
// do this as a side effect; it now keeps work in flight.
void releaseProbeInFlight(const ProbeField& field);
// Order the never-measured probes of the following schedule() calls by distance
// to point (world units) instead of slot order. Cleared by configure/invalidate.
void setProbeFocus(const ProbeField& field, const float point[3]);
} // namespace RayFusion
