#pragma once

#include <algorithm>

namespace AppRuntime::FireCadence {

// Carry the fraction of the frame past the due time during a held burst.
// Once the cooldown is already idle, a later shot starts a fresh interval.
inline float advance(float& cooldown, float dt) {
    const float remaining = cooldown - dt;
    const float overrun = cooldown > 0.f ? (std::max)(0.f, -remaining) : 0.f;
    cooldown = (std::max)(0.f, remaining);
    return overrun;
}

inline bool coolingDown(float cooldown) {
    return cooldown > 1.e-6f;
}

inline float next(float interval, float overrun, bool continuing_burst) {
    return continuing_burst ? (std::max)(0.f, interval - overrun) : interval;
}

} // namespace AppRuntime::FireCadence
