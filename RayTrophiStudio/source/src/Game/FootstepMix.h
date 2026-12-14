#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>

namespace Game::FootstepMix {

// Game-thread playback only. Movement, perception and tracks keep every contact.
inline std::unordered_map<std::string, double> lastStep;

inline float npcGain(float distanceSquared) {
    if (!(distanceSquared < 144.f)) {
        return 0.f;
    }
    const float t = std::clamp((std::sqrt(distanceSquared) - 2.f) / 10.f, 0.f, 1.f);
    return 0.40f * (1.f - t) * (1.f - t) * (1.f + 2.f * t);
}

inline bool admit(const std::string& actor, double now, float speed) {
    const double run = std::clamp((speed - 3.2) / 1.6, 0.0, 1.0);
    const double interval = 0.31 - 0.09 * run;
    const auto it = lastStep.find(actor);
    if (it != lastStep.end() && now >= it->second && now - it->second < interval) {
        return false;
    }
    if (it == lastStep.end() && lastStep.size() >= 256) {
        lastStep.erase(lastStep.begin());
    }
    lastStep[actor] = now;
    return true;
}

} // namespace Game::FootstepMix
