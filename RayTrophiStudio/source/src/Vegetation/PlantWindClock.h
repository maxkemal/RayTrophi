#pragma once

#include <atomic>
#include <chrono>

// Short, non-serialized raster audition. Keep the timeline and CUDA clock intact.
namespace Vegetation::WindClock {
using Clock = std::chrono::steady_clock;
inline std::atomic<Clock::duration::rep> start{0};
inline std::atomic<float> frameTime{-1.0f};

inline float elapsed() {
    const auto tick = start.load(std::memory_order_acquire);
    if (!tick) {
        return -1.0f;
    }
    const auto duration = Clock::now().time_since_epoch() - Clock::duration(tick);
    const float seconds = std::chrono::duration<float>(duration).count();
    return seconds < 60.0f ? seconds : -1.0f;
}

inline void play(bool active) {
    start.store(active ? Clock::now().time_since_epoch().count() : 0,
                std::memory_order_release);
}

// Sample once per Studio frame so shadow tiles and GPU culling see the same
// time. Wake once more after Stop or timeout to restore the timeline pose.
inline bool tick(float atmosphereTime) {
    const float audition = elapsed();
    const float now = audition >= 0 ? audition : atmosphereTime;
    const float before = frameTime.exchange(now, std::memory_order_relaxed);
    return now != before;
}
} // namespace Vegetation::WindClock
