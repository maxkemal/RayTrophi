#pragma once

#include <array>
#include <chrono>
#include <cstdint>

namespace AppRuntime {

// The operator tick and live material tick both run on the host thread.
// Each display tracks its own generation. Reading never consumes a frame.
struct CameraFrame {
    using Clock = std::chrono::steady_clock;
    static constexpr int width = 640;
    static constexpr int height = 360;
    std::array<std::uint8_t, width * height * 4> rgba{};
    Clock::time_point updated{};
    Clock::time_point requested{};
    std::uint32_t sequence = 0;
    std::uint64_t generation = 0;

    void clear() {
        if (sequence) {
            rgba.fill(0);
            sequence = 0;
            updated = {};
        }
    }

    bool available() {
        requested = Clock::now();
        return sequence && requested - updated < std::chrono::seconds(1);
    }
};

inline CameraFrame& cameraFrame() {
    static CameraFrame frame;
    return frame;
}
} // namespace AppRuntime
