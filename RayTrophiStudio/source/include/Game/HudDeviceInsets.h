#pragma once

#include <array>

namespace Game {

// Returns Android's safe display insets in the caller's logical pixel space as
// {left, top, right, bottom}. Desktop and unavailable-platform builds return zero.
// The Android implementation is fed by PlayerActivity's cached WindowInsets
// fractions, so this call is read-only and inexpensive on the render thread.
#if defined(__ANDROID__)
std::array<float, 4> hudDeviceInsets(float width, float height);
#else
inline std::array<float, 4> hudDeviceInsets(float, float) {
    return {0.0f, 0.0f, 0.0f, 0.0f};
}
#endif

} // namespace Game
