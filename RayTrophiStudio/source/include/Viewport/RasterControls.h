#pragma once

#include <atomic>
#include <cstdint>

namespace Backend::RasterControls {
// Process-local profiling switches. Sample once at the start of each pass.
// Existing frame-timing consumers expect timestamps until explicitly disabled.
constexpr uint32_t timing = 1u;
constexpr uint32_t diagnostics = 2u;
constexpr uint32_t bands = 4u;
// Unsupported devices retain the single draw path in RasterGpuCull::ensure.
#if defined(__ANDROID__) || defined(__EMSCRIPTEN__)
inline std::atomic<uint32_t> requested{timing};
#else
inline std::atomic<uint32_t> requested{timing | bands};
#endif

inline uint32_t read() {
    return requested.load(std::memory_order_relaxed);
}
} // namespace Backend::RasterControls
