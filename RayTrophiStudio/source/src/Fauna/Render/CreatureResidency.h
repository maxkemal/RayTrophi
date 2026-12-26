#pragma once
#include <chrono>
#include <cstdint>

namespace Fauna::Render {
struct Residency {
    using Clock = std::chrono::steady_clock;
    Clock::time_point lastUse{};
    uint64_t generation = 0;
    bool rayReader = false;

    void touch(Clock::time_point now) {
        lastUse = now;
        ++generation;
    }

    bool expired(Clock::time_point now, bool tracing) const {
        return generation && !(tracing && rayReader) &&
               now - lastUse >= std::chrono::seconds(60);
    }

    bool canRelease(uint64_t submitted, bool signalled) const {
        return signalled && submitted == generation && !rayReader;
    }
};
} // namespace Fauna::Render
