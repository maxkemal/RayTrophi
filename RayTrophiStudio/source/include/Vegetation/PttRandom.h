#pragma once
// Ported from ProcThreeTree src/random.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttMath.h"

namespace Vegetation::Ptt {

// mulberry32. Every stream is independent; the draw count is compared with the upstream trace.
class Random {
public:
    // Upstream adds the step to the seed as a double before truncating it.
    explicit Random(double seed) : next_(toUint32(seed + static_cast<double>(kStep))) {}

    double operator()() {
        ++draws_;
        uint32_t t = next_;
        next_ += kStep;
        t = (t ^ (t >> 15)) * (t | 1u);
        t ^= t + (t ^ (t >> 7)) * (t | 61u);
        return static_cast<double>(t ^ (t >> 14)) / 4294967296.0;
    }

    uint64_t draws() const { return draws_; }

private:
    static constexpr uint32_t kStep = 0x6d2b79f5u;
    uint32_t next_;
    uint64_t draws_ = 0;
};

} // namespace Vegetation::Ptt
