#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Fauna::Render {
struct FurCandidate {
    uint64_t id;
    float metres, legHeight;
    uint32_t batch, row;
};

struct ShellPush {
    uint32_t corners, layers;
    float lastOpacity, rankFade, legHeight;
};

inline float furRamp(float t) {
    t = std::clamp(t, 0.f, 1.f);
    return t * t * (3 - 2 * t);
}

inline float rankFur(std::vector<FurCandidate>& list, uint32_t limit) {
    std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) {
        return a.metres == b.metres ? a.id < b.id : a.metres < b.metres;
    });
    if (list.size() <= limit) {
        return 21.f;
    }
    const float cutoff = list[limit].metres;
    list.resize(limit);
    return cutoff;
}

inline ShellPush shellPush(const FurCandidate& item, uint32_t corners, float cutoff) {
    // Negative leg height selects short plumage rather than mammal fur.
    const float layers = (item.legHeight < 0 ? 2.f : 16.f) * furRamp((20.f - item.metres) / 16.f);
    const auto count = static_cast<uint32_t>(std::ceil(layers));
    const float alpha = count ? layers - float(count - 1) : 0;
    return {corners, count, alpha, furRamp((cutoff - item.metres) / 0.5f), item.legHeight};
}
} // namespace Fauna::Render
