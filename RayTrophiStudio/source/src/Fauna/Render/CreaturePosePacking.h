#pragma once
#include "CreatureModelBake.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace Fauna::Render::Packing {
struct Box {
    float lo[3], step[3];
};

inline uint32_t oct(const float* n) {
    const float sum = std::abs(n[0]) + std::abs(n[1]) + std::abs(n[2]);
    float x = n[0] / sum, y = n[1] / sum;
    if (n[2] < 0) {
        const float oldX = x;
        x = std::copysign(1 - std::abs(y), oldX);
        y = std::copysign(1 - std::abs(oldX), y);
    }
    auto encode = [](float v) {
        return uint32_t(std::lround(std::clamp(v * 0.5f + 0.5f, 0.f, 1.f) * 255));
    };
    return encode(x) | (encode(y) << 8);
}

inline void encode(std::vector<uint32_t>& words, const Box& box, const PoseVertex& v) {
    uint32_t q[3]{};
    for (int k = 0; k < 3; ++k) {
        if (box.step[k] > 0) {
            const float unit = (v.position[k] - box.lo[k]) / box.step[k];
            q[k] = uint32_t(std::lround(std::clamp(unit, 0.f, 65535.f)));
        }
    }
    words.push_back(q[0] | (q[1] << 16));
    words.push_back(q[2] | (oct(v.normal) << 16));
}

inline float coordinate(const std::vector<uint32_t>& words, uint32_t at, const Box& box, int k) {
    const auto bits = words[at + k / 2] >> ((k % 2) * 16);
    return box.lo[k] + float(bits & 65535u) * box.step[k];
}

// Keep the original logical clock so step phase, transitions and history do
// not drift. Store one slow key every three ticks. A block mask locates
// corrections for vertices whose interpolation misses the error bound.
inline void compress(ModelBake& asset) {
    auto& m = asset.model;
    auto& w = asset.poseWords;
    const uint32_t count = uint32_t(m.surface.size());
    asset.sourcePoseBytes = m.poses.size() * sizeof(PoseVertex);
    w.resize(5 * (m.poses.size() / count));
    for (size_t i = 0; i < clipCount; ++i) {
        const auto& clip = m.clips[i];
        if (size_t(clip.resolved) != i || !clip.frames) {
            continue;
        }
        const bool slow = clip.resolved == Clip::Idle || clip.resolved == Clip::Graze ||
                          clip.resolved == Clip::Rest || clip.resolved == Clip::Alert;
        const uint32_t stride = slow ? 3u : 1u;
        const auto* src = m.poses.data() + size_t(clip.firstFrame) * count;
        Box box{};
        for (int k = 0; k < 3; ++k) {
            float lo = src[0].position[k], hi = lo;
            for (size_t j = 1; j < size_t(count) * clip.frames; ++j) {
                lo = (std::min)(lo, src[j].position[k]);
                hi = (std::max)(hi, src[j].position[k]);
            }
            box.lo[k] = lo;
            box.step[k] = (hi - lo) / 65535.f;
        }
        const auto bounds = uint32_t(w.size());
        for (float x : box.lo) {
            w.push_back(std::bit_cast<uint32_t>(x));
        }
        for (float x : box.step) {
            w.push_back(std::bit_cast<uint32_t>(x));
        }
        const auto keys = uint32_t(w.size());
        for (uint32_t f = 0; f < clip.frames; f += stride) {
            for (uint32_t v = 0; v < count; ++v) {
                encode(w, box, src[f * count + v]);
            }
        }
        for (uint32_t f = 0; f < clip.frames; ++f) {
            const auto row = 5 * (clip.firstFrame + f);
            const uint32_t left = f / stride * stride;
            const uint32_t right = (std::min)(left + stride, clip.frames);
            const float t = float(f - left) / float(right - left);
            w[row] = bounds;
            w[row + 1] = keys + 2 * count * (left / stride);
            w[row + 2] = keys + 2 * count * ((right % clip.frames) / stride);
            w[row + 3] = std::bit_cast<uint32_t>(t);
            if (f != left) {
                w[row + 4] = uint32_t(w.size());
                w.resize(w.size() + 2 * ((count + 31) / 32));
            }
            for (uint32_t v = 0; v < count; ++v) {
                const auto& exact = src[f * count + v];
                const bool foot = exact.position[1] < box.lo[1] + 0.1f;
                auto error = [&](uint32_t a, uint32_t b, float mix) {
                    float sum = 0;
                    for (int k = 0; k < 3; ++k) {
                        float x = coordinate(w, a, box, k);
                        float y = coordinate(w, b, box, k);
                        float d = x + (y - x) * mix - exact.position[k];
                        sum += d * d;
                    }
                    return std::sqrt(sum);
                };
                float e = error(w[row + 1] + 2 * v, w[row + 2] + 2 * v, t);
                if (f != left && e > (foot ? 0.0001f : 0.00195f)) {
                    const auto block = w[row + 4] + 2 * (v / 32);
                    const auto at = uint32_t(w.size());
                    if (!w[block]) {
                        w[block + 1] = at;
                    }
                    w[block] |= 1u << (v % 32);
                    encode(w, box, exact);
                    e = error(at, at, 0);
                }
                asset.maxErrorM = (std::max)(asset.maxErrorM, e);
                if (foot) {
                    asset.footErrorM = (std::max)(asset.footErrorM, e);
                }
            }
        }
    }
    if (asset.maxErrorM > 0.002f) {
        throw std::runtime_error("clip bounds exceed 2 mm position precision");
    }
    std::vector<PoseVertex>().swap(m.poses);
}
} // namespace Fauna::Render::Packing
