#include "TrackBuffer.h"

#include <algorithm>
#include <cmath>

namespace Fauna::Tracks {

TrackBuffer::TrackBuffer(size_t capacity) : capacity_(std::max<size_t>(1, capacity)) {
    points_.reserve(capacity_);
    memo_.assign(4096, FootMemo{});
}

void TrackBuffer::clear() {
    points_.clear();
    std::fill(memo_.begin(), memo_.end(), FootMemo{});
    memo_count_ = 0;
    write_cursor_ = 0;
}

void TrackBuffer::rehash(size_t new_bucket_count) {
    std::vector<FootMemo> next(new_bucket_count, FootMemo{});
    const size_t mask = new_bucket_count - 1;
    for (const FootMemo& m : memo_) {
        if (!m.occupied) {
            continue;
        }
        size_t idx = static_cast<size_t>(LiveWorld::hashKey(m.key)) & mask;
        while (next[idx].occupied) {
            idx = (idx + 1) & mask;
        }
        next[idx] = m;
    }
    memo_ = std::move(next);
}

TrackBuffer::FootMemo& TrackBuffer::lookupMemo(const LiveWorld::EntityKey& key,
                                               uint8_t initial_phase, bool& inserted) {
    if ((memo_count_ + 1) * 10 >= memo_.size() * 7) {
        rehash(memo_.empty() ? 4096 : memo_.size() * 2);
    }
    const size_t mask = memo_.size() - 1;
    size_t idx = static_cast<size_t>(LiveWorld::hashKey(key)) & mask;
    while (memo_[idx].occupied) {
        if (memo_[idx].key == key) {
            inserted = false;
            return memo_[idx];
        }
        idx = (idx + 1) & mask;
    }
    memo_[idx] = FootMemo{key, initial_phase, 1};
    ++memo_count_;
    inserted = true;
    return memo_[idx];
}

void TrackBuffer::update(std::span<const TrackInput> animals, float dt, float rain_mm_per_h,
                         const SurfaceAt& surface) {
    const float fade_rate = (0.015f + std::max(0.0f, rain_mm_per_h) * 0.08f) * std::max(0.0f, dt);

    // Age & fade existing tracks.
    const float clamped_dt = std::max(0.0f, dt);
    for (TrackPoint& tp : points_) {
        tp.age_seconds += clamped_dt;
        tp.opacity = std::max(0.0f, tp.opacity - fade_rate);
    }

    // Emit one footprint per foot-strike phase crossing (O(1) lookup, no duplicate strike).
    for (const TrackInput& a : animals) {
        const float wrapped = a.stride - std::floor(a.stride);
        const uint8_t phase = static_cast<uint8_t>(std::clamp(static_cast<int>(wrapped * 4.0f), 0, 3));

        bool inserted = false;
        FootMemo& memo = lookupMemo(a.key, phase, inserted);
        if (inserted) {
            continue;
        }
        if (memo.last_phase == phase) {
            continue;
        }
        memo.last_phase = phase;

        const Foot foot = static_cast<Foot>(phase);
        const float side = (phase % 2 == 0) ? -1.0f : 1.0f;
        const float rx = std::cos(a.yaw) * a.foot_offset_m * side;
        const float rz = -std::sin(a.yaw) * a.foot_offset_m * side;

        TrackPoint tp;
        tp.up = a.up;
        const float dy = -(a.up.x * rx + a.up.z * rz) / (std::max)(0.1f, a.up.y);
        tp.at = Vec3(a.at.x + rx, a.at.y + dy, a.at.z + rz);
        if (surface) {
            tp.surface = surface(tp.at);
            if (!tp.surface) continue;
        }
        tp.yaw = a.yaw;
        tp.species = a.species;
        tp.foot = foot;
        tp.age_seconds = 0.0f;
        tp.opacity = 1.0f;

        if (points_.size() < capacity_) {
            points_.push_back(tp);
        } else {
            points_[write_cursor_] = tp;
            write_cursor_ = (write_cursor_ + 1) % capacity_;
        }
    }
}

} // namespace Fauna::Tracks
