#pragma once

#include "LiveWorld/EntityKey.h"
#include "Vec3.h"

#include <cstdint>
#include <span>
#include <functional>
#include <vector>

// Fixed-capacity footprint ring buffer (Living World 5th queue, package I1).
// Engine-independent; emits one track per foot strike from `stride`, fades with time & rain.
namespace Fauna::Tracks {

enum class Foot : uint8_t { FrontLeft = 0, FrontRight, HindLeft, HindRight };

struct TrackPoint {
    Vec3 at{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;
    uint16_t species = 0;
    Foot foot = Foot::FrontLeft;
    float age_seconds = 0.0f;
    Vec3 up{0, 1, 0};
    uint8_t surface = 1;
    float opacity = 1.0f; // 1 fresh -> 0 erased by time/rain
};

struct TrackInput {
    LiveWorld::EntityKey key;
    Vec3 at{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;
    uint16_t species = 0;
    float stride = 0.0f;      // [0, 1)
    Vec3 up{0, 1, 0};
    float foot_offset_m = 0.2f;
};

class TrackBuffer {
  public:
    explicit TrackBuffer(size_t capacity = 2048);

    // Advances ages/rain fade and records new foot strikes when `stride` crosses quarter-phases.
    using SurfaceAt = std::function<uint8_t(const Vec3&)>;
    void update(std::span<const TrackInput> animals, float dt, float rain_mm_per_h,
                const SurfaceAt& surface = {});
    std::span<const TrackPoint> points() const { return points_; }
    size_t capacity() const { return capacity_; }
    void clear();

  private:
    struct FootMemo {
        LiveWorld::EntityKey key;
        uint8_t last_phase = 255;
        uint8_t occupied = 0;
    };

    FootMemo& lookupMemo(const LiveWorld::EntityKey& key, uint8_t initial_phase, bool& inserted);
    void rehash(size_t new_bucket_count);

    size_t capacity_ = 2048;
    size_t write_cursor_ = 0;
    size_t memo_count_ = 0;
    std::vector<TrackPoint> points_;
    std::vector<FootMemo> memo_; // open-addressing hash table, power-of-2 size
};

} // namespace Fauna::Tracks
