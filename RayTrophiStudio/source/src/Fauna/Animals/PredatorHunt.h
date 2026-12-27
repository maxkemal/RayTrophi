#pragma once

#include "LiveWorld/ChangeLedger.h"
#include "Vec3.h"

#include <cstdint>

// Engine-independent predator hunt state machine (Living World 5th queue, package P5).
// Attack-player is strictly separate and OFF by default.
namespace Fauna::Animals {

enum class HuntPhase : uint8_t { Idle = 0, Track, Stalk, Chase, Eat, Rest, Circle, Lunge, Bite, Retreat };

struct HuntSettings {
    bool attack_player = false; // strictly off by default
    float stalk_dist_m = 45.0f;
    float chase_dist_m = 18.0f;
    float catch_dist_m = 1.6f;
    float max_chase_seconds = 10.0f;
    float rest_seconds = 60.0f;
};

struct HuntResult {
    HuntPhase phase = HuntPhase::Idle;
    bool caught = false;
    bool gave_up = false;
};

// Simulates one chase deterministically from seed and returns true if prey is caught.
// Writes ChangeKind::Removed into `ledger` (when non-null) on a successful kill.
bool simulateChase(uint64_t seed, uint32_t chase_index, float predator_speed_mps,
                   float prey_speed_mps, const LiveWorld::EntityKey& prey_key,
                   LiveWorld::ChangeLedger* ledger, double now_seconds,
                   const HuntSettings& settings = {});

} // namespace Fauna::Animals
