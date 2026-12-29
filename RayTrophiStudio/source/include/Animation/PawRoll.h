#pragma once

#include "Matrix4x4.h"
#include <vector>

namespace PawRoll {
// Metres in the sole frame (+Y up, +Z forward). Supply actual rig landmarks.
// The ball is the toe joint. Set breakDegrees to zero for a rigid hoof.
struct Foot {
    Vec3 heel, ball, tip, inside, outside;
    Matrix4x4 ankleRest;
    float breakDegrees = 35.0f;
    unsigned digits = 1;
};

struct Channels {
    float roll = 0, bank = 0, toeCurl = 0, toeSpread = 0; // degrees
};

struct Result {
    Matrix4x4 ankleWorld;
    Matrix4x4 soleWorld;
    // Joint-local deltas, ordered from inside to outside. Apply about each toe base.
    std::vector<Matrix4x4> toes;
};

// Positive roll lifts the heel, negative rocks back. Positive bank bears on outside.
// Returns false without changing output for malformed data.
bool solve(const Matrix4x4& base, const Foot& foot, Channels channels, Result& output);
}
