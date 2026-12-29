#include "Animation/PawRoll.h"
#include <algorithm>
#include <cmath>

namespace PawRoll {
namespace {
constexpr float radians = 0.01745329252f;

Matrix4x4 around(const Vec3& pivot, const Matrix4x4& rotation) {
    return Matrix4x4::translation(pivot) * rotation * Matrix4x4::translation(-pivot);
}

bool valid(const Matrix4x4& matrix) {
    for (const auto& row : matrix.m) {
        for (float value : row) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
    }
    return std::abs(matrix.determinant()) > 1e-25f;
}
}

bool solve(const Matrix4x4& base, const Foot& foot, Channels channels, Result& output) {
    if (!valid(base) || !valid(foot.ankleRest) || foot.digits > 32 ||
        !std::isfinite(foot.breakDegrees) || foot.breakDegrees < 0 ||
        !std::isfinite(channels.roll) || !std::isfinite(channels.bank) ||
        !std::isfinite(channels.toeCurl) || !std::isfinite(channels.toeSpread)) {
        return false;
    }
    for (const Vec3& point : {foot.heel, foot.ball, foot.tip, foot.inside, foot.outside}) {
        if (!std::isfinite(point.length_squared())) {
            return false;
        }
    }

    // The toe segment stays flat until breakover. Rotate the entire articulated
    // foot about the tip only after that, without switching a loaded pivot.
    const float flex = std::clamp(channels.roll, 0.0f, foot.breakDegrees);
    const float lift = std::max(0.0f, channels.roll - flex);
    const float back = std::min(0.0f, channels.roll);
    const Vec3& edge = channels.bank >= 0 ? foot.outside : foot.inside;
    const float side = foot.outside.x >= foot.inside.x ? -1.0f : 1.0f;
    Result result;
    result.soleWorld = base *
        around(edge, Matrix4x4::rotationZ(side * channels.bank * radians)) *
        around(foot.heel, Matrix4x4::rotationX(back * radians)) *
        around(foot.tip, Matrix4x4::rotationX(lift * radians)) *
        around(foot.ball, Matrix4x4::rotationX(flex * radians));
    result.ankleWorld = result.soleWorld * foot.ankleRest;
    for (unsigned i = 0; i < foot.digits; ++i) {
        const float fan = foot.digits > 1
            ? 2.0f * static_cast<float>(i) / static_cast<float>(foot.digits - 1) - 1.0f
            : 0.0f;
        result.toes.push_back(Matrix4x4::rotationX((channels.toeCurl - flex) * radians) *
            Matrix4x4::rotationY(-side * fan * channels.toeSpread * radians));
    }
    output = std::move(result);
    return true;
}
}
