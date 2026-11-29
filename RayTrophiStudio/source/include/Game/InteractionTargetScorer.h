#pragma once

#include "Vec3.h"

#include <algorithm>
#include <cmath>

namespace Game {

// Reach is measured from the actor to the nearest point of the target. Camera
// direction ranks targets inside a forgiving forward cone. The caller checks
// visibility through the scene's collision query before accepting a score.
class InteractionTargetScorer {
public:
    InteractionTargetScorer(const Vec3& player_position, const Vec3& view_origin,
                            const Vec3& view_direction, float reach)
        : player_position_(player_position), view_origin_(view_origin), reach_(reach) {
        const float length = view_direction.length();
        if (std::isfinite(length) && length > 1.e-6f) {
            view_direction_ = view_direction / length;
        }
    }

    float score(const Vec3& target, float target_radius = 0.0f) const {
        if (!std::isfinite(reach_) || reach_ <= 0.0f || !std::isfinite(target_radius) ||
            view_direction_.length_squared() < 0.5f) {
            return -1.0f;
        }
        const float distance = (target - player_position_).length();
        const float radius = (std::max)(0.0f, target_radius);
        if (!std::isfinite(distance) || distance > reach_ + radius) {
            return -1.0f;
        }
        const Vec3 view_offset = target - view_origin_;
        const float view_distance = view_offset.length();
        if (!std::isfinite(view_distance)) {
            return -1.0f;
        }
        const float alignment = view_distance <= 1.e-6f
            ? 1.0f : Vec3::dot(view_direction_, view_offset) / view_distance;
        constexpr float minimum_alignment = 0.5f;  // 60-degree half cone.
        if (alignment < minimum_alignment) {
            return -1.0f;
        }
        const float surface_distance = (std::max)(0.0f, distance - radius);
        const float proximity = 1.0f - surface_distance / reach_;
        return 0.75f * alignment + 0.25f * proximity;
    }

private:
    Vec3 player_position_;
    Vec3 view_origin_;
    Vec3 view_direction_{0.0f};
    float reach_;
};

} // namespace Game
