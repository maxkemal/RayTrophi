#pragma once

#include "Paint/BalloonBirthAnimation.h"
#include "Vec3.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace Paint {

// Optional authored spawn points for mesh balloons. An entry is a world-space
// point and is intentionally indexed by visual/balloon id. Keeping this parser
// outside BalloonPaintDemo avoids embedding fixture-specific placement rules in
// the gameplay implementation.
inline std::vector<Vec3> parseBalloonSpawnPositions(const nlohmann::json& config,
                                                    std::size_t balloon_count,
                                                    bool mesh_visuals) {
    if (!config.contains("spawn_positions")) {
        return {};
    }
    if (!mesh_visuals || !config["spawn_positions"].is_array() ||
        config["spawn_positions"].size() != balloon_count) {
        throw std::runtime_error(
            "spawn_positions requires mesh visuals and exactly one [x, y, z] per balloon");
    }
    std::vector<Vec3> positions;
    positions.reserve(balloon_count);
    for (const auto& value : config["spawn_positions"]) {
        if (!value.is_array() || value.size() != 3) {
            throw std::runtime_error("spawn_positions entries must be [x, y, z]");
        }
        Vec3 point;
        for (int axis = 0; axis < 3; ++axis) {
            if (!value[axis].is_number() || !std::isfinite(value[axis].get<double>()) ||
                std::fabs(value[axis].get<double>()) > 10000.0) {
                throw std::runtime_error("spawn_positions coordinates must be finite in +/-10000");
            }
            point[axis] = value[axis].get<float>();
        }
        positions.push_back(point);
    }
    return positions;
}

template<class Balloons, class IsVisible>
int findReachableBalloon(const Balloons& balloons, IsVisible&& visible, const Vec3& player,
                         const Vec3& origin, const Vec3& direction, float reach,
                         float pick_radius, Vec3& out_position) {
    const float length = direction.length();
    if (!std::isfinite(reach) || reach <= 0.f || !std::isfinite(length) || length <= 1.e-6f) {
        return -1;
    }
    const Vec3 ray = direction / length;
    const float reach_squared = reach * reach;
    float nearest = (player - origin).length() + reach;
    int found = -1;
    for (std::size_t i = 0; i < balloons.size(); ++i) {
        const auto& balloon = balloons[i];
        if (!balloon.inflated || (balloon.position - player).length_squared() > reach_squared) {
            continue;
        }
        const Vec3 offset = balloon.position - origin;
        const float along = Vec3::dot(offset, ray);
        const float radius = pick_radius * balloon.size + .25f;
        if (along < 0.f || along > nearest ||
            (offset - ray * along).length_squared() > radius * radius || !visible(i)) {
            continue;
        }
        nearest = along;
        found = static_cast<int>(i);
        out_position = balloon.position;
    }
    return found;
}

template<class Balloons, class Scene, class Visit>
void visitInflatedBalloonTargets(const Balloons& balloons, Scene& scene,
                                 const nlohmann::json& config, double seconds,
                                 float pick_radius, Visit&& visit) {
    const auto nodes = config.find("visual_nodes");
    const double birth_seconds = config.value("birth_seconds", 0.75);
    for (std::size_t i = 0; i < balloons.size(); ++i) {
        const auto& balloon = balloons[i];
        if (!balloon.inflated) {
            continue;
        }
        float radius = pick_radius * balloon.size;
        if (nodes != config.end()) {
            const auto& name = (*nodes)[i].get_ref<const std::string&>();
            const auto* mesh = scene.getFlatNodeMesh(name);
            if (!mesh || !mesh->visible) {
                continue;
            }
            const auto born = balloonBirthScale(seconds - balloon.birth_started_at, birth_seconds);
            radius *= (std::max)(born.radial, born.vertical);
        }
        visit(static_cast<int>(i), balloon.position, radius);
    }
}

} // namespace Paint
