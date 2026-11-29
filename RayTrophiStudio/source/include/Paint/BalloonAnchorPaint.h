#pragma once

#include "Paint/WetPaintGpu.h"
#include "Vec3.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace Paint {

struct BalloonPaintAnchor {
    Vec3 position = Vec3(0.0f);
    Vec3 normal = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 color = Vec3(-1.f);
};

inline void validateBalloonAnchorPaintOptions(const nlohmann::json& config) {
    const auto& dabs = config["paint_anchor_dabs"];
    if (!dabs.is_number_integer() ||
        (dabs.get<int>() != 0 && (dabs.get<int>() < 3 || dabs.get<int>() > 5))) {
        throw std::runtime_error("paint_anchor_dabs must be 0 (off) or an integer 3..5");
    }
    const auto check = [&](const char* key, double low, double high) {
        const auto& option = config[key];
        if (!option.is_number()) {
            throw std::runtime_error(std::string(key) + " must be numeric");
        }
        const double value = option.get<double>();
        if (!std::isfinite(value) || value < low || value > high) {
            throw std::runtime_error(std::string(key) + " is out of range");
        }
    };
    check("paint_anchor_radius", .005, .5);
    check("paint_anchor_spread", 0, .5);
    check("paint_anchor_amount", 0, 1);
}

inline std::vector<BalloonPaintAnchor> parseBalloonPaintAnchors(
    const nlohmann::json& config, std::size_t balloon_count, bool mesh_visuals) {
    if (!config.contains("paint_anchors")) {
        return {};
    }
    if (!mesh_visuals || !config["paint_anchors"].is_array() ||
        config["paint_anchors"].size() != balloon_count) {
        throw std::runtime_error(
            "paint_anchors requires mesh visuals and exactly one anchor per balloon");
    }
    std::vector<BalloonPaintAnchor> anchors;
    anchors.reserve(balloon_count);
    for (const auto& value : config["paint_anchors"]) {
        const nlohmann::json* position = &value;
        const nlohmann::json* normal = nullptr;
        if (value.is_object()) {
            if (!value.contains("position")) {
                throw std::runtime_error("paint_anchors objects require position");
            }
            position = &value["position"];
            normal = value.contains("normal") ? &value["normal"] : nullptr;
        }
        if (!position->is_array() || position->size() != 3) {
            throw std::runtime_error("paint_anchors entries must be [x, y, z]");
        }
        BalloonPaintAnchor anchor;
        for (int axis = 0; axis < 3; ++axis) {
            if (!(*position)[axis].is_number() ||
                !std::isfinite((*position)[axis].get<double>()) ||
                std::fabs((*position)[axis].get<double>()) > 10000.0) {
                throw std::runtime_error("paint_anchors coordinates must be finite in +/-10000");
            }
            anchor.position[axis] = (*position)[axis].get<float>();
        }
        if (normal) {
            if (!normal->is_array() || normal->size() != 3) {
                throw std::runtime_error("paint_anchors normal must be [x, y, z]");
            }
            for (int axis = 0; axis < 3; ++axis) {
                if (!(*normal)[axis].is_number() ||
                    !std::isfinite((*normal)[axis].get<double>())) {
                    throw std::runtime_error("paint_anchors normal must be finite");
                }
                anchor.normal[axis] = (*normal)[axis].get<float>();
            }
            if (anchor.normal.length_squared() < 1.0e-8f) {
                throw std::runtime_error("paint_anchors normal cannot be zero");
            }
            anchor.normal = anchor.normal.normalize();
        }
        if (value.is_object() && value.contains("color")) {
            const auto& color = value["color"];
            if (!color.is_array() || color.size() != 3) {
                throw std::runtime_error("paint_anchors color must be [r, g, b]");
            }
            for (int axis = 0; axis < 3; ++axis) {
                if (!color[axis].is_number()) {
                    throw std::runtime_error("paint_anchors color must be numeric");
                }
                const auto channel = color[axis].get<float>();
                if (!std::isfinite(channel) || channel < 0.f || channel > 1.f) {
                    throw std::runtime_error("paint_anchors color must be in [0, 1]");
                }
                anchor.color[axis] = channel;
            }
        }
        anchors.push_back(anchor);
    }
    return anchors;
}

inline void queueBalloonAnchorPaint(WetPaintGpu& paint,
                                    const BalloonPaintAnchor& anchor,
                                    const Vec3& color, int dab_count, float radius,
                                    float spread, float amount, std::mt19937& random) {
    if (dab_count <= 0) {
        return;
    }
    std::uniform_real_distribution<float> jitter(-spread, spread);
    const Vec3& dab_color = anchor.color.x >= 0.f ? anchor.color : color;
    for (int i = 0; i < dab_count; ++i) {
        WetPaintDab dab;
        dab.position[0] = anchor.position.x + jitter(random);
        dab.position[1] = anchor.position.y + jitter(random);
        dab.position[2] = anchor.position.z + jitter(random);
        dab.normal[0] = anchor.normal.x;
        dab.normal[1] = anchor.normal.y;
        dab.normal[2] = anchor.normal.z;
        dab.color[0] = dab_color.x;
        dab.color[1] = dab_color.y;
        dab.color[2] = dab_color.z;
        dab.radius = radius;
        dab.amount = amount;
        dab.facing = true;
        paint.queueDab(dab);
    }
}

} // namespace Paint
