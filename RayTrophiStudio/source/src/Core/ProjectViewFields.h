#pragma once
#include "AreaLight.h"
#include "Camera.h"
#include "json.hpp"
#include <cmath>

// Optional fields keep a shot intact through an RTP save/reopen. Absent values
// retain the legacy constructor defaults, including the old area orientation.
namespace ProjectViewFields {
inline void save(nlohmann::json& j, const Camera& camera) {
    j["orthographic"] = camera.orthographic;
    j["ortho_height"] = camera.ortho_height;
    j["aspect_ratio"] = camera.aspect_ratio;
    j["near_dist"] = camera.near_dist;
    j["far_dist"] = camera.far_dist;
}

inline void restore(const nlohmann::json& j, Camera& camera) {
    if (!j.contains("aspect_ratio")) {
        return;
    }
    auto positive = [&](const char* key, float fallback) {
        auto it = j.find(key);
        if (it == j.end() || !it->is_number()) {
            return fallback;
        }
        float value = it->get<float>();
        return value > 0 && std::isfinite(value) ? value : fallback;
    };
    camera.aspect = camera.aspect_ratio = positive("aspect_ratio", camera.aspect_ratio);
    camera.ortho_height = positive("ortho_height", camera.ortho_height);
    if (j.contains("orthographic") && j.at("orthographic").is_boolean()) {
        camera.orthographic = j.at("orthographic").get<bool>();
    }
    float nearClip = positive("near_dist", camera.near_dist);
    float farClip = positive("far_dist", camera.far_dist);
    if (nearClip < farClip) {
        camera.near_dist = nearClip;
        camera.far_dist = farClip;
    }
    camera.update_camera_vectors();
    camera.save_initial_state();
}

inline void save(nlohmann::json& j, const AreaLight& light) {
    auto u = light.getU();
    auto v = light.getV();
    j["area_u"] = {u.x, u.y, u.z};
    j["area_v"] = {v.x, v.y, v.z};
}

inline void restore(const nlohmann::json& j, AreaLight& light) {
    auto axis = [&](const char* name, Vec3& value) {
        auto it = j.find(name);
        if (it == j.end() || !it->is_array() || it->size() != 3) {
            return false;
        }
        const auto& a = *it;
        if (!a[0].is_number() || !a[1].is_number() || !a[2].is_number()) {
            return false;
        }
        value = Vec3(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
        return std::isfinite(value.length_squared());
    };
    Vec3 u, v;
    if (axis("area_u", u) && axis("area_v", v) && Vec3::cross(u, v).length_squared() > 1.e-10f) {
        light.setUVVectors(u, v);
    }
}
}
