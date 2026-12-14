#pragma once

#include "AABB.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiCore.h"
#include "Camera.h"
#include "RigidBodySystem.h"
#include "TerrainManager.h"
#include "UIContext.h"
#include "scene_data.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace rtapi {

namespace observe_detail {

inline bool isFiniteVec3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline const char* motionTypeName(RayTrophiSim::RigidBodyMotionType mt) {
    switch (mt) {
        case RayTrophiSim::RigidBodyMotionType::Static:
            return "static";
        case RayTrophiSim::RigidBodyMotionType::Kinematic:
            return "kinematic";
        case RayTrophiSim::RigidBodyMotionType::Dynamic:
            return "dynamic";
        default:
            return "unknown";
    }
}

inline bool projectWorldAabb(const Camera& cam, const Vec3& wmin, const Vec3& wmax,
                             bool& out_in_frustum, float out_screen_bbox[4]) {
    const AABB box(wmin, wmax);
    if (!cam.orthographic) {
        out_in_frustum = cam.isAABBInFrustum(box);
    } else {
        out_in_frustum = true;
    }

    const Vec3 forward = cam.w * -1.0f;
    const float half_h = cam.orthographic
        ? (cam.ortho_height * 0.5f)
        : std::tan(cam.vfov * 3.14159265358979323846f / 360.0f);
    const float aspect = cam.aspect_ratio > 1e-4f ? cam.aspect_ratio : 1.7777f;
    const float half_w = half_h * aspect;
    if (half_h <= 1e-6f || half_w <= 1e-6f) {
        return false;
    }

    float s_min = 1e9f;
    float t_min = 1e9f;
    float s_max = -1e9f;
    float t_max = -1e9f;
    bool any_in_front = false;

    for (int i = 0; i < 8; ++i) {
        const Vec3 corner(
            (i & 1) ? wmax.x : wmin.x,
            (i & 2) ? wmax.y : wmin.y,
            (i & 4) ? wmax.z : wmin.z);
        const Vec3 rel = corner - cam.lookfrom;
        const float z = Vec3::dot(rel, forward);
        const float x = Vec3::dot(rel, cam.u);
        const float y = Vec3::dot(rel, cam.v);

        float s = 0.0f;
        float t = 0.0f;
        if (cam.orthographic) {
            any_in_front = true;
            s = 0.5f + x / (2.0f * half_w);
            t = 0.5f + y / (2.0f * half_h);
        } else {
            if (z <= 1e-4f) {
                continue;
            }
            any_in_front = true;
            s = 0.5f + 0.5f * (x / (z * half_w));
            t = 0.5f + 0.5f * (y / (z * half_h));
        }
        s_min = (std::min)(s_min, s);
        t_min = (std::min)(t_min, t);
        s_max = (std::max)(s_max, s);
        t_max = (std::max)(t_max, t);
    }

    if (!any_in_front) {
        if (cam.orthographic) {
            out_in_frustum = false;
        }
        return false;
    }

    if (cam.orthographic) {
        out_in_frustum = !(s_max < 0.0f || s_min > 1.0f || t_max < 0.0f || t_min > 1.0f);
    }
    out_screen_bbox[0] = std::clamp(s_min, 0.0f, 1.0f);
    out_screen_bbox[1] = std::clamp(t_min, 0.0f, 1.0f);
    out_screen_bbox[2] = std::clamp(s_max, 0.0f, 1.0f);
    out_screen_bbox[3] = std::clamp(t_max, 0.0f, 1.0f);
    return true;
}

inline bool isTerrainObjectName(const std::string& name) {
    const auto& terrains = TerrainManager::getInstance().getTerrains();
    for (const auto& t : terrains) {
        if (t.name == name) {
            return true;
        }
    }
    return false;
}

inline bool isInsideAnyTerrainFootprint(float world_x, float world_z) {
    const auto& terrains = TerrainManager::getInstance().getTerrains();
    for (const auto& t : terrains) {
        if (t.heightmap.data.empty() || t.heightmap.scale_xz <= 0.0f) {
            continue;
        }
        Vec3 local(world_x, 0.0f, world_z);
        if (t.transform) {
            local = t.transform->getFinal().inverse().transform_point(local);
        }
        if (local.x >= 0.0f && local.x <= t.heightmap.scale_xz &&
            local.z >= 0.0f && local.z <= t.heightmap.scale_xz) {
            return true;
        }
    }
    return false;
}

} // namespace observe_detail

inline Result observeSpatial(const nlohmann::json& config, nlohmann::json& output) {
    UIContext* ctx = boundContext();
    if (!ctx) {
        return Result::fail("rtapi is not bound to an active scene context");
    }
    if (!config.is_object()) {
        return Result::fail("observe.spatial requires a JSON object");
    }

    const std::string prefix = config.value("prefix", std::string());
    const bool in_frustum_only = config.value("in_frustum_only", false);
    const bool visible_only = config.value("visible_only", false);
    const bool physics_only = config.value("physics_only", false);
    const int max_items = std::clamp(config.value("max_items", 256), 1, 2048);
    const float radius = config.value("radius", 0.0f);

    Vec3 query_center(0.0f, 0.0f, 0.0f);
    if (config.contains("center") && config.at("center").is_array() &&
        config.at("center").size() == 3) {
        const auto& c = config.at("center");
        if (c[0].is_number() && c[1].is_number() && c[2].is_number()) {
            query_center = Vec3(c[0].get<float>(), c[1].get<float>(), c[2].get<float>());
        }
    } else if (ctx->scene.camera) {
        query_center = ctx->scene.camera->lookfrom;
    }

    std::unordered_map<std::string, const RayTrophiSim::RigidBodyObject*> rb_map;
    rb_map.reserve(ctx->scene.rigid_bodies.size());
    for (const auto& rb : ctx->scene.rigid_bodies) {
        if (!rb.source_name.empty()) {
            rb_map[rb.source_name] = &rb;
        }
    }

    const auto names = listObjects();
    const int total_objects = static_cast<int>(names.size());
    const Camera* cam = ctx->scene.camera.get();

    nlohmann::json items = nlohmann::json::array();
    bool truncated = false;

    for (const auto& name : names) {
        if (!prefix.empty() && name.rfind(prefix, 0) != 0) {
            continue;
        }
        const auto rb_it = rb_map.find(name);
        const bool has_physics = (rb_it != rb_map.end() && rb_it->second->enabled);
        if (physics_only && !has_physics) {
            continue;
        }

        ObjectInfo info;
        if (!getObjectInfo(name, info).ok) {
            continue;
        }
        ObjectVisibility vis;
        const bool visible = getObjectVisibility(name, vis).ok ? vis.visible : true;
        if (visible_only && !visible) {
            continue;
        }

        const Vec3 wmin = info.has_bounds ? info.world_min : Vec3(0.0f);
        const Vec3 wmax = info.has_bounds ? info.world_max : Vec3(0.0f);
        const Vec3 center = (wmin + wmax) * 0.5f;

        if (radius > 0.0f && (center - query_center).length_squared() > radius * radius) {
            continue;
        }

        bool in_frustum = false;
        float screen_bbox[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool has_screen_bbox = false;
        if (cam && info.has_bounds &&
            observe_detail::isFiniteVec3(wmin) && observe_detail::isFiniteVec3(wmax)) {
            has_screen_bbox = observe_detail::projectWorldAabb(
                *cam, wmin, wmax, in_frustum, screen_bbox);
        }
        if (in_frustum_only && !in_frustum) {
            continue;
        }

        if (static_cast<int>(items.size()) >= max_items) {
            truncated = true;
            break;
        }

        nlohmann::json entry = {
            {"name", name},
            {"has_bounds", info.has_bounds},
            {"world_min", {wmin.x, wmin.y, wmin.z}},
            {"world_max", {wmax.x, wmax.y, wmax.z}},
            {"center", {center.x, center.y, center.z}},
            {"triangle_count", info.triangle_count},
            {"visible", visible},
            {"in_frustum", in_frustum},
            {"has_physics", has_physics}
        };
        if (has_screen_bbox) {
            entry["screen_bbox"] = {
                screen_bbox[0], screen_bbox[1], screen_bbox[2], screen_bbox[3]
            };
        }
        if (has_physics) {
            entry["physics_motion"] = observe_detail::motionTypeName(rb_it->second->motion_type);
        }
        items.push_back(std::move(entry));
    }

    output = {
        {"total_objects", total_objects},
        {"count", static_cast<int>(items.size())},
        {"truncated", truncated},
        {"objects", std::move(items)}
    };
    return Result::success();
}

// Base invariants (bounds_finite, grounded_on_terrain, no_interpenetration).
// Called by observeCheckInvariants (RtApiObserveChecks.cpp), which owns the
// public entry point and adds the measured/skipped checks.
inline Result observeCheckInvariantsBase(const nlohmann::json& config, nlohmann::json& output) {
    UIContext* ctx = boundContext();
    if (!ctx) {
        return Result::fail("rtapi is not bound to an active scene context");
    }
    if (!config.is_object()) {
        return Result::fail("observe.check_invariants requires a JSON object");
    }

    std::vector<std::string> requested;
    if (config.contains("checks")) {
        if (!config.at("checks").is_array()) {
            return Result::fail("checks must be an array of strings");
        }
        for (const auto& entry : config.at("checks")) {
            if (entry.is_string()) {
                requested.push_back(entry.get<std::string>());
            }
        }
    }
    if (requested.empty()) {
        requested = {"bounds_finite", "grounded_on_terrain", "no_interpenetration"};
    }

    const float ground_tolerance = (std::max)(0.0f, config.value("ground_tolerance", 0.5f));
    const int max_violations = std::clamp(config.value("max_violations", 64), 1, 512);

    auto wants = [&requested](const char* key) {
        return std::find(requested.begin(), requested.end(), key) != requested.end();
    };

    const bool check_bounds = wants("bounds_finite");
    const bool check_ground = wants("grounded_on_terrain");
    const bool check_interpen = wants("no_interpenetration");

    nlohmann::json checked = nlohmann::json::array();
    if (check_bounds) checked.push_back("bounds_finite");
    if (check_ground) checked.push_back("grounded_on_terrain");
    if (check_interpen) checked.push_back("no_interpenetration");

    nlohmann::json violations = nlohmann::json::array();
    auto pushViolation = [&](const char* check, const std::string& entity,
                             const std::string& detail) {
        if (static_cast<int>(violations.size()) < max_violations) {
            violations.push_back({
                {"check", check},
                {"entity", entity},
                {"detail", detail}
            });
        }
    };

    const auto names = listObjects();
    const bool has_terrain = TerrainManager::getInstance().hasActiveTerrain();

    if (check_bounds || check_ground) {
        for (const auto& name : names) {
            ObjectInfo info;
            if (!getObjectInfo(name, info).ok || !info.has_bounds) {
                continue;
            }
            const bool finite = observe_detail::isFiniteVec3(info.world_min) &&
                                observe_detail::isFiniteVec3(info.world_max);
            if (check_bounds && !finite) {
                pushViolation("bounds_finite", name, "world AABB contains NaN or Inf");
                continue;
            }
            if (check_ground && finite && has_terrain &&
                !observe_detail::isTerrainObjectName(name)) {
                ObjectVisibility vis;
                if (getObjectVisibility(name, vis).ok && !vis.visible) {
                    continue;
                }
                const Vec3 center = (info.world_min + info.world_max) * 0.5f;
                if (observe_detail::isInsideAnyTerrainFootprint(center.x, center.z)) {
                    const float ground_y =
                        TerrainManager::getInstance().sampleHeight(center.x, center.z);
                    if (info.world_min.y < ground_y - ground_tolerance) {
                        pushViolation(
                            "grounded_on_terrain",
                            name,
                            "world_min.y (" + std::to_string(info.world_min.y) +
                                ") is below terrain height (" + std::to_string(ground_y) + ")");
                    }
                }
            }
        }
    }

    if (check_interpen && !ctx->scene.rigid_bodies.empty()) {
        struct DynBox {
            std::string name;
            Vec3 min_p;
            Vec3 max_p;
            bool is_static = false;
        };
        std::vector<DynBox> boxes;
        boxes.reserve((std::min)(ctx->scene.rigid_bodies.size(), size_t{128}));
        for (const auto& rb : ctx->scene.rigid_bodies) {
            if (!rb.enabled || rb.source_name.empty() || boxes.size() >= 128) {
                continue;
            }
            ObjectInfo info;
            if (!getObjectInfo(rb.source_name, info).ok || !info.has_bounds) {
                continue;
            }
            if (!observe_detail::isFiniteVec3(info.world_min) ||
                !observe_detail::isFiniteVec3(info.world_max)) {
                continue;
            }
            boxes.push_back({
                rb.source_name,
                info.world_min,
                info.world_max,
                rb.motion_type == RayTrophiSim::RigidBodyMotionType::Static
            });
        }

        constexpr float kMargin = 0.02f;
        for (size_t i = 0; i < boxes.size(); ++i) {
            for (size_t j = i + 1; j < boxes.size(); ++j) {
                if (boxes[i].is_static && boxes[j].is_static) {
                    continue;
                }
                const bool overlap =
                    (boxes[i].min_p.x + kMargin < boxes[j].max_p.x - kMargin) &&
                    (boxes[i].max_p.x - kMargin > boxes[j].min_p.x + kMargin) &&
                    (boxes[i].min_p.y + kMargin < boxes[j].max_p.y - kMargin) &&
                    (boxes[i].max_p.y - kMargin > boxes[j].min_p.y + kMargin) &&
                    (boxes[i].min_p.z + kMargin < boxes[j].max_p.z - kMargin) &&
                    (boxes[i].max_p.z - kMargin > boxes[j].min_p.z + kMargin);
                if (overlap) {
                    pushViolation(
                        "no_interpenetration",
                        boxes[i].name + " <-> " + boxes[j].name,
                        "physics world AABBs interpenetrate");
                }
            }
        }
    }

    output = {
        {"ok", violations.empty()},
        {"checked", std::move(checked)},
        {"violation_count", static_cast<int>(violations.size())},
        {"violations", std::move(violations)}
    };
    return Result::success();
}

// Entry point for observe.check_invariants. Runs the base checks above plus
// reachable_from_spawn, light_luminance_ok and zero_raster_as_invariant.
// Defined in src/Api/RtApiObserveChecks.cpp.
Result observeCheckInvariants(const nlohmann::json& config, nlohmann::json& output);

// observe.snapshot: writes the captured viewport frame (JPEG) to `path` and
// returns the probe measurement. Defined in RtApiObserveChecks.cpp.
Result observeSnapshot(const nlohmann::json& config, nlohmann::json& output);

// agent.get_diagnostics: read-only aggregation of existing rtapi readings.
// Fields whose source is unavailable are omitted and listed in `unavailable`.
Result agentGetDiagnostics(const nlohmann::json& config, nlohmann::json& output);

} // namespace rtapi
