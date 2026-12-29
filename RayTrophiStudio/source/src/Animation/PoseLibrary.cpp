#include "Animation/PoseLibrary.h"
#include <algorithm>
#include <cmath>

namespace PoseLibrary {
namespace {
using Json = nlohmann::json;
constexpr float degrees = 57.29577951f;

bool unit(Quaternion& q) {
    const float norm = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (!std::isfinite(norm) || norm < 1e-12f) {
        return false;
    }
    q.normalize();
    return true;
}

std::string opposite(const std::string& role) {
    if (role.compare(0, 5, "left_") == 0) {
        return "right_" + role.substr(5);
    }
    if (role.compare(0, 6, "right_") == 0) {
        return "left_" + role.substr(6);
    }
    return role;
}

struct Hinge {
    const char* limb;
    const char* parent;
    const char* joint;
    const char* child;
    const char* limit;
    float sign;
};

constexpr Hinge hinges[] = {
    {"front.", "scapula", "upper", "lower", "shoulder", 1},
    {"front.", "upper", "lower", "wrist", "elbow", -1},
    {"front.", "lower", "wrist", "toe", "wrist", 1},
    {"hind.", "upper", "lower", "wrist", "stifle", 1},
    {"hind.", "lower", "wrist", "toe", "hock", -1}
};

// Same oriented sagittal interior angles as rig_motion. Correct only the
// residual pitch, keeping the posed lateral component of the child direction.
bool constrain(const Json& rig, Rotations& changed, Report& report) {
    std::map<std::string, Vec3> rest;
    for (const auto& row : rig.at("joints")) {
        const auto& v = row.at(2);
        Vec3 point(v.at(0).get<float>(), v.at(1).get<float>(), v.at(2).get<float>());
        if (!std::isfinite(point.length_squared())) {
            return false;
        }
        rest.emplace(row.at(0).get<std::string>(), point);
    }
    const auto& limits = rig.at("limits_deg");
    for (const auto& h : hinges) {
        const std::string prefix = std::string("left_") + h.limb;
        const std::string name = std::string(h.limb) + h.limit;
        if (!limits.contains(name)) {
            continue;
        }
        const float lo = limits.at(name).at(0).get<float>();
        const float hi = limits.at(name).at(1).get<float>();
        if (!(0 <= lo && lo <= hi && hi <= 360)) {
            return false;
        }
        for (bool right : {false, true}) {
            const std::string key = prefix + h.joint;
            auto it = changed.find(right ? opposite(key) : key);
            if (it == changed.end()) {
                continue;
            }
            Vec3 a = rest.at(prefix + h.parent) - rest.at(key);
            Vec3 b = rest.at(prefix + h.child) - rest.at(key);
            if (right) {
                b.x = -b.x;
            }
            b = it->second.rotate(b);
            if (std::hypot(a.y, a.z) < 1e-7f || std::hypot(b.y, b.z) < 1e-7f) {
                return false;
            }
            float angle = h.sign * (std::atan2(a.z, a.y) - std::atan2(b.z, b.y)) * degrees;
            angle = std::remainder(angle - (lo + hi) * 0.5f, 360.0f) + (lo + hi) * 0.5f;
            const float correction = h.sign * (angle - std::clamp(angle, lo, hi));
            if (correction != 0) {
                const float half = correction * 0.5f / degrees;
                it->second = Quaternion(std::cos(half), std::sin(half), 0, 0) * it->second;
                if (!unit(it->second)) {
                    return false;
                }
                report.limited.push_back(it->first);
            }
        }
    }
    return true;
}
}

bool read(const Json& document, Pose& result) {
    try {
        if (document.at("schema") != "raytrophi.pose" || document.at("version") != 1 ||
            !document.at("roles").is_object() || document.at("roles").empty()) {
            return false;
        }
        Pose pose;
        pose.name = document.at("name").get<std::string>();
        pose.source = document.value("source", Json::object());
        if (pose.name.empty() || !pose.source.is_object()) {
            return false;
        }
        pose.root_height_delta_m = pose.source.value("root_height_delta_m", 0.0f);
        pose.reference_hip_height_m = pose.source.value("reference_hip_height_m", 0.0f);
        if (!std::isfinite(pose.root_height_delta_m) ||
            !std::isfinite(pose.reference_hip_height_m) ||
            pose.reference_hip_height_m < 0.0f) {
            return false;
        }
        for (const auto& item : document.at("roles").items()) {
            const auto& q = item.value();
            if (item.key().empty() || !q.is_array() || q.size() != 4) {
                return false;
            }
            Quaternion delta(q.at(0).get<float>(), q.at(1).get<float>(),
                             q.at(2).get<float>(), q.at(3).get<float>());
            if (!unit(delta)) {
                return false;
            }
            pose.roles.emplace(item.key(), delta);
        }
        result = std::move(pose);
        return true;
    } catch (const Json::exception&) {
        return false;
    }
}

bool write(const Pose& pose, Json& document) {
    if (pose.name.empty() || pose.roles.empty() || !pose.source.is_object() ||
        !std::isfinite(pose.root_height_delta_m) ||
        !std::isfinite(pose.reference_hip_height_m) || pose.reference_hip_height_m < 0.0f) {
        return false;
    }
    Json roles = Json::object();
    for (auto [role, q] : pose.roles) {
        if (role.empty() || !unit(q)) {
            return false;
        }
        roles[role] = {q.w, q.x, q.y, q.z};
    }
    Json source = pose.source;
    source["root_height_delta_m"] = pose.root_height_delta_m;
    source.erase("reference_hip_height_m");
    if (pose.reference_hip_height_m > 0.0f) {
        source["reference_hip_height_m"] = pose.reference_hip_height_m;
    }
    document = {{"schema", "raytrophi.pose"}, {"version", 1}, {"name", pose.name},
                {"source", std::move(source)}, {"roles", std::move(roles)}};
    return true;
}

bool apply(const Pose& pose, const Options& options, Rotations& target, Report& report,
           const Json* rig) {
    if (!(options.weight >= 0 && options.weight <= 1) || pose.roles.empty() ||
        !std::isfinite(pose.root_height_delta_m) ||
        !std::isfinite(pose.reference_hip_height_m) || pose.reference_hip_height_m < 0.0f) {
        return false;
    }
    Rotations changes;
    Report pending;
    if (options.selected.empty() || options.selected.count("root")) {
        pending.root_height_delta_m = options.weight * pose.root_height_delta_m;
    }
    for (auto [role, q] : pose.roles) {
        const auto key = options.mirror ? opposite(role) : role;
        if (!options.selected.empty() && !options.selected.count(key)) {
            continue;
        }
        if (key.empty() || !unit(q)) {
            return false;
        }
        if (options.mirror) {
            q.y = -q.y;
            q.z = -q.z;
        }
        auto it = target.find(key);
        if (it == target.end()) {
            pending.missing.push_back(key);
            continue;
        }
        if (options.weight > 0) {
            auto current = it->second;
            if (!unit(current)) {
                return false;
            }
            auto blended = Quaternion::slerp(current, q, options.weight);
            if (!unit(blended)) {
                return false;
            }
            changes.emplace(key, blended);
        }
    }
    try {
        if (rig && !changes.empty() && !constrain(*rig, changes, pending)) {
            return false;
        }
        if (rig && pose.reference_hip_height_m > 1e-6f &&
            std::abs(pending.root_height_delta_m) > 1e-8f) {
            float targetHip = 0.0f;
            for (const auto& row : rig->at("joints")) {
                const std::string name = row.at(0).get<std::string>();
                if (name == "pelvis" || name == "hips" || name == "hip") {
                    targetHip = row.at(2).at(1).get<float>();
                    break;
                }
            }
            if (!std::isfinite(targetHip) || targetHip <= 0.0f) {
                return false;
            }
            pending.root_height_delta_m *= targetHip / pose.reference_hip_height_m;
            if (!std::isfinite(pending.root_height_delta_m)) {
                return false;
            }
        }
    } catch (const Json::exception&) {
        return false;
    } catch (const std::out_of_range&) {
        return false;
    }
    for (const auto& entry : changes) {
        target.at(entry.first) = entry.second;
    }
    report = std::move(pending);
    return true;
}
}
