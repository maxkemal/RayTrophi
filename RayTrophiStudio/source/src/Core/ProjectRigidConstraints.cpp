#include "ProjectRigidConstraints.h"

#include <cmath>

#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"

namespace RayTrophiSim {
namespace {
using JoltIntegration::JoltConstraintType;
using JoltIntegration::JoltMotorMode;

const char* typeToString(JoltConstraintType t) {
    switch (t) {
    case JoltConstraintType::Hinge:    return "hinge";
    case JoltConstraintType::Slider:   return "slider";
    case JoltConstraintType::Distance: return "distance";
    case JoltConstraintType::Fixed:
    default:                           return "fixed";
    }
}

bool typeFromString(const std::string& s, JoltConstraintType& out) {
    if (s == "fixed")    { out = JoltConstraintType::Fixed;    return true; }
    if (s == "hinge")    { out = JoltConstraintType::Hinge;    return true; }
    if (s == "slider")   { out = JoltConstraintType::Slider;   return true; }
    if (s == "distance") { out = JoltConstraintType::Distance; return true; }
    return false;
}

const char* motorToString(JoltMotorMode m) {
    switch (m) {
    case JoltMotorMode::Velocity: return "velocity";
    case JoltMotorMode::Position: return "position";
    case JoltMotorMode::Off:
    default:                      return "off";
    }
}

bool motorFromString(const std::string& s, JoltMotorMode& out) {
    if (s == "off")      { out = JoltMotorMode::Off;      return true; }
    if (s == "velocity") { out = JoltMotorMode::Velocity; return true; }
    if (s == "position") { out = JoltMotorMode::Position; return true; }
    return false;
}

nlohmann::json vecToJson(const Vec3& v) {
    return nlohmann::json::array({v.x, v.y, v.z});
}

bool readVec(const nlohmann::json& o, const char* key, Vec3& out, std::string& err) {
    auto it = o.find(key);
    if (it == o.end()) return true;   // absent keeps the default
    if (!it->is_array() || it->size() != 3) { err = std::string(key) + " must be [x,y,z]"; return false; }
    float c[3];
    for (int i = 0; i < 3; ++i) {
        if (!(*it)[i].is_number()) { err = std::string(key) + " has a non-numeric component"; return false; }
        c[i] = (*it)[i].get<float>();
        if (!std::isfinite(c[i])) { err = std::string(key) + " is not finite"; return false; }
    }
    out = Vec3(c[0], c[1], c[2]);
    return true;
}

bool readFloat(const nlohmann::json& o, const char* key, float& out, std::string& err) {
    auto it = o.find(key);
    if (it == o.end()) return true;
    if (!it->is_number()) { err = std::string(key) + " must be a number"; return false; }
    const float v = it->get<float>();
    if (!std::isfinite(v)) { err = std::string(key) + " is not finite"; return false; }
    out = v;
    return true;
}

bool readString(const nlohmann::json& o, const char* key, std::string& out, std::string& err) {
    auto it = o.find(key);
    if (it == o.end()) return true;
    if (!it->is_string()) { err = std::string(key) + " must be a string"; return false; }
    out = it->get<std::string>();
    return true;
}
} // namespace

nlohmann::json saveRigidConstraints(const RigidBodySystem& system) {
    nlohmann::json arr = nlohmann::json::array();
    for (const RigidConstraintSpec& c : system.constraints()) {
        nlohmann::json o;
        o["id"] = c.id;
        o["body_a"] = c.body_a;
        o["body_b"] = c.body_b;
        o["type"] = typeToString(c.type);
        o["anchor"] = vecToJson(c.anchor);
        o["anchor_b"] = vecToJson(c.anchor_b);
        o["axis"] = vecToJson(c.axis);
        o["limits_enabled"] = c.limits_enabled;
        o["limit_min"] = c.limit_min;
        o["limit_max"] = c.limit_max;
        o["min_distance"] = c.min_distance;
        o["max_distance"] = c.max_distance;
        o["motor_max_force"] = c.motor_max_force;
        o["motor_mode"] = motorToString(c.motor_mode);
        o["motor_target"] = c.motor_target;
        arr.push_back(std::move(o));
    }
    return arr;
}

void loadRigidConstraints(RigidBodySystem& system, const nlohmann::json& j,
                          std::vector<std::string>& warnings) {
    // Drop whatever the system held (copy ids first: removeConstraint mutates the list).
    std::vector<std::string> old_ids;
    for (const RigidConstraintSpec& c : system.constraints()) old_ids.push_back(c.id);
    for (const std::string& id : old_ids) system.removeConstraint(id);

    if (j.is_null()) return;
    if (!j.is_array()) { warnings.push_back("rigid_constraints is not an array; ignored"); return; }

    size_t index = 0;
    for (const nlohmann::json& o : j) {
        const std::string tag = "rigid_constraints[" + std::to_string(index++) + "]: ";
        if (!o.is_object()) { warnings.push_back(tag + "not an object; skipped"); continue; }

        RigidConstraintSpec s;
        std::string err;
        std::string type_str = "fixed", motor_str = "off";
        bool ok = readString(o, "id", s.id, err) && readString(o, "body_a", s.body_a, err) &&
                  readString(o, "body_b", s.body_b, err) && readString(o, "type", type_str, err) &&
                  readString(o, "motor_mode", motor_str, err) &&
                  readVec(o, "anchor", s.anchor, err) && readVec(o, "anchor_b", s.anchor_b, err) &&
                  readVec(o, "axis", s.axis, err) &&
                  readFloat(o, "limit_min", s.limit_min, err) && readFloat(o, "limit_max", s.limit_max, err) &&
                  readFloat(o, "min_distance", s.min_distance, err) &&
                  readFloat(o, "max_distance", s.max_distance, err) &&
                  readFloat(o, "motor_max_force", s.motor_max_force, err) &&
                  readFloat(o, "motor_target", s.motor_target, err);
        if (ok) {
            auto it = o.find("limits_enabled");
            if (it != o.end()) {
                if (it->is_boolean()) s.limits_enabled = it->get<bool>();
                else { err = "limits_enabled must be a boolean"; ok = false; }
            }
        }
        if (!ok) { warnings.push_back(tag + err + "; skipped"); continue; }
        if (!typeFromString(type_str, s.type)) { warnings.push_back(tag + "unknown type '" + type_str + "'; skipped"); continue; }
        if (!motorFromString(motor_str, s.motor_mode)) { warnings.push_back(tag + "unknown motor_mode '" + motor_str + "'; skipped"); continue; }

        std::string add_err;
        if (!system.addConstraint(s, add_err))
            warnings.push_back(tag + "rejected: " + add_err);
    }
}
} // namespace RayTrophiSim
