#include "Mech/MechRig.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace Mech {
namespace {

bool finite(double value) { return std::isfinite(value); }

bool object(const Json &value, std::string &error, const char *name) {
    if (!value.is_object()) {
        error = std::string(name) + " must be an object";
        return false;
    }
    return true;
}

bool keys(const Json &value, std::initializer_list<const char *> allowed, std::string &error,
          const char *name) {
    std::set<std::string> known;
    for (const char *key : allowed) {
        known.emplace(key);
    }
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (!known.count(it.key())) {
            error = std::string(name) + " has unknown field: " + it.key();
            return false;
        }
    }
    return true;
}

bool string(const Json &value, const char *key, std::string &out, std::string &error,
            bool required = false) {
    if (!value.contains(key)) {
        if (required) {
            error = std::string("missing ") + key;
        }
        return !required;
    }
    if (!value[key].is_string()) {
        error = std::string(key) + " must be a string";
        return false;
    }
    out = value[key].get<std::string>();
    if (required && out.empty()) {
        error = std::string(key) + " must be a non-empty string";
        return false;
    }
    return true;
}

bool number(const Json &value, const char *key, double &out, std::string &error,
            bool required = false) {
    if (!value.contains(key)) {
        if (required) {
            error = std::string("missing ") + key;
        }
        return !required;
    }
    if (!value[key].is_number() || !finite(value[key].get<double>())) {
        error = std::string(key) + " must be a finite number";
        return false;
    }
    out = value[key].get<double>();
    return true;
}

bool vec3(const Json &value, const char *key, Vec3 &out, std::string &error,
          bool required = false) {
    if (!value.contains(key)) {
        if (required) {
            error = std::string("missing ") + key;
        }
        return !required;
    }
    const Json &v = value[key];
    if (!v.is_array() || v.size() != 3) {
        error = std::string(key) + " must be an array of 3 finite numbers";
        return false;
    }
    double n[3]{};
    for (int i = 0; i < 3; ++i) {
        if (!v[static_cast<size_t>(i)].is_number() ||
            !finite(v[static_cast<size_t>(i)].get<double>())) {
            error = std::string(key) + " must be an array of 3 finite numbers";
            return false;
        }
        n[i] = v[static_cast<size_t>(i)].get<double>();
    }
    out = Vec3(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]));
    return true;
}

Json vec3(const Vec3 &v) { return Json::array({v.x, v.y, v.z}); }

bool partRef(const std::string &id, const std::set<std::string> &parts, std::string &error,
             const char *field) {
    if (!id.empty() && !parts.count(id)) {
        error = std::string(field) + " references unknown part: " + id;
        return false;
    }
    return true;
}

bool parseBody(const Json &value, Body &body, std::string &error) {
    if (!object(value, error, "body") ||
        !keys(value, {"object", "mass", "center_of_mass"}, error, "body") ||
        !string(value, "object", body.object, error, true) ||
        !number(value, "mass", body.mass, error)) {
        return false;
    }
    if (body.mass <= 0.) {
        error = "body.mass must be > 0";
        return false;
    }
    return vec3(value, "center_of_mass", body.center_of_mass, error);
}

} // namespace

bool parse(const Json &json, Definition &out, std::string &error) {
    error.clear();
    if (!object(json, error, "mechanical rig") ||
        !keys(json, {"body", "parts", "wheels", "engine", "aero", "thrusters"}, error,
              "mechanical rig") ||
        !json.contains("body") || !parseBody(json["body"], out.body, error)) {
        if (error.empty()) {
            error = "mechanical rig requires body";
        }
        return false;
    }
    out.parts.clear();
    out.wheels.clear();
    out.aero.clear();
    out.thrusters.clear();
    out.engine = Engine{};

    if (json.contains("parts")) {
        if (!json["parts"].is_array()) {
            error = "parts must be an array";
            return false;
        }
        std::set<std::string> ids;
        for (const auto &value : json["parts"]) {
            Part part;
            if (!object(value, error, "part") ||
                !keys(value,
                      {"id", "object", "parent", "joint", "pivot", "axis", "min", "max", "channel",
                       "scale", "offset", "rate", "blur_part"},
                      error, "part") ||
                !string(value, "id", part.id, error, true) ||
                !string(value, "object", part.object, error, true) ||
                !string(value, "parent", part.parent, error) ||
                !string(value, "joint", part.joint, error) ||
                !vec3(value, "pivot", part.pivot, error) ||
                !vec3(value, "axis", part.axis, error) || !number(value, "min", part.min, error) ||
                !number(value, "max", part.max, error) ||
                !string(value, "channel", part.channel, error) ||
                !number(value, "scale", part.scale, error) ||
                !number(value, "offset", part.offset, error) ||
                !number(value, "rate", part.rate, error) ||
                !string(value, "blur_part", part.blur_part, error)) {
                return false;
            }
            if (!ids.insert(part.id).second) {
                error = "duplicate part id: " + part.id;
                return false;
            }
            if (part.parent == out.body.object) {
                part.parent.clear();
            }
            if (part.joint != "fixed" && part.joint != "hinge" && part.joint != "slider" &&
                part.joint != "spin") {
                error = "part.joint must be fixed|hinge|slider|spin";
                return false;
            }
            if (part.axis.length() <= 1.0e-6f) {
                error = "part.axis must be non-zero";
                return false;
            }
            if (part.min > part.max) {
                error = "part.min must be <= part.max";
                return false;
            }
            if (part.scale == 0. || part.rate < 0.) {
                error = "part.scale must be non-zero and rate must be >= 0";
                return false;
            }
            out.parts.push_back(std::move(part));
        }
        std::set<std::string> partObjects;
        for (const auto &part : out.parts) {
            if (!partObjects.insert(part.object).second) {
                error = "duplicate part object: " + part.object;
                return false;
            }
            if (!partRef(part.parent, ids, error, "part.parent") ||
                !partRef(part.blur_part, ids, error, "part.blur_part")) {
                return false;
            }
        }
        for (const auto &part : out.parts) {
            if (!part.blur_part.empty()) {
                const auto it =
                    std::find_if(out.parts.begin(), out.parts.end(), [&](const Part &candidate) {
                        return candidate.id == part.blur_part;
                    });
                if (it == out.parts.end() || part.joint != "spin" || it->id == part.id) {
                    error = "spin must reference a separate blur part";
                    return false;
                }
            }
        }
        for (const auto &part : out.parts) {
            std::set<std::string> seen;
            std::string current = part.parent;
            while (!current.empty()) {
                if (!seen.insert(current).second) {
                    error = "cyclic part parent hierarchy";
                    return false;
                }
                auto it = std::find_if(out.parts.begin(), out.parts.end(),
                                       [&](const Part &p) { return p.id == current; });
                current = it == out.parts.end() ? std::string{} : it->parent;
            }
        }
    }
    const std::set<std::string> ids = [&]() {
        std::set<std::string> r;
        for (const auto &p : out.parts) {
            r.insert(p.id);
        }
        return r;
    }();

    if (json.contains("wheels")) {
        if (!json["wheels"].is_array()) {
            error = "wheels must be an array";
            return false;
        }
        std::set<std::string> wheelParts;
        for (const auto &value : json["wheels"]) {
            Wheel wheel;
            if (!object(value, error, "wheel") ||
                !keys(value,
                      {"part", "radius", "width", "travel", "spring_hz", "damping", "steer",
                       "drive", "brake", "handbrake"},
                      error, "wheel") ||
                !string(value, "part", wheel.part, error, true) ||
                !number(value, "radius", wheel.radius, error) ||
                !number(value, "width", wheel.width, error) ||
                !number(value, "travel", wheel.travel, error) ||
                !number(value, "spring_hz", wheel.spring_hz, error) ||
                !number(value, "damping", wheel.damping, error) ||
                !number(value, "steer", wheel.steer, error) ||
                !number(value, "drive", wheel.drive, error) ||
                !number(value, "brake", wheel.brake, error) ||
                !number(value, "handbrake", wheel.handbrake, error) ||
                !partRef(wheel.part, ids, error, "wheel.part")) {
                return false;
            }
            if (!wheelParts.insert(wheel.part).second) {
                error = "duplicate wheel part: " + wheel.part;
                return false;
            }
            if (wheel.radius <= 0. || wheel.width <= 0. || wheel.travel < 0. ||
                wheel.spring_hz < 0. || wheel.damping < 0. || wheel.steer < 0. ||
                wheel.steer > 1. || wheel.drive < 0. || wheel.drive > 1. || wheel.brake < 0. ||
                wheel.brake > 1. || wheel.handbrake < 0. || wheel.handbrake > 1.) {
                error = "wheel dimensions and controls are out of range";
                return false;
            }
            out.wheels.push_back(std::move(wheel));
        }
    }
    if (json.contains("engine")) {
        const auto &value = json["engine"];
        if (!object(value, error, "engine") ||
            !keys(value, {"torque_curve", "idle_rpm", "max_rpm", "gears", "differential"}, error,
                  "engine") ||
            !number(value, "idle_rpm", out.engine.idle_rpm, error) ||
            !number(value, "max_rpm", out.engine.max_rpm, error) ||
            !number(value, "differential", out.engine.differential, error)) {
            return false;
        }
        if (out.engine.idle_rpm < 0. || out.engine.max_rpm <= out.engine.idle_rpm ||
            out.engine.differential <= 0.) {
            error = "engine rpm/differential range invalid";
            return false;
        }
        if (value.contains("gears")) {
            if (!value["gears"].is_array() || value["gears"].empty()) {
                error = "engine.gears must be a non-empty array";
                return false;
            }
            out.engine.gears.clear();
            for (const auto &gear : value["gears"]) {
                if (!gear.is_number() || !finite(gear.get<double>()) || gear.get<double>() == 0.) {
                    error = "engine.gears must contain finite non-zero numbers";
                    return false;
                } else {
                    out.engine.gears.push_back(gear.get<double>());
                }
            }
        }
        if (value.contains("torque_curve")) {
            if (!value["torque_curve"].is_array()) {
                error = "engine.torque_curve must be an array";
                return false;
            }
            out.engine.torque_curve.clear();
            double previousRpm = -1.;
            for (const auto &pair : value["torque_curve"]) {
                if (!pair.is_array() || pair.size() != 2 || !pair[0].is_number() ||
                    !pair[1].is_number() || !finite(pair[0].get<double>()) ||
                    !finite(pair[1].get<double>()) || pair[0].get<double>() <= previousRpm) {
                    error = "engine.torque_curve rpm values must increase";
                    return false;
                }
                previousRpm = pair[0].get<double>();
                out.engine.torque_curve.emplace_back(pair[0].get<double>(), pair[1].get<double>());
            }
        }
    }
    if (json.contains("aero")) {
        if (!json["aero"].is_array()) {
            error = "aero must be an array";
            return false;
        }
        for (const auto &value : json["aero"]) {
            Aero a;
            if (!object(value, error, "aero") ||
                !keys(value,
                      {"center", "normal", "chord", "area", "cl0", "cl_alpha", "stall", "cd0",
                       "aspect", "control_part", "control_gain"},
                      error, "aero") ||
                !vec3(value, "center", a.center, error) ||
                !vec3(value, "normal", a.normal, error) || !vec3(value, "chord", a.chord, error) ||
                !number(value, "area", a.area, error) || !number(value, "cl0", a.cl0, error) ||
                !number(value, "cl_alpha", a.cl_alpha, error) ||
                !number(value, "stall", a.stall, error) || !number(value, "cd0", a.cd0, error) ||
                !number(value, "aspect", a.aspect, error) ||
                !string(value, "control_part", a.control_part, error) ||
                !number(value, "control_gain", a.control_gain, error) ||
                !partRef(a.control_part, ids, error, "aero.control_part")) {
                return false;
            }
            if (a.normal.length() <= 1e-6f || a.chord.length() <= 1e-6f || a.area <= 0. ||
                a.stall <= 0. || a.cd0 < 0. || a.aspect <= 0.) {
                error = "aero vectors or coefficients are out of range";
                return false;
            }
            out.aero.push_back(std::move(a));
        }
    }
    if (json.contains("thrusters")) {
        if (!json["thrusters"].is_array()) {
            error = "thrusters must be an array";
            return false;
        }
        for (const auto &value : json["thrusters"]) {
            Thruster t;
            if (!object(value, error, "thruster") ||
                !keys(value, {"part", "pivot", "axis", "max_force", "kind", "spool"}, error,
                      "thruster") ||
                !string(value, "part", t.part, error, true) ||
                !vec3(value, "pivot", t.pivot, error) || !vec3(value, "axis", t.axis, error) ||
                !number(value, "max_force", t.max_force, error) ||
                !string(value, "kind", t.kind, error) || !number(value, "spool", t.spool, error) ||
                !partRef(t.part, ids, error, "thruster.part")) {
                return false;
            }
            if (t.axis.length() <= 1e-6f || t.max_force < 0. || t.spool < 0. || t.spool > 1. ||
                (t.kind != "prop" && t.kind != "jet")) {
                error = "thruster axis, force, spool or kind invalid";
                return false;
            }
            out.thrusters.push_back(std::move(t));
        }
    }
    return true;
}

Json serialize(const Definition &rig) {
    Json result;
    result["body"] = {{"object", rig.body.object},
                      {"mass", rig.body.mass},
                      {"center_of_mass", vec3(rig.body.center_of_mass)}};
    result["parts"] = Json::array();
    for (const auto &p : rig.parts) {
        result["parts"].push_back({{"id", p.id},
                                   {"object", p.object},
                                   {"parent", p.parent},
                                   {"joint", p.joint},
                                   {"pivot", vec3(p.pivot)},
                                   {"axis", vec3(p.axis)},
                                   {"min", p.min},
                                   {"max", p.max},
                                   {"channel", p.channel},
                                   {"scale", p.scale},
                                   {"offset", p.offset},
                                   {"rate", p.rate},
                                   {"blur_part", p.blur_part}});
    }
    result["wheels"] = Json::array();
    for (const auto &w : rig.wheels) {
        result["wheels"].push_back({{"part", w.part},
                                    {"radius", w.radius},
                                    {"width", w.width},
                                    {"travel", w.travel},
                                    {"spring_hz", w.spring_hz},
                                    {"damping", w.damping},
                                    {"steer", w.steer},
                                    {"drive", w.drive},
                                    {"brake", w.brake},
                                    {"handbrake", w.handbrake}});
    }
    result["engine"] = {{"torque_curve", Json::array()},
                        {"idle_rpm", rig.engine.idle_rpm},
                        {"max_rpm", rig.engine.max_rpm},
                        {"differential", rig.engine.differential},
                        {"gears", rig.engine.gears}};
    for (const auto &[rpm, torque] : rig.engine.torque_curve) {
        result["engine"]["torque_curve"].push_back({rpm, torque});
    }
    result["aero"] = Json::array();
    for (const auto &a : rig.aero) {
        result["aero"].push_back({{"center", vec3(a.center)},
                                  {"normal", vec3(a.normal)},
                                  {"chord", vec3(a.chord)},
                                  {"area", a.area},
                                  {"cl0", a.cl0},
                                  {"cl_alpha", a.cl_alpha},
                                  {"stall", a.stall},
                                  {"cd0", a.cd0},
                                  {"aspect", a.aspect},
                                  {"control_part", a.control_part},
                                  {"control_gain", a.control_gain}});
    }
    result["thrusters"] = Json::array();
    for (const auto &t : rig.thrusters) {
        result["thrusters"].push_back({{"part", t.part},
                                       {"pivot", vec3(t.pivot)},
                                       {"axis", vec3(t.axis)},
                                       {"max_force", t.max_force},
                                       {"kind", t.kind},
                                       {"spool", t.spool}});
    }
    return result;
}

} // namespace Mech
