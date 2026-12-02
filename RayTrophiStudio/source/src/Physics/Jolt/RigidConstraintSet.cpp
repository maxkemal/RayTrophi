#include "RigidConstraintSet.h"

#include "globals.h"   // SCENE_LOG_WARN

#include <algorithm>

namespace RayTrophiSim {

using namespace JoltIntegration;

const RigidConstraintSpec* RigidConstraintSet::find(const std::string& id) const {
    for (const auto& s : specs_) if (s.id == id) return &s;
    return nullptr;
}

bool RigidConstraintSet::add(const RigidConstraintSpec& spec, std::string& error) {
    if (spec.id.empty()) { error = "constraint id is empty"; return false; }
    if (find(spec.id)) { error = "duplicate constraint id: " + spec.id; return false; }
    specs_.push_back(spec);
    return true;
}

bool RigidConstraintSet::remove(const std::string& id, JoltWorld* world) {
    auto it = std::find_if(specs_.begin(), specs_.end(),
                           [&](const RigidConstraintSpec& s) { return s.id == id; });
    if (it == specs_.end()) return false;
    auto lv = live_.find(id);
    if (lv != live_.end()) {
        if (world && world->isInitialized()) world->removeConstraint(lv->second);
        live_.erase(lv);
    }
    warned_.erase(id);
    specs_.erase(it);
    return true;
}

bool RigidConstraintSet::setMotor(const std::string& id, JoltMotorMode mode, float target,
                                  JoltWorld* world, std::string& error) {
    auto it = std::find_if(specs_.begin(), specs_.end(),
                           [&](const RigidConstraintSpec& s) { return s.id == id; });
    if (it == specs_.end()) { error = "unknown constraint id: " + id; return false; }
    if (it->type != JoltConstraintType::Hinge && it->type != JoltConstraintType::Slider) {
        error = "motor is only supported on Hinge and Slider constraints";
        return false;
    }
    it->motor_mode = mode;
    it->motor_target = target;
    auto lv = live_.find(id);
    if (lv != live_.end() && world && world->isInitialized())
        world->setConstraintMotor(lv->second, mode, target);   // else applied on (re)build
    return true;
}

bool RigidConstraintSet::value(const std::string& id, const JoltWorld* world, float& out) const {
    auto lv = live_.find(id);
    if (lv == live_.end() || !world || !world->isInitialized()) return false;
    return world->getConstraintValue(lv->second, out);
}

void RigidConstraintSet::dropLiveForNode(const std::string& node, JoltWorld* world) {
    for (const auto& s : specs_) {
        if (s.body_a != node && s.body_b != node) continue;
        auto lv = live_.find(s.id);
        if (lv == live_.end()) continue;
        if (world && world->isInitialized()) world->removeConstraint(lv->second);
        live_.erase(lv);
    }
}

void RigidConstraintSet::rebuild(JoltWorld& world, const HandleLookup& lookup) {
    if (specs_.empty()) return;
    for (const auto& s : specs_) {
        auto lv = live_.find(s.id);
        if (lv != live_.end()) {
            float v = 0.0f;
            if (world.getConstraintValue(lv->second, v)) continue;   // still alive
            live_.erase(lv);   // died with one of its bodies; rebuild below
        }
        JoltBodyHandle ha = kInvalidBody, hb = kInvalidBody;
        const bool a_ok = lookup(s.body_a, ha);
        const bool b_ok = s.body_b.empty() || lookup(s.body_b, hb);
        if (!a_ok || !b_ok) {
            if (warned_.insert(s.id).second) {
                SCENE_LOG_WARN("[Constraint] '" + s.id + "' not live: body '" +
                               (!a_ok ? s.body_a : s.body_b) +
                               "' is not a live rigid body (unknown, disabled or not created)");
            }
            continue;
        }
        JoltConstraintDesc d;
        d.type = s.type;
        d.body_a = ha;
        d.body_b = hb;
        d.anchor = s.anchor;
        d.anchor_b = s.anchor_b;
        d.axis = s.axis;
        d.limits_enabled = s.limits_enabled;
        d.limit_min = s.limit_min;
        d.limit_max = s.limit_max;
        d.min_distance = s.min_distance;
        d.max_distance = s.max_distance;
        d.motor_max_force = s.motor_max_force;
        const JoltConstraintHandle h = world.createConstraint(d);
        if (h == kInvalidConstraint) {
            if (warned_.insert(s.id).second)
                SCENE_LOG_WARN("[Constraint] '" + s.id + "' could not be created in Jolt");
            continue;
        }
        warned_.erase(s.id);
        live_[s.id] = h;
        if (s.motor_mode != JoltMotorMode::Off)
            world.setConstraintMotor(h, s.motor_mode, s.motor_target);
    }
}

} // namespace RayTrophiSim
