#include "Animation/ControlConstraints.h"
#include <algorithm>
#include <cmath>
#include <set>

namespace ControlConstraints {
namespace {
bool finiteVector(const Vec3& v) {
    return std::isfinite(v.length_squared());
}

bool normalize(Transform& value) {
    auto& q = value.rotation;
    float n = q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z;
    if (!std::isfinite(n) || n < 1e-12f || !finiteVector(value.position) ||
        !finiteVector(value.scale)) {
        return false;
    }
    q.normalize();
    return true;
}

bool align(Transform& value, Vec3 axis, Vec3 direction) {
    if (!finiteVector(axis) || !finiteVector(direction) ||
        axis.length_squared() < 1e-12f || direction.length_squared() < 1e-12f) {
        return false;
    }
    auto correction = Quaternion::rotationBetween(value.rotation.rotate(axis), direction);
    value.rotation = correction * value.rotation;
    return normalize(value);
}

bool targeted(Kind kind) {
    return kind != Kind::Limit && kind != Kind::Surface;
}

bool apply(const Rule& rule, const Transform& target, const Ground& ground, Transform& value) {
    Transform goal = value;
    Transform offset = rule.offset;
    if (!normalize(offset) || !std::isfinite(rule.distance)) {
        return false;
    }
    switch (rule.kind) {
    case Kind::Position:
        goal.position = target.position + target.rotation.rotate(offset.position);
        break;
    case Kind::Rotation:
        goal.rotation = target.rotation * offset.rotation;
        break;
    case Kind::Scale:
        goal.scale = Vec3(target.scale.x * offset.scale.x, target.scale.y * offset.scale.y,
                          target.scale.z * offset.scale.z);
        break;
    case Kind::Aim:
        if (!align(goal, rule.axis, target.position - value.position)) {
            return false;
        }
        goal.rotation = goal.rotation * offset.rotation;
        break;
    case Kind::Distance: {
        Vec3 delta = value.position - target.position;
        if (rule.distance < 0 || (delta.length_squared() < 1e-12f && rule.distance > 0)) {
            return false;
        }
        goal.position = target.position;
        if (rule.distance > 0) {
            goal.position = goal.position + delta.normalize() * rule.distance;
        }
        break;
    }
    case Kind::Limit: {
        const auto& lo = rule.minimum;
        const auto& hi = rule.maximum;
        if (!finiteVector(lo) || !finiteVector(hi) || lo.x > hi.x || lo.y > hi.y ||
            lo.z > hi.z) {
            return false;
        }
        goal.position = Vec3(std::clamp(value.position.x, lo.x, hi.x),
                             std::clamp(value.position.y, lo.y, hi.y),
                             std::clamp(value.position.z, lo.z, hi.z));
        break;
    }
    case Kind::Surface: {
        Vec3 point, normal;
        if (!ground || !ground(value.position, point, normal) || !align(goal, rule.axis, normal)) {
            return false;
        }
        goal.position = point + normal.normalize() * rule.distance;
        break;
    }
    default:
        return false;
    }
    if (!normalize(goal)) {
        return false;
    }
    value.position = value.position + (goal.position - value.position) * rule.weight;
    value.scale = value.scale + (goal.scale - value.scale) * rule.weight;
    value.rotation = Quaternion::slerp(value.rotation, goal.rotation, rule.weight);
    return normalize(value);
}
}

bool maintainOffset(Rule& rule, const Transform& owner, const Transform& target) {
    Transform from = owner, to = target;
    if (!normalize(from) || !normalize(to)) {
        return false;
    }
    Transform offset;
    switch (rule.kind) {
    case Kind::Position:
        offset.position = to.rotation.conjugate().rotate(from.position - to.position);
        break;
    case Kind::Aim:
        to.rotation = from.rotation;
        if (!align(to, rule.axis, to.position - from.position)) {
            return false;
        }
        [[fallthrough]];
    case Kind::Rotation:
        offset.rotation = to.rotation.conjugate() * from.rotation;
        break;
    case Kind::Scale:
        if (to.scale.x == 0 || to.scale.y == 0 || to.scale.z == 0) {
            return false;
        }
        offset.scale = Vec3(from.scale.x / to.scale.x, from.scale.y / to.scale.y,
                            from.scale.z / to.scale.z);
        break;
    case Kind::Distance:
        rule.distance = (from.position - to.position).length();
        return true;
    default:
        return false;
    }
    if (!normalize(offset)) {
        return false;
    }
    rule.offset = offset;
    return true;
}

bool solve(Poses& poses, const Stacks& stacks, const Ground& ground, std::string& error) {
    Poses next = poses;
    std::map<std::string, size_t> pending;
    std::map<std::string, std::vector<std::string>> followers;
    std::vector<std::string> ready;
    error.clear();
    for (const auto& [owner, rules] : stacks) {
        if (!next.count(owner) || !normalize(next.at(owner))) {
            error = "invalid owner: " + owner;
            return false;
        }
        size_t count = 0;
        for (const auto& rule : rules) {
            if (!(rule.weight >= 0 && rule.weight <= 1)) {
                error = "invalid weight: " + owner;
                return false;
            }
            if (rule.weight == 0 || !targeted(rule.kind)) {
                continue;
            }
            if (!next.count(rule.target) || !normalize(next.at(rule.target))) {
                error = "invalid target: " + rule.target;
                return false;
            }
            if (stacks.count(rule.target)) {
                followers[rule.target].push_back(owner);
                ++count;
            }
        }
        pending[owner] = count;
        if (!count) {
            ready.push_back(owner);
        }
    }
    for (size_t i = 0; i < ready.size(); ++i) {
        const std::string owner = ready[i];
        auto& value = next.at(owner);
        for (const auto& rule : stacks.at(owner)) {
            if (rule.weight == 0) {
                continue;
            }
            const auto& target = targeted(rule.kind) ? next.at(rule.target) : value;
            if (!apply(rule, target, ground, value)) {
                error = "invalid constraint or unavailable surface: " + owner;
                return false;
            }
        }
        for (const auto& dependent : followers[owner]) {
            if (--pending[dependent] == 0) {
                ready.push_back(dependent);
            }
        }
    }
    if (ready.size() != stacks.size()) {
        error = "constraint cycle";
        return false;
    }
    for (const auto& entry : stacks) {
        poses.at(entry.first) = next.at(entry.first);
    }
    return true;
}
}
