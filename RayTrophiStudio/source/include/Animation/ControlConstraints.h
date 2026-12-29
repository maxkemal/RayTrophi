#pragma once

#include "Quaternion.h"
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ControlConstraints {
// World space, metres, +Y up. Scale may be signed.
struct Transform {
    Vec3 position;
    Quaternion rotation;
    Vec3 scale = Vec3(1, 1, 1);
};

enum class Kind { Position, Rotation, Scale, Aim, Distance, Limit, Surface };

struct Rule {
    Kind kind = Kind::Position;
    std::string target;
    float weight = 1;
    Transform offset; // Position in target axes, local rotation, multiplicative scale.
    Vec3 axis = Vec3(0, 0, 1); // Local aim axis. Set to +Y to align to ground.
    float distance = 0; // Radius, or signed clearance along the surface normal.
    Vec3 minimum, maximum; // World position box for Limit.
};

using Poses = std::map<std::string, Transform>;
using Stacks = std::map<std::string, std::vector<Rule>>;
using Ground = std::function<bool(const Vec3& query, Vec3& point, Vec3& normal)>;

// Capture offsets at bind time for follow, aim and distance rules.
bool maintainOffset(Rule& rule, const Transform& owner, const Transform& target);

// Evaluate targets first, then each owner's stack in vector order. Zero weight disables
// a rule. Errors (including cycles and missing ground) leave all input poses untouched.
bool solve(Poses& poses, const Stacks& stacks, const Ground& ground, std::string& error);
}
