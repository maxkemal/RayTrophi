#include "Animation/ControlSpace.h"
#include <cmath>
#include <limits>

namespace ControlSpace {
namespace {
bool affine(const Matrix4x4& value) {
    for (const auto& row : value.m) {
        for (float v : row) {
            if (!std::isfinite(v)) {
                return false;
            }
        }
    }
    return value.m[3][0] == 0 && value.m[3][1] == 0 && value.m[3][2] == 0 &&
        std::abs(value.m[3][3] - 1) < 1e-5f;
}

bool resolve(const Parent& target, const Scene& scene, Matrix4x4& result) {
    if (target.kind == Kind::World) {
        result = Matrix4x4::identity();
        return target.id.empty();
    }
    auto it = scene.world.find(target.id);
    if (target.id.empty() || it == scene.world.end() || !affine(it->second)) {
        return false;
    }
    result = it->second;
    return true;
}
}

bool wouldCycle(const std::string& control, const std::string& target, const Parents& parents) {
    std::string id = target;
    for (size_t depth = 0; !id.empty(); ++depth) {
        if (id == control || depth > parents.size()) {
            return true;
        }
        auto it = parents.find(id);
        if (it == parents.end()) {
            break;
        }
        id = it->second;
    }
    return false;
}

const Binding& Track::at(int frame) const {
    auto it = keys.upper_bound(frame);
    return it == keys.begin() ? initial : std::prev(it)->second;
}

bool evaluate(const Binding& binding, const Scene& scene, Matrix4x4& world) {
    Matrix4x4 parent;
    if (!resolve(binding.parent, scene, parent)) {
        return false;
    }
    Matrix4x4 composed = parent * binding.local;
    if (!affine(composed)) {
        return false;
    }
    world = composed;
    return true;
}

bool switchTo(const std::string& control, const Matrix4x4& world, const Parent& target,
              const Scene& scene, Binding& result) {
    Matrix4x4 parent;
    if (control.empty() || !affine(world) || wouldCycle(control, target.id, scene.parents) ||
        !resolve(target, scene, parent) || std::abs(parent.determinant()) < 1e-25f) {
        return false;
    }
    Binding candidate{target, parent.inverse() * world};
    Matrix4x4 check;
    if (!evaluate(candidate, scene, check)) {
        return false;
    }
    // Reject poorly conditioned inverses instead of inserting a visible jump.
    for (int i = 0; i < 3; ++i) {
        const float scale = std::abs(world.m[i][3]) + std::abs(parent.m[i][3]);
        const float tolerance = 0.00005f + 4.f * std::numeric_limits<float>::epsilon() * scale;
        if (std::abs(check.m[i][3] - world.m[i][3]) >= tolerance) {
            return false;
        }
        Vec3 axis(world.m[0][i], world.m[1][i], world.m[2][i]);
        Vec3 actual(check.m[0][i], check.m[1][i], check.m[2][i]);
        if (axis.length_squared() == 0 ||
            (actual - axis).length() >= axis.length() * 0.00087266f) {
            return false;
        }
    }
    result = candidate;
    return true;
}

bool key(Track& track, int frame, const std::string& control, const Matrix4x4& world,
         const Parent& target, const Scene& scene) {
    Binding binding;
    if (!switchTo(control, world, target, scene, binding)) {
        return false;
    }
    track.keys.insert_or_assign(frame, binding);
    return true;
}
}
