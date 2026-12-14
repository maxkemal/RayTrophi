#include "PhysicalPose.h"

#include <cmath>

namespace PhysicalAnimation {

Vec3 origin(const Matrix4x4& transform) {
    return transform.transform_point(Vec3(0.f));
}

bool finite(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// Rodrigues rotation, expressed in world space about the evaluated joint.
Matrix4x4 around(const Vec3& pivot, const Vec3& axis, float radians) {
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    const float t = 1.f - c;
    const float x = axis.x;
    const float y = axis.y;
    const float z = axis.z;
    Matrix4x4 r(
        c + x*x*t, x*y*t - z*s, x*z*t + y*s, 0.f,
        y*x*t + z*s, c + y*y*t, y*z*t - x*s, 0.f,
        z*x*t - y*s, z*y*t + x*s, c + z*z*t, 0.f,
        0.f, 0.f, 0.f, 1.f);
    return Matrix4x4::translation(pivot) * r * Matrix4x4::translation(-pivot);
}

bool advance(Spring& spring, float hz, float limit, float dt) {
    // Closed form of x'' + 2*w*x' + w*w*x = 0. No frame-rate-dependent Euler steps.
    const float w = 6.283185307f * hz;
    const Vec3 b = spring.speed + spring.angle * w;
    const float decay = std::exp(-w * dt);
    spring.angle = (spring.angle + b * dt) * decay;
    spring.speed = (spring.speed - b * (w * dt)) * decay;
    const float magnitude = spring.angle.length();
    if (magnitude > limit) {
        const Vec3 axis = spring.angle / magnitude;
        spring.angle = axis * limit;
        const float outward = Vec3::dot(axis, spring.speed);
        if (outward > 0.f) {
            spring.speed -= axis * outward;
        }
    }
    return magnitude > .001f || spring.speed.length() > .01f;
}

} // namespace PhysicalAnimation
