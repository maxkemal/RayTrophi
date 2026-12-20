#pragma once
// Scalar, vector and typed-array semantics shared by the ProcThreeTree port.
//
// Ported from three.js 0.187.0 src/math/{Vector3,Quaternion,MathUtils}.js
// (MIT, Copyright (c) 2010-2026 three.js authors). Texts: assets/licenses/threejs.
// ECMAScript conversions follow the specification; jsHypot follows V8.
//
// Porting rules:
//  - Locals are double. A buffer that is a typed array upstream keeps that element type.
//  - Draw each random number into its own named const. C++ leaves the evaluation order of
//    function arguments and arithmetic operands unspecified; JavaScript is left to right.
//  - Use these helpers instead of std::round / std::hypot / plain integer casts.

#include <algorithm>
#include <cmath>
#include <cstdint>

// Fused multiply-add would change the last bit of most expressions.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace Vegetation::Ptt {

inline constexpr double kPi = 3.141592653589793;

// ECMAScript ToInt32 as an unsigned bit pattern.
inline uint32_t toUint32(double v) {
    if (!std::isfinite(v)) return 0u;
    double m = std::fmod(std::trunc(v), 4294967296.0);
    if (m < 0.0) m += 4294967296.0;
    return static_cast<uint32_t>(m);
}

// Math.round: ties go towards positive infinity.
inline double jsRound(double v) {
    const double f = std::floor(v);
    return v - f >= 0.5 ? f + 1.0 : f;
}

// Store into a Uint8ClampedArray: ties go to even.
inline uint8_t toUint8Clamped(double v) {
    if (!(v > 0.0)) return 0;
    if (v >= 255.0) return 255;
    const double f = std::floor(v), d = v - f;
    const auto n = static_cast<uint32_t>(f);
    return static_cast<uint8_t>(d > 0.5 || (d == 0.5 && (n & 1u)) ? n + 1u : n);
}

// Store into a Uint8Array: truncates and wraps.
inline uint8_t toUint8(double v) { return static_cast<uint8_t>(toUint32(v)); }

inline double clamp(double v, double lo, double hi) { return (std::max)(lo, (std::min)(hi, v)); }

// Argument order of THREE.MathUtils.smoothstep, not of GLSL.
inline double smoothstep(double x, double lo, double hi) {
    if (x <= lo) return 0.0;
    if (x >= hi) return 1.0;
    x = (x - lo) / (hi - lo);
    return x * x * (3.0 - 2.0 * x);
}

// V8 scales by the largest magnitude and uses a compensated sum. std::hypot differs by up to 2 ulp.
template <class... Args>
double jsHypot(Args... args) {
    const double values[] = {std::fabs(static_cast<double>(args))...};
    double largest = 0.0;
    for (const double v : values) largest = (std::max)(largest, v);
    if (largest == 0.0) return 0.0;
    double sum = 0.0, compensation = 0.0;
    for (const double v : values) {
        const double n = v / largest;
        const double summand = n * n - compensation;
        const double preliminary = sum + summand;
        compensation = (preliminary - sum) - summand;
        sum = preliminary;
    }
    return std::sqrt(sum) * largest;
}

// Mutating methods keep the THREE.Vector3 names and return *this, so call chains port literally.
// clone() is a plain copy.
struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;

    Vec3& set(double nx, double ny, double nz) { x = nx; y = ny; z = nz; return *this; }
    Vec3& add(const Vec3& v) { x += v.x; y += v.y; z += v.z; return *this; }
    Vec3& sub(const Vec3& v) { x -= v.x; y -= v.y; z -= v.z; return *this; }
    Vec3& multiplyScalar(double s) { x *= s; y *= s; z *= s; return *this; }
    Vec3& divideScalar(double s) { return multiplyScalar(1.0 / s); }
    // By value: v may alias *this.
    Vec3& addScaledVector(Vec3 v, double s) { x += v.x * s; y += v.y * s; z += v.z * s; return *this; }
    Vec3& lerp(const Vec3& v, double t) {
        x += (v.x - x) * t;
        y += (v.y - y) * t;
        z += (v.z - z) * t;
        return *this;
    }
    double dot(const Vec3& v) const { return x * v.x + y * v.y + z * v.z; }
    double lengthSq() const { return x * x + y * y + z * z; }
    double length() const { return std::sqrt(lengthSq()); }
    double distanceToSquared(const Vec3& v) const {
        const double dx = x - v.x, dy = y - v.y, dz = z - v.z;
        return dx * dx + dy * dy + dz * dz;
    }
    double distanceTo(const Vec3& v) const { return std::sqrt(distanceToSquared(v)); }
    Vec3& normalize() {
        const double l = length();
        return divideScalar(l == 0.0 || std::isnan(l) ? 1.0 : l);
    }
    Vec3& crossVectors(Vec3 a, Vec3 b) {
        x = a.y * b.z - a.z * b.y;
        y = a.z * b.x - a.x * b.z;
        z = a.x * b.y - a.y * b.x;
        return *this;
    }
    Vec3& cross(const Vec3& v) { return crossVectors(*this, v); }
    // axis must have unit length.
    Vec3& applyAxisAngle(const Vec3& axis, double angle) {
        const double half = angle / 2.0, s = std::sin(half);
        const double qx = axis.x * s, qy = axis.y * s, qz = axis.z * s, qw = std::cos(half);
        const double vx = x, vy = y, vz = z;
        const double tx = 2.0 * (qy * vz - qz * vy);
        const double ty = 2.0 * (qz * vx - qx * vz);
        const double tz = 2.0 * (qx * vy - qy * vx);
        x = vx + qw * tx + qy * tz - qz * ty;
        y = vy + qw * ty + qz * tx - qx * tz;
        z = vz + qw * tz + qx * ty - qy * tx;
        return *this;
    }
};

} // namespace Vegetation::Ptt
