#include "Mech/MechChaseCamera.h"

#include <algorithm>
#include <cmath>

namespace Mech {

void MechChaseCamera::setConfig(const ChaseCameraConfig& cfg) {
    config_ = cfg;
    config_.distance = std::clamp(config_.distance, 1.0f, 40.0f);
    config_.height = std::clamp(config_.height, 0.3f, 20.0f);
    config_.stiffness = std::clamp(config_.stiffness, 0.5f, 40.0f);
    config_.lookAhead = std::clamp(config_.lookAhead, 0.0f, 20.0f);
    config_.speedPullback = std::clamp(config_.speedPullback, 0.0f, 0.5f);
    config_.minGroundClearance = std::clamp(config_.minGroundClearance, 0.1f, 5.0f);
}

void MechChaseCamera::cycleMode() {
    switch (config_.mode) {
        case ChaseCameraMode::Chase: config_.mode = ChaseCameraMode::Hood; break;
        case ChaseCameraMode::Hood:  config_.mode = ChaseCameraMode::Free; break;
        case ChaseCameraMode::Free:  config_.mode = ChaseCameraMode::Chase; break;
    }
    initialized_ = false;
}

void MechChaseCamera::reset() {
    initialized_ = false;
    orbitYaw_ = 0.0f;
    orbitPitch_ = 0.0f;
}

void MechChaseCamera::setOrbitOffset(float yawRad, float pitchRad, bool holding) {
    if (holding) {
        orbitYaw_ = yawRad;
        orbitPitch_ = std::clamp(pitchRad, -0.5f, 0.9f);
    } else {
        // Released: update() smoothly decays orbit offsets back to 0.
        orbitYaw_ = std::clamp(orbitYaw_, -3.14159f, 3.14159f);
    }
}

ChaseCameraOutput MechChaseCamera::update(const Matrix4x4& vehicleWorld,
                                          const Vec3& linearVelocity,
                                          float groundY,
                                          float dt) {
    ChaseCameraOutput out;
    if (config_.mode == ChaseCameraMode::Free) {
        out.active = false;
        return out;
    }

    const Vec3 vehPos(vehicleWorld.m[0][3], vehicleWorld.m[1][3], vehicleWorld.m[2][3]);
    Vec3 vehFwd(vehicleWorld.m[0][2], 0.0f, vehicleWorld.m[2][2]);
    if (vehFwd.length() < 1e-4f) {
        vehFwd = smoothedForward_;
    } else {
        vehFwd = vehFwd.normalize();
    }

    const float safeDt = (std::isfinite(dt) && dt > 0.0f) ? std::min(dt, 0.25f) : (1.0f / 60.0f);
    const float alpha = 1.0f - std::exp(-config_.stiffness * safeDt);
    const float orbitDecay = std::exp(-6.0f * safeDt);

    // Smooth forward heading cleanly; reverse speed never flips the camera back and forth.
    const float horizSpeed = std::hypot(linearVelocity.x, linearVelocity.z);
    if (!initialized_) {
        smoothedForward_ = vehFwd;
    } else if (horizSpeed > 0.25f) {
        Vec3 blended = smoothedForward_ * (1.0f - alpha) + vehFwd * alpha;
        if (blended.length() > 1e-4f) {
            smoothedForward_ = blended.normalize();
        }
    }

    if (config_.mode == ChaseCameraMode::Hood) {
        const Vec3 hoodPos = vehicleWorld.transform_point(Vec3(0.0f, 1.55f, 0.45f));
        const Vec3 hoodTarget = hoodPos + vehFwd * 20.0f;
        currentPos_ = hoodPos;
        currentTarget_ = hoodTarget;
        initialized_ = true;
        out.position = currentPos_;
        out.target = currentTarget_;
        out.active = true;
        return out;
    }

    // Apply subtle speed-based pullback along the vehicle axis.
    const float dynDist = config_.distance + horizSpeed * config_.speedPullback;
    const float cosY = std::cos(orbitYaw_);
    const float sinY = std::sin(orbitYaw_);
    const Vec3 orbitDir(
        smoothedForward_.x * cosY - smoothedForward_.z * sinY,
        0.0f,
        smoothedForward_.x * sinY + smoothedForward_.z * cosY);

    Vec3 desiredPos = vehPos - orbitDir * dynDist + Vec3(0.0f, config_.height + std::sin(orbitPitch_) * dynDist * 0.5f, 0.0f);
    if (std::isfinite(groundY)) {
        desiredPos.y = (std::max)(desiredPos.y, groundY + config_.minGroundClearance);
    }
    const Vec3 desiredTarget = vehPos + smoothedForward_ * config_.lookAhead + Vec3(0.0f, 1.0f, 0.0f);

    if (!initialized_) {
        currentPos_ = desiredPos;
        currentTarget_ = desiredTarget;
        initialized_ = true;
    } else {
        currentPos_ = currentPos_ * (1.0f - alpha) + desiredPos * alpha;
        currentTarget_ = currentTarget_ * (1.0f - alpha) + desiredTarget * alpha;
        // Clamp final position above ground as well so the camera never clips underground.
        if (std::isfinite(groundY)) {
            currentPos_.y = (std::max)(currentPos_.y, groundY + config_.minGroundClearance);
        }
        orbitYaw_ *= orbitDecay;
        orbitPitch_ *= orbitDecay;
    }

    out.position = currentPos_;
    out.target = currentTarget_;
    out.active = true;
    return out;
}

const char* MechChaseCamera::modeName(ChaseCameraMode mode) {
    switch (mode) {
        case ChaseCameraMode::Free:  return "free";
        case ChaseCameraMode::Chase: return "chase";
        case ChaseCameraMode::Hood:  return "hood";
    }
    return "chase";
}

bool MechChaseCamera::parseMode(const std::string& name, ChaseCameraMode& outMode) {
    if (name == "free")  { outMode = ChaseCameraMode::Free;  return true; }
    if (name == "chase") { outMode = ChaseCameraMode::Chase; return true; }
    if (name == "hood")  { outMode = ChaseCameraMode::Hood;  return true; }
    return false;
}

MechChaseCamera& chaseCamera() {
    static MechChaseCamera instance;
    return instance;
}

namespace {
struct Quat4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};

Quat4 matToQuat(const float r[3][3]) {
    Quat4 q;
    const float trace = r[0][0] + r[1][1] + r[2][2];
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (r[2][1] - r[1][2]) / s;
        q.y = (r[0][2] - r[2][0]) / s;
        q.z = (r[1][0] - r[0][1]) / s;
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        const float s = std::sqrt(1.0f + r[0][0] - r[1][1] - r[2][2]) * 2.0f;
        q.w = (r[2][1] - r[1][2]) / s;
        q.x = 0.25f * s;
        q.y = (r[0][1] + r[1][0]) / s;
        q.z = (r[0][2] + r[2][0]) / s;
    } else if (r[1][1] > r[2][2]) {
        const float s = std::sqrt(1.0f + r[1][1] - r[0][0] - r[2][2]) * 2.0f;
        q.w = (r[0][2] - r[2][0]) / s;
        q.x = (r[0][1] + r[1][0]) / s;
        q.y = 0.25f * s;
        q.z = (r[1][2] + r[2][1]) / s;
    } else {
        const float s = std::sqrt(1.0f + r[2][2] - r[0][0] - r[1][1]) * 2.0f;
        q.w = (r[1][0] - r[0][1]) / s;
        q.x = (r[0][2] + r[2][0]) / s;
        q.y = (r[1][2] + r[2][1]) / s;
        q.z = 0.25f * s;
    }
    const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (len > 1e-6f) {
        q.x /= len;
        q.y /= len;
        q.z /= len;
        q.w /= len;
    }
    return q;
}

Quat4 slerpQuat(const Quat4& a, Quat4 b, float t) {
    float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (dot < 0.0f) {
        dot = -dot;
        b.x = -b.x;
        b.y = -b.y;
        b.z = -b.z;
        b.w = -b.w;
    }
    if (dot > 0.9995f) {
        Quat4 q{
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t
        };
        const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (len > 1e-6f) {
            q.x /= len; q.y /= len; q.z /= len; q.w /= len;
        }
        return q;
    }
    const float theta0 = std::acos(std::clamp(dot, -1.0f, 1.0f));
    const float theta = theta0 * t;
    const float sinTheta = std::sin(theta);
    const float sinTheta0 = std::sin(theta0);
    const float s0 = std::cos(theta) - dot * sinTheta / sinTheta0;
    const float s1 = sinTheta / sinTheta0;
    return Quat4{
        s0 * a.x + s1 * b.x,
        s0 * a.y + s1 * b.y,
        s0 * a.z + s1 * b.z,
        s0 * a.w + s1 * b.w
    };
}
} // namespace

Matrix4x4 interpolateTransform(const Matrix4x4& a, const Matrix4x4& b, float alpha) {
    const float t = std::clamp(alpha, 0.0f, 1.0f);
    if (t <= 0.0f) return a;
    if (t >= 1.0f) return b;

    auto extractBasis = [](const Matrix4x4& m, float r[3][3], float s[3]) {
        for (int c = 0; c < 3; ++c) {
            const float lx = m.m[0][c];
            const float ly = m.m[1][c];
            const float lz = m.m[2][c];
            const float len = std::sqrt(lx * lx + ly * ly + lz * lz);
            s[c] = (len > 1e-6f) ? len : 1.0f;
            const float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
            r[0][c] = lx * inv;
            r[1][c] = ly * inv;
            r[2][c] = lz * inv;
        }
    };

    float ra[3][3], rb[3][3], sa[3], sb[3];
    extractBasis(a, ra, sa);
    extractBasis(b, rb, sb);

    const Quat4 q = slerpQuat(matToQuat(ra), matToQuat(rb), t);
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

    const float sc[3] = {
        sa[0] + (sb[0] - sa[0]) * t,
        sa[1] + (sb[1] - sa[1]) * t,
        sa[2] + (sb[2] - sa[2]) * t
    };

    Matrix4x4 out = Matrix4x4::identity();
    out.m[0][0] = (1.0f - 2.0f * (yy + zz)) * sc[0];
    out.m[1][0] = (2.0f * (xy + wz)) * sc[0];
    out.m[2][0] = (2.0f * (xz - wy)) * sc[0];

    out.m[0][1] = (2.0f * (xy - wz)) * sc[1];
    out.m[1][1] = (1.0f - 2.0f * (xx + zz)) * sc[1];
    out.m[2][1] = (2.0f * (yz + wx)) * sc[1];

    out.m[0][2] = (2.0f * (xz + wy)) * sc[2];
    out.m[1][2] = (2.0f * (yz - wx)) * sc[2];
    out.m[2][2] = (1.0f - 2.0f * (xx + yy)) * sc[2];

    out.m[0][3] = a.m[0][3] + (b.m[0][3] - a.m[0][3]) * t;
    out.m[1][3] = a.m[1][3] + (b.m[1][3] - a.m[1][3]) * t;
    out.m[2][3] = a.m[2][3] + (b.m[2][3] - a.m[2][3]) * t;
    return out;
}

} // namespace Mech
