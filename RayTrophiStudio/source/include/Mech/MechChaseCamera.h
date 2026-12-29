#pragma once

#include "Matrix4x4.h"
#include "Vec3.h"
#include <string>

namespace Mech {

enum class ChaseCameraMode {
    Free = 0,
    Chase = 1,
    Hood = 2,
};

struct ChaseCameraConfig {
    ChaseCameraMode mode = ChaseCameraMode::Chase;
    float distance = 6.2f;       // metres behind vehicle
    float height = 2.4f;         // metres above vehicle origin
    float stiffness = 8.0f;      // exponential spring stiffness (1/s)
    float lookAhead = 2.2f;      // metres ahead along vehicle forward
    float speedPullback = 0.08f; // extra metres per m/s
    float minGroundClearance = 0.45f;
};

struct ChaseCameraOutput {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 target{0.0f, 0.0f, 0.0f};
    bool active = false;
};

// Frame-rate-independent vehicle chase camera updated in lockstep with the vehicle pose.
class MechChaseCamera {
  public:
    void setConfig(const ChaseCameraConfig& cfg);
    const ChaseCameraConfig& config() const { return config_; }
    void cycleMode();

    void reset();
    void setOrbitOffset(float yawRad, float pitchRad, bool holding);

    // Updates position and target together using real frame dt.
    // groundY is the ground elevation beneath the desired camera XZ.
    ChaseCameraOutput update(const Matrix4x4& vehicleWorld,
                             const Vec3& linearVelocity,
                             float groundY,
                             float dt);

    static const char* modeName(ChaseCameraMode mode);
    static bool parseMode(const std::string& name, ChaseCameraMode& outMode);

  private:
    ChaseCameraConfig config_;
    bool initialized_ = false;
    Vec3 currentPos_{0.0f, 0.0f, 0.0f};
    Vec3 currentTarget_{0.0f, 0.0f, 0.0f};
    Vec3 smoothedForward_{0.0f, 0.0f, 1.0f};
    float orbitYaw_ = 0.0f;
    float orbitPitch_ = 0.0f;
};

// Shared chase camera instance (kept pure/standalone in MechChaseCamera.cpp).
MechChaseCamera& chaseCamera();

// Pure transform interpolation (linear translation + normalized quaternion slerp for rotation/scale).
Matrix4x4 interpolateTransform(const Matrix4x4& a, const Matrix4x4& b, float alpha);

} // namespace Mech
