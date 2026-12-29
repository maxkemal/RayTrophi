#pragma once

#include "Mech/MechRig.h"
#include <memory>
#include <string>

namespace RayTrophiSim::JoltIntegration {
class JoltWorld;
}

namespace Mech {

class VehicleJolt {
public:
    VehicleJolt();
    ~VehicleJolt();

    VehicleJolt(const VehicleJolt&) = delete;
    VehicleJolt& operator=(const VehicleJolt&) = delete;
    VehicleJolt(VehicleJolt&&) noexcept;
    VehicleJolt& operator=(VehicleJolt&&) noexcept;

    bool create(RayTrophiSim::JoltIntegration::JoltWorld& world,
                const Definition& rig,
                const Matrix4x4& initialWorld,
                std::string& error,
                const Vec3& localBoundsMin = Vec3(-0.9f, -0.2f, -1.8f),
                const Vec3& localBoundsMax = Vec3(0.9f, 0.5f, 1.8f));
    void destroy();
    bool valid() const;
    RayTrophiSim::JoltIntegration::JoltWorld* world() const;

    void applyChannels(const Channels& channels, double dt = 1.0 / 60.0);
    void resetPose(const Matrix4x4& world);
    void setLinearVelocity(const Vec3& velocityMps);
    Vec3 linearVelocity() const;
    Vec3 position() const;

    void syncFromPhysics(const Definition& rig, const Channels& channels,
                         State& state, double dt,
                         Matrix4x4& outChassisWorld, Pose& outPose) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Mech
