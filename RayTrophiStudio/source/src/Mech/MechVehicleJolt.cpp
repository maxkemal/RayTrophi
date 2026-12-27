#include "Mech/MechVehicleJolt.h"
#include "Physics/Jolt/JoltWorld.h"

#pragma warning(push)
#pragma warning(disable: 4100 4127 4244 4324 4458)
#include <Jolt/Jolt.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#pragma warning(pop)

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <vector>

namespace Mech {
namespace {

constexpr double kPi = 3.14159265358979323846;

JPH::Vec3 toJph(const Vec3& v) {
    return JPH::Vec3(v.x, v.y, v.z);
}

Vec3 fromJph(const JPH::Vec3& v) {
    return Vec3(v.GetX(), v.GetY(), v.GetZ());
}

Vec3 mulVec3(const Vec3& a, const Vec3& b) {
    return Vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}

void extractRotationScalePosition(const Matrix4x4& m, JPH::RVec3& outPos,
                                  JPH::Quat& outRot, Vec3& outScale) {
    outPos = JPH::RVec3(m.m[0][3], m.m[1][3], m.m[2][3]);
    JPH::Mat44 jmat = JPH::Mat44::sIdentity();
    float s[3]{1.0f, 1.0f, 1.0f};
    for (int c = 0; c < 3; ++c) {
        JPH::Vec3 col(m.m[0][c], m.m[1][c], m.m[2][c]);
        const float len = col.Length();
        if (len > 1e-6f) {
            s[c] = len;
            col /= len;
        }
        jmat.SetColumn3(c, col);
    }
    outScale = Vec3(s[0], s[1], s[2]);
    outRot = jmat.GetRotation().GetQuaternion().Normalized();
}

Matrix4x4 fromJphMatScaled(const JPH::RMat44& m, const Vec3& scale) {
    Matrix4x4 out = Matrix4x4::identity();
    const float s[3]{scale.x, scale.y, scale.z};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r][c] = m.GetColumn4(c)[r] * s[c];
        }
        out.m[r][3] = static_cast<float>(m.GetTranslation()[r]);
    }
    return out;
}

double wrapAngle(double angle) {
    double a = std::fmod(angle, 2.0 * kPi);
    if (a < 0.0) {
        a += 2.0 * kPi;
    }
    return a;
}

double readChannel(const Channels& ch, const std::string& name, double fallback = 0.0) {
    const auto it = ch.find(name);
    return (it != ch.end() && std::isfinite(it->second)) ? it->second : fallback;
}

} // namespace

struct VehicleJolt::Impl {
    RayTrophiSim::JoltIntegration::JoltWorld* world = nullptr;
    JPH::PhysicsSystem* physics = nullptr;
    JPH::BodyID chassisId;
    JPH::Ref<JPH::VehicleConstraint> constraint;
    JPH::Ref<JPH::VehicleCollisionTester> tester;
    Vec3 bodyScale{1.0f, 1.0f, 1.0f};
    std::vector<std::string> wheelPartIds;
};

VehicleJolt::VehicleJolt() = default;
VehicleJolt::~VehicleJolt() {
    destroy();
}
VehicleJolt::VehicleJolt(VehicleJolt&&) noexcept = default;
VehicleJolt& VehicleJolt::operator=(VehicleJolt&&) noexcept = default;

bool VehicleJolt::create(RayTrophiSim::JoltIntegration::JoltWorld& world,
                         const Definition& rig,
                         const Matrix4x4& initialWorld,
                         std::string& error,
                         const Vec3& localBoundsMin,
                         const Vec3& localBoundsMax) {
    destroy();
    const auto access = world.vehicleWorldAccess();
    auto* sys = static_cast<JPH::PhysicsSystem*>(access.physicsSystem);
    if (!sys || !world.isInitialized()) {
        error = "JoltWorld is not initialized";
        return false;
    }
    if (rig.wheels.empty()) {
        error = "vehicle mode requires at least one wheel";
        return false;
    }

    JPH::RVec3 pos;
    JPH::Quat rot;
    Vec3 bodyScale(1.0f, 1.0f, 1.0f);
    extractRotationScalePosition(initialWorld, pos, rot, bodyScale);

    // Find lowest wheel center in scaled local space so chassis box never sinks into ground.
    float minWheelY = localBoundsMax.y * bodyScale.y;
    bool hasWheelPivot = false;
    for (const auto& w : rig.wheels) {
        const auto pit = std::find_if(rig.parts.begin(), rig.parts.end(),
                                      [&](const Part& p) { return p.id == w.part; });
        if (pit != rig.parts.end()) {
            const float wy = pit->pivot.y * bodyScale.y;
            minWheelY = hasWheelPivot ? (std::min)(minWheelY, wy) : wy;
            hasWheelPivot = true;
        }
    }

    Vec3 bMin = mulVec3(localBoundsMin, bodyScale);
    Vec3 bMax = mulVec3(localBoundsMax, bodyScale);
    if (hasWheelPivot) {
        bMin.y = (std::max)(bMin.y, minWheelY);
    }
    const Vec3 halfExt((std::max)(0.25f, (bMax.x - bMin.x) * 0.5f),
                       (std::max)(0.15f, (bMax.y - bMin.y) * 0.5f),
                       (std::max)(0.35f, (bMax.z - bMin.z) * 0.5f));
    const Vec3 boxCenter((bMin.x + bMax.x) * 0.5f,
                         (bMin.y + bMax.y) * 0.5f,
                         (bMin.z + bMax.z) * 0.5f);
    const Vec3 comScaled = mulVec3(rig.body.center_of_mass, bodyScale);

    JPH::RefConst<JPH::Shape> box = new JPH::BoxShape(toJph(halfExt));
    JPH::RefConst<JPH::Shape> placed = new JPH::RotatedTranslatedShape(
        toJph(boxCenter), JPH::Quat::sIdentity(), box);
    const JPH::Vec3 comShift = toJph(comScaled - boxCenter);
    JPH::RefConst<JPH::Shape> shape = new JPH::OffsetCenterOfMassShape(placed, comShift);

    JPH::BodyCreationSettings bcs(shape, pos, rot, JPH::EMotionType::Dynamic,
                                  static_cast<JPH::ObjectLayer>(access.movingLayer));
    bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = static_cast<float>((std::max)(100.0, rig.body.mass));
    bcs.mAllowSleeping = false;

    JPH::BodyInterface& bi = sys->GetBodyInterface();
    JPH::Body* body = bi.CreateBody(bcs);
    if (!body) {
        error = "failed to create Jolt vehicle chassis body";
        return false;
    }
    bi.AddBody(body->GetID(), JPH::EActivation::Activate);

    JPH::VehicleConstraintSettings vcs;
    vcs.mUp = JPH::Vec3::sAxisY();
    vcs.mForward = JPH::Vec3::sAxisZ();
    vcs.mMaxPitchRollAngle = JPH::DegreesToRadians(75.0f);

    impl_ = std::make_unique<Impl>();
    impl_->world = &world;
    impl_->physics = sys;
    impl_->chassisId = body->GetID();
    impl_->bodyScale = bodyScale;

    std::vector<std::pair<size_t, double>> drivenWheels;
    double totalDrive = 0.0;
    for (size_t i = 0; i < rig.wheels.size(); ++i) {
        const auto& w = rig.wheels[i];
        const auto pit = std::find_if(rig.parts.begin(), rig.parts.end(),
                                      [&](const Part& p) { return p.id == w.part; });
        if (pit == rig.parts.end()) {
            destroy();
            error = "unknown wheel part: " + w.part;
            return false;
        }
        const double scaledRadius = (std::max)(0.05, w.radius * static_cast<double>(bodyScale.y));
        const double scaledWidth = (std::max)(0.05, w.width * static_cast<double>(bodyScale.x));
        const double scaledTravel = (std::max)(0.03, w.travel * static_cast<double>(bodyScale.y));
        const Vec3 scaledPivot = mulVec3(pit->pivot, bodyScale);

        auto* ws = new JPH::WheelSettingsWV();
        // Jolt takes this in body space (GetWorldTransform), so the centre-of-mass shift must not appear here.
        ws->mPosition = toJph(scaledPivot) +
                        JPH::Vec3(0.0f, static_cast<float>(scaledTravel * 0.5), 0.0f);
        ws->mSuspensionDirection = JPH::Vec3(0.0f, -1.0f, 0.0f);
        ws->mSteeringAxis = JPH::Vec3::sAxisY();
        ws->mWheelUp = JPH::Vec3::sAxisY();
        ws->mWheelForward = JPH::Vec3::sAxisZ();
        ws->mRadius = static_cast<float>(scaledRadius);
        ws->mWidth = static_cast<float>(scaledWidth);
        ws->mSuspensionMinLength = 0.03f;
        ws->mSuspensionMaxLength = static_cast<float>(scaledTravel + 0.03);
        ws->mSuspensionSpring.mFrequency = static_cast<float>((std::max)(0.5, w.spring_hz));
        ws->mSuspensionSpring.mDamping = static_cast<float>((std::max)(0.1, w.damping));
        ws->mMaxSteerAngle = JPH::DegreesToRadians(36.0f) * static_cast<float>(std::clamp(w.steer, 0.0, 1.0));
        const float massPerWheel = static_cast<float>(rig.body.mass / static_cast<double>(rig.wheels.size()));
        ws->mMaxBrakeTorque = static_cast<float>(std::clamp(w.brake, 0.0, 2.0)) * massPerWheel * 5.0f;
        ws->mMaxHandBrakeTorque = static_cast<float>(std::clamp(w.handbrake, 0.0, 2.0)) * massPerWheel * 12.0f;
        ws->mLongitudinalFriction.Clear();
        ws->mLongitudinalFriction.AddPoint(0.0f, 2.0f);
        ws->mLongitudinalFriction.AddPoint(0.06f, 1.2f);
        ws->mLongitudinalFriction.AddPoint(0.2f, 1.0f);
        ws->mLongitudinalFriction.AddPoint(1.0f, 0.9f);
        ws->mLateralFriction.Clear();
        ws->mLateralFriction.AddPoint(0.0f, 0.0f);
        ws->mLateralFriction.AddPoint(3.0f, 1.2f);
        ws->mLateralFriction.AddPoint(20.0f, 1.0f);

        vcs.mWheels.push_back(ws);
        impl_->wheelPartIds.push_back(w.part);
        if (w.drive > 0.01) {
            drivenWheels.emplace_back(i, w.drive);
            totalDrive += w.drive;
        }
    }

    auto* ctrl = new JPH::WheeledVehicleControllerSettings();
    double peakTorque = 420.0;
    for (const auto& pt : rig.engine.torque_curve) {
        peakTorque = (std::max)(peakTorque, pt.second);
    }
    ctrl->mEngine.mMaxTorque = static_cast<float>(peakTorque);
    ctrl->mEngine.mMinRPM = static_cast<float>((std::max)(400.0, rig.engine.idle_rpm));
    ctrl->mEngine.mMaxRPM = (std::max)(ctrl->mEngine.mMinRPM + 1000.0f,
                                       static_cast<float>(rig.engine.max_rpm));

    if (!rig.engine.gears.empty()) {
        ctrl->mTransmission.mGearRatios.clear();
        for (double g : rig.engine.gears) {
            if (g > 0.05) {
                ctrl->mTransmission.mGearRatios.push_back(static_cast<float>(g));
            }
        }
    }
    ctrl->mTransmission.mReverseGearRatios = {-3.0f};
    ctrl->mTransmission.mSwitchTime = 0.2f;

    const float diffRatio = static_cast<float>((std::max)(1.0, rig.engine.differential));
    if (!drivenWheels.empty() && totalDrive > 0.0) {
        for (size_t k = 0; k < drivenWheels.size(); k += 2) {
            JPH::VehicleDifferentialSettings diff;
            diff.mLeftWheel = static_cast<int>(drivenWheels[k].first);
            double groupDrive = drivenWheels[k].second;
            if (k + 1 < drivenWheels.size()) {
                diff.mRightWheel = static_cast<int>(drivenWheels[k + 1].first);
                groupDrive += drivenWheels[k + 1].second;
            } else {
                diff.mRightWheel = -1; // Single or odd trailing driven wheel
            }
            diff.mDifferentialRatio = diffRatio;
            diff.mEngineTorqueRatio = static_cast<float>(groupDrive / totalDrive);
            ctrl->mDifferentials.push_back(diff);
        }
    } else if (vcs.mWheels.size() >= 2) {
        JPH::VehicleDifferentialSettings diff;
        diff.mLeftWheel = 0;
        diff.mRightWheel = 1;
        diff.mDifferentialRatio = diffRatio;
        diff.mEngineTorqueRatio = 1.0f;
        ctrl->mDifferentials.push_back(diff);
    } else if (vcs.mWheels.size() == 1) {
        JPH::VehicleDifferentialSettings diff;
        diff.mLeftWheel = 0;
        diff.mRightWheel = -1;
        diff.mDifferentialRatio = diffRatio;
        diff.mEngineTorqueRatio = 1.0f;
        ctrl->mDifferentials.push_back(diff);
    }

    vcs.mController = ctrl;
    impl_->constraint = new JPH::VehicleConstraint(*body, vcs);
    impl_->tester = new JPH::VehicleCollisionTesterCastCylinder(
        static_cast<JPH::ObjectLayer>(access.movingLayer), 0.1f);
    impl_->constraint->SetVehicleCollisionTester(impl_->tester);

    sys->AddConstraint(impl_->constraint);
    sys->AddStepListener(impl_->constraint);
    return true;
}

void VehicleJolt::destroy() {
    if (!impl_) {
        return;
    }
    const bool worldAlive = impl_->world && impl_->world->isInitialized() && impl_->physics;
    if (worldAlive && impl_->constraint) {
        impl_->physics->RemoveStepListener(impl_->constraint);
        impl_->physics->RemoveConstraint(impl_->constraint);
    }
    if (worldAlive && !impl_->chassisId.IsInvalid()) {
        JPH::BodyInterface& bi = impl_->physics->GetBodyInterface();
        if (bi.IsAdded(impl_->chassisId)) {
            bi.RemoveBody(impl_->chassisId);
        }
        bi.DestroyBody(impl_->chassisId);
    }
    impl_.reset();
}

bool VehicleJolt::valid() const {
    return impl_ && impl_->world && impl_->world->isInitialized() &&
           impl_->physics && impl_->constraint && !impl_->chassisId.IsInvalid();
}

RayTrophiSim::JoltIntegration::JoltWorld* VehicleJolt::world() const {
    return impl_ ? impl_->world : nullptr;
}

void VehicleJolt::applyChannels(const Channels& channels) {
    if (!valid()) {
        return;
    }
    auto* ctrl = static_cast<JPH::WheeledVehicleController*>(impl_->constraint->GetController());
    if (!ctrl) {
        return;
    }
    const double throttle = std::clamp(readChannel(channels, "throttle"), -1.0, 1.0);
    const double brake = std::clamp(readChannel(channels, "brake"), 0.0, 1.0);
    const double handbrake = std::clamp(readChannel(channels, "handbrake"), 0.0, 1.0);
    const double steer = std::clamp(readChannel(channels, "steer"), -1.0, 1.0);
    ctrl->SetDriverInput(static_cast<float>(throttle),
                         static_cast<float>(steer),
                         static_cast<float>(brake),
                         static_cast<float>(handbrake));
    if (handbrake > 0.5 && std::abs(throttle) < 0.05 && linearVelocity().length() < 0.15f) {
        JPH::BodyInterface& bi = impl_->physics->GetBodyInterface();
        bi.SetLinearVelocity(impl_->chassisId, JPH::Vec3::sZero());
        bi.SetAngularVelocity(impl_->chassisId, JPH::Vec3::sZero());
    } else if (std::abs(throttle) > 1e-3 || brake > 1e-3 || handbrake > 1e-3 || std::abs(steer) > 1e-3) {
        impl_->physics->GetBodyInterface().ActivateBody(impl_->chassisId);
    }
}

void VehicleJolt::setLinearVelocity(const Vec3& velocityMps) {
    if (!valid()) {
        return;
    }
    JPH::BodyInterface& bi = impl_->physics->GetBodyInterface();
    bi.ActivateBody(impl_->chassisId);
    bi.SetLinearVelocity(impl_->chassisId, toJph(velocityMps));
}

Vec3 VehicleJolt::linearVelocity() const {
    if (!valid()) {
        return Vec3(0.0f);
    }
    return fromJph(impl_->physics->GetBodyInterface().GetLinearVelocity(impl_->chassisId));
}

Vec3 VehicleJolt::position() const {
    if (!valid()) {
        return Vec3(0.0f);
    }
    const JPH::RVec3 p = impl_->physics->GetBodyInterface().GetPosition(impl_->chassisId);
    return Vec3(static_cast<float>(p.GetX()), static_cast<float>(p.GetY()),
                static_cast<float>(p.GetZ()));
}

void VehicleJolt::syncFromPhysics(const Definition& rig, const Channels& channels,
                                  State& state, double dt,
                                  Matrix4x4& outChassisWorld, Pose& outPose) const {
    if (!valid()) {
        return;
    }
    const JPH::RMat44 chassisMat = impl_->physics->GetBodyInterface().GetWorldTransform(impl_->chassisId);
    outChassisWorld = fromJphMatScaled(chassisMat, impl_->bodyScale);

    // Evaluate non-wheel parts (doors, steering wheel, hatches, etc.) normally.
    outPose = evaluate(rig, channels, state, dt, 0.0, {});

    std::unordered_set<std::string> wheelParts(impl_->wheelPartIds.begin(), impl_->wheelPartIds.end());
    const auto& wheels = impl_->constraint->GetWheels();
    for (size_t i = 0; i < wheels.size() && i < impl_->wheelPartIds.size(); ++i) {
        const JPH::Wheel* wheel = wheels[i];
        const std::string& partId = impl_->wheelPartIds[i];
        const double spin = wrapAngle(static_cast<double>(wheel->GetRotationAngle()));
        const double steer = static_cast<double>(wheel->GetSteerAngle());
        const double susp = static_cast<double>(wheel->GetSuspensionLength());
        const std::string prefix = "wheel." + std::to_string(i);
        state.derived[prefix + ".spin"] = spin;
        state.derived[prefix + ".steer"] = steer;
        state.derived[prefix + ".travel"] = susp;
        state.values[partId] = spin;

        const auto pit = std::find_if(rig.parts.begin(), rig.parts.end(),
                                      [&](const Part& p) { return p.id == partId; });
        if (pit != rig.parts.end()) {
            const float restLen = static_cast<float>(rig.wheels[i].travel * 0.5);
            const float dy = restLen - static_cast<float>(susp / (std::max)(1e-4f, impl_->bodyScale.y));
            Matrix4x4 tPivot = Matrix4x4::translation(pit->pivot + Vec3(0.0f, dy, 0.0f));
            Matrix4x4 rSteer = Matrix4x4::identity();
            {
                const float c = static_cast<float>(std::cos(steer));
                const float s = static_cast<float>(std::sin(steer));
                rSteer.m[0][0] = c;  rSteer.m[0][2] = s;
                rSteer.m[2][0] = -s; rSteer.m[2][2] = c;
            }
            Matrix4x4 rSpin = Matrix4x4::identity();
            {
                const float c = static_cast<float>(std::cos(spin));
                const float s = static_cast<float>(std::sin(spin));
                rSpin.m[1][1] = c; rSpin.m[1][2] = -s;
                rSpin.m[2][1] = s; rSpin.m[2][2] = c;
            }
            Matrix4x4 invPivot = Matrix4x4::translation(pit->pivot * -1.0f);
            outPose.local[partId] = tPivot * rSteer * rSpin * invPivot;
        }
    }

    if (const auto* ctrl = static_cast<const JPH::WheeledVehicleController*>(
            impl_->constraint->GetController())) {
        state.derived["engine.rpm"] = static_cast<double>(ctrl->GetEngine().GetCurrentRPM());
    }
}

} // namespace Mech
