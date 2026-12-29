#include "Mech/MechVehicleJolt.h"
#include "Terrain/GroundTrackService.h"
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
#include <cfloat>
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

// A flat cylinder resting on flat ground touches it along a line across the tyre,
// so the cast reports a point anywhere within half the width of the wheel plane,
// differing per wheel and per step. That shifts the effective track by up to one
// tyre width. Move the point onto the wheel mid-plane; hit, normal and length stay.
class MidPlaneCylinderTester final : public JPH::VehicleCollisionTesterCastCylinder {
public:
    using JPH::VehicleCollisionTesterCastCylinder::VehicleCollisionTesterCastCylinder;

    bool Collide(JPH::PhysicsSystem& system, const JPH::VehicleConstraint& vehicle, JPH::uint wheel,
                 JPH::RVec3Arg origin, JPH::Vec3Arg direction, const JPH::BodyID& chassis,
                 JPH::Body*& body, JPH::SubShapeID& subShape, JPH::RVec3& point,
                 JPH::Vec3& normal, float& length) const override {
        if (!JPH::VehicleCollisionTesterCastCylinder::Collide(system, vehicle, wheel, origin,
                direction, chassis, body, subShape, point, normal, length)) {
            return false;
        }
        const JPH::Vec3 axle = vehicle.GetWheelWorldTransform(
            wheel, JPH::Vec3::sAxisX(), JPH::Vec3::sAxisY()).GetAxisX().Normalized();
        point -= axle * JPH::Vec3(point - origin).Dot(axle);
        return true;
    }
};

struct Beam {
    int a = 0, b = 0;
    float xA = 0, xB = 0;
    float roll = 0, inset = 0;
    float hzA = 0, hzB = 0;
    bool rigid = false;
};

struct TransferCase {
    Beam front, rear;
    float finalDrive = 1, low = 1, shift = 1;
    float seconds = .25f, capacity = 0;
    int range = 1;
    std::array<float, 3> target{}, engagement{};

    void configure(JPH::WheeledVehicleController::Differentials& diffs) const {
        diffs.clear();
        auto add = [&](const Beam& beam) {
            JPH::VehicleDifferentialSettings diff;
            diff.mLeftWheel = beam.a;
            diff.mRightWheel = beam.b;
            diff.mDifferentialRatio = finalDrive * shift;
            diff.mEngineTorqueRatio = range == 0 ? 1.f : .5f;
            diff.mLimitedSlipRatio = FLT_MAX;
            diffs.push_back(diff);
        };
        // A zero torque fraction still contributes to Jolt's clutch speed.
        // Remove the disconnected front shaft entirely in 2H.
        if (range != 0) {
            add(front);
        }
        add(rear);
    }

    void inputs(const Channels& channels, JPH::WheeledVehicleController& ctrl) {
        const double requested = readChannel(channels, "drive.range", 1);
        const int next = requested == 0 ? 0 : requested == 2 ? 2 : 1;
        if (next != range) {
            range = next;
            configure(ctrl.GetDifferentials());
        }
        const char* names[] = {"lock.front", "lock.center", "lock.rear"};
        for (size_t i = 0; i < target.size(); ++i) {
            target[i] = static_cast<float>(std::clamp(readChannel(channels, names[i]), 0., 1.));
        }
        if (range == 0) {
            target[1] = engagement[1] = 0;
        }
    }

    void step(JPH::WheeledVehicleController& ctrl, float dt) {
        const float delta = dt / seconds;
        for (size_t i = 0; i < target.size(); ++i) {
            engagement[i] += std::clamp(target[i] - engagement[i], -delta, delta);
        }
        const float rate = (low - 1) * delta;
        shift += std::clamp((range == 2 ? low : 1.f) - shift, -rate, rate);
        for (auto& diff : ctrl.GetDifferentials()) {
            diff.mDifferentialRatio = finalDrive * shift;
        }
    }

    // Signed, equal-and-opposite clutch impulses. The effective inverse inertia
    // includes the half-speed Jacobians of both open axle carriers. Limiting
    // the impulse to the synchronization point prevents reversal of slip.
    void couple(JPH::VehicleConstraint& vehicle, float dt) const {
        auto& wheels = vehicle.GetWheels();
        const int ids[] = {front.a, front.b, rear.a, rear.b};
        const float rows[3][4] = {{1, -1, 0, 0}, {.5f, .5f, -.5f, -.5f}, {0, 0, 1, -1}};
        for (size_t row = 0; row < engagement.size(); ++row) {
            if (engagement[row] <= 0) {
                continue;
            }
            float slip = 0, inverse = 0;
            float jacobian[4]{};
            bool braked = false;
            for (size_t k = 0; k < 4; ++k) {
                auto* wheel = static_cast<JPH::WheelWV*>(wheels[ids[k]]);
                const float j = rows[row][k];
                braked |= j != 0 && wheel->mBrakeImpulse > 0;
                jacobian[k] = j / wheel->GetSettings()->mInertia;
                inverse += j * jacobian[k];
                slip += j * wheel->GetAngularVelocity();
            }
            if (braked) {
                continue;
            }
            const float limit = capacity * dt * engagement[row];
            const float blend = -std::expm1(-120.f * dt * engagement[row]);
            const float impulse = std::clamp(-blend * slip / inverse, -limit, limit);
            for (size_t k = 0; k < 4; ++k) {
                auto* wheel = wheels[ids[k]];
                wheel->SetAngularVelocity(wheel->GetAngularVelocity() + jacobian[k] * impulse);
            }
        }
    }
};

// Beam endpoints keep a constant separation as the axle articulates. The
// inboard spring seats see 80% of the end-to-end stroke difference. The
// resulting spring forces are mapped back to the two wheel contacts.
void articulate(Beam& beam, JPH::VehicleConstraint& vehicle, bool reset = false) {
    if (!beam.rigid) {
        return;
    }
    auto* a = vehicle.GetWheel(beam.a);
    auto* b = vehicle.GetWheel(beam.b);
    auto* sa = const_cast<JPH::WheelSettings*>(a->GetSettings());
    auto* sb = const_cast<JPH::WheelSettings*>(b->GetSettings());
    const float span = beam.xB - beam.xA;
    const float dy = reset ? 0.f : a->GetSuspensionLength() - b->GetSuspensionLength();
    beam.roll = std::asin(std::clamp(dy / span, -.95f, .95f));
    beam.inset = .5f * span * (1.f - std::cos(beam.roll));
    sa->mPosition.SetX(beam.xA + beam.inset);
    sb->mPosition.SetX(beam.xB - beam.inset);
    const JPH::Vec3 up(-std::sin(beam.roll), std::cos(beam.roll), 0.f);
    sa->mWheelUp = sb->mWheelUp = up;
    sa->mSteeringAxis = sb->mSteeringAxis = up;
    // The less compressed spring receives load from the opposite end.
    // A non-negative preload preserves Jolt's droop and hard-stop semantics.
    const float transfer = .5f * (1.f - .8f * .8f) * dy;
    auto spring = [](JPH::WheelSettings& settings, float hz, float length, float change) {
        const float compression = (std::max)(1e-5f, settings.mSuspensionMaxLength - length);
        settings.mSuspensionPreloadLength = (std::max)(0.f, change);
        const float ratio = std::clamp(1.f + change / compression, .5f, 1.f);
        settings.mSuspensionSpring.mFrequency = hz * std::sqrt(ratio);
    };
    spring(*sa, beam.hzA, a->GetSuspensionLength(), transfer);
    spring(*sb, beam.hzB, b->GetSuspensionLength(), -transfer);
}

Vec3 loadedCenter(const Definition& rig, const Pose* pose, double& mass) {
    mass = rig.body.mass;
    if (!rig.drivetrain || rig.drivetrain->loads.empty()) {
        return rig.body.center_of_mass;
    }
    Vec3 moment = rig.body.center_of_mass * static_cast<float>(mass);
    for (const auto& load : rig.drivetrain->loads) {
        Vec3 p = load.center;
        if (pose) {
            for (auto id = load.part; !id.empty();) {
                const auto it = std::find_if(rig.parts.begin(), rig.parts.end(),
                    [&](const Part& part) { return part.id == id; });
                if (it == rig.parts.end()) {
                    break;
                }
                p = pose->local.at(id).transform_point(p);
                id = it->parent;
            }
        }
        mass += load.mass;
        moment = moment + p * static_cast<float>(load.mass);
    }
    return moment / static_cast<float>(mass);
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
    std::vector<float> baseMaxBrakeTorque;
    std::vector<float> wheelAbsFactor;
    std::vector<float> wheelGripPeak;
    std::vector<float> wheelBaseGrip;
    std::vector<float> wheelLastGripScale;
    std::vector<float> baseWheelRadius;
    std::vector<float> wheelLastSlip;
    std::vector<float> wheelLastBrakeTorque;
    std::vector<float> wheelLastSink;
    std::vector<float> wheelLastDrag;
    std::vector<float> wheelLastTraction;
    std::vector<float> beforeDrive, netTorque;
    std::optional<TransferCase> transfer;
    JPH::RefConst<JPH::Shape> placedBox;
    Vec3 center, boxCenter;
    float physicsDt = 0;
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
    double totalMass = 0;
    const Vec3 comScaled = mulVec3(loadedCenter(rig, nullptr, totalMass), bodyScale);

    JPH::RefConst<JPH::Shape> box = new JPH::BoxShape(toJph(halfExt));
    JPH::RefConst<JPH::Shape> placed = new JPH::RotatedTranslatedShape(
        toJph(boxCenter), JPH::Quat::sIdentity(), box);
    const JPH::Vec3 comShift = toJph(comScaled - boxCenter);
    JPH::RefConst<JPH::Shape> shape = new JPH::OffsetCenterOfMassShape(placed, comShift);

    JPH::BodyCreationSettings bcs(shape, pos, rot, JPH::EMotionType::Dynamic,
                                  static_cast<JPH::ObjectLayer>(access.movingLayer));
    bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = static_cast<float>((std::max)(100.0, totalMass));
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
    impl_->placedBox = placed;
    impl_->center = comScaled;
    impl_->boxCenter = boxCenter;
    impl_->beforeDrive.resize(rig.wheels.size());
    impl_->netTorque.resize(rig.wheels.size());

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
        const float massPerWheel = static_cast<float>(totalMass / static_cast<double>(rig.wheels.size()));
        const float brakeTorque = static_cast<float>(std::clamp(w.brake, 0.0, 2.0)) * massPerWheel * 7.5f;
        ws->mMaxBrakeTorque = brakeTorque;
        // Jolt defaults to 0.9 kg m^2 (small car wheel). Such a light wheel is stopped by the
        // brakes within a single step below ~70 km/h, which reads as slip 1 and starves ABS.
        // An off-road tyre plus rim weighs ~35 kg at 0.40 m x 0.24 m, mostly near the tread.
        const float wheelR = static_cast<float>(w.radius);
        const float wheelMass = 35.0f * (wheelR / 0.40f) * (wheelR / 0.40f) *
                                (static_cast<float>(w.width) / 0.24f);
        ws->mInertia = (std::max)(0.3f, 0.75f * wheelMass * wheelR * wheelR);
        ws->mMaxHandBrakeTorque = static_cast<float>(std::clamp(w.handbrake, 0.0, 2.0)) * massPerWheel * 12.0f;
        impl_->baseMaxBrakeTorque.push_back(brakeTorque);
        impl_->wheelAbsFactor.push_back(1.0f);
        const float grip = static_cast<float>(std::clamp(w.grip, 0.1, 5.0));
        impl_->wheelGripPeak.push_back(1.15f * grip);
        impl_->wheelBaseGrip.push_back(grip);
        impl_->wheelLastGripScale.push_back(1.0f);
        impl_->baseWheelRadius.push_back(ws->mRadius);
        impl_->wheelLastSlip.push_back(0.0f);
        impl_->wheelLastBrakeTorque.push_back(0.0f);
        impl_->wheelLastSink.push_back(0.0f);
        impl_->wheelLastDrag.push_back(0.0f);
        impl_->wheelLastTraction.push_back(0.0f);
        ws->mLongitudinalFriction.Clear();
        ws->mLongitudinalFriction.AddPoint(0.0f, 1.0f * grip);
        ws->mLongitudinalFriction.AddPoint(0.06f, 1.15f * grip);
        ws->mLongitudinalFriction.AddPoint(0.2f, 0.98f * grip);
        ws->mLongitudinalFriction.AddPoint(1.0f, 0.78f * grip);
        ws->mLateralFriction.Clear();
        ws->mLateralFriction.AddPoint(0.0f, 0.0f);
        ws->mLateralFriction.AddPoint(3.0f, 1.15f * grip);
        ws->mLateralFriction.AddPoint(20.0f, 0.95f * grip);

        vcs.mWheels.push_back(ws);
        impl_->wheelPartIds.push_back(w.part);
        if (w.drive > 0.01) {
            drivenWheels.emplace_back(i, w.drive);
            totalDrive += w.drive;
        }
    }

    auto* ctrl = new JPH::WheeledVehicleControllerSettings();
    ctrl->mEngine.mMinRPM = static_cast<float>((std::max)(400.0, rig.engine.idle_rpm));
    ctrl->mEngine.mMaxRPM = (std::max)(ctrl->mEngine.mMinRPM + 1000.0f,
                                       static_cast<float>(rig.engine.max_rpm));

    double peakTorque = 0.0;
    for (const auto& pt : rig.engine.torque_curve) {
        if (pt.second > peakTorque) {
            peakTorque = pt.second;
        }
    }
    if (peakTorque > 0.0) {
        ctrl->mEngine.mMaxTorque = static_cast<float>(peakTorque);
        ctrl->mEngine.mNormalizedTorque.Clear();
        const double maxRpm = static_cast<double>(ctrl->mEngine.mMaxRPM);
        for (const auto& pt : rig.engine.torque_curve) {
            const float normRpm = static_cast<float>(std::clamp(pt.first / maxRpm, 0.0, 1.0));
            const float normTq = static_cast<float>(std::clamp(pt.second / peakTorque, 0.0, 1.0));
            ctrl->mEngine.mNormalizedTorque.AddPoint(normRpm, normTq);
        }
        ctrl->mEngine.mNormalizedTorque.Sort();
    } else {
        ctrl->mEngine.mMaxTorque = 300.0f;
    }

    if (!rig.engine.gears.empty()) {
        ctrl->mTransmission.mGearRatios.clear();
        for (double g : rig.engine.gears) {
            if (g > 0.05) {
                ctrl->mTransmission.mGearRatios.push_back(static_cast<float>(g));
            }
        }
    }
    ctrl->mTransmission.mReverseGearRatios = {
        static_cast<float>(rig.engine.reverse < 0.0 ? rig.engine.reverse : -3.0)};
    ctrl->mTransmission.mSwitchTime = 0.2f;

    const float diffRatio = static_cast<float>((std::max)(1.0, rig.engine.differential));
    if (rig.drivetrain) {
        const auto& config = *rig.drivetrain;
        auto& drive = impl_->transfer.emplace();
        auto axle = [&](const Axle& source, Beam& beam) {
            auto index = [&](const std::string& name) {
                const auto& ids = impl_->wheelPartIds;
                return static_cast<int>(std::find(ids.begin(), ids.end(), name) - ids.begin());
            };
            beam.a = index(source.wheels[0]);
            beam.b = index(source.wheels[1]);
            if (beam.a >= 4 || beam.b >= 4 || beam.a == beam.b || vcs.mWheels.size() != 4) {
                return false;
            }
            beam.rigid = source.rigid;
            beam.xA = vcs.mWheels[beam.a]->mPosition.GetX();
            beam.xB = vcs.mWheels[beam.b]->mPosition.GetX();
            beam.hzA = vcs.mWheels[beam.a]->mSuspensionSpring.mFrequency;
            beam.hzB = vcs.mWheels[beam.b]->mSuspensionSpring.mFrequency;
            if (source.anti_roll > 0) {
                JPH::VehicleAntiRollBar bar;
                bar.mLeftWheel = beam.a;
                bar.mRightWheel = beam.b;
                bar.mStiffness = static_cast<float>(source.anti_roll);
                vcs.mAntiRollBars.push_back(bar);
            }
            return std::abs(beam.xA - beam.xB) > 1e-6f;
        };
        if (!axle(config.front, drive.front) || !axle(config.rear, drive.rear) ||
            drive.front.a == drive.rear.a || drive.front.a == drive.rear.b ||
            drive.front.b == drive.rear.a || drive.front.b == drive.rear.b) {
            delete ctrl;
            destroy();
            error = "invalid four-wheel axle layout";
            return false;
        }
        drive.finalDrive = diffRatio;
        drive.low = static_cast<float>(config.low_ratio);
        drive.seconds = static_cast<float>(config.lock_seconds);
        drive.capacity = static_cast<float>(config.lock_torque);
        ctrl->mDifferentialLimitedSlipRatio = FLT_MAX;
        drive.configure(ctrl->mDifferentials);
    } else if (!drivenWheels.empty() && totalDrive > 0.0) {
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
    // Vehicles without a drivetrain keep the stock cast and their previous handling.
    const auto moving = static_cast<JPH::ObjectLayer>(access.movingLayer);
    impl_->tester = rig.drivetrain
        ? static_cast<JPH::VehicleCollisionTester*>(new MidPlaneCylinderTester(moving, 0.1f))
        : new JPH::VehicleCollisionTesterCastCylinder(moving, 0.1f);
    impl_->constraint->SetVehicleCollisionTester(impl_->tester);

    // Sample on the physics substep, not the presentation clock. Jolt applies
    // engine and brakes between these callbacks, and tire contact impulses after.
    auto* runtime = impl_.get();
    impl_->constraint->SetPostCollideCallback(
        [runtime](JPH::VehicleConstraint& vehicle, const JPH::PhysicsStepListenerContext& ctx) {
            runtime->physicsDt = ctx.mDeltaTime;
            if (auto& drive = runtime->transfer) {
                auto* controller = static_cast<JPH::WheeledVehicleController*>(vehicle.GetController());
                drive->step(*controller, ctx.mDeltaTime);
                articulate(drive->front, vehicle);
                articulate(drive->rear, vehicle);
            }
            const auto& wheels = vehicle.GetWheels();
            for (size_t i = 0; i < wheels.size(); ++i) {
                const auto* wheel = static_cast<const JPH::WheelWV*>(wheels[i]);
                const float damping = wheel->GetSettings()->mAngularDamping;
                runtime->beforeDrive[i] = wheel->GetAngularVelocity() *
                    (std::max)(0.f, 1.f - damping * ctx.mDeltaTime);
            }
        });
    impl_->constraint->SetPostStepCallback(
        [runtime](JPH::VehicleConstraint& vehicle, const JPH::PhysicsStepListenerContext& ctx) {
            if (runtime->transfer) {
                runtime->transfer->couple(vehicle, ctx.mDeltaTime);
            }
            const auto& wheels = vehicle.GetWheels();
            for (size_t i = 0; i < wheels.size(); ++i) {
                const auto* wheel = static_cast<const JPH::WheelWV*>(wheels[i]);
                const float delta = wheel->GetAngularVelocity() - runtime->beforeDrive[i];
                runtime->netTorque[i] = wheel->GetSettings()->mInertia * delta / ctx.mDeltaTime;
            }
        });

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

void VehicleJolt::applyChannels(const Channels& channels, double dt) {
    if (!valid()) {
        return;
    }
    auto* ctrl = static_cast<JPH::WheeledVehicleController*>(impl_->constraint->GetController());
    if (!ctrl) {
        return;
    }
    const float stepDt = static_cast<float>(std::clamp(dt, 1.0 / 240.0, 0.1));
    const double throttle = std::clamp(readChannel(channels, "throttle"), -1.0, 1.0);
    const double brake = std::clamp(readChannel(channels, "brake"), 0.0, 1.0);
    const double handbrake = std::clamp(readChannel(channels, "handbrake"), 0.0, 1.0);
    const double steer = std::clamp(readChannel(channels, "steer"), -1.0, 1.0);
    if (impl_->transfer) {
        impl_->transfer->inputs(channels, *ctrl);
    }

    // ABS2: per-wheel feed-forward torque ceiling (mu * live_load * radius) combined
    // with a smooth inter-step slip controller (target slip 0.06..0.12, fast drop,
    // ~0.1 s recovery). Handbraked wheels stay outside ABS so they can lock.
    JPH::BodyInterface& bi = impl_->physics->GetBodyInterface();
    const JPH::BodyLockInterfaceNoLock& lockIface = impl_->physics->GetBodyLockInterfaceNoLock();
    const JPH::RMat44 mat = bi.GetWorldTransform(impl_->chassisId);
    const JPH::Vec3 fwd = mat.GetAxisZ();
    const float fwdSpeed = std::abs(bi.GetLinearVelocity(impl_->chassisId).Dot(fwd));
    auto& wheels = impl_->constraint->GetWheels();
    for (size_t i = 0; i < wheels.size() && i < impl_->baseMaxBrakeTorque.size(); ++i) {
        JPH::Wheel* wheel = wheels[i];
        if (!wheel || !wheel->GetSettings()) continue;
        const auto* ws = static_cast<const JPH::WheelSettingsWV*>(wheel->GetSettings());
        const float baseTorque = impl_->baseMaxBrakeTorque[i];
        const bool isHandbraked = (handbrake > 0.5 && ws->mMaxHandBrakeTorque > 0.0f);
        const bool grounded = wheel->HasContact();
        float loadN = 0.0f;
        float surfaceMu = 1.0f;
        if (grounded) {
            const float previousDt = impl_->physicsDt > 0 ? impl_->physicsDt : stepDt;
            loadN = (std::max)(0.0f, wheel->GetSuspensionLambda() / previousDt);
            const JPH::BodyID cId = wheel->GetContactBodyID();
            if (!cId.IsInvalid()) {
                JPH::BodyLockRead lock(lockIface, cId);
                if (lock.Succeeded()) {
                    surfaceMu = std::clamp(lock.GetBody().GetFriction(), 0.05f, 3.0f);
                }
            }
        }
        const float wheelSpeed = std::abs(wheel->GetAngularVelocity()) * ws->mRadius;
        const float slip = (grounded && fwdSpeed > 0.5f)
            ? std::clamp((fwdSpeed - wheelSpeed) / (std::max)(fwdSpeed, 1.0f), 0.0f, 1.0f)
            : 0.0f;
        const float driveSpeedRef = (std::max)(
            (std::max)(std::fabs(fwdSpeed), std::fabs(wheelSpeed)), 1.0f);
        const float driveSlip = grounded
            ? std::clamp(std::fabs(wheelSpeed - fwdSpeed) / driveSpeedRef, 0.0f, 1.0f)
            : 0.0f;
        const float gripPeak = (i < impl_->wheelGripPeak.size()) ? impl_->wheelGripPeak[i] : 1.15f;
        float effectiveGripScale = 1.0f;
        // D3-B/D3-E: Per-wheel soil stamping, physical sinkage, traction cap, and contact-point rolling drag.
        if (Terrain::GroundTrackService::instance().isEnabled() && grounded && loadN > 10.0f &&
            i < impl_->baseWheelRadius.size()) {
            const JPH::RVec3 cpJ = wheel->GetContactPosition();
            Terrain::WheelContact wc;
            wc.worldX = static_cast<float>(cpJ.GetX());
            wc.worldZ = static_cast<float>(cpJ.GetZ());
            wc.forwardX = fwd.GetX();
            wc.forwardZ = fwd.GetZ();
            wc.loadN = loadN;
            wc.widthM = static_cast<float>((std::max)(0.05f, ws->mWidth));
            wc.radiusM = (std::max)(0.05f, impl_->baseWheelRadius[i]);
            wc.slipRatio = driveSlip;
            wc.dt = stepDt;
            const auto fb = Terrain::GroundTrackService::instance().stampWheel(
                wc, nullptr, false, static_cast<int>(i));
            impl_->wheelLastSink[i] = fb.sinkageM;
            impl_->wheelLastDrag[i] = fb.rollingDragN;
            impl_->wheelLastTraction[i] = fb.tractionN;
            // Physical sinkage lowers effective contact radius (not double-subtracted visually).
            const_cast<JPH::WheelSettingsWV*>(ws)->mRadius =
                (std::max)(0.05f, impl_->baseWheelRadius[i] - fb.sinkageM);
            // Cap wheel peak friction via min(tireMu*N, peakTractionN) so Jolt's own slip curve
            // supplies the slip mobilization without double-damping launches at slip = 0.
            const float tireMu = std::sqrt((std::max)(0.01f, surfaceMu * gripPeak));
            const float capTractionN = (fb.peakTractionN > 0.0f) ? fb.peakTractionN : fb.tractionN;
            const float soilMu = capTractionN / loadN;
            const float effMu = (std::min)(tireMu, soilMu);
            effectiveGripScale = std::clamp(effMu / (std::max)(0.01f, tireMu), 0.10f, 1.0f);
            // Apply rolling resistance at the contact point (pulls sideways on asymmetric mud).
            const JPH::Vec3 v = bi.GetLinearVelocity(impl_->chassisId);
            const float hSpd = std::hypot(v.GetX(), v.GetZ());
            if (hSpd > 0.02f && fb.rollingDragN > 0.0f) {
                float invMass = 0.0f;
                {
                    JPH::BodyLockRead cLock(lockIface, impl_->chassisId);
                    if (cLock.Succeeded() && cLock.GetBody().GetMotionProperties()) {
                        invMass = cLock.GetBody().GetMotionProperties()->GetInverseMass();
                    }
                }
                const float maxDrag = (invMass > 1e-6f) ? (0.5f * hSpd / (invMass * stepDt)) : 0.0f;
                const float drag = (std::min)(fb.rollingDragN, maxDrag);
                const float inv = -drag / hSpd;
                bi.AddForce(impl_->chassisId,
                            JPH::Vec3(v.GetX() * inv, 0.0f, v.GetZ() * inv),
                            cpJ);
            }
        } else if (i < impl_->baseWheelRadius.size()) {
            const_cast<JPH::WheelSettingsWV*>(ws)->mRadius = impl_->baseWheelRadius[i];
            impl_->wheelLastSink[i] = 0.0f;
            impl_->wheelLastDrag[i] = 0.0f;
            impl_->wheelLastTraction[i] = 0.0f;
        }
        // Actually enforce soil traction cap inside Jolt's tire friction curves (not just ABS brake).
        // Because Jolt combines friction via sqrt(surfaceMu * tireMu), scale tire curves by s^2.
        if (i < impl_->wheelBaseGrip.size() && i < impl_->wheelLastGripScale.size() &&
            std::fabs(effectiveGripScale - impl_->wheelLastGripScale[i]) > 0.005f) {
            impl_->wheelLastGripScale[i] = effectiveGripScale;
            const float scaledGrip = impl_->wheelBaseGrip[i] *
                                     effectiveGripScale * effectiveGripScale;
            auto* mutableWs = const_cast<JPH::WheelSettingsWV*>(ws);
            mutableWs->mLongitudinalFriction.Clear();
            mutableWs->mLongitudinalFriction.AddPoint(0.0f, 1.0f * scaledGrip);
            mutableWs->mLongitudinalFriction.AddPoint(0.06f, 1.15f * scaledGrip);
            mutableWs->mLongitudinalFriction.AddPoint(0.2f, 0.98f * scaledGrip);
            mutableWs->mLongitudinalFriction.AddPoint(1.0f, 0.78f * scaledGrip);
            mutableWs->mLateralFriction.Clear();
            mutableWs->mLateralFriction.AddPoint(0.0f, 0.0f);
            mutableWs->mLateralFriction.AddPoint(3.0f, 1.15f * scaledGrip);
            mutableWs->mLateralFriction.AddPoint(20.0f, 0.95f * scaledGrip);
        }
        const float ffCeiling = (grounded && loadN > 10.0f)
            ? (std::sqrt(surfaceMu * gripPeak) * effectiveGripScale * loadN * ws->mRadius * 1.12f) // same combine as Jolt
            : baseTorque;
        float factor = impl_->wheelAbsFactor[i];
        const float capTorque = grounded ? (std::min)(baseTorque, ffCeiling) : baseTorque;
        // Jolt zeroes the wheel speed whenever one step of brake torque can stop it. Near that
        // speed the slip reading says nothing about grip; the torque ceiling alone is the limit.
        const float oneStepStopSpeed = static_cast<float>(brake) * capTorque * stepDt /
                                       (std::max)(ws->mInertia, 0.01f) * ws->mRadius;
        if (isHandbraked || brake <= 0.05 || fwdSpeed <= (std::max)(1.5f, 1.3f * oneStepStopSpeed) ||
            !grounded) {
            factor = 1.0f;
        } else {
            if (slip > 0.12f) {
                const float over = std::clamp((slip - 0.12f) / 0.35f, 0.0f, 1.0f);
                factor -= (8.0f + 16.0f * over) * stepDt;
            } else if (slip < 0.08f) {
                factor += 10.0f * stepDt; // ~0.1 s full recovery
            }
            factor = std::clamp(factor, 0.15f, 1.0f);
        }
        // Jolt keeps a stopped wheel stopped for as long as any brake torque acts on it, so
        // lowering the torque cannot recover a locked wheel (or one that landed at rest).
        // Release it for this step and let the tyre spin it up. Below the ABS cutoff speed
        // wheels are allowed to lock.
        const bool locked = brake > 0.0 && !isHandbraked && grounded &&
                            fwdSpeed > (std::max)(1.5f, 1.3f * oneStepStopSpeed) &&
                            wheelSpeed < 0.1f * fwdSpeed;
        const float appliedMax = locked ? 0.0f : capTorque * factor;
        impl_->wheelAbsFactor[i] = factor;
        impl_->wheelLastSlip[i] = slip;
        impl_->wheelLastBrakeTorque[i] = isHandbraked
            ? ws->mMaxHandBrakeTorque
            : static_cast<float>(brake) * appliedMax;
        const_cast<JPH::WheelSettingsWV*>(ws)->mMaxBrakeTorque = appliedMax;
    }

    ctrl->SetDriverInput(static_cast<float>(throttle),
                         static_cast<float>(steer),
                         static_cast<float>(brake),
                         static_cast<float>(handbrake));
    if (handbrake > 0.5 && std::abs(throttle) < 0.05 && linearVelocity().length() < 0.15f) {
        bi.SetLinearVelocity(impl_->chassisId, JPH::Vec3::sZero());
        bi.SetAngularVelocity(impl_->chassisId, JPH::Vec3::sZero());
    } else if (std::abs(throttle) > 1e-3 || brake > 1e-3 || handbrake > 1e-3 || std::abs(steer) > 1e-3) {
        bi.ActivateBody(impl_->chassisId);
    }
}

void VehicleJolt::resetPose(const Matrix4x4& world) {
    if (!valid()) {
        return;
    }
    JPH::RVec3 pos;
    JPH::Quat rot;
    Vec3 scale(1.0f, 1.0f, 1.0f);
    extractRotationScalePosition(world, pos, rot, scale);
    impl_->bodyScale = scale;
    JPH::BodyInterface& bi = impl_->physics->GetBodyInterface();
    bi.SetPositionAndRotation(impl_->chassisId, pos, rot, JPH::EActivation::Activate);
    bi.SetLinearVelocity(impl_->chassisId, JPH::Vec3::sZero());
    bi.SetAngularVelocity(impl_->chassisId, JPH::Vec3::sZero());
    for (size_t i = 0; i < impl_->constraint->GetWheels().size(); ++i) {
        if (JPH::Wheel* w = impl_->constraint->GetWheels()[i]) {
            w->SetAngularVelocity(0.0f);
            w->SetRotationAngle(0.0f);
        }
        if (i < impl_->baseMaxBrakeTorque.size()) {
            const_cast<JPH::WheelSettingsWV*>(
                static_cast<const JPH::WheelSettingsWV*>(
                    impl_->constraint->GetWheels()[i]->GetSettings()))->mMaxBrakeTorque =
                impl_->baseMaxBrakeTorque[i];
            impl_->wheelAbsFactor[i] = 1.0f;
            impl_->wheelLastSlip[i] = 0.0f;
            impl_->wheelLastBrakeTorque[i] = 0.0f;
        }
    }
    if (auto* ctrl = static_cast<JPH::WheeledVehicleController*>(impl_->constraint->GetController())) {
        ctrl->SetDriverInput(0.0f, 0.0f, 0.0f, 0.0f);
        if (auto& drive = impl_->transfer) {
            drive->range = 1;
            drive->shift = 1;
            drive->target = {};
            drive->engagement = {};
            drive->configure(ctrl->GetDifferentials());
            articulate(drive->front, *impl_->constraint, true);
            articulate(drive->rear, *impl_->constraint, true);
        }
    }
    impl_->physicsDt = 0;
    std::fill(impl_->netTorque.begin(), impl_->netTorque.end(), 0.f);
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
        state.derived[prefix + ".slip"] = (i < impl_->wheelLastSlip.size())
            ? static_cast<double>(impl_->wheelLastSlip[i]) : 0.0;
        state.derived[prefix + ".brake_torque"] = (i < impl_->wheelLastBrakeTorque.size())
            ? static_cast<double>(impl_->wheelLastBrakeTorque[i]) : 0.0;
        state.derived[prefix + ".load"] = wheel->HasContact() && impl_->physicsDt > 0
            ? (std::max)(0.f, wheel->GetSuspensionLambda() / impl_->physicsDt) : 0.f;
        state.derived[prefix + ".torque"] = impl_->netTorque[i];
        state.derived[prefix + ".omega"] = wheel->GetAngularVelocity();
        state.derived[prefix + ".speed"] = wheel->GetAngularVelocity() * wheel->GetSettings()->mRadius;
        state.values[partId] = spin;

        const auto pit = std::find_if(rig.parts.begin(), rig.parts.end(),
                                      [&](const Part& p) { return p.id == partId; });
        const float sinkM = (i < impl_->wheelLastSink.size()) ? impl_->wheelLastSink[i] : 0.0f;
        state.derived[prefix + ".sinkage_m"] = sinkM;
        state.derived[prefix + ".rolling_drag_n"] =
            (i < impl_->wheelLastDrag.size()) ? impl_->wheelLastDrag[i] : 0.0f;
        state.derived[prefix + ".traction_n"] =
            (i < impl_->wheelLastTraction.size()) ? impl_->wheelLastTraction[i] : 0.0f;
        if (pit != rig.parts.end()) {
            const float restLen = static_cast<float>(rig.wheels[i].travel * 0.5);
            // Physical sinkage already dropped the wheel/chassis via mRadius; do not double-subtract.
            const float dy = restLen - static_cast<float>(susp / (std::max)(1e-4f, impl_->bodyScale.y));
            float dx = 0, roll = 0;
            if (const auto& drive = impl_->transfer) {
                const int id = static_cast<int>(i);
                const auto& front = drive->front;
                const auto& axle = id == front.a || id == front.b ? front : drive->rear;
                dx = (id == axle.a ? axle.inset : -axle.inset) / impl_->bodyScale.x;
                roll = axle.roll;
            }
            Matrix4x4 tPivot = Matrix4x4::translation(pit->pivot + Vec3(dx, dy, 0.0f));
            if (roll != 0) {
                tPivot = tPivot * Matrix4x4::rotationZ(roll);
            }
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

    if (const auto& drive = impl_->transfer) {
        state.derived["drive.ratio"] = drive->shift;
        state.derived["drive.front_lock"] = drive->engagement[0];
        state.derived["drive.center_lock"] = drive->engagement[1];
        state.derived["drive.rear_lock"] = drive->engagement[2];
        double mass = 0;
        const Vec3 center = mulVec3(loadedCenter(rig, &outPose, mass), impl_->bodyScale);
        if ((center - impl_->center).length_squared() > 1e-10f) {
            // Keep the body-space origin and the authored mass override. Only
            // move the centre after physics has finished using the old shape.
            JPH::RefConst<JPH::Shape> shape = new JPH::OffsetCenterOfMassShape(
                impl_->placedBox, toJph(center - impl_->boxCenter));
            impl_->physics->GetBodyInterface().SetShape(
                impl_->chassisId, shape, false, JPH::EActivation::Activate);
            impl_->center = center;
        }
        state.derived["vehicle.mass"] = mass;
        state.derived["vehicle.com_x"] = center.x;
        state.derived["vehicle.com_y"] = center.y;
        state.derived["vehicle.com_z"] = center.z;
    }

    if (const auto* ctrl = static_cast<const JPH::WheeledVehicleController*>(
            impl_->constraint->GetController())) {
        const double rpm = static_cast<double>(ctrl->GetEngine().GetCurrentRPM());
        const int gear = ctrl->GetTransmission().GetCurrentGear();
        const JPH::Vec3 fwd = chassisMat.GetAxisZ();
        const float vFwd = impl_->physics->GetBodyInterface().GetLinearVelocity(impl_->chassisId).Dot(fwd);
        state.derived["engine.rpm"] = rpm;
        state.derived["vehicle.speed_kmh"] = static_cast<double>(std::abs(vFwd)) * 3.6;
        state.derived["vehicle.gear"] = static_cast<double>(gear);
        state.derived["reverse"] = (gear < 0) ? 1.0 : 0.0;
        state.derived["engine.temp"] = std::clamp(88.0 + (rpm / 5600.0) * 14.0, 20.0, 120.0);
        // Inputs (brake, fuel) must never appear here: a derived name can no longer be set as a channel.
    }
}

} // namespace Mech
