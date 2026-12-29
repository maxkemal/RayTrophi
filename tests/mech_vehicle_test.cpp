#include "Mech/MechRig.h"
#include "Mech/MechVehicleJolt.h"
#include "Physics/Jolt/JoltWorld.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace {
using RayTrophiSim::JoltIntegration::JoltBodyDesc;
using RayTrophiSim::JoltIntegration::JoltMotionType;
using RayTrophiSim::JoltIntegration::JoltShapeType;
using RayTrophiSim::JoltIntegration::JoltWorld;

Mech::Definition makeCarRig() {
    Mech::Json doc = {
        {"body", {{"object", "chassis"}, {"mass", 1200.0}, {"center_of_mass", {0.0, 0.35, 0.0}}}},
        {"parts", {
            {{"id", "fl"}, {"object", "fl"}, {"parent", ""}, {"joint", "spin"}, {"pivot", {-0.8, -0.1, 1.3}}, {"axis", {1, 0, 0}}},
            {{"id", "fr"}, {"object", "fr"}, {"parent", ""}, {"joint", "spin"}, {"pivot", {0.8, -0.1, 1.3}}, {"axis", {1, 0, 0}}},
            {{"id", "rl"}, {"object", "rl"}, {"parent", ""}, {"joint", "spin"}, {"pivot", {-0.8, -0.1, -1.3}}, {"axis", {1, 0, 0}}},
            {{"id", "rr"}, {"object", "rr"}, {"parent", ""}, {"joint", "spin"}, {"pivot", {0.8, -0.1, -1.3}}, {"axis", {1, 0, 0}}},
            {{"id", "door"}, {"object", "door"}, {"parent", ""}, {"joint", "hinge"}, {"channel", "door.main"}, {"min", 0.0}, {"max", 1.0}, {"rate", 10.0}, {"pivot", {0.9, 0.2, 0.0}}, {"axis", {0, 1, 0}}},
        }},
        {"wheels", {
            {{"part", "fl"}, {"radius", 0.35}, {"width", 0.22}, {"travel", 0.22}, {"spring_hz", 2.0}, {"damping", 0.7}, {"steer", 1.0}, {"drive", 1.0}, {"brake", 1.0}, {"handbrake", 1.0}},
            {{"part", "fr"}, {"radius", 0.35}, {"width", 0.22}, {"travel", 0.22}, {"spring_hz", 2.0}, {"damping", 0.7}, {"steer", 1.0}, {"drive", 1.0}, {"brake", 1.0}, {"handbrake", 1.0}},
            {{"part", "rl"}, {"radius", 0.35}, {"width", 0.22}, {"travel", 0.22}, {"spring_hz", 2.0}, {"damping", 0.7}, {"steer", 0.0}, {"drive", 1.0}, {"brake", 1.0}, {"handbrake", 1.0}},
            {{"part", "rr"}, {"radius", 0.35}, {"width", 0.22}, {"travel", 0.22}, {"spring_hz", 2.0}, {"damping", 0.7}, {"steer", 0.0}, {"drive", 1.0}, {"brake", 1.0}, {"handbrake", 1.0}},
        }},
        {"engine", {
            {"torque_curve", {{1000.0, 380.0}, {4000.0, 480.0}, {6500.0, 400.0}}},
            {"idle_rpm", 900.0},
            {"max_rpm", 6500.0},
            {"differential", 3.6},
            {"gears", {3.2, 2.1, 1.4, 1.0, 0.8}},
        }},
    };
    Mech::Definition rig;
    std::string err;
    assert(Mech::parse(doc, rig, err));
    return rig;
}

Matrix4x4 rotX(float angle) {
    Matrix4x4 m = Matrix4x4::identity();
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    m.m[1][1] = c; m.m[1][2] = -s;
    m.m[2][1] = s; m.m[2][2] = c;
    return m;
}

void addFlatGround(JoltWorld& world, float friction = 1.0f, float slopeRad = 0.0f) {
    JoltBodyDesc ground;
    ground.shape = JoltShapeType::Box;
    ground.half_extents = Vec3(400.0f, 0.5f, 400.0f);
    ground.motion_type = JoltMotionType::Static;
    ground.dynamic = false;
    ground.friction = friction;
    ground.transform = rotX(slopeRad) * Matrix4x4::translation(Vec3(0.0f, -0.5f, 0.0f));
    const auto h = world.createBody(ground);
    assert(h != RayTrophiSim::JoltIntegration::kInvalidBody);
}

void testRestStability(const Mech::Definition& rig) {
    JoltWorld world;
    assert(world.init());
    addFlatGround(world, 1.0f, 0.0f);
    Mech::VehicleJolt veh;
    std::string err;
    assert(veh.create(world, rig, Matrix4x4::translation(Vec3(0.0f, 0.55f, 0.0f)), err));
    for (int i = 0; i < 60; ++i) {
        world.update(1.0f / 60.0f);
    }
    const Vec3 p0 = veh.position();
    for (int i = 0; i < 600; ++i) {
        veh.applyChannels({{"brake", 0.5}});
        world.update(1.0f / 60.0f);
    }
    const Vec3 p1 = veh.position();
    const float drift = std::hypot(p1.x - p0.x, p1.z - p0.z);
    std::cout << "  rest_drift_m=" << drift << "\n";
    assert(drift < 0.01f);
}

void testBrakingDistance(const Mech::Definition& rig) {
    JoltWorld world;
    assert(world.init());
    addFlatGround(world, 1.0f, 0.0f);
    Mech::VehicleJolt veh;
    std::string err;
    assert(veh.create(world, rig, Matrix4x4::translation(Vec3(0.0f, 0.55f, 0.0f)), err));
    for (int i = 0; i < 60; ++i) {
        world.update(1.0f / 60.0f);
    }
    const float v0 = 100.0f / 3.6f; // 27.778 m/s
    veh.setLinearVelocity(Vec3(0.0f, 0.0f, v0));
    const float z0 = veh.position().z;
    for (int i = 0; i < 420; ++i) {
        veh.applyChannels({{"brake", 1.0}});
        world.update(1.0f / 60.0f);
        if (veh.linearVelocity().z < 0.2f) {
            break;
        }
    }
    const float stopDist = veh.position().z - z0;
    const float target = 39.3f;
    std::cout << "  brake_100kph_m=" << stopDist << " (target ~" << target << " +-15%)\n";
    assert(stopDist >= target * 0.85f && stopDist <= target * 1.15f);
}

void testSlopeHandbrake(const Mech::Definition& rig) {
    JoltWorld world;
    assert(world.init());
    const float slopeRad = 30.0f * 3.14159265f / 180.0f;
    addFlatGround(world, 1.0f, slopeRad);
    Mech::VehicleJolt veh;
    std::string err;
    const Matrix4x4 init = rotX(slopeRad) * Matrix4x4::translation(Vec3(0.0f, 0.55f, 0.0f));
    assert(veh.create(world, rig, init, err));
    for (int i = 0; i < 60; ++i) {
        veh.applyChannels({{"handbrake", 1.0}, {"brake", 1.0}});
        world.update(1.0f / 60.0f);
    }
    const Vec3 p0 = veh.position();
    for (int i = 0; i < 300; ++i) {
        veh.applyChannels({{"handbrake", 1.0}});
        world.update(1.0f / 60.0f);
    }
    const Vec3 p1 = veh.position();
    const float slip = (p1 - p0).length();
    std::cout << "  slope_30deg_handbrake_slip_m=" << slip << " p0=(" << p0.x << "," << p0.y << "," << p0.z << ") p1=(" << p1.x << "," << p1.y << "," << p1.z << ")" << std::endl;
    assert(slip < 0.05f);
}

double runAtHz(const Mech::Definition& rig, int hz, double& outMsPerStep) {
    JoltWorld world;
    assert(world.init());
    addFlatGround(world, 1.0f, 0.0f);
    Mech::VehicleJolt veh;
    std::string err;
    assert(veh.create(world, rig, Matrix4x4::translation(Vec3(0.0f, 0.55f, 0.0f)), err));
    const float dt = 1.0f / static_cast<float>(hz);
    const int steps = hz * 3;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) {
        veh.applyChannels({{"throttle", 0.7}, {"steer", 0.25}}, dt);
        world.update(dt);
    }
    const auto t1 = std::chrono::steady_clock::now();
    outMsPerStep = std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
    return veh.position().length();
}

void testAckermannTurnRadius(const Mech::Definition& rig) {
    JoltWorld world;
    assert(world.init());
    addFlatGround(world, 1.0f, 0.0f);
    Mech::VehicleJolt veh;
    std::string err;
    assert(veh.create(world, rig, Matrix4x4::translation(Vec3(0.0f, 0.55f, 0.0f)), err));
    for (int i = 0; i < 60; ++i) {
        world.update(1.0f / 60.0f);
    }
    const double steerInput = 0.4;
    const double maxSteerRad = 36.0 * (3.14159265358979323846 / 180.0);
    const double delta = steerInput * maxSteerRad;
    const double wheelbase = 2.6;
    const double ackermannR = wheelbase / std::tan(delta);
    // Drive a full steady circle at ~5 m/s
    Vec3 minP(1e9f), maxP(-1e9f);
    for (int i = 0; i < 1500; ++i) {
        const Vec3 v = veh.linearVelocity();
        const float spd = std::hypot(v.x, v.z);
        const double thr = spd < 5.0f ? 0.35 : 0.05;
        veh.applyChannels({{"throttle", thr}, {"steer", steerInput}});
        world.update(1.0f / 60.0f);
        if (i > 300) {
            const Vec3 p = veh.position();
            minP.x = (std::min)(minP.x, p.x); maxP.x = (std::max)(maxP.x, p.x);
            minP.z = (std::min)(minP.z, p.z); maxP.z = (std::max)(maxP.z, p.z);
        }
    }
    const double measuredR = 0.25 * ((maxP.x - minP.x) + (maxP.z - minP.z));
    const double relErr = std::abs(measuredR - ackermannR) / ackermannR;
    std::cout << "  ackermann_R=" << ackermannR << " measured_R=" << measuredR
              << " err=" << (relErr * 100.0) << "%" << std::endl;
    assert(relErr < 0.10);
}

void testRateConsistencyAndPerf(const Mech::Definition& rig) {
    double ms60 = 0.0, ms120 = 0.0;
    const double d60 = runAtHz(rig, 60, ms60);
    const double d120 = runAtHz(rig, 120, ms120);
    const double relDiff = std::abs(d60 - d120) / (std::max)(1.0, d120);
    std::cout << "  hz_60_vs_120_rel_diff=" << (relDiff * 100.0) << "% vehicle_ms=" << ms60 << "\n";
    assert(relDiff < 0.03);
}
} // namespace

void testScaledGroundOriginWorldResetAndNonWheel(const Mech::Definition& rig) {
    // (a) 0.01-scaled FBX body + (b) ground-origin mesh (localMin.y = 0) + (c) odd 3-wheel drive + (d) door part + world shutdown/recreate
    Mech::Json scaledDoc = Mech::serialize(rig);
    for (auto& p : scaledDoc["parts"]) {
        for (auto& c : p["pivot"]) c = c.get<double>() * 100.0;
    }
    for (auto& w : scaledDoc["wheels"]) {
        w["radius"] = w["radius"].get<double>() * 100.0;
        w["width"] = w["width"].get<double>() * 100.0;
        w["travel"] = w["travel"].get<double>() * 100.0;
    }
    // Make odd driven wheel count (3 driven wheels)
    scaledDoc["wheels"][1]["drive"] = 0.0;
    scaledDoc["body"]["center_of_mass"] = {0.0, 35.0, 0.0};
    Mech::Definition scaledRig;
    std::string err;
    assert(Mech::parse(scaledDoc, scaledRig, err));

    JoltWorld world;
    assert(world.init());
    addFlatGround(world, 1.0f, 0.0f);

    Matrix4x4 init01 = Matrix4x4::translation(Vec3(0.0f, 0.55f, 0.0f));
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            init01.m[r][c] *= 0.01f;

    Mech::VehicleJolt veh;
    assert(veh.create(world, scaledRig, init01, err,
                      Vec3(-90.0f, 0.0f, -180.0f), Vec3(90.0f, 120.0f, 180.0f)));
    Mech::State state;
    Mech::Channels channels{{"brake", 0.5}, {"door.main", 0.7}};
    Matrix4x4 chassisOut;
    Mech::Pose poseOut;
    for (int i = 0; i < 120; ++i) {
        veh.applyChannels(channels);
        world.update(1.0f / 60.0f);
        veh.syncFromPhysics(scaledRig, channels, state, 1.0 / 60.0, chassisOut, poseOut);
    }
    const float col0Scale = Vec3(chassisOut.m[0][0], chassisOut.m[1][0], chassisOut.m[2][0]).length();
    assert(std::abs(col0Scale - 0.01f) < 1e-4f);
    // Non-wheel door part should be evaluated (not identity)
    const auto& doorMat = poseOut.local.at("door");
    assert(std::abs(doorMat.m[0][0] - std::cos(0.7f)) < 0.05f);

    // Destroy world while VehicleJolt exists -> must not crash, and must recreate cleanly
    world.shutdown();
    assert(!veh.valid());
    veh.destroy();
    assert(world.init());
    addFlatGround(world, 1.0f, 0.0f);
    assert(veh.create(world, scaledRig, init01, err,
                      Vec3(-90.0f, 0.0f, -180.0f), Vec3(90.0f, 120.0f, 180.0f)));
    std::cout << "  scaled_0.01_ground_origin_odd3_door_reset=PASS (scale=" << col0Scale << ")" << std::endl;
}

namespace {
Mech::Definition make4x4() {
    auto doc = Mech::serialize(makeCarRig());
    doc["drivetrain"] = {
        {"front", {{"wheels", {"fl", "fr"}}, {"rigid", true}, {"anti_roll", 3200}}},
        {"rear", {{"wheels", {"rl", "rr"}}, {"rigid", true}, {"anti_roll", 2600}}},
        {"low_ratio", 2.6}, {"lock_torque", 3500}, {"lock_seconds", .25}
    };
    Mech::Definition rig, check;
    std::string error;
    assert(Mech::parse(doc, rig, error));
    assert(Mech::parse(Mech::serialize(rig), check, error));
    assert(check.drivetrain && check.drivetrain->rear.rigid);
    assert(check.drivetrain->front.anti_roll == 3200);
    assert(check.drivetrain->low_ratio == 2.6);
    assert(!Mech::validDriveChannel(rig, "drive.range", .5));
    assert(!Mech::validDriveChannel(rig, "lock.front", 1.1));
    assert(!Mech::validDriveChannel(makeCarRig(), "lock.center", 1));
    doc["drivetrain"]["rear"]["wheels"][0] = "fl";
    assert(!Mech::parse(doc, check, error));
    doc = Mech::serialize(rig);
    doc["drivetrain"]["low_ratio"] = 1;
    assert(!Mech::parse(doc, check, error));
    return rig;
}

struct Run {
    JoltWorld world;
    Mech::Definition rig;
    Mech::VehicleJolt car;
    Mech::State state;
    Mech::Pose pose;
    Matrix4x4 chassis;
    float dt;

    explicit Run(const Mech::Definition& definition, int hz = 60)
        : rig(definition), dt(1.f / static_cast<float>(hz)) {
        assert(world.init());
    }

    void box(Vec3 center, Vec3 half) {
        JoltBodyDesc ground;
        ground.shape = JoltShapeType::Box;
        ground.half_extents = half;
        ground.motion_type = JoltMotionType::Static;
        ground.dynamic = false;
        ground.friction = 1.f;
        ground.transform = Matrix4x4::translation(center);
        assert(world.createBody(ground) != RayTrophiSim::JoltIntegration::kInvalidBody);
    }

    void advance(const Mech::Channels& channels, int steps = 1) {
        for (int i = 0; i < steps; ++i) {
            car.applyChannels(channels, dt);
            world.update(dt);
            car.syncFromPhysics(rig, channels, state, dt, chassis, pose);
        }
    }

    void start() {
        std::string error;
        assert(car.create(world, rig, Matrix4x4::translation(0, .55f, 0), error));
        advance({{"brake", 1}}, 120);
    }
};

float brake80(const Mech::Definition& rig) {
    Run r(rig);
    addFlatGround(r.world);
    r.start();
    // Spin the wheels through contact before measuring ABS at road speed.
    const Vec3 cruise(0, 0, 80.f / 3.6f);
    for (int i = 0; i < 60; ++i) {
        r.car.setLinearVelocity(cruise);
        r.advance({});
    }
    r.car.setLinearVelocity(cruise);
    for (int i = 0; i < 4; ++i) {
        const auto speed = r.state.derived.at("wheel." + std::to_string(i) + ".speed");
        assert(std::abs(speed / cruise.z - 1) < .1);
    }
    const float start = r.car.position().z;
    for (int i = 0; i < 420 && r.car.linearVelocity().z > .2f; ++i) {
        r.advance({{"brake", 1}});
    }
    assert(std::abs(r.car.linearVelocity().z) <= .2f);
    return r.car.position().z - start;
}

void testRangesAndLoads(Mech::Definition rig) {
    std::swap(rig.wheels[1], rig.wheels[2]);
    rig.drivetrain->loads.push_back({"door", Vec3(.9f, .3f, -.7f), 45});
    rig.drivetrain->loads.push_back({"", Vec3(0, .4f, -.5f), 100});
    Run r(rig);
    addFlatGround(r.world);
    r.start();
    auto& d = r.state.derived;
    assert(d.at("vehicle.mass") == 1345);
    const double x = d.at("vehicle.com_x");
    double load = 0;
    for (int i = 0; i < 4; ++i) {
        load += d.at("wheel." + std::to_string(i) + ".load");
    }
    assert(std::abs(load / (1345 * 9.81) - 1) < .05);
    r.advance({{"drive.range", 0}, {"throttle", .7}, {"door.main", .8}}, 25);
    assert(std::abs(d.at("vehicle.com_x") - x) > .001);
    assert(std::abs(d.at("wheel.0.torque")) < .01);
    assert(std::abs(d.at("wheel.2.torque")) < .01);
    assert(std::abs(d.at("wheel.1.torque")) > 1);
    assert(std::abs(d.at("wheel.1.speed") - .35 * d.at("wheel.1.omega")) < 1e-4);
    const Mech::Channels low{{"drive.range", 2}, {"lock.front", 1}, {"lock.center", 1},
                             {"lock.rear", 1}, {"throttle", .4}};
    r.advance(low);
    assert(d.at("drive.front_lock") > 0 && d.at("drive.front_lock") < .1);
    assert(d.at("drive.ratio") > 1 && d.at("drive.ratio") < 1.2);
    r.advance(low, 20);
    assert(std::abs(d.at("drive.ratio") - 2.6) < 1e-5);
    assert(d.at("drive.center_lock") == 1);
    r.car.resetPose(Matrix4x4::translation(0, .55f, 0));
    r.advance({});
    assert(d.at("drive.front_lock") == 0 && d.at("drive.ratio") == 1);
}

float climbWithAirborneWheel(Mech::Definition rig, bool locked) {
    // Two ledges support both right wheels and the left rear. A rearward
    // centre keeps the static support triangle stable. Gravity supplies grade.
    rig.body.center_of_mass.z = -.45f;
    Run r(rig);
    r.box(Vec3(1.5f, -.5f, 0), Vec3(1.5f, .5f, 20));
    r.box(Vec3(-1.5f, -.5f, -10), Vec3(1.5f, .5f, 10));
    r.start();
    assert(r.state.derived.at("wheel.0.load") == 0);
    for (int i = 1; i < 4; ++i) {
        assert(r.state.derived.at("wheel." + std::to_string(i) + ".load") > 10);
    }
    r.world.setGravity(Vec3(0, -9.48f, -2.52f));
    const float start = r.car.position().z;
    const double lock = locked ? 1 : 0;
    r.advance({{"throttle", .65}, {"drive.range", 1}, {"lock.front", lock},
               {"lock.center", lock}, {"lock.rear", lock}}, 75);
    return r.car.position().z - start;
}

void testLowStep(const Mech::Definition& rig) {
    Run r(rig);
    addFlatGround(r.world);
    r.box(Vec3(0, .125f, 12), Vec3(4, .125f, 10));
    r.start();
    const float start = r.car.position().y;
    const Mech::Channels low{{"drive.range", 2}, {"lock.front", 1}, {"lock.center", 1},
                             {"lock.rear", 1}};
    r.advance(low, 30);
    auto throttle = low;
    throttle["throttle"] = .65;
    for (int i = 0; i < 360 && r.car.position().z < 5; ++i) {
        r.advance(throttle);
    }
    std::cout << "  step_4L_z=" << r.car.position().z << std::endl;
    assert(r.car.position().z >= 5 && r.car.position().y - start > .18f);
}

void testStaticTilt(Mech::Definition rig) {
    // Quasi-static tilt table in chassis coordinates. Stiff springs isolate
    // the geometric limit from compliant roll. Use measured settled COM height.
    for (auto& w : rig.wheels) {
        w.spring_hz = 8;
        w.grip = 4;
    }
    Run r(rig, 120);
    addFlatGround(r.world, 2);
    r.start();
    const float height = r.car.position().y + rig.body.center_of_mass.y;
    const float expected = std::atan(.8f / height);
    float measured = 0;
    for (int i = 1; i < 130; ++i) {
        const float angle = static_cast<float>(i) * .00872664626f;
        r.world.setGravity(Vec3(9.81f * std::sin(angle), -9.81f * std::cos(angle), 0));
        // The rollover angle is a static limit, so both left wheels must stay unloaded for
        // the whole step. A single unloaded sample is a tyre stick-slip jolt on stiff springs.
        int lifted = 0;
        for (int k = 0; k < 30; ++k) {
            r.advance({{"brake", 1}});
            const auto& d = r.state.derived;
            if (d.at("wheel.0.load") + d.at("wheel.2.load") < 20) {
                ++lifted;
            }
        }
        if (lifted == 30) {
            measured = angle;
            break;
        }
    }
    std::cout << "  tilt_rad=" << measured << " expected=" << expected << std::endl;
    assert(std::abs(measured / expected - 1) <= .05f);
}

// Braking distance from 100 km/h. Wheels start at rest unless preSpun.
float brake100(const Mech::Definition& rig, bool preSpun, float friction) {
    Run r(rig);
    addFlatGround(r.world, friction);
    r.start();
    const Vec3 cruise(0, 0, 100.f / 3.6f);
    for (int i = 0; preSpun && i < 60; ++i) {
        r.car.setLinearVelocity(cruise);
        r.advance({});
    }
    r.car.setLinearVelocity(cruise);
    const float start = r.car.position().z;
    for (int i = 0; i < 1800 && r.car.linearVelocity().z > .2f; ++i) {
        r.advance({{"brake", 1}});
    }
    assert(std::abs(r.car.linearVelocity().z) <= .2f);
    return r.car.position().z - start;
}

void testLockedWheelRecovery(const Mech::Definition& rig) {
    for (float friction : {1.f, .3f}) {
        const float spun = brake100(rig, true, friction);
        const float unspun = brake100(rig, false, friction);
        std::cout << "  brake_100_m mu=" << friction << " spun=" << spun << " unspun=" << unspun << std::endl;
        assert(std::abs(unspun / spun - 1) <= .15f);
    }
    // The handbrake stays outside ABS and must hold its wheels locked at speed.
    Run r(rig);
    addFlatGround(r.world);
    r.start();
    r.car.setLinearVelocity(Vec3(0, 0, 80.f / 3.6f));
    r.advance({{"handbrake", 1}}, 30);
    assert(r.car.linearVelocity().z > 5);
    for (int i = 0; i < 4; ++i) {
        assert(std::abs(r.state.derived.at("wheel." + std::to_string(i) + ".omega")) < 1e-3);
    }
}

void test4x4(const Mech::Definition& legacy) {
    const auto rig = make4x4();
    const float oldStop = brake80(legacy);
    const float stop = brake80(rig);
    std::cout << "  brake_80_m legacy=" << oldStop << " 4H=" << stop << std::endl;
    assert(oldStop > 0 && std::abs(stop / oldStop - 1) <= .03f);
    testLockedWheelRecovery(legacy);
    testLockedWheelRecovery(rig);
    testRangesAndLoads(rig);
    const float open = climbWithAirborneWheel(rig, false);
    const float locked = climbWithAirborneWheel(rig, true);
    std::cout << "  airborne_open_m=" << open << " locked_m=" << locked << std::endl;
    assert(open < .25f && locked > 1.f);
    testLowStep(rig);
    testStaticTilt(rig);
    testRateConsistencyAndPerf(rig);
}
}

int main() {
    const auto rig = makeCarRig();
    test4x4(rig);
    testRestStability(rig);
    testBrakingDistance(rig);
    testAckermannTurnRadius(rig);
    testSlopeHandbrake(rig);
    testRateConsistencyAndPerf(rig);
    testScaledGroundOriginWorldResetAndNonWheel(rig);
    std::cout << "PASS: mech_vehicle_test\n";
    return 0;
}
