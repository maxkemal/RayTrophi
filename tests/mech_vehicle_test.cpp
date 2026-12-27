#include "Mech/MechRig.h"
#include "Mech/MechVehicleJolt.h"
#include "Physics/Jolt/JoltWorld.h"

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
        veh.applyChannels({{"throttle", 0.7}, {"steer", 0.25}});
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

int main() {
    const auto rig = makeCarRig();
    testRestStability(rig);
    testBrakingDistance(rig);
    testAckermannTurnRadius(rig);
    testSlopeHandbrake(rig);
    testRateConsistencyAndPerf(rig);
    testScaledGroundOriginWorldResetAndNonWheel(rig);
    std::cout << "PASS: mech_vehicle_test\n";
    return 0;
}
