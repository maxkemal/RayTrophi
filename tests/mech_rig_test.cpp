#include "Mech/MechRig.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace {
using Mech::Channels;
using Mech::Definition;
using Mech::Json;
using Mech::Pose;
using Mech::State;

constexpr double kPi = 3.14159265358979323846;
constexpr double kEpsilon = 1.0e-4;

Json validRigJson() {
    return Json{
        {"body", {{"object", "car_body"}, {"mass", 1200.0}, {"center_of_mass", {0.0, 0.45, 0.0}}}},
        {"parts", Json::array({{{"id", "wheel_fl"},
                                {"object", "wheel_fl"},
                                {"parent", "car_body"},
                                {"joint", "spin"},
                                {"pivot", {-0.8, 0.0, 1.2}},
                                {"axis", {1.0, 0.0, 0.0}}},
                               {{"id", "wheel_fr"},
                                {"object", "wheel_fr"},
                                {"parent", "car_body"},
                                {"joint", "spin"},
                                {"pivot", {0.8, 0.0, 1.2}},
                                {"axis", {1.0, 0.0, 0.0}}},
                               {{"id", "wheel_rl"},
                                {"object", "wheel_rl"},
                                {"parent", "car_body"},
                                {"joint", "spin"},
                                {"pivot", {-0.8, 0.0, -1.2}},
                                {"axis", {1.0, 0.0, 0.0}}},
                               {{"id", "wheel_rr"},
                                {"object", "wheel_rr"},
                                {"parent", "car_body"},
                                {"joint", "spin"},
                                {"pivot", {0.8, 0.0, -1.2}},
                                {"axis", {1.0, 0.0, 0.0}}},
                               {{"id", "prop"},
                                {"object", "prop"},
                                {"parent", "car_body"},
                                {"joint", "spin"},
                                {"channel", "prop.rpm"},
                                {"blur_part", "prop_blur"},
                                {"pivot", {0.0, 0.8, -1.5}},
                                {"axis", {0.0, 0.0, 1.0}}},
                               {{"id", "prop_blur"},
                                {"object", "prop_blur"},
                                {"parent", "car_body"},
                                {"joint", "fixed"},
                                {"pivot", {0.0, 0.8, -1.5}},
                                {"axis", {0.0, 0.0, 1.0}}},
                               {{"id", "door"},
                                {"object", "door"},
                                {"parent", "car_body"},
                                {"joint", "hinge"},
                                {"channel", "door.main"},
                                {"min", 0.0},
                                {"max", 1.0},
                                {"rate", 1.0},
                                {"pivot", {1.0, 0.8, 0.0}},
                                {"axis", {0.0, 1.0, 0.0}}}})},
        {"wheels", Json::array({{{"part", "wheel_fl"}, {"radius", 0.35}, {"steer", 1.0}},
                                {{"part", "wheel_fr"}, {"radius", 0.35}, {"steer", 1.0}},
                                {{"part", "wheel_rl"}, {"radius", 0.35}},
                                {{"part", "wheel_rr"}, {"radius", 0.35}}})},
        {"engine",
         {{"idle_rpm", 900.0},
          {"max_rpm", 6500.0},
          {"differential", 3.5},
          {"gears", {3.2, 2.1, 1.4, 1.0, 0.8}}}}};
}

Definition parseValid() {
    Definition rig;
    std::string error;
    assert(Mech::parse(validRigJson(), rig, error));
    assert(error.empty());
    return rig;
}

double wrapped(double value) {
    value = std::fmod(value, 2.0 * kPi);
    return value < 0.0 ? value + 2.0 * kPi : value;
}

void assertNear(double actual, double expected, double tolerance = kEpsilon) {
    assert(std::isfinite(actual));
    assert(std::abs(actual - expected) <= tolerance);
}

void assertPoseEqual(const Pose &a, const Pose &b) {
    assert(a.local.size() == b.local.size());
    for (const auto &[name, ma] : a.local) {
        const auto it = b.local.find(name);
        assert(it != b.local.end());
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                assertNear(ma.m[row][col], it->second.m[row][col]);
            }
        }
    }
}

void testValidation() {
    const Json base = validRigJson();
    Definition out;
    std::string error;

    Json unknown = base;
    unknown["unexpected"] = true;
    assert(!Mech::parse(unknown, out, error) && !error.empty());

    Json missingBody = base;
    missingBody["body"].erase("object");
    error.clear();
    assert(!Mech::parse(missingBody, out, error) && !error.empty());

    Json zeroAxis = base;
    zeroAxis["parts"][0]["axis"] = {0.0, 0.0, 0.0};
    error.clear();
    assert(!Mech::parse(zeroAxis, out, error) && !error.empty());

    Json cycle = base;
    cycle["parts"][0]["parent"] = "wheel_fr";
    cycle["parts"][1]["parent"] = "wheel_fl";
    error.clear();
    assert(!Mech::parse(cycle, out, error) && !error.empty());
}

void testKinematics(const Definition &rig) {
    State state;
    Channels channels{{"steer", 0.5}};
    const Pose pose = Mech::evaluate(rig, channels, state, 1.0, 10.0);
    const double spin = 10.0 / 0.35;
    assertNear(state.distance, 10.0);
    assertNear(state.derived.at("wheel.0.spin"), wrapped(spin));
    assertNear(state.derived.at("wheel.1.spin"), wrapped(spin));

    Mech::evaluate(rig, channels, state, 1.0, -2.0);
    assertNear(state.distance, 8.0);
    assertNear(state.derived.at("wheel.0.spin"), wrapped(8.0 / 0.35));

    const double left = state.derived.at("wheel.0.steer");
    const double right = state.derived.at("wheel.1.steer");
    assert(std::abs(left) > 1.0e-6 && std::abs(right) > 1.0e-6);
    assert(std::abs(left - right) > 1.0e-6); // Ackermann, not parallel steering.

    // Ackermann's two front-wheel lines meet at one turn centre.  With the
    // front axle at z=1.2 and wheelbase 2.4, compare x + wheelbase/tan(a).
    const double leftCentre = -0.8 + 2.4 / std::tan(left);
    const double rightCentre = 0.8 + 2.4 / std::tan(right);
    assert(std::abs(leftCentre - rightCentre) < 1.0e-3);
    const double leftRear = state.derived.at("wheel.2.steer");
    const double rightRear = state.derived.at("wheel.3.steer");
    assertNear(leftRear, 0.0);
    assertNear(rightRear, 0.0);
    // A hinge channel is rate limited rather than teleporting to its target.
    State doorState;
    Mech::evaluate(rig, {{"door.main", 1.0}}, doorState, 0.1, 0.0);
    assert(doorState.values.at("door") > 0.0);
    assert(doorState.values.at("door") <= 0.1 + kEpsilon);
    (void)pose;
}

void testRateIndependence(const Definition &rig) {
    const Channels channels{{"steer", -0.35}};
    State slow, fast;
    Pose slowPose;
    for (int i = 0; i < 30; ++i) {
        slowPose = Mech::evaluate(rig, channels, slow, 1.0 / 30.0, 10.0 / 30.0);
    }
    Pose fastPose;
    for (int i = 0; i < 120; ++i) {
        fastPose = Mech::evaluate(rig, channels, fast, 1.0 / 120.0, 10.0 / 120.0);
    }
    assertNear(slow.distance, fast.distance);
    assert(slow.derived.size() == fast.derived.size());
    for (const auto &[name, value] : slow.derived) {
        assertNear(value, fast.derived.at(name));
    }
    assertPoseEqual(slowPose, fastPose);
}

void testSaveRestoreAndBlur(const Definition &rig) {
    State original;
    const Channels channels{{"steer", 0.2}};
    Mech::evaluate(rig, channels, original, 1.0 / 60.0, 1.0);
    const Json saved = Mech::saveState(original);
    State restored;
    std::string error;
    assert(Mech::loadState(saved, restored, error));
    assert(error.empty());
    assertNear(original.distance, restored.distance);
    assert(original.values == restored.values);
    assert(original.derived == restored.derived);
    assert(original.visible == restored.visible);

    Definition roundTrip;
    assert(Mech::parse(Mech::serialize(rig), roundTrip, error));
    assert(roundTrip.body.object == rig.body.object);
    assert(roundTrip.parts.size() == rig.parts.size());
    assert(roundTrip.wheels.size() == rig.wheels.size());
    assert(roundTrip.parts.front().pivot.x == rig.parts.front().pivot.x);

    State blur;
    Mech::evaluate(rig, {{"prop.rpm", 3000.}}, blur, 1.0 / 60.0, 2.0);
    assert(blur.visible.at("prop_blur"));
    State sharp;
    Mech::evaluate(rig, {}, sharp, 1.0 / 60.0, 0.05);
    assert(!sharp.visible.at("prop_blur"));
}

void benchmark(Definition rig) {
    while (rig.parts.size() < 12) {
        Mech::Part p;
        p.id = p.object = "extra" + std::to_string(rig.parts.size());
        rig.parts.push_back(p);
    }
    assert(rig.parts.size() == 12);
    const auto start = std::chrono::steady_clock::now();
    for (int vehicle = 0; vehicle < 200; ++vehicle) {
        State state;
        const Channels channels{{"steer", (vehicle % 11 - 5) / 10.0}};
        Mech::evaluate(rig, channels, state, 1.0 / 60.0, 0.1);
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "mech_rig 200x12 evaluate_ms=" << ms << '\n';
}
} // namespace

int main() {
    testValidation();
    const Definition rig = parseValid();
    testKinematics(rig);
    testRateIndependence(rig);
    testSaveRestoreAndBlur(rig);
    benchmark(rig);
    return 0;
}
