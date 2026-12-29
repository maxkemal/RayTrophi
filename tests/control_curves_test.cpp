#include "Animation/ControlCurves.h"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace RigAuthoring;

int main() {
    // 1. Scalar curve: auto tangents, loop first == last, shift/scale, bake & reduce < 0.1 mm.
    ScalarCurve c;
    c.controlId = "paw_FL";
    c.channelId = "ty";
    c.loop = true;
    c.setKey({0.0, 0.0, 0, 0, TangentMode::Auto, TangentMode::Auto});
    c.setKey({0.5, 0.12, 0, 0, TangentMode::Auto, TangentMode::Auto});
    c.setKey({1.0, 0.0, 0, 0, TangentMode::Auto, TangentMode::Auto});
    c.computeAutoTangents();

    assert(std::fabs(c.evaluate(0.0) - c.evaluate(1.0)) < 1e-9);
    assert(c.evaluate(0.25) > 0.04 && c.evaluate(0.25) < 0.08);

    // Time shift & scale
    ScalarCurve shifted = c;
    shifted.shiftTime(1.0);
    assert(std::fabs(shifted.evaluate(1.5) - 0.12) < 1e-6);
    shifted.scaleTime(1.0, 2.0);
    assert(std::fabs(shifted.evaluate(2.0) - 0.12) < 1e-6);

    // Step tangent holds value until next key
    ScalarCurve stepCurve;
    stepCurve.setKey({0.0, 1.0, 0, 0, TangentMode::Step, TangentMode::Step});
    stepCurve.setKey({1.0, 5.0, 0, 0, TangentMode::Step, TangentMode::Step});
    assert(std::fabs(stepCurve.evaluate(0.99) - 1.0) < 1e-9);

    // 2. Rotation curve: shortest-arc slerp (sign flip q == -q) & loop first == last
    RotationCurve rc;
    rc.controlId = "head";
    rc.loop = true;
    const Quaternion q0(1.0f, 0.0f, 0.0f, 0.0f);
    const Quaternion qMid(0.70710678f, 0.0f, 0.70710678f, 0.0f); // 90 deg Y
    const Quaternion qNeg(-1.0f, 0.0f, 0.0f, 0.0f);              // Same as q0, opposite sign
    rc.setKey(0.0, q0);
    rc.setKey(0.5, qMid);
    rc.setKey(1.0, qNeg);
    assert(quaternionAngleErrorDeg(rc.evaluate(0.0), rc.evaluate(1.0)) < 0.001);
    assert(quaternionAngleErrorDeg(rc.evaluate(0.25),
                                   Quaternion(0.9238795f, 0.0f, 0.3826834f, 0.0f)) < 0.05);

    // 3. Bake -> readback error < 0.1 mm (1e-4 m) and < 0.05 deg
    const BakedClip baked = bakeCurves({c}, {rc}, 0.0, 1.0, 60.0, true, 5e-5);
    const auto& bs = baked.scalarChannels.at("paw_FL.ty");
    const auto& br = baked.rotationChannels.at("head");
    double maxPosErr = 0.0;
    double maxRotErr = 0.0;
    for (int i = 0; i <= 200; ++i) {
        const double t = static_cast<double>(i) / 200.0;
        maxPosErr = std::max(maxPosErr, std::fabs(c.evaluate(t) - bs.evaluate(t)));
        maxRotErr = std::max(maxRotErr, quaternionAngleErrorDeg(rc.evaluate(t), br.evaluate(t)));
    }
    assert(maxPosErr < 1e-4); // < 0.1 mm
    assert(maxRotErr < 0.05); // < 0.05 deg

    std::cout << "control_curves_test PASS (maxPosErr=" << maxPosErr * 1000.0
              << "mm maxRotErr=" << maxRotErr << "deg reducedKeys=" << bs.keys.size() << ")\n";
    return 0;
}
