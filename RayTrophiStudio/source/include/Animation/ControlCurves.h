#pragma once

#include "Quaternion.h"
#include <string>
#include <unordered_map>
#include <vector>

namespace RigAuthoring {

enum class TangentMode {
    Auto,
    Flat,
    Linear,
    Step,
};

struct CurveKey {
    double time = 0.0;
    double value = 0.0;
    double inTangent = 0.0;
    double outTangent = 0.0;
    TangentMode inMode = TangentMode::Auto;
    TangentMode outMode = TangentMode::Auto;
};

struct ScalarCurve {
    std::string controlId;
    std::string channelId;
    std::vector<CurveKey> keys; // Kept sorted by time.
    bool loop = false;

    void setKey(const CurveKey& key);
    void removeKeyAt(double time, double eps = 1e-6);
    void computeAutoTangents();
    double evaluate(double time) const;

    void shiftTime(double deltaSeconds);
    void scaleTime(double pivotSeconds, double factor);

    // Samples uniformly across [startTime, endTime] at fps and reduces redundant keys
    // while keeping max absolute reconstruction error <= maxError.
    ScalarCurve reduce(double maxError, double sampleFps = 60.0) const;
};

struct RotationKey {
    double time = 0.0;
    Quaternion value; // Unit quaternion.
};

struct RotationCurve {
    std::string controlId;
    std::vector<RotationKey> keys; // Kept sorted by time.
    bool loop = false;

    void setKey(double time, const Quaternion& q);
    // Shortest-arc slerp evaluation; looped clips wrap cleanly with first == last.
    Quaternion evaluate(double time) const;
};

// Baked uniform clip snapshot for a set of control channels.
struct BakedClip {
    double startTime = 0.0;
    double endTime = 0.0;
    double fps = 60.0;
    bool loop = false;
    std::unordered_map<std::string, ScalarCurve> scalarChannels;
    std::unordered_map<std::string, RotationCurve> rotationChannels;
};

BakedClip bakeCurves(const std::vector<ScalarCurve>& scalars,
                     const std::vector<RotationCurve>& rotations,
                     double startTime,
                     double endTime,
                     double fps,
                     bool loop,
                     double scalarTolerance = 1e-5);

// Helper for shortest-arc quaternion slerp and angular error measurement (degrees).
Quaternion slerpShortestArc(const Quaternion& a, const Quaternion& b, double t);
double quaternionAngleErrorDeg(const Quaternion& a, const Quaternion& b);

} // namespace RigAuthoring
