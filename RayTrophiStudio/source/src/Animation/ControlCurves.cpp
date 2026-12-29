#include "Animation/ControlCurves.h"

#include <algorithm>
#include <cmath>

namespace RigAuthoring {
namespace {

constexpr double kPi = 3.14159265358979323846;

double wrapTime(double t, double t0, double t1) {
    const double span = t1 - t0;
    if (span <= 1e-12) {
        return t0;
    }
    double u = std::fmod(t - t0, span);
    if (u < 0.0) {
        u += span;
    }
    return t0 + u;
}

double hermite(double p0, double m0, double p1, double m1, double u, double dt) {
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = u3 - u2;
    return h00 * p0 + h10 * (m0 * dt) + h01 * p1 + h11 * (m1 * dt);
}

Quaternion normalizedSafe(Quaternion q) {
    const double lenSq = static_cast<double>(q.w) * q.w + static_cast<double>(q.x) * q.x +
                         static_cast<double>(q.y) * q.y + static_cast<double>(q.z) * q.z;
    if (!std::isfinite(lenSq) || lenSq < 1e-16) {
        return Quaternion(1.0f, 0.0f, 0.0f, 0.0f);
    }
    const double inv = 1.0 / std::sqrt(lenSq);
    return Quaternion(static_cast<float>(q.w * inv),
                      static_cast<float>(q.x * inv),
                      static_cast<float>(q.y * inv),
                      static_cast<float>(q.z * inv));
}

} // namespace

void ScalarCurve::setKey(const CurveKey& key) {
    if (!std::isfinite(key.time) || !std::isfinite(key.value)) {
        return;
    }
    for (auto& existing : keys) {
        if (std::fabs(existing.time - key.time) < 1e-6) {
            existing = key;
            return;
        }
    }
    auto it = std::lower_bound(
        keys.begin(), keys.end(), key.time,
        [](const CurveKey& a, double t) { return a.time < t; });
    keys.insert(it, key);
}

void ScalarCurve::removeKeyAt(double time, double eps) {
    keys.erase(
        std::remove_if(keys.begin(), keys.end(),
                       [time, eps](const CurveKey& k) { return std::fabs(k.time - time) <= eps; }),
        keys.end());
}

void ScalarCurve::computeAutoTangents() {
    const size_t n = keys.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        keys[0].inTangent = 0.0;
        keys[0].outTangent = 0.0;
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        CurveKey& k = keys[i];
        double slopeIn = 0.0;
        double slopeOut = 0.0;
        if (i > 0) {
            const double dt = k.time - keys[i - 1].time;
            slopeIn = (dt > 1e-12) ? (k.value - keys[i - 1].value) / dt : 0.0;
        }
        if (i + 1 < n) {
            const double dt = keys[i + 1].time - k.time;
            slopeOut = (dt > 1e-12) ? (keys[i + 1].value - k.value) / dt : 0.0;
        }
        double autoSlope = 0.0;
        if (i == 0) {
            autoSlope = loop ? (0.5 * ((keys.back().value - keys[n - 2].value) /
                                       std::max(1e-12, keys.back().time - keys[n - 2].time) +
                                       slopeOut))
                             : slopeOut;
        } else if (i + 1 == n) {
            autoSlope = loop ? (0.5 * (slopeIn +
                                       (keys[1].value - keys[0].value) /
                                           std::max(1e-12, keys[1].time - keys[0].time)))
                             : slopeIn;
        } else {
            // Smooth Catmull-Rom tangent that avoids overshoot at extrema.
            if (slopeIn * slopeOut <= 0.0) {
                autoSlope = 0.0;
            } else {
                autoSlope = 0.5 * (slopeIn + slopeOut);
            }
        }
        if (k.inMode == TangentMode::Auto) k.inTangent = autoSlope;
        else if (k.inMode == TangentMode::Flat) k.inTangent = 0.0;
        else if (k.inMode == TangentMode::Linear) k.inTangent = slopeIn;
        else if (k.inMode == TangentMode::Step) k.inTangent = 0.0;

        if (k.outMode == TangentMode::Auto) k.outTangent = autoSlope;
        else if (k.outMode == TangentMode::Flat) k.outTangent = 0.0;
        else if (k.outMode == TangentMode::Linear) k.outTangent = slopeOut;
        else if (k.outMode == TangentMode::Step) k.outTangent = 0.0;
    }
}

double ScalarCurve::evaluate(double time) const {
    if (keys.empty() || !std::isfinite(time)) {
        return 0.0;
    }
    if (keys.size() == 1) {
        return keys.front().value;
    }
    const double t0 = keys.front().time;
    const double t1 = keys.back().time;
    const double t = loop ? wrapTime(time, t0, t1) : std::clamp(time, t0, t1);
    if (t <= t0) return keys.front().value;
    if (t >= t1) return loop ? keys.front().value : keys.back().value;

    auto upper = std::upper_bound(
        keys.begin(), keys.end(), t,
        [](double val, const CurveKey& k) { return val < k.time; });
    const size_t idx1 = static_cast<size_t>(std::distance(keys.begin(), upper));
    const CurveKey& a = keys[idx1 - 1];
    const CurveKey& b = keys[idx1];
    if (a.outMode == TangentMode::Step) {
        return a.value;
    }
    const double dt = b.time - a.time;
    if (dt <= 1e-12) {
        return b.value;
    }
    const double u = (t - a.time) / dt;
    if (a.outMode == TangentMode::Linear && b.inMode == TangentMode::Linear) {
        return a.value + (b.value - a.value) * u;
    }
    return hermite(a.value, a.outTangent, b.value, b.inTangent, u, dt);
}

void ScalarCurve::shiftTime(double deltaSeconds) {
    if (!std::isfinite(deltaSeconds)) {
        return;
    }
    for (auto& k : keys) {
        k.time += deltaSeconds;
    }
}

void ScalarCurve::scaleTime(double pivotSeconds, double factor) {
    if (!std::isfinite(pivotSeconds) || !std::isfinite(factor) || factor <= 1e-6) {
        return;
    }
    for (auto& k : keys) {
        k.time = pivotSeconds + (k.time - pivotSeconds) * factor;
        k.inTangent /= factor;
        k.outTangent /= factor;
    }
}

ScalarCurve ScalarCurve::reduce(double maxError, double sampleFps) const {
    ScalarCurve out = *this;
    if (keys.size() <= 2 || maxError <= 0.0 || sampleFps <= 0.0) {
        return out;
    }
    std::vector<CurveKey> reduced;
    reduced.push_back(keys.front());
    size_t i = 0;
    while (i + 1 < keys.size()) {
        size_t best = i + 1;
        for (size_t j = keys.size() - 1; j > i + 1; --j) {
            ScalarCurve test;
            test.loop = false;
            test.keys = {keys[i], keys[j]};
            test.computeAutoTangents();
            const double tStart = keys[i].time;
            const double tEnd = keys[j].time;
            const int steps = std::max(2, static_cast<int>(std::ceil((tEnd - tStart) * sampleFps)));
            double maxErr = 0.0;
            for (int s = 0; s <= steps; ++s) {
                const double t = tStart + (tEnd - tStart) * (static_cast<double>(s) / steps);
                maxErr = std::max(maxErr, std::fabs(evaluate(t) - test.evaluate(t)));
                if (maxErr > maxError) {
                    break;
                }
            }
            if (maxErr <= maxError) {
                best = j;
                break;
            }
        }
        reduced.push_back(keys[best]);
        i = best;
    }
    out.keys = std::move(reduced);
    if (out.loop && out.keys.size() >= 2) {
        out.keys.back().value = out.keys.front().value;
    }
    out.computeAutoTangents();
    return out;
}

void RotationCurve::setKey(double time, const Quaternion& q) {
    if (!std::isfinite(time)) {
        return;
    }
    const Quaternion unit = normalizedSafe(q);
    for (auto& existing : keys) {
        if (std::fabs(existing.time - time) < 1e-6) {
            existing.value = unit;
            return;
        }
    }
    auto it = std::lower_bound(
        keys.begin(), keys.end(), time,
        [](const RotationKey& a, double t) { return a.time < t; });
    keys.insert(it, RotationKey{time, unit});
}

Quaternion slerpShortestArc(const Quaternion& aIn, const Quaternion& bIn, double t) {
    const Quaternion a = normalizedSafe(aIn);
    Quaternion b = normalizedSafe(bIn);
    double dot = static_cast<double>(a.w) * b.w + static_cast<double>(a.x) * b.x +
                 static_cast<double>(a.y) * b.y + static_cast<double>(a.z) * b.z;
    if (dot < 0.0) {
        b = Quaternion(-b.w, -b.x, -b.y, -b.z);
        dot = -dot;
    }
    dot = std::clamp(dot, -1.0, 1.0);
    if (dot > 0.9995) {
        return normalizedSafe(Quaternion(
            static_cast<float>(a.w + t * (b.w - a.w)),
            static_cast<float>(a.x + t * (b.x - a.x)),
            static_cast<float>(a.y + t * (b.y - a.y)),
            static_cast<float>(a.z + t * (b.z - a.z))));
    }
    const double theta0 = std::acos(dot);
    const double sinTheta0 = std::sin(theta0);
    const double s0 = std::sin((1.0 - t) * theta0) / sinTheta0;
    const double s1 = std::sin(t * theta0) / sinTheta0;
    return normalizedSafe(Quaternion(
        static_cast<float>(s0 * a.w + s1 * b.w),
        static_cast<float>(s0 * a.x + s1 * b.x),
        static_cast<float>(s0 * a.y + s1 * b.y),
        static_cast<float>(s0 * a.z + s1 * b.z)));
}

double quaternionAngleErrorDeg(const Quaternion& aIn, const Quaternion& bIn) {
    const Quaternion a = normalizedSafe(aIn);
    const Quaternion b = normalizedSafe(bIn);
    double dot = std::fabs(static_cast<double>(a.w) * b.w + static_cast<double>(a.x) * b.x +
                           static_cast<double>(a.y) * b.y + static_cast<double>(a.z) * b.z);
    dot = std::clamp(dot, 0.0, 1.0);
    return 2.0 * std::acos(dot) * (180.0 / kPi);
}

Quaternion RotationCurve::evaluate(double time) const {
    if (keys.empty() || !std::isfinite(time)) {
        return Quaternion(1.0f, 0.0f, 0.0f, 0.0f);
    }
    if (keys.size() == 1) {
        return keys.front().value;
    }
    const double t0 = keys.front().time;
    const double t1 = keys.back().time;
    const double t = loop ? wrapTime(time, t0, t1) : std::clamp(time, t0, t1);
    if (t <= t0) return keys.front().value;
    if (t >= t1) return loop ? keys.front().value : keys.back().value;

    auto upper = std::upper_bound(
        keys.begin(), keys.end(), t,
        [](double val, const RotationKey& k) { return val < k.time; });
    const size_t idx1 = static_cast<size_t>(std::distance(keys.begin(), upper));
    const RotationKey& a = keys[idx1 - 1];
    const RotationKey& b = keys[idx1];
    const double dt = b.time - a.time;
    if (dt <= 1e-12) {
        return b.value;
    }
    return slerpShortestArc(a.value, b.value, (t - a.time) / dt);
}

BakedClip bakeCurves(const std::vector<ScalarCurve>& scalars,
                     const std::vector<RotationCurve>& rotations,
                     double startTime,
                     double endTime,
                     double fps,
                     bool loop,
                     double scalarTolerance) {
    BakedClip clip;
    clip.startTime = startTime;
    clip.endTime = endTime;
    clip.fps = (fps > 1e-3) ? fps : 60.0;
    clip.loop = loop;
    if (endTime <= startTime) {
        return clip;
    }
    const int frames = std::max(1, static_cast<int>(std::ceil((endTime - startTime) * clip.fps)));
    for (const auto& sc : scalars) {
        ScalarCurve baked;
        baked.controlId = sc.controlId;
        baked.channelId = sc.channelId;
        baked.loop = loop;
        for (int f = 0; f <= frames; ++f) {
            const double t = startTime + (endTime - startTime) * (static_cast<double>(f) / frames);
            const double v = (loop && f == frames) ? sc.evaluate(startTime) : sc.evaluate(t);
            CurveKey k;
            k.time = t;
            k.value = v;
            k.inMode = TangentMode::Linear;
            k.outMode = TangentMode::Linear;
            baked.keys.push_back(k);
        }
        baked.computeAutoTangents();
        if (scalarTolerance > 0.0) {
            baked = baked.reduce(scalarTolerance, clip.fps);
        }
        clip.scalarChannels[sc.controlId + "." + sc.channelId] = std::move(baked);
    }
    for (const auto& rc : rotations) {
        RotationCurve baked;
        baked.controlId = rc.controlId;
        baked.loop = loop;
        for (int f = 0; f <= frames; ++f) {
            const double t = startTime + (endTime - startTime) * (static_cast<double>(f) / frames);
            const Quaternion q = (loop && f == frames) ? rc.evaluate(startTime) : rc.evaluate(t);
            baked.keys.push_back(RotationKey{t, q});
        }
        clip.rotationChannels[rc.controlId] = std::move(baked);
    }
    return clip;
}

} // namespace RigAuthoring
