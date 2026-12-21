// Ported from three.js 0.187.0 src/extras/curves/CatmullRomCurve3.js and src/extras/core/Curve.js
// (MIT, Copyright (c) 2010-2026 three.js authors). Texts: assets/licenses/threejs.

#include "Vegetation/PttCurve.h"

namespace Vegetation::Ptt {
namespace {

// Nonuniform Catmull-Rom segment between x1 and x2, evaluated at t in [0, 1].
double segment(double x0, double x1, double x2, double x3, double dt0, double dt1, double dt2, double t) {
    double t1 = (x1 - x0) / dt0 - (x2 - x0) / (dt0 + dt1) + (x2 - x1) / dt1;
    double t2 = (x2 - x1) / dt1 - (x3 - x1) / (dt1 + dt2) + (x3 - x2) / dt2;
    t1 *= dt1;
    t2 *= dt1;
    const double c0 = x1;
    const double c1 = t1;
    const double c2 = -3.0 * x1 + 3.0 * x2 - 2.0 * t1 - t2;
    const double c3 = 2.0 * x1 - 2.0 * x2 + t1 + t2;
    const double tt = t * t;
    const double ttt = tt * t;
    return c0 + c1 * t + c2 * tt + c3 * ttt;
}

Vec3 pointAt(const std::vector<Vec3>& points, double t) {
    const int last = static_cast<int>(points.size()) - 1;
    const double p = last * t;
    int i = static_cast<int>(std::floor(p));
    double weight = p - i;
    if (weight == 0.0 && i == last) {
        i = last - 1;
        weight = 1.0;
    }
    const Vec3 p1 = points[static_cast<size_t>(i)];
    const Vec3 p2 = points[static_cast<size_t>(i) + 1u];
    // Extrapolate past either end.
    Vec3 p0 = p1, p3 = p2;
    if (i > 0) p0 = points[static_cast<size_t>(i) - 1u];
    else p0.sub(p2).add(p1);
    if (i + 2 <= last) p3 = points[static_cast<size_t>(i) + 2u];
    else p3.sub(p1).add(p2);

    double dt0 = std::pow(p0.distanceToSquared(p1), 0.25);
    double dt1 = std::pow(p1.distanceToSquared(p2), 0.25);
    double dt2 = std::pow(p2.distanceToSquared(p3), 0.25);
    // Repeated points.
    if (dt1 < 1e-4) dt1 = 1.0;
    if (dt0 < 1e-4) dt0 = dt1;
    if (dt2 < 1e-4) dt2 = dt1;
    return {segment(p0.x, p1.x, p2.x, p3.x, dt0, dt1, dt2, weight),
            segment(p0.y, p1.y, p2.y, p3.y, dt0, dt1, dt2, weight),
            segment(p0.z, p1.z, p2.z, p3.z, dt0, dt1, dt2, weight)};
}

} // namespace

Vec3 catmullRomAt(const std::vector<Vec3>& points, double t) {
    return points.size() < 2 ? Vec3{} : pointAt(points, clamp(t, 0.0, 1.0));
}

std::vector<Vec3> catmullRomPoints(const std::vector<Vec3>& points, int divisions) {
    std::vector<Vec3> result;
    if (points.size() < 2u || divisions < 1) return result;
    result.reserve(static_cast<size_t>(divisions) + 1u);
    for (int d = 0; d <= divisions; ++d)
        result.push_back(pointAt(points, static_cast<double>(d) / divisions));
    return result;
}

} // namespace Vegetation::Ptt
