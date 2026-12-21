#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

// Returns stable source indices for the small set of handles shown in Branch Edit.
// Keep endpoints, then split at the largest remaining deviation from a chord.
template <typename Point>
inline std::vector<std::size_t> visibleBranchControlIndices(
    const std::vector<Point>& points, std::size_t max_visible = 9, bool showAll = false) {
    std::vector<std::size_t> result;
    if (showAll) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            result.push_back(i);
        }
        return result;
    }
    if (points.empty() || max_visible == 0) {
        return result;
    }
    if (points.size() == 1 || max_visible == 1) {
        return {0};
    }
    result = {0, points.size() - 1};
    const auto errorToChord = [&points](std::size_t index, std::size_t begin,
                                        std::size_t end) {
        const double ax = points[begin].x;
        const double ay = points[begin].y;
        const double az = points[begin].z;
        const double dx = static_cast<double>(points[end].x) - ax;
        const double dy = static_cast<double>(points[end].y) - ay;
        const double dz = static_cast<double>(points[end].z) - az;
        const double lengthSquared = dx * dx + dy * dy + dz * dz;
        double t = 0.0;
        if (lengthSquared > 1e-18) {
            const double px = static_cast<double>(points[index].x) - ax;
            const double py = static_cast<double>(points[index].y) - ay;
            const double pz = static_cast<double>(points[index].z) - az;
            t = std::clamp((px * dx + py * dy + pz * dz) / lengthSquared, 0.0, 1.0);
        }
        const double ex = static_cast<double>(points[index].x) - (ax + dx * t);
        const double ey = static_cast<double>(points[index].y) - (ay + dy * t);
        const double ez = static_cast<double>(points[index].z) - (az + dz * t);
        return ex * ex + ey * ey + ez * ez;
    };
    while (result.size() < max_visible) {
        double bestError = 0.0;
        std::size_t bestIndex = points.size();
        for (std::size_t segment = 0; segment + 1 < result.size(); ++segment) {
            for (std::size_t index = result[segment] + 1; index < result[segment + 1]; ++index) {
                const double error = errorToChord(index, result[segment], result[segment + 1]);
                if (error > bestError) {
                    bestError = error;
                    bestIndex = index;
                }
            }
        }
        if (bestIndex == points.size() || bestError <= 1e-12) {
            break;
        }
        result.push_back(bestIndex);
        std::sort(result.begin(), result.end());
    }
    return result;
}
