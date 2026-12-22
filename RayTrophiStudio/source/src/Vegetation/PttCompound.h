#pragma once
// ProcThreeTree foliage.js, leaflet and broadleafSpray, commit 3f0e5cf.
// MIT, Copyright (c) 2026 SamG-Coder and contributors. See assets/licenses/procthreetree.

#include "TreeProfiles.h"
#include "Vegetation/PttMath.h"
#include <algorithm>
#include <cmath>

namespace Vegetation::Ptt {

struct LeafletSample {
    bool solid;
    double vein;
};

// Resolve only the closest pair in atlas space. The card and its UVs remain shared.
inline LeafletSample sampleLeaflets(const CompoundProfile& p, double x, double v,
                                    double side, int variant) {
    using std::abs;
    using std::exp;
    using std::pow;
    using std::sin;
    const double lastIndex = p.pairs - 1.0;
    const bool single = p.pairs == 1;
    if (!p.spray) {
        const double last = p.terminal ? 0.69 : 0.745;
        const double start = single ? 0.37 : 0.13;
        const double step = single ? 0.46 : (last - start) / lastIndex;
        const double row = (v - start - x * (single ? 0.28 : 0.141) - 0.015 * x * x) / step
                         + 0.045 * side;
        const double id = std::clamp(double(jsRound(row)), 0.0, lastIndex);
        const double age = single ? 0 : id / lastIndex;
        const double reach = (0.91 - 0.28 * age * age)
                           * (0.96 + 0.037 * sin(id * 29 + variant + side));
        const double t = std::clamp((x - 0.01) / reach, 0.0, 1.0);
        const double d = abs(row - id);
        const double secondary = t * p.pinnae + 0.14 * side;
        const double width = p.pinnae ? 0.45 * pow(sin(t * kPi), 0.34)
                                     : 0.42 * pow(sin(t * kPi), 0.61);
        const double serration = p.pinnae ? 1 - 0.67 * pow(abs(sin(kPi * secondary)), 6) : 1;
        const double tipStart = single ? 0.48 : last;
        const double apex = std::clamp((v - tipStart) / (0.97 - tipStart), 0.0, 1.0);
        const bool tip = p.terminal && x < (single ? 0.374 : 0.156) * pow(sin(apex * kPi), 0.65);
        const bool axis = x < 0.028 && v > 0 && v < (p.terminal ? 0.82 : last + 0.026);
        const double vein = tip || axis ? exp(-x * 47)
            : 0.78 * exp(-d * 24) + 0.35 * exp(-abs(sin(kPi * secondary + 3 * d)) * 8);
        return {axis || tip || (x < reach && d < width * serration), vein};
    }

    const double pitch = p.pairs == 1 ? 0.45 : (p.last - p.first) / lastIndex;
    const double along = (v - p.first - p.rise * x - 0.023 * x * x
        - 0.011 * x * sin(12 * v + variant + 2.4 * side)) / pitch - p.stagger * side * 0.5;
    const double i = std::clamp(double(jsRound(along)), 0.0, lastIndex);
    const double age = i / (std::max)(1.0, lastIndex);
    const double reach = (0.936 - 0.257 * age * age)
                       * (0.976 + 0.024 * sin(4.8 * i + variant + side));
    const double t = x / reach;
    const double d = abs(along - i - p.curve * t * (1 - t));
    const double end = p.last + (p.terminal ? 0.15 : 0.023 + pitch * p.stagger * 0.5);
    const bool axis = x < 0.024 && v > 0.003 && v < end;
    const double base = p.last + p.tipGap;
    const double apex = std::clamp((v - base) / (0.975 - base), 0.0, 1.0);
    const auto edge = [&](double phase) {
        return 1 - p.tooth * (1 - (phase - std::floor(phase)));
    };
    const double tipWidth = p.terminalWidth * pow(sin(kPi * apex), 0.64) * (0.87 + 0.24 * apex);
    if (axis || (p.terminal && x < tipWidth * edge(8 * apex))) {
        return {true, exp(-x * 54) + 0.32 * exp(-abs(sin(23 * apex - 13 * x)) * 9)};
    }
    if (t >= 1 || d >= 0.69) {
        return {false, 0};
    }
    if (p.pinnae) {
        const bool elongated = p.pairs == 3 && p.pinnae >= 10;
        const double sweep = elongated ? 1.65 + 0.42 * sin(11 * t + i + side) : 0.72;
        const double cell = t * (p.pinnae + 0.42) - sweep * d - 0.27;
        const double distance = abs(cell - jsRound(cell));
        const double span = elongated ? 0.348 + 0.045 * sin(2.7 * jsRound(cell) + i + variant)
                                      : p.pairs == 2 ? 0.21 : 0.451;
        const double fraction = d / (span * (1 - 0.37 * t * t));
        const double width = (0.35 + 0.042 * sin(4 * cell + i + variant))
                           * pow(sin(kPi * std::clamp(fraction, 0.0, 1.0)), 0.53);
        const bool solid = (d < (elongated ? 0.021 : 0.048) && t * p.pinnae < p.pinnae - 0.65)
            || (cell > -0.48 && cell < p.pinnae - 0.5 && fraction < 1 && distance < width);
        return {solid, 0.71 * exp(-d * 26) + 0.52 * exp(-distance * 19)};
    }
    const double blade = (std::max)(0.0, t - p.stalk) / (1 - p.stalk);
    const double width = p.slender * pow(sin(kPi * blade), p.butterfly ? 0.37 : 0.68);
    const bool solid = d < width * edge(8 * t + 0.22 * variant) || (t < p.stalk && d < 0.026);
    return {solid, 0.91 * exp(-d * 31) + 0.37 * exp(-abs(sin(22 * t - 6 * d + 0.3 * side)) * 9)};
}

} // namespace Vegetation::Ptt
