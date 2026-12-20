// Ported from ProcThreeTree src/{bark,bark-patterns}.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttBark.h"
#include "Vegetation/PttMath.h"

namespace Vegetation::Ptt {
namespace {

double clamp01(double x) { return clamp(x, 0.0, 1.0); }

double smooth(double x) {
    x = clamp01(x);
    return x * x * (3.0 - 2.0 * x);
}

double ridge(double t) { return std::fabs(t - jsRound(t)) * 2.0; }

double cut(double d, double width) {
    const double t = clamp01(1.0 - std::fabs(d) / width);
    return t * t * (3.0 - 2.0 * t);
}

} // namespace

BarkField::BarkField(const NoiseSource& noise, const Recipe& recipe)
    : noise_(noise), scarred_(recipe.scars != 0.0), grainLean_(recipe.grainLean), depth_(recipe.grooveDepth) {
    const double scale = recipe.grooveScale;
    const auto period = [scale](double n) { return static_cast<int>((std::max)(2.0, jsRound(n / scale))); };
    const auto boundedPeriod = [&period](double n) { return (std::min)(255, period(n)); };
    const bool plate = recipe.barkType == "plate";
    net_ = recipe.barkType == "reticulate";
    faceAcross_ = period(plate ? 11.0 : 24.0);
    faceAlong_ = period(plate ? 12.0 : 5.0);
    columns_ = boundedPeriod(plate ? 14.0 : net_ ? 16.0 : 18.0);
    forks_ = boundedPeriod(net_ ? 23.0 : 32.0);
    length_ = boundedPeriod(plate ? 7.0 : net_ ? 6.0 : 5.0);
    if (plate) {
        checks_ = 0.88;
        rough_ = 1.22;
    } else if (net_) {
        width_ = 0.245;
        checks_ = 0.28;
        rough_ = 0.93;
    }

    if (!scarred_) return;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 4; ++i) {
            const auto rand = [&](int k) { return noise_.noise((i + k * 5) / 89.0, (j + k * 7) / 67.0, 89, 67); };
            Site& site = sites_[static_cast<size_t>(j * 4 + i)];
            site.size = (0.38 + 0.62 * rand(4)) * smooth((recipe.scars - rand(1)) * 6.0);
            site.x = 0.36 + rand(2) * 0.28;
            site.y = 0.38 + rand(3) * 0.24;
            site.slant = (rand(5) - 0.5) * 0.7;
            site.stretch = 0.81 + rand(6) * 0.34;
        }
}

BarkSample BarkField::sample(double u, double v) const {
    const double drift = noise_.noise(u, v, 5, 3) - 0.5;
    const double grain = noise_.noise(u, v, 15, 8) - 0.5;
    const double chip = noise_.noise(u, v, 47, 31) - 0.5;
    const double grit = noise_.noise(u, v, 133, 119) - 0.5;
    double x = u + 0.061 * drift + 0.024 * grain + 0.009 * chip + 0.003 * grit;
    x += (grainLean_ * std::sin(2.0 * kPi * v)) / 6.283185;
    double y = v + 0.058 * grain + 0.016 * chip + 0.005 * grit;
    double wound = 0.0, rim = 0.0, rings = 0.0, core = 0.0;
    if (scarred_) {
        const double sx = (u - std::floor(u)) * 4.0, sy = (v - std::floor(v)) * 3.0;
        // A tiny negative coordinate can round up to the far edge.
        const int column = (std::min)(3, static_cast<int>(sx)), row = (std::min)(2, static_cast<int>(sy));
        const Site& site = sites_[static_cast<size_t>(row * 4 + column)];
        if (site.size > 0.0) {
            const double dy = (sy - std::floor(sy) - site.y) / site.size;
            const double dx = (sx - std::floor(sx) - site.x) / site.size + dy * site.slant;
            const double d2 = 1.44 * dx * dx + site.stretch * dy * dy;
            if (d2 < 0.105) {
                const double bend = 1.0 - smooth(d2 / 0.105);
                x -= dx * bend * site.size * 0.188;
                y += dy * bend * site.size * 0.054;
                const double d = (std::max)(0.0, std::sqrt(d2) * 7.6 + chip * 0.29 + grit * 0.17);
                core = 1.0 - smooth((d - 0.27) * 2.6);
                wound = 1.0 - smooth(std::fabs(d - 0.53) * 6.0);
                rim = (1.0 - smooth(std::fabs(d - 0.86) * 2.75)) * (0.91 + grain);
                rings = std::sin(d * 30.0 + 1.9 * grit) * (1.0 - smooth(d * 0.74));
            }
        }
    }
    BarkSample s;
    s.x = x;
    s.y = y;
    s.face = noise_.noise(x, y, faceAcross_, faceAlong_);
    s.drift = drift;
    s.grain = grain;
    s.chip = chip;
    s.grit = grit;
    s.wound = wound;
    s.core = core;
    s.rings = rings;
    s.collar = rim;
    s.scar = 0.41 * rim - 0.39 * wound - 0.32 * core;
    fractures(s);
    return s;
}

void BarkField::fractures(BarkSample& s) const {
    const double splinter = noise_.noise(s.x, s.y, 83, 14) - 0.5;
    const double ragged = rough_ * (0.15 * s.chip + 0.078 * s.grit + 0.16 * splinter);
    const double bend = noise_.noise(s.x, s.y, columns_, length_) - 0.5;
    const double lean = net_ ? 2.0 * s.y : 0.0;
    const double axis = s.x * columns_ + 0.94 * bend + ragged + lean + 0.33 * s.grain;
    const double gap = std::fabs(axis - jsRound(axis));
    const double width = width_ * (1.13 + 0.78 * s.grain + 0.52 * s.chip + 0.6 * splinter);
    const double open = clamp01(0.78 + 1.55 * (s.face - 0.5) + 0.75 * s.chip);
    const double seam = cut(gap, width) * open;
    const double lip = cut(gap - width, width) * open;
    const double fork = s.x * forks_ - lean + 1.54 * s.grain - 0.83 * bend + ragged;
    const double exposure = (net_ ? 0.8 : 0.54) - 1.23 * (s.face - 0.5) + 0.62 * s.chip;
    const double branch = cut(ridge(fork), 0.41) * clamp01(exposure);
    const double cross = noise_.noise(s.x, s.y + 0.016 * bend, columns_, 32) + 0.097 * s.grit + 0.09 * splinter;
    const double check = cut(cross - 0.48, 0.105) * clamp01(0.64 + 1.08 * s.chip - 0.63 * s.grain);
    const double split = (std::max)({seam, (net_ ? 0.97 : 0.63) * branch, checks_ * check});
    const double splinters = cut(splinter + 0.19 * s.grit, 0.127) * clamp01(0.5 + s.grain + s.chip);
    const double channel = clamp01(split + 0.2 * splinters);
    const double lift = 0.18 * lip + 0.23 * splinter + 0.19 * bend + 0.17 * rough_ * s.chip;
    s.edge = gap;
    s.groove = channel;
    s.relief = s.scar + depth_ * (lift + 0.18 * (s.face - 0.5) - 0.64 * channel);
    s.stain = 0.17 * s.grain + 0.12 * s.drift + 0.12 * splinter;
    s.fleck = check * checks_;
}

} // namespace Vegetation::Ptt
