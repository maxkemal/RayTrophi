#pragma once
// ProcThreeTree spruce.js, commit 3f0e5cf. MIT, Copyright (c) 2026 SamG-Coder
// and contributors. See assets/licenses/procthreetree.
#include "TreeProfiles.h"
#include "Vegetation/PttFoliage.h"
#include "Vegetation/PttRandom.h"
#include <algorithm>
#include <cmath>

namespace Vegetation::Ptt {

// Each atlas tile has an independent stream. Changing resolution must not move needles.
template<class Tile>
void growSpruceTile(Tile& out, const Recipe& p, const LeafProfile& leaf,
                    const SpruceShootProfile& kind, int tile) {
    using std::sin;
    using std::cos;
    const int pairs = static_cast<int>(p.leafPairs.value_or(kind.pairs));
    const int cluster = static_cast<int>(p.needleBundle.value_or(kind.tuft));
    const double rise = p.needleRise.value_or(kind.rise);
    const double length = out.length = kind.length;
    const double span = out.span = length * leaf.width * kind.aspect;
    Random random(p.seed + 7381.0 + 7607.0 * tile);
    const auto jitter = [&] { return random() * 2 - 1; };
    const bool shortNeedles = kind.maxMm <= 8;
    const double frequency = shortNeedles ? 0.95
        : std::clamp(0.54 * length / (kind.maxMm / 1000) / 32, 0.21, 0.64);
    const int count = std::clamp(int(jsRound(pairs * (frequency + 0.15 * random()))), 5, 19);
    const double reach = (std::min)(0.23 * length, kind.maxMm / 1000);
    const double leader = length * 0.955 - reach;
    const double lean = span * (jitter() * 0.19 + leaf.bend);
    const double curve = span * (0.065 + random() * 0.14) * (tile % 2 ? 1 : -1);
    const auto twig = [&](const Vec3& a, const Vec3& b, int order, double fresh, bool terminal) {
        Vec3 dir = Vec3(b).sub(a);
        const double size = dir.length();
        dir.normalize();
        const Vec3 side = Vec3(dir).cross({0, 0, 1}).normalize();
        const Vec3 face = Vec3(side).cross(dir);
        const double radius = order == 0 ? 0.0032 - 0.0019 * fresh : order == 1 ? 0.0017 : 0.001;
        out.stems.push_back({a, b, radius, 0.38});
        if (terminal) {
            const double bud = order == 2 ? 0.0014 : 0.0021;
            out.buds.push_back({b, Vec3(b).addScaledVector(dir, 2.2 * bud), bud, 0.74});
        }
        const double density = (1 + pairs * 0.02) * (order == 0 ? 0.54 : 1);
        const double spacing = (shortNeedles ? 0.001 : 0.00145) * cluster;
        const int sites = (std::max)(2, int(jsRound(size * density / spacing)));
        const double phase = random() * 6.28;
        for (int i = 0; i < sites; ++i) {
            const double t = (i + 0.5 + 0.29 * jitter()) / sites;
            const Vec3 base = Vec3(a).addScaledVector(dir, size * t);
            for (int k = 0; k < cluster; ++k) {
                const double turn = phase + i * 2.39996 + 0.27 * jitter() + k * 6.283 / cluster;
                const double slope = std::clamp(rise * 1.46 + 0.26 * jitter()
                    + 0.52 * std::pow(t, 5), 0.04, 1.28);
                Vec3 axis = Vec3(side).multiplyScalar(cos(turn));
                axis.addScaledVector(face, sin(turn) * kind.depth).normalize();
                axis.multiplyScalar(cos(slope)).addScaledVector(dir, sin(slope));
                const double mm = kind.minMm + (kind.maxMm - kind.minMm)
                    * (0.15 + 0.7 * random() + 0.15 * sin(3.14 * t));
                const Vec3 tip = Vec3(base).addScaledVector(axis, mm * 0.001);
                const double light = 0.05 + 0.37 * fresh + 0.18 * t + 0.34 * jitter() + axis.z * 0.24;
                out.needles.push_back({base, tip, 0.00083, light});
            }
        }
    };

    Vec3 prev{};
    for (int i = 0; i <= count; ++i) {
        const double f = i == count ? 1 : 0.065 + 0.81 * (i + 0.39 + jitter() * 0.32) / count;
        const Vec3 origin{lean * f + curve * sin(3.14 * f), leader * f, span * 0.14 * f * f};
        twig(prev, origin, 0, f, i == count);
        prev = origin;
        if (i == count) {
            break;
        }
        const double sign = (i + tile) % 2 ? 1 : -1;
        const double wide = (span * 0.91 - sign * origin.x) * (1 - 0.68 * f * f);
        const double dx = sign * (std::max)(span * 0.1, wide - reach * 0.74) * (0.62 + 0.38 * random());
        const double dy = (std::min)(leader * (1 - f) * 0.85, span * (kind.sweep + 0.31 + 0.62 * random()));
        const double dz = span * (0.44 * jitter() + 0.13);
        const Vec3 end = Vec3(origin).add({dx, dy, dz});
        const int forks = (kind.maxMm < 18 ? 2 : 1) + int(random() * (kind.maxMm >= 24 ? 2 : 3));
        Vec3 last = origin;
        for (int j = 0; j <= forks; ++j) {
            const double u = j == forks ? 1 : (j + 0.6 + 0.22 * jitter()) / (forks + 0.5);
            Vec3 knot = Vec3(origin).lerp(end, u);
            knot.x += sin(u * kPi) * dx * 0.12;
            knot.y -= sin(u * kPi) * dy * 0.13;
            twig(last, knot, 1, u * 0.7 + f * 0.3, j == forks);
            last = knot;
            if (j == forks) {
                break;
            }
            const double side = j % 2 ? 1 : -1;
            Vec3 branch{dx * 0.24 - side * sign * dy * 0.32,
                        dy * 0.28 + side * sign * dx * 0.38, span * 0.32 * jitter()};
            branch.multiplyScalar(0.36 + 0.61 * random()).add(knot);
            const double limit = std::clamp(span * 0.96 - reach, span * 0.4, span * 0.84);
            branch.x = std::clamp(branch.x, -limit, limit);
            branch.y = (std::min)(leader, branch.y);
            twig(knot, branch, 2, 0.65 + 0.35 * f, true);
        }
    }
    constexpr size_t limit = 12000;
    if (out.needles.size() > limit) {
        for (size_t i = 0; i < limit; ++i) {
            out.needles[i] = out.needles[i * out.needles.size() / limit];
        }
        out.needles.resize(limit);
    }
}

} // namespace Vegetation::Ptt
