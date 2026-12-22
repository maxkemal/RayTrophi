#pragma once

// ProcThreeTree 3f0e5cf, src/plants/australian-trees.js and src/grow.js.
// MIT, SamG-Coder and contributors. See assets/licenses/procthreetree.
#include "Vegetation/PttGrow.h"
#include "Vegetation/PttGrowShared.h"

namespace Vegetation::Ptt::Australian {
struct Form {
    std::string_view species;
    int arms;
    double height, reach, drop, bend;
    bool basal, fill;
};

inline const Form* profile(const Recipe& p) {
    static constexpr Form forms[] = {
#include "PttAustralianForms.inl"
    };
    if (p.cutHeight <= 0) {
        for (const auto& form : forms) {
            if (form.species == p.species) {
                return &form;
            }
        }
    }
    return nullptr;
}

inline double boleRadius(const Form& form, double start, double t) {
    const double split = (std::min)(0.9, start / form.height);
    const double crown = (std::max)(0.0, (t - split) / (1 - split));
    return (0.99 - 0.26 * t) * (1 - 0.965 * std::pow(crown, 0.87));
}

struct Leader {
    int limb;
    double angle;
    double radius;
};

struct Bough {
    int parent;
    double attach, direction, reach, rise, edge, radius;
};

// Keep limb generation interleaved with crown draws on the main stream.
struct Scaffold {
    Leader leaders[6]{};
    int size = 0;
    double split = 0;
    double span = 0;

    template<class Draw, class Sample, class Append>
    void grow(const Form& form, const Recipe& p, int trunk, double spread,
              Draw draw, Sample at, Append append) {
        span = spread * p.height;
        split = (std::min)(0.85, p.start / form.height);
        const double phase = draw() * kPi;
        leaders[size++] = {trunk, phase, 0.39};
        const int arms = (std::min)(form.arms, int(p.branches) - 1);
        for (int k = 0; k < arms; ++k) {
            const double rank = double(k) / arms;
            const double angle = phase + k * 2 * kPi / arms +
                                 draw() * (0.22 + 0.24 * p.irregularity);
            const double t = form.basal ? 0.012 + 0.041 * rank : split + (1 - split) * rank * 0.64;
            const auto base = at(trunk, t);
            const double reach = span * form.reach * (1.09 - 0.29 * rank + draw() * 0.19);
            Vec3 delta = radial(angle).multiplyScalar(reach);
            const double top = form.height - form.drop * (1.14 - 0.87 * rank + 0.38 * draw());
            delta.y = (std::max)(0.052 * p.height, p.height * top - base.y);
            delta.x += p.lean * delta.y;
            const double radius = form.basal ? 0.67 + 0.14 * draw()
                                             : 0.58 - 0.29 * rank + 0.053 * draw();
            const int path = append(k, t, base, delta, p.radius * radius);
            leaders[size++] = {path, angle, radius * 0.55};
        }
    }

    template<class Draw, class Sample>
    Bough branch(const Form& form, const Recipe& p, int i, double azimuth,
                 Draw draw, Sample at) const {
        const int slot = i % size;
        const auto& leader = leaders[slot];
        const int count = (int(p.branches) - slot + size - 1) / size;
        const int order = i / size;
        const double u = (order + 0.53 + 0.18 * draw()) / count;
        const double start = slot ? (form.fill ? 0.22 : 0.38) : split + 0.34 * (1 - split);
        const double t = order == count - 1 ? 0.987 : start + (1 - start) * u;
        const auto base = at(leader.limb, t);
        const int sign = (order + slot) % 2 ? 1 : -1;
        const double a = slot ? leader.angle + sign * (1.42 - u + 0.42 * draw()) : azimuth;
        const double reach = span * (slot ? 0.46 : 0.36) *
                             (1.25 - 0.45 * u + draw() * (0.16 + 0.21 * p.irregularity));
        const double x = base.x - p.lean * base.y + 0.77 * reach * std::cos(a);
        const double z = base.z + 0.77 * reach * std::sin(a);
        const double edge = span > 0 ? (std::min)(1.0, jsHypot(x, z) / span) : 1.0;
        const double fall = form.fill ? 0.45 : form.basal ? 0.32 : 0.29;
        const double target = 0.93 - (1 - p.start) * (fall * (edge * edge) + 0.215 * (1 - u));
        const double top = target + draw() * (form.fill ? 0.068 : 0.108);
        const double rise = (p.height * top - base.y) * (0.46 + 0.84 * p.lift) *
                            (slot ? 0.66 + 0.27 * u : 1);
        return {leader.limb, t, a, reach, rise, edge, leader.radius * (1.26 - 0.74 * t)};
    }
};
} // namespace Vegetation::Ptt::Australian
