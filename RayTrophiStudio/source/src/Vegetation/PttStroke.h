#pragma once

// Adapted from ProcThreeTree v2.20.0 branch-growth.js (MIT, SamG-Coder and
// contributors, see assets/licenses/procthreetree). Included inside Grower's namespace.
double Grower::socketRadius(const GrowthLimb& host, double t) const {
    // Interpolate the actual two wood rows, particularly important on low LOD tips.
    const int segments = woodSegments(p_, host);
    const auto row = [&](int i) {
        const double u = double(i) / segments;
        if (!host.level) {
            return host.radius * (0.027 + 0.973 * std::pow(1 - u, profile_.trunkTaper));
        }
        const double tip = host.tip >= 0 ? host.tip : clamp(p_.tipRadius, 0.01, 0.5);
        return taperRadius(host.radius, u, host.level, tip);
    };
    const double x = t * segments;
    const int i = (std::min)(int(x), segments - 1);
    return row(i) + (row(i + 1) - row(i)) * (x - i);
}

void Grower::sprout(int index, double length, const BranchSpline& guide) {
    const auto& brush = *guide.brush;
    const auto seed = toUint32(p_.seed) ^ (uint32_t(guide.id + 13) * 104729u) ^
                      (uint32_t(brush.variation + 37) * 2654435761u);
    Random wood(seed);
    Random random(seed + 1123.0);
    auto* saved = rng_;
    rng_ = &wood;
    const auto name = out_.limbs[index].id;
    const double radius = out_.limbs[index].radius;
    const auto leaves = [&](int id, double scale, double first, int stream) {
        if (brush.foliage > 0) {
            out_.shoots.push_back({id, at(id, 0.5), 1.06, true, seed + 893.0 + stream * 7919.0,
                                   brush.foliage * scale, first});
        }
    };
    const auto normal = [](const Vec3& axis, double angle) {
        const Vec3 up = std::abs(axis.y) > 0.93 ? Vec3{0, 0, 1} : kUp;
        return Vec3(axis).cross(up).normalize().applyAxisAngle(axis, angle);
    };
    const double phase = random() * (2 * kPi);
    for (int i = 0; i < brush.shoots; ++i) {
        const double u = (i + 0.5 + (random() - 0.5) * 0.48) / brush.shoots;
        const double t = 0.19 + u * 0.79;
        const Vec3 base = at(index, t);
        const auto f = at(index, (std::min)(1.0, t + 0.03)).sub(at(index, t - 0.03)).normalize();
        Vec3 dir = normal(f, phase + i * 2.39996 + (random() - 0.5) * 0.55);
        const double reach = brush.reach * length * 0.33 * (0.8 + random() * 0.37) *
                             std::sqrt(1 - 0.78 * u);
        dir.multiplyScalar(0.86).addScaledVector(f, 0.64 + 0.4 * u)
            .addScaledVector(kUp, 0.32 + random() * 0.19 - p_.droop * 0.64)
            .normalize().multiplyScalar(reach);
        dir.y = (std::max)(-0.88 * base.y, dir.y);
        const double size = (std::min)(radius * 0.32 * (1 - 0.74 * u),
                                       0.59 * socketRadius(out_.limbs[index], t));
        const auto id = name + "/f" + std::to_string(i);
        const int side = limb(LimbKind::Fork, index, t, id, base, dir, size, 6, 5, 0.12);
        out_.limbs[side].tip = 0.1;
        const int count = std::clamp(int(jsRound(reach / p_.height * 37)), 1, 5);
        dir.normalize();
        for (int k = 0; k < count; ++k) {
            const double q = 0.21 + 0.79 * (k + 0.81) / count;
            const Vec3 start = at(side, q);
            Vec3 step = normal(dir, phase + 2.4 * k + i);
            step.addScaledVector(dir, 0.74 + random() * 0.59)
                .addScaledVector(kUp, 0.36 - p_.droop).normalize();
            step.multiplyScalar(reach * (0.29 + random() * 0.31));
            step.y = (std::max)(-0.85 * start.y, step.y);
            const double width = (std::min)(size * 0.31 * (1 - 0.5 * q),
                                            0.59 * socketRadius(out_.limbs[side], q));
            const int twig = limb(LimbKind::Shoot, side, q, id + "/s" + std::to_string(k),
                                  start, step, width, 5, 5, 0.08);
            out_.limbs[twig].tip = 0.12;
            leaves(twig, 1.1, 0, 2 + i * 8 + k);
        }
        leaves(side, 0.91, 0.24, 1 + i * 8);
    }
    leaves(index, 1, brush.shoots ? 0.68 : 0, 0);
    rng_ = saved;
    out_.streams.push_back({double(seed), wood.draws()});
}


std::vector<Vec3> spacedStroke(const std::vector<Vec3>& controls, double height,
                               bool smooth, double& length) {
    // three.js getSpacedPoints uses 200 arc divisions, then evaluates the
    // curve at the interpolated parameter rather than joining lookup points.
    const auto path = smooth ? catmullRomPoints(controls, 200) : controls;
    std::vector<double> arc{0};
    for (size_t i = 1; i < path.size(); ++i) {
        arc.push_back(arc.back() + path[i - 1].distanceTo(path[i]));
    }
    length = arc.back();
    const int steps = std::clamp(int(jsRound(length / height * 44 + controls.size() * 0.6)), 8, 44);
    std::vector<Vec3> spaced{path.front()};
    size_t i = 1;
    for (int j = 1; j <= steps; ++j) {
        const double d = length * j / steps;
        while (i + 1 < arc.size() && arc[i] < d) {
            ++i;
        }
        const double span = arc[i] - arc[i - 1];
        const double u = span > 0 ? (d - arc[i - 1]) / span : 0;
        auto p = smooth ? catmullRomAt(controls, (double(i - 1) + u) / (path.size() - 1)) :
                          Vec3(path[i - 1]).lerp(path[i], u);
        p.y = (std::max)(0.0001 * height, p.y);
        spaced.push_back(p);
    }
    return spaced;
}
