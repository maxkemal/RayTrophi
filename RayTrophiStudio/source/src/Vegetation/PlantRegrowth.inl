// Adapted from ProcThreeTree src/grow.js 2bb8c3a, MIT.
// Copyright (c) 2026 SamG-Coder and contributors. See assets/licenses/procthreetree.
void Grower::regrow(int trunk, int index, double u, double angle, double cut) {
    const bool stool = cut < 0.6;
    const double age = 1.0 - std::exp(-p_.regrowthYears * (stool ? 0.26 : 0.21));
    const double length = (std::min)(p_.height * (stool ? 0.87 : 0.62) * age,
                                     p_.regrowthYears * 1.32);
    const double attach = 0.91 + 0.08 * u;
    const std::string id = "t/cut" + std::to_string(index);
    const Vec3 socket = radial(angle).multiplyScalar(p_.radius * (stool ? 1.3 : 0.84))
                                    .addScaledVector(kUp, p_.radius * 0.28);
    const int foot = limb(LimbKind::Branch, trunk, attach, id, at(trunk, attach), socket,
                          p_.radius * 0.32, 4, 8, 0);
    const auto base = at(foot, 1);
    const double radius = (std::min)(p_.radius * 0.23, length * 0.014);
    const Vec3 rise = radial(angle).multiplyScalar(length * (0.09 + u * (stool ? 0.39 : 0.25)))
                                   .addScaledVector(kUp, length * (0.72 + 0.31 * (*rng_)()));
    const int shoot = limb(LimbKind::Fork, foot, 1, id + "/f0", base, rise,
                           radius, 10, 7, 0.025);
    out_.shoots.push_back({shoot, base, 1, false, 0, 0.85, 0.42});
    const int buds = int(std::ceil(3 + age * (stool ? 11 : 17)));
    for (int k = 0; k < buds; ++k) {
        const double t = 0.22 + 0.76 * k / buds;
        Vec3 delta = radial(angle + k * 2.4).multiplyScalar(
            length * (0.08 + 0.16 * (*rng_)()) * (1 - 0.58 * t));
        delta.y = length * (0.07 + 0.12 * (*rng_)());
        const int twig = limb(LimbKind::Shoot, shoot, t, id + "/f0/s" + std::to_string(k),
                              at(shoot, t), delta, radius * 0.28, 4, 4, 0);
        out_.shoots.push_back({twig, base, 1, false, 0, 1.45});
    }
}
