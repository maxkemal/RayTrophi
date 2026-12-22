// Ported from ProcThreeTree src/{bark,bark-patterns}.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttBark.h"
#include "Vegetation/PttMath.h"
#include "TreeProfiles.h"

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
    const auto& type = recipe.barkType;
    diamond_ = type == "diamond";
    cork_ = type == "cork";
    shaggy_ = type == "shaggy";
    // designer.js coarse controls mesh displacement independently from texture relief.
    coarse_ = plate || diamond_ || cork_ || shaggy_ || type == "furrowed" ||
              type == "block" || type == "reticulate" || type == "scaly" || type == "fibrous";
    net_ = recipe.barkType == "reticulate";
    faceAcross_ = period(plate ? 11.0 : 24.0);
    faceAlong_ = period(plate ? 12.0 : 5.0);
    columns_ = boundedPeriod(plate ? 14.0 : net_ ? 16.0 : 18.0);
    forks_ = boundedPeriod(net_ ? 23.0 : 32.0);
    length_ = boundedPeriod(plate ? 7.0 : net_ ? 6.0 : 5.0);
    if (plate && treeProfile(recipe.species).aleppoPlates) {
        // bark-patterns.js selects the species fracture profile before the bark family.
        columns_ = boundedPeriod(11.0);
        forks_ = boundedPeriod(28.0);
        length_ = boundedPeriod(5.0);
        width_ = 0.20;
        checks_ = 0.66;
        rough_ = 1.05;
    } else if (plate) {
        checks_ = 0.88;
        rough_ = 1.22;
    } else if (diamond_ || cork_ || shaggy_) {
        columns_ = boundedPeriod(shaggy_ ? 17 : 13);
        length_ = boundedPeriod(shaggy_ ? 3 : 5);
        forks_ = boundedPeriod(shaggy_ ? 34 : diamond_ ? 16 : 32);
        width_ = shaggy_ ? 0.19 : 0.29;
        checks_ = cork_ ? 0.64 : 0.24;
        rough_ = cork_ ? 1.8 : 0.83;
    } else if (type == "fine" || type == "mottled") {
        finish_ = type == "fine" ? Finish::Fine : Finish::Mottled;
    } else if (type == "scroll") {
        finish_ = Finish::Scroll;
        columns_ = boundedPeriod(6);
        length_ = boundedPeriod(14);
    } else if (type == "fibrous") {
        finish_ = Finish::Fibrous;
        columns_ = boundedPeriod(31);
        length_ = boundedPeriod(3);
        wrinkleAcross_ = boundedPeriod(64);
        wrinkleAlong_ = boundedPeriod(9);
    } else if (type == "satin" && recipe.species == "Tibetan Cherry") {
        finish_ = Finish::Cherry;
        columns_ = boundedPeriod(8);
        length_ = boundedPeriod(73);
        wrinkleAcross_ = boundedPeriod(3);
        wrinkleAlong_ = boundedPeriod(31);
    } else if (type == "satin" || type == "lenticel") {
        finish_ = type == "satin" ? Finish::Satin : Finish::Lenticel;
        columns_ = boundedPeriod(type == "satin" ? 10 : 24);
        length_ = boundedPeriod(90);
        forks_ = boundedPeriod(148);
        wrinkleAlong_ = boundedPeriod(92);
    } else if (recipe.barkType == "paper") {
        paper_ = recipe.species == "Silver Birch" ? Paper::Silver
            : recipe.species == "River Birch" ? Paper::River
            : recipe.species == "Paper Birch" ? Paper::White : Paper::Generic;
        columns_ = boundedPeriod(17);
        length_ = boundedPeriod(134);
        wrinkleAcross_ = boundedPeriod(paper_ == Paper::River ? 11 : 6);
        wrinkleAlong_ = boundedPeriod(15);
    } else if (recipe.barkType == "scaly") {
        scaly_ = true;
        columns_ = boundedPeriod(24);
        length_ = boundedPeriod(22);
        wrinkleAcross_ = boundedPeriod(39);
        wrinkleAlong_ = boundedPeriod(51);
    } else if (recipe.barkType == "smooth") {
        fluted_ = recipe.species == "American Beech" || recipe.species == "Sacred Fig";
        wrinkleAcross_ = boundedPeriod(13);
        wrinkleAlong_ = boundedPeriod(85);
        smoothSkin_ = true;
        columns_ = boundedPeriod(fluted_ ? 8 : 24);
        length_ = boundedPeriod(fluted_ ? 3 : 90);
        forks_ = boundedPeriod(fluted_ ? 16 : 148);
    } else if (recipe.barkType == "block") {
        block_ = true;
        columns_ = boundedPeriod(10);
        length_ = boundedPeriod(7);
        forks_ = boundedPeriod(23);
        checks_ = 0.91;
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
    if (finish_ != Finish::None) {
        finish(s, u, v);
    } else if (paper_ == Paper::Generic) {
        // No generic paper sculpt. The texture pass paints the peeling sheets.
        s.relief = s.scar;
    } else if (nativePaper()) {
        const bool river = paper_ == Paper::River;
        const bool silver = paper_ == Paper::Silver;
        const double yy = v + 0.016 * drift + 0.006 * grain + 0.0018 * grit;
        const double pore = noise_.noise(u, yy, columns_, length_);
        const double dash = clamp01((pore + 0.078 * chip - 0.735) * 9);
        const double sheet = noise_.noise(x, yy + (river ? 0.039 : 0.013) * chip,
                                          wrinkleAcross_, wrinkleAlong_)
            + (river ? 0.33 : 0.122) * chip + 0.096 * grit;
        const double tear = river ? 0.55 : silver ? 0.73 : 0.775;
        const double peeled = clamp01((sheet - tear) * 18);
        const double edge = cut(sheet - tear, 0.053);
        const double lip = cut(sheet - tear + 0.07, 0.086);
        const double dark = silver ? 0.51 : 0.19;
        double lift = 0.047 * cut(pore - 0.71, 0.09) + 0.025 * chip;
        lift += (river ? 0.22 : 0.11) * lip - 0.067 * peeled;
        s.groove = 0.39 * dash + (river ? 0.62 : 0.3) * edge + dark * 0.53 * peeled;
        s.stain = -dark * peeled - 0.3 * dash + 0.1 * lip - 0.047 + 0.12 * (sheet - 0.5);
        s.fleck = peeled;
        s.relief = s.scar + depth_ * (lift - 0.56 * s.groove + 0.1 * (s.face - 0.5));
    } else if (fluted_) {
        const double flutes = noise_.noise(x, y, columns_, length_);
        const double wrinkle = noise_.noise(u, v + 0.012 * drift + 0.004 * grain,
                                            wrinkleAcross_, wrinkleAlong_);
        const double fold = cut(flutes - 0.23, 0.22);
        const double line = clamp01((wrinkle + 0.065 * grit - 0.76) * 7);
        const double mottling = noise_.noise(x, y, wrinkleAcross_, forks_);
        const double lift = 0.14 * (flutes - 0.5) + 0.039 * wrinkle;
        s.groove = 0.18 * line + 0.104 * fold;
        s.stain = 0.24 * (flutes - 0.5) + 0.153 * (mottling - 0.5) - 0.117 * line;
        s.relief = s.scar + depth_ * (lift - 0.56 * s.groove + 0.1 * (s.face - 0.5));
    } else {
        fractures(s);
    }
    return s;
}

void BarkField::finish(BarkSample& s, double u, double v) const {
    double lift = 0;
    if (finish_ == Finish::Fine || finish_ == Finish::Mottled) {
        // These two families are painted in bark.js, after the texel noise is known.
        s.relief = s.scar;
        return;
    }
    if (finish_ == Finish::Scroll) {
        const double terrace = 3 * (noise_.noise(s.x, s.y, columns_, length_) +
                                    0.18 * s.chip + 0.07 * s.grit);
        const double layer = clamp01((std::floor(terrace) + 0.5) / 4);
        s.groove = 0.54 * cut(ridge(terrace), 0.37);
        lift = 0.3 * layer + 0.12 * cut(ridge(terrace) - 0.27, 0.2);
        s.stain = (layer - 0.45) * 1.12;
        s.fleck = 1 - layer;
    } else if (finish_ == Finish::Fibrous) {
        const double seam = noise_.cells(s.x, s.y, columns_, length_);
        const double fibres = noise_.noise(s.x + 0.002 * s.grit, s.y,
                                           wrinkleAcross_, wrinkleAlong_);
        lift = 0.29 * (fibres - 0.5) + 0.09 * s.face;
        s.groove = clamp01(0.35 * cut(seam, 0.2) + 0.37 * cut(fibres - 0.53, 0.24));
        s.stain = 0.14 * s.face;
    } else if (finish_ == Finish::Cherry) {
        const double y = v + 0.016 * s.drift + 0.006 * s.grain + 0.002 * s.grit;
        const double mark = noise_.noise(u, y, columns_, length_);
        const double dash = clamp01((mark + 0.039 * s.grit - 0.703) * 9);
        const double lip = cut(mark - 0.694, 0.091);
        const double stripe = noise_.noise(u, y, wrinkleAcross_, wrinkleAlong_);
        s.groove = 0.38 * dash;
        lift = 0.13 * lip + 0.12 * (stripe - 0.5) + 0.06 * s.grain;
        s.stain = 0.55 * (stripe - 0.5) + lip * 0.4 - 0.26 * dash;
        s.fleck = lip;
    } else {
        const bool satin = finish_ == Finish::Satin;
        const double y = s.y - 0.048 * s.grain - 0.012 * s.chip + 0.01 * s.drift;
        const double lines = noise_.noise(s.x, y, columns_, length_);
        const double pore = clamp01((lines + 0.08 * s.grit - 0.7) * 8);
        const double strength = satin ? 0.68 : 1.0;
        lift = strength * (0.1 * cut(lines - 0.7, 0.092) +
                           0.071 * noise_.noise(s.x, y, 6, forks_)) + 0.065 * s.grain;
        s.groove = pore * 0.46 * strength;
        s.stain = satin ? 0.23 * noise_.noise(s.x, y, 3, wrinkleAlong_) - 0.18 * pore
                        : 0.12 * s.drift - 0.22 * pore;
    }
    s.relief = s.scar + depth_ * (lift - 0.56 * s.groove + 0.1 * (s.face - 0.5));
}

void BarkField::fractures(BarkSample& s) const {
    if (scaly_) {
        // Native spruce scales overlap. The generic scaly pattern is a different field.
        const double layer = noise_.noise(s.x, s.y, columns_, length_);
        const double flake = noise_.noise(s.x, s.y, wrinkleAcross_, wrinkleAlong_) - 0.5;
        const double margin = layer + 0.32 * flake + 0.16 * s.chip + 0.06 * s.grit - 0.49;
        const double worn = clamp01(0.47 + 1.46 * s.grain + 1.27 * flake + 0.84 * s.chip);
        s.groove = 0.73 * cut(margin, 0.11) * worn + 0.21 * cut(flake, 0.1);
        const double lift = 0.23 * cut(margin - 0.14, 0.16) * worn + 0.34 * flake;
        s.stain = 0.17 * s.grain + 0.24 * s.chip + 0.23 * flake + 0.16 * (s.face - 0.5);
        s.relief = s.scar + depth_ * (lift - 0.56 * s.groove + 0.1 * (s.face - 0.5));
        return;
    }
    if (smoothSkin_) {
        const double yy = s.y - 0.048 * s.grain - 0.012 * s.chip + 0.01 * s.drift;
        const double lines = noise_.noise(s.x, yy, columns_, length_);
        const double pore = clamp01((lines + 0.08 * s.grit - 0.7) * 8);
        const double rim = cut(lines - 0.7, 0.092);
        const double lift = 0.17 * (0.1 * rim + 0.071 * noise_.noise(s.x, yy, 6, forks_))
                          + 0.065 * s.grain;
        s.groove = pore * 0.46 * 0.17;
        s.stain = 0.12 * s.drift - 0.22 * pore * 0.17;
        s.relief = s.scar + depth_ * (lift - 0.56 * s.groove + 0.1 * (s.face - 0.5));
        return;
    }
    const double splinter = noise_.noise(s.x, s.y, 83, 14) - 0.5;
    const double ragged = rough_ * (0.15 * s.chip + 0.078 * s.grit + 0.16 * splinter);
    const double bend = noise_.noise(s.x, s.y, columns_, length_) - 0.5;
    const double lean = diamond_ ? 3.0 * s.y : net_ ? 2.0 * s.y : 0.0;
    const double axis = s.x * columns_ + 0.94 * bend + ragged + lean + 0.33 * s.grain;
    const double gap = std::fabs(axis - jsRound(axis));
    const double width = width_ * (1.13 + 0.78 * s.grain + 0.52 * s.chip + 0.6 * splinter);
    const double open = clamp01(0.78 + 1.55 * (s.face - 0.5) + 0.75 * s.chip);
    const double seam = cut(gap, width) * open;
    const double lip = cut(gap - width, width) * open;
    const double fork = s.x * forks_ - lean + 1.54 * s.grain - 0.83 * bend + ragged;
    const double exposure = (diamond_ || net_ ? 0.8 : 0.54) - 1.23 * (s.face - 0.5) + 0.62 * s.chip;
    const double branch = cut(ridge(fork), diamond_ ? 0.53 : 0.41) * clamp01(exposure);
    const double cross = noise_.noise(s.x, s.y + 0.016 * bend, columns_, block_ ? 19 : 32)
                       + 0.097 * s.grit + 0.09 * splinter;
    const double check = cut(cross - 0.48, block_ ? 0.15 : 0.105)
                       * clamp01((block_ ? 0.82 : 0.64) + 1.08 * s.chip - 0.63 * s.grain);
    const double split = (std::max)({seam, (diamond_ || net_ ? 0.97 : 0.63) * branch, checks_ * check});
    const double splinters = cut(splinter + 0.19 * s.grit, 0.127) * clamp01(0.5 + s.grain + s.chip);
    const double channel = clamp01(split + (cork_ ? 0.42 : 0.2) * splinters);
    const double lift = (shaggy_ ? 0.43 : 0.18) * lip + 0.23 * splinter +
                        0.19 * bend + 0.17 * rough_ * s.chip;
    s.edge = gap;
    s.groove = channel;
    s.relief = s.scar + depth_ * (lift + 0.18 * (s.face - 0.5) - 0.64 * channel);
    s.stain = 0.17 * s.grain + 0.12 * s.drift + 0.12 * splinter
            + (block_ ? 0.23 * (cross - 0.5) : 0.0);
    s.fleck = shaggy_ ? lip : check * checks_;
}

} // namespace Vegetation::Ptt
