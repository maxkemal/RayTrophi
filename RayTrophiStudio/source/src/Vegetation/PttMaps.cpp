// Ported from ProcThreeTree src/{maps,bark,leaf-design,autumn,pine,conifer}.js,
// commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.
// Balanced native foliage without custom flowers or fruit.

#include "Vegetation/PttBark.h"
#include "TreeProfiles.h"
#include "PttCompound.h"
#include "PttSpruce.h"
#include "Vegetation/PttColor.h"
#include "Vegetation/PttFoliage.h"
#include "Vegetation/PttNoise.h"
#include "Vegetation/PttRandom.h"

#include <algorithm>
#include <limits>
#include <string_view>

namespace Vegetation::Ptt {
namespace {

using std::exp;
using std::fabs;
using std::pow;
using std::sin;

double sat(double x) { return clamp(x, 0.0, 1.0); }
double mix(double a, double b, double k) { return a + (b - a) * k; }
double smooth(double x) {
    x = sat(x);
    return x * x * (3.0 - 2.0 * x);
}

std::array<double, 3> srgbTint(const std::string& hex) {
    const Color c = colorFromHex(hex).convertLinearToSRGB();
    return {c.r, c.g, c.b};
}

struct Canvas {
    int n;
    uint8_t* albedo;
    uint8_t* orm;
    std::vector<float> height; // Float32Array upstream
    const std::atomic<bool>* cancel;
    bool cancelled() const { return cancel && cancel->load(std::memory_order_relaxed); }
};

void paintBark(const Recipe& p, const NoiseSource& source, Canvas& canvas) {
    const std::array<double, 3> tint = srgbTint(p.bark);
    const BarkField field(source, p);
    const bool paper = p.barkType == "paper";
    const bool river = paper && p.species == "River Birch";
    const bool genericPaper = paper && !field.nativePaper();
    const bool fineGrain = p.barkType == "fine";
    const bool mottled = p.barkType == "mottled";
    const bool cherry = p.barkType == "satin" && p.species == "Tibetan Cherry";
    const bool thin = p.barkType == "smooth" || p.barkType == "satin" ||
                      p.barkType == "lenticel";
    const double fineSkin = thin || field.nativePaper() ? 0.24 : 1.0;
    const double wearMask = thin ? 0.25 : paper ? 0.45 : fineGrain ? 0.6 : 1.0;
    const bool bleachedPlates = treeProfile(p.species).aleppoPlates && p.barkType == "plate";
    const auto noise = [&source](double u, double v, int w, int h) { return source.noise(u, v, w, h); };
    const int n = canvas.n;
    Random random(p.seed);
    size_t i = 0;
    for (int row = 0; row < n; ++row) {
        if (canvas.cancelled()) return;
        for (int col = 0; col < n; ++col, ++i) {
            const double u = (col + 0.5) / n, v = (row + 0.5) / n;
            const BarkSample s = field.sample(u, v);
            const double x = s.x, y = s.y;
            const double dust = random() - 0.5;
            const double fibre = noise(x, y, 98, 18) - 0.5;
            const double thread = noise(x + 0.002 * s.grit, y, 237, 48) - 0.5;
            const double flake = noise(x, y, 86, 93) - 0.5;
            const double pore = noise(x, y, 213, 237) - 0.5;
            const double streak = noise(x, y, 42, 7) - 0.5;
            const double mottling = noise(u, v, 7, 10) - 0.5;

            const double fissure = smooth((s.groove - 0.36) * 2.4);
            const double fibres = (0.21 * fibre + 0.16 * thread + 0.1 * streak) * fineSkin;
            double h = 0.46 + s.relief - s.scar + fibres + 0.07 * pore - 0.12 * fissure;
            double cavity = sat(0.51 * s.groove + 0.39 * fissure + 0.1 * fineSkin * flake);
            double exposed = sat(0.48 * s.groove + 0.72 * s.fleck + 0.11 * s.grain);
            double ash = sat(0.21 + 0.29 * s.grain + 0.27 * s.drift - 0.51 * cavity) * 0.74;
            double value = 0.94 + s.stain + 0.16 * s.grain + 0.11 * s.drift + fibres + 0.11 * flake + 0.12 * s.chip +
                           0.32 * s.relief;
            if (mottled) {
                const double patch = 0.61 * noise(x, y, 7, 5) + 0.29 * s.grain +
                                     0.097 * s.chip + 0.037 * s.grit + 0.02 * pore;
                const double layer = patch * 8;
                const double rim = 1 - smooth(fabs(layer - std::floor(layer + 0.5)) * 7);
                h = 0.41 + 0.062 * std::floor(layer) - 0.105 * rim + 0.062 * fibre;
                exposed = 0.81 * smooth(1.5 - layer * 0.52);
                ash = 0.49 * smooth(layer - 1.8);
                value = 0.61 + 0.15 * std::floor(layer) + 0.11 * rim +
                        0.1 * s.drift + 0.12 * flake;
                cavity = 0.21 * rim;
            } else if (fineGrain) {
                const double line = (1 - smooth(fabs(fibre + 0.05 * thread) * 14)) *
                                    smooth(2 * s.chip + 0.57);
                const double scar = smooth((noise(x, y, 14, 92) + 0.12 * s.grit - 0.77) * 7);
                h = 0.44 + 0.16 * s.grain + 0.19 * streak + 0.09 * fibre +
                    0.09 * thread - 0.17 * line - 0.14 * scar;
                cavity = 0.34 * line + 0.23 * scar;
                ash = 0.31 + 0.43 * s.drift;
                value = 0.97 + 0.36 * s.drift + 0.2 * s.chip + 0.19 * s.grain +
                        0.18 * streak + 0.12 * flake;
                exposed = 0;
            } else if (genericPaper) {
                const double yy = v + 0.022 * s.drift + 0.008 * s.grain + 0.002 * s.grit;
                const double slit = smooth((noise(u + 0.01 * s.chip, yy, 22, 173)
                    + 0.1 * dust + 0.16 * flake - 0.735) * 7);
                const double peel = noise(x, yy, 9, 18) + 0.31 * s.chip + 0.21 * s.grit + 0.14 * pore;
                const double scar = smooth((peel - 0.71) * 11);
                const double crease = noise(u, yy + 0.002 * pore, 7, 89);
                const double strip = smooth((crease + s.chip * 0.24 - 0.72) * 12);
                const double curl = (1 - smooth(fabs(crease - 0.77) * 19))
                    * smooth(0.47 + s.grain + s.chip);
                const double lip = 1 - smooth(fabs(peel - 0.69) * 22);
                h = 0.48 + 0.14 * s.grain - 0.31 * slit - 0.4 * scar + 0.19 * lip
                    + 0.055 * fibre + 0.17 * curl - 0.11 * strip;
                cavity = sat(0.88 * scar + 0.63 * slit + 0.24 * strip);
                exposed = 0.52 * scar + 0.24 * slit + 0.18 * strip;
                ash = 0;
                value = 1.01 + 0.26 * s.drift + 0.13 * s.chip + 0.17 * lip
                    - 0.19 * scar + 0.19 * curl;
            }
            h += s.scar;

            // Short chips follow the grain. Pores break through the dried outer scales.
            const double fleck = noise(x * 2.0, y * 2.0, 223, 177) - 0.5;
            const double hair = noise((x + 0.0016 * pore) * 3.0, y, 227, 109) - 0.5;
            const double fine = 0.41 * fleck + 0.29 * hair + 0.3 * dust;
            const double pit = smooth((pore + 0.63 * fine + 0.22 * s.grit - 0.33) * 10.0);
            const double crack = (1.0 - smooth(fabs(thread + 0.46 * hair + 0.14 * dust) * 10.0)) *
                                 smooth((s.grain + fibre + 0.32) * 2.0);
            const double worn = smooth(0.48 + 0.74 * mottling + 1.1 * s.chip + 0.97 * streak + 0.61 * fine);
            const double scuff = smooth((flake + 0.6 * pore + 0.62 * s.grit + fine * 0.62 - 0.31) * 10.0) * worn;
            const double splinters =
                0.36 * hair + 0.28 * fleck + 0.18 * dust - 0.27 * crack - 0.39 * pit + 0.28 * scuff;
            const double weathered = wearMask * (0.48 + 0.54 * worn) * (1.0 - 0.55 * cavity);
            h += (0.26 * splinters + 0.11 * scuff) * weathered + 0.09 * s.rings;
            value += (splinters + 0.13 * scuff) * weathered + 0.13 * s.rings + 0.17 * s.collar - 0.21 * s.core;
            cavity = sat(cavity + 0.42 * s.wound + 0.34 * s.core + 0.18 * pit * wearMask);
            exposed = sat(exposed + 0.24 * scuff + 0.46 * s.core + 0.19 * s.collar);

            // The current recipe supports mature bark only (juvenile = 0).
            if (bleachedPlates) {
                const double gap = source.cells(x + 0.014 * streak, y + 0.012 * s.grain, 11, 5);
                const double broken = smooth((0.104 + 0.071 * s.chip + 0.087 * s.grit - gap) * 15.0);
                const double skin = smooth(0.68 + 1.9 * mottling + 1.2 * fibre +
                                           0.73 * flake - 1.27 * broken);
                h += (0.12 * skin - 0.22 * broken) * p.grooveDepth;
                cavity = (std::max)(cavity, 0.69 * broken);
                ash += 0.42 * skin;
                exposed += 0.89 * (1.0 - skin);
            }

            // A pale crust around smaller islands of green growth, with raised, broken margins.
            const double island =
                0.61 * noise(u, v, 11, 13) + 0.24 * noise(u, v, 34, 39) + 0.15 * noise(u, v, 71, 85);
            const double border = island + 0.14 * s.grit + 0.11 * fine + 0.05 * pore - (0.83 - p.lichen * 0.39);
            const double spread = (std::min)(1.0, p.lichen * 4.0) * (1.0 - 0.78 * cavity);
            const double colony = smooth(border * 28.0) * spread;
            const double margin = (1.0 - smooth(fabs(border - 0.022) * 29.0)) * spread;
            const double chalk = sat(0.41 + 0.9 * flake + 0.42 * pore + 0.6 * mottling + 0.43 * margin + 0.7 * fine);
            const double texture = 0.115 * s.grit + 0.16 * pore + 0.09 * dust + 0.09 * flake;
            const double faded =
                p.weathering * smooth(0.56 + 1.4 * s.drift + 0.85 * mottling + 0.66 * thread - 0.61 * cavity);
            const double tone = (value + texture + 0.21 * ash + 0.17 * faded) * (1.0 - cavity * 0.58);
            const double warmth = 0.19 * exposed - 0.115 * ash - 0.21 * faded;
            uint8_t* albedo = canvas.albedo + i * 4u;
            for (int c = 0; c < 3; ++c) {
                double base = tint[static_cast<size_t>(c)] * (1.0 + (1.0 - c) * warmth);
                if (cherry) {
                    base *= c == 0 ? 1.0 : c == 1 ? 0.92 + 0.75 * s.fleck
                                                   : 0.89 + 0.93 * s.fleck;
                } else if (river) {
                    base *= c == 0 ? 0.95 - 0.09 * s.fleck
                        : c == 1 ? 1.18 - 0.38 * s.fleck : 1.43 - 0.61 * s.fleck;
                }
                const double lichen = (c == 0 ? 0.28 : c == 1 ? 0.34 : 0.18) + 0.43 * chalk;
                const double crust = (c == 2 ? 0.625 : 0.71) + 0.13 * fine;
                const double colour = tone * base * (1.0 - 0.89 * colony) + 0.89 * colony * (lichen + texture);
                albedo[c] = toUint8Clamped(255.0 * (colour + (crust - colour) * margin * 0.76));
            }
            albedo[3] = 255;
            const double elevation = h + 0.14 * texture + 0.084 * margin + 0.138 * colony;
            canvas.height[i] = static_cast<float>(elevation * p.ridges);
            uint8_t* orm = canvas.orm + i * 4u;
            orm[0] = toUint8Clamped(255.0 * sat(0.99 - 0.39 * cavity + 0.05 * s.grit));
            orm[1] = toUint8Clamped(255.0 * sat(p.roughness + 0.16 * cavity - 0.19 * exposed + 0.13 * ash + texture +
                                                0.12 * fine - 0.12 * colony));
            orm[3] = toUint8Clamped(255.0 * sat(0.23 + 0.61 * elevation));
        }
    }
}

// Compares the height with its surroundings at three scales. Wraps like the texture.
void bakeCavities(Canvas& canvas) {
    const int n = canvas.n, mask = n - 1;
    const int steps[3] = {1, (std::max)(2, n >> 8), (std::max)(4, n >> 6)};
    const auto at = [&](int x, int y) {
        return static_cast<double>(canvas.height[static_cast<size_t>((y & mask) * n + (x & mask))]);
    };
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            const double h = at(x, y);
            double occlusion = 0.0;
            for (const int d : steps) {
                const double around = (at(x - d, y) + at(x + d, y) + at(x, y - d) + at(x, y + d)) * 0.25;
                occlusion += sat(((around - h) * n * 0.013) / d) * 0.22;
            }
            uint8_t& ao = canvas.orm[static_cast<size_t>(y * n + x) * 4u];
            ao = toUint8Clamped(ao * (1.0 - occlusion));
        }
}

double edgeOffset(std::string_view style, double phase, double depth) {
    const double x = phase - std::floor(phase);
    if (style == "serrate") return depth * (x - 0.72);
    if (style == "double") return depth * (0.66 * x + 0.34 * std::fmod(x * 3.0, 1.0) - 0.66);
    if (style == "scalloped") return depth * (sin(x * kPi) - 0.84);
    if (style == "spiny")
        return depth * (pow(fabs(2.0 * x - 1.0), 0.62) - 0.64 + pow(fabs(2.0 * x - 1.0), 14.0) * 0.41);
    if (style == "wavy") return depth * sin(phase * kPi * 2.0);
    return 0.0;
}

// outlineWidth() of a round-lobed oak. The lobes turn towards the apex, offset between the sides.
double oakOutline(const Recipe& p, const LeafProfile& leaf, double f, double x, double side, int variant) {
    const double arch = sin(f * kPi);
    const double phase = (f - 0.12 * x) * leaf.lobes + 0.17 * side + 0.074 * sin(16.0 * f + variant) +
                         0.083 * variant + 0.053 * sin(f * 27.0 + 1.3 * side) +
                         0.036 * side * sin(f * 11.0 + variant);
    const double d = fabs(phase - jsRound(phase)) * 2.0;
    const double wave = pow((std::max)(0.0, 1.0 - d * d), 0.65);
    double outline = pow(arch, 0.43) * (0.73 + 0.32 * f) * (1.0 - leaf.depth + leaf.depth * wave);
    outline *= 1.0 + 0.057 * sin(11.0 * f + side + variant) + 0.038 * sin(23.0 * f + side * 2.0);
    // The first pair of lobes turns back around the short petiole.
    const double ear = (f - 0.055 - 0.012 * side) / 0.062;
    outline = (std::max)(outline, 0.43 * std::sqrt((std::max)(0.0, 1.0 - ear * ear)));
    const double teeth = leaf.teeth != 0.0 ? leaf.teeth : 12.0;
    if (p.margin != "native") outline += edgeOffset(p.margin, f * teeth + 0.19 * side, p.toothDepth);
    outline *= 1.0 + p.taper * (f - 0.5) + side * p.asymmetry * arch;
    if (p.apex > 0.0) outline *= 1.0 - 0.91 * sat(((f - 1.0 + p.apex) * 2.0) / p.apex);
    return (std::min)(0.974, outline);
}

double veinPattern(const Recipe& p, double across, double f, double outline, double ribs, double noise) {
    const double x = fabs(across);
    const double mid = exp((-x * 64.0) / p.veinWidth);
    double q = f - 0.27 * x - 0.11 * x * x + 0.009 * noise;
    if (p.venation == "parallel") q = x * (0.67 + 0.26 * f);
    else if (p.venation == "palmate") q = std::atan2(across, (f - 0.095) * 1.53) / kPi;
    else if (p.venation == "arcuate") q = f - 0.64 * x * x - 0.14 * x;
    else if (p.venation == "forked") {
        const double radius = jsHypot(x, f);
        const double angle = std::atan2(x, f) * ribs;
        const double forks = radius > 0.66 ? 4.0 : radius > 0.31 ? 2.0 : 1.0;
        return 0.8 * exp((-fabs(sin(angle * forks)) * 9.0) / p.veinWidth);
    }
    const double rib = exp((-fabs(q * ribs - jsRound(q * ribs)) * 23.0) / p.veinWidth);
    const double border = p.venation == "marginal" ? exp((-fabs(x - outline * 0.89) * 57.0) / p.veinWidth) : 0.0;
    return mid + 0.72 * rib * (1.0 - 0.6 * x) + 0.81 * border +
           0.137 * exp(-fabs(sin(133.0 * q + 35.0 * x + noise)) * 8.0);
}

// Keep stem, fascicle and bud order separate for depth ties.
struct PineStroke {
    Vec3 a, b;
    double radius, light;
    bool taper = true;
};

struct PineTile {
    double length;
    double span;
    std::vector<PineStroke> stems, needles, buds;

    void grow(const Recipe& p, int tile) {
        const auto profile = leafProfile(p);
        const auto& tree = treeProfile(p.species);
        if (tree.spruce) {
            growSpruceTile(*this, p, profile, *tree.spruce, tile);
            return;
        }
        auto pine = tree.pine;
        pine.pairs = int(p.leafPairs.value_or(pine.pairs));
        pine.tuft = int(p.needleBundle.value_or(pine.tuft));
        pine.rise = p.needleRise.value_or(pine.rise);
        length = pine.length;
        const double needle = pine.needle;
        span = length * profile.width * pine.aspect;
        const double fall = (std::min)(0.27, needle * 0.56 + 0.18 * pine.weep);
        Random random(p.seed + 5197.0 + 31583.0 * tile);
        const auto jitter = [&] { return 2.0 * random() - 1.0; };
        const double tip = length * 0.965 - needle * 1.07;
        const double leanNoise = jitter();
        const double lean = span * (profile.bend + 0.19 * leanNoise);
        const double forkNoise = random();
        const int forks = static_cast<int>(clamp(jsRound(length / (needle * 1.75)), 3.0, 7.0) +
                                           std::floor(forkNoise * 3.0));
        const double phase = random() * kPi * 2.0;
        const auto branch = [&](Vec3 a, Vec3 b, bool leader, double start, double end) {
            const double radius = (std::min)(0.005, length * 0.011) * (leader ? 1.0 - 0.48 * start : 0.57);
            stems.push_back({a, b, radius, 0.38});
            Vec3 dir = Vec3(b).sub(a);
            const double distance = dir.length();
            dir.normalize();
            if (end == 1.0) {
                // Bud endpoints are projected after fitting the stem to the tile.
                buds.push_back({b, dir, radius * 1.38, 0.74});
            }
            const double bare = leader && pine.bent() ? 0.19 : 0.09;
            if (end <= bare) {
                return;
            }
            const Vec3 side = Vec3(dir).cross({0.0, 0.0, 1.0}).normalize();
            const Vec3 front = Vec3(side).cross(dir);
            const double low = (std::max)(0.0, (bare - start) / (end - start));
            const double density = (0.52 + 0.059 * pine.pairs) * (pine.bent() ? 630.0 : 970.0);
            const double sites = (std::max)(1.0, jsRound(distance * (1.0 - low) * density / pine.tuft));
            const double turn = random() * 2.0 * kPi;
            for (int i = 0; i < sites; ++i) {
                const double position = jitter();
                const double t = low + (1.0 - low) * (i + 0.5 + 0.35 * position) / sites;
                const Vec3 base = Vec3(a).lerp(b, t);
                const double age = start + (end - start) * t;
                const double az = turn + i * 2.39996 + 0.21 * jitter();
                const double slopeNoise = jitter();
                const double slope = clamp(pine.rise * 0.92 + 0.31 * age + 0.44 * pow(age, 4.0) +
                                           0.2 * slopeNoise, 0.16, 1.44);
                const double sizeNoise = random();
                const double size = needle * (0.72 + 0.36 * sizeNoise) * (1.0 - 0.13 * pow(age, 7.0));
                const double splay = 0.12 + 0.19 * random();
                for (int k = 0; k < pine.tuft; ++k) {
                    const double angleNoise = jitter();
                    const double angle = ((k + 0.25 * angleNoise) * 2.0 * kPi) / pine.tuft;
                    const double theta = az + std::cos(angle) * splay;
                    const double rise = slope + sin(angle) * splay * 0.69;
                    Vec3 d = Vec3(side).multiplyScalar(std::cos(theta)).addScaledVector(front, sin(theta));
                    d.multiplyScalar(std::cos(rise)).addScaledVector(dir, sin(rise));
                    d.z -= pine.weep * (1.0 - age * 0.63);
                    d.normalize();
                    const double stretch = random();
                    Vec3 point = Vec3(base).addScaledVector(d, size * (0.92 + 0.13 * stretch));
                    point.y = (std::max)(0.018 * length, point.y);
                    const double lightNoise = jitter();
                    const double light = 0.06 + 0.52 * age + 0.24 * d.z + 0.29 * lightNoise +
                                         (leader ? 0.02 : 0.0);
                    if (pine.bent()) {
                        Vec3 mid = Vec3(base).lerp(point, 0.5);
                        mid.addScaledVector(dir, size * fall * (0.55 - age * 0.22));
                        mid.z += size * fall * 0.42;
                        point.z -= size * fall * (0.52 - age * 0.26);
                        needles.push_back({base, mid, 0.00083, light - 0.09, false});
                        needles.push_back({mid, point, 0.00083, light});
                    } else {
                        needles.push_back({base, point, 0.00083, light});
                    }
                }
            }
        };
        Vec3 origin{};
        double start = 0.0;
        for (int i = 0; i <= forks; ++i) {
            const int group = i / 3;
            const double offset = i == forks ? 0.0 : jitter();
            const double t = i == forks ? 1.0 :
                0.13 + 0.54 * (group + 0.32 + 0.17 * (i % 3) + 0.07 * offset) / std::ceil(forks / 3.0);
            const Vec3 node{lean * t + 0.085 * span * sin(kPi * t), tip * t, span * 0.16 * t * t};
            branch(origin, node, true, start, t);
            if (t < 1.0) {
                const double angleNoise = jitter();
                const double a = phase + (i % 3) * 2.0 * kPi / 3.0 + group * 2.4 + 0.27 * angleNoise;
                const double across = (std::max)(span * 0.32, span * 0.98 - needle * 0.63);
                const double radial = random();
                const double lift = random();
                const Vec3 b{std::cos(a) * across * (0.83 + 0.16 * radial),
                             tip * (t + (1.0 - t) * (0.32 + 0.52 * lift)),
                             sin(a) * span * 0.45 + span * 0.14};
                branch(node, b, false, 0.0, 1.0);
            }
            origin = node;
            start = t;
        }
        double x = span * 0.96, y = length * 0.99;
        for (const auto& stroke : needles) {
            x = (std::max)(x, fabs(stroke.b.x));
            y = (std::max)(y, stroke.b.y);
        }
        const auto fit = [&](Vec3& point) {
            point.x *= (span * 0.96) / x;
            point.y *= (length * 0.99) / y;
        };
        for (auto* strokes : {&stems, &needles}) {
            for (auto& stroke : *strokes) {
                fit(stroke.a);
                fit(stroke.b);
            }
        }
        // Thin whole fascicles only after computing the fit across all needles.
        const size_t stride = pine.tuft * (pine.bent() ? 2u : 1u);
        const size_t limit = (pine.bent() ? 4200u : 12000u) / pine.tuft;
        const size_t count = needles.size() / stride;
        if (count > limit) {
            for (size_t i = 0; i < limit; ++i) {
                const size_t from = (i * count / limit) * stride;
                if (from != i * stride) {
                    std::copy_n(needles.begin() + from, stride, needles.begin() + i * stride);
                }
            }
            needles.resize(limit * stride);
        }
        for (auto& bud : buds) {
            fit(bud.a);
            bud.b = Vec3(bud.a).addScaledVector(bud.b, 2.2 * bud.radius);
        }
    }
};

void paintPine(const Recipe& p, Canvas& canvas) {
    const auto tint = srgbTint(p.leaf);
    const auto tip = srgbTint(p.tips);
    const double rough = std::sqrt(p.leafRoughness);
    const int side = canvas.n / 2;
    std::vector<float> depth(static_cast<size_t>(side) * side);
    for (size_t i = 0; i < canvas.height.size(); ++i) {
        for (size_t k = 0; k < 3; ++k) {
            canvas.albedo[4 * i + k] = toUint8Clamped(255.0 * tint[k]);
        }
        canvas.height[i] = 0.05f;
        canvas.orm[4 * i] = 239;
        canvas.orm[4 * i + 1] = toUint8Clamped(255.0 * rough);
    }
    for (int tile = 0; tile < 4; ++tile) {
        if (canvas.cancelled()) {
            return;
        }
        PineTile shoot;
        shoot.grow(p, tile);
        const int ox = tile % 2 * side, oy = tile / 2 * side;
        const double sx = side * 0.495 / shoot.span, sy = side * 0.99 / shoot.length;
        std::fill(depth.begin(), depth.end(), -std::numeric_limits<float>::infinity());
        const auto stroke = [&](const PineStroke& line, bool stem) {
            const Vec3& a = line.a;
            const Vec3& b = line.b;
            const double x0 = side * 0.5 + a.x * sx - 0.5, y0 = side * 0.005 + a.y * sy - 0.5;
            const double dx = (b.x - a.x) * sx, dy = (b.y - a.y) * sy;
            const double inv = 1.0 / (std::max)(0.00001, dx * dx + dy * dy);
            const double size = (std::max)({stem ? 1.26 : 0.78, line.radius * sy,
                                            side * (stem ? 0.0037 : 0.0025)});
            const auto lo = [&](double v, double d) {
                return (std::max)(1, static_cast<int>(std::ceil(v + (std::min)(0.0, d) - size)));
            };
            const auto hi = [&](double v, double d) {
                return (std::min)(side - 2, static_cast<int>(std::floor(v + (std::max)(0.0, d) + size)));
            };
            const double light = line.light;
            const double fade = clamp(light * 0.59, 0.0, 0.78);
            const int right = hi(x0, dx), bottom = hi(y0, dy);
            for (int y = lo(y0, dy); y <= bottom; ++y) {
                for (int x = lo(x0, dx); x <= right; ++x) {
                    const double u = x - x0, v = y - y0;
                    const double t = sat((u * dx + v * dy) * inv);
                    const double d = (u - dx * t) * (u - dx * t) + (v - dy * t) * (v - dy * t);
                    const double w = size * (stem || !line.taper ? 1.0 - 0.16 * t : 1.0 - 0.62 * pow(t, 4.0));
                    const double z = a.z + (b.z - a.z) * t;
                    auto& old = depth[static_cast<size_t>(y) * side + x];
                    if (d > w * w || old > z) {
                        continue;
                    }
                    old = static_cast<float>(z);
                    const size_t i = static_cast<size_t>(y + oy) * canvas.n + x + ox;
                    const double ridge = 1.0 - d / (w * w);
                    const double exposure = sat(double(y) / side + 0.8 * fabs(double(x) / side - 0.5));
                    const double value = 0.57 + 0.32 * light + 0.13 * ridge * p.veins +
                        0.18 * t + 0.22 * exposure - 0.12 * p.spots * (1.0 - light);
                    constexpr double wood[] = {0.46, 0.3, 0.18};
                    for (size_t k = 0; k < 3; ++k) {
                        const double c = stem ? wood[k] : mix(tint[k], tip[k], fade);
                        canvas.albedo[4 * i + k] = toUint8Clamped(255.0 * c * value);
                    }
                    canvas.albedo[4 * i + 3] = 255;
                    canvas.height[i] = static_cast<float>(0.05 + 0.086 * ridge + 0.058 * light);
                    canvas.orm[4 * i] = toUint8Clamped(255.0 * sat(0.67 + 0.21 * light + 0.18 * exposure));
                    const double gloss = stem ? 0.84 : rough + 0.06 - 0.08 * ridge;
                    canvas.orm[4 * i + 1] = toUint8Clamped(255.0 * gloss);
                }
            }
        };
        for (auto* batch : {&shoot.stems, &shoot.needles, &shoot.buds}) {
            for (const auto& line : *batch) {
                stroke(line, batch != &shoot.needles);
            }
        }
    }
}

// Woodland blade profiles from ProcThreeTree maps.js. Keep the vein coordinate
// coupled to the margin so deep sinuses meet the rib instead of cutting it off.
double woodlandOak(const BroadleafProfile& blade, const LeafProfile& leaf, double f,
                   double x, double side, int variant, double serration, double& lateral) {
    const double arch = sin(kPi * f);
    lateral = f - 0.147 * x + 0.017 * side;
    if (blade.kind == BladeKind::DeepSinus) {
        lateral = f - (blade.sweep + 0.185 * (f - 0.28)) * x -
            (0.31 - 0.56 * f + 0.072 * side + 0.055 * sin(13 * f + variant + side)) / leaf.ribs;
        const double phase = 2 * kPi * lateral * leaf.ribs;
        const double sinus = 0.5 - 0.5 * cos(phase);
        const double teeth = 0.184 * pow(0.5 + 0.5 * cos(4 * phase + side * 0.3), 4) * (1 - sinus);
        const double edge = 0.88 - leaf.depth * pow(sinus, 1.28) * 0.87 + teeth;
        double outline = edge * pow(arch, 0.53) * (0.89 + 0.24 * f);
        if (f > 0.69) {
            const double d = f - 0.939;
            const double tip = (1 - f) * 3.9 + 0.125 * exp(-d * d * 3100);
            outline = (std::min)(tip, (std::max)(outline, 0.33 * sin(kPi * (f - 0.69) / 0.31)));
        }
        return outline;
    }
    if (blade.kind == BladeKind::Pointed) {
        const double wave = (f - 0.19 * x) * kPi * (leaf.lobes ? 2 * leaf.lobes : 8.6) +
            0.43 * side + 0.2 * variant;
        return (0.58 + leaf.depth * 0.5 * pow(0.5 + 0.5 * cos(wave), 1.7) +
                0.084 * cos(3 * wave)) * pow(arch, 0.44);
    }
    const double lobes = leaf.lobes ? 2 * leaf.lobes : 9.4;
    const double scallop = cos((f - 0.115 * x) * kPi * (lobes + variant * 0.59) +
                               0.53 * side + 0.18 * sin(23 * f));
    const double outline = (0.75 + leaf.depth * 0.5 * scallop - 0.037 * cos(2 * acos(scallop))) *
        pow(arch, 0.49) * (0.72 + 0.53 * f) + serration * 0.3;
    if (blade.kind == BladeKind::Waist) {
        const double d = f - 0.49;
        return outline * (0.82 + 0.27 * f - 0.54 * exp(-d * d * 155));
    }
    return outline;
}

double bladeOutline(const Recipe& p, const LeafProfile& leaf, double f, double side,
                    int variant, double speck, const BroadleafProfile* blade,
                    double x, double v, double& lateral) {
    const double arch = sin(kPi * f);
    double tooth = 0.0;
    if (leaf.teeth && p.margin == "native") {
        tooth = 0.026 * std::cos(f * kPi * 2.0 * leaf.teeth + 0.44 * side + variant) +
                0.012 * std::cos(f * kPi * 4.0 * leaf.teeth + variant);
    }
    double outline = 0.91 * pow(arch, 0.64) * (1.27 - 0.69 * f);
    if (blade && blade->compound) {
        const double serration = 0.016 * sin(163 * v + variant)
            + 0.009 * sin(274 * v + side) + 0.014 * (speck - 0.5);
        outline = 0.87 * pow(arch, 0.74) * (1.28 - 0.56 * f) + serration;
    } else if (blade && p.shape == "oak") {
        const double serration = 0.016 * sin(163 * v + variant) +
            0.009 * sin(274 * v + side) + 0.014 * (speck - 0.5);
        outline = woodlandOak(*blade, leaf, f, x, side, variant, serration, lateral);
    } else {
        if (blade && blade->kind == BladeKind::Chestnut) {
            outline = pow(arch, 0.54) * (1 - 0.33 * f) +
                0.09 * pow(0.5 + 0.5 * cos(f * leaf.teeth * kPi * 2), 6);
        } else if (blade) {
            switch (blade->kind) {
            case BladeKind::Diamond:
                outline = 0.92 * pow(arch, 0.71) * (1.47 - 0.99 * f);
                break;
            case BladeKind::OvalPointed:
                outline = 0.91 * pow(arch, 0.64) * (1.27 - 0.69 * f);
                break;
            case BladeKind::Triangular:
                outline = 0.93 * pow(arch, 0.245) * (1.36 - 1.24 * f);
                break;
            case BladeKind::Lance:
                outline = 0.83 * pow(arch, 0.72) * (1.28 - 0.63 * f);
                break;
            case BladeKind::Strap:
                outline = 0.8 * pow(arch, 0.24) * (1.16 - 0.43 * f);
                break;
            case BladeKind::Ovate:
                outline = 0.91 * pow(arch, 0.64) * (1.29 - 0.61 * f);
                break;
            case BladeKind::Obovate:
                outline = 0.87 * pow(arch, 0.48) * (0.59 + 0.75 * f);
                break;
            case BladeKind::Oblong:
                outline = 0.87 * pow(arch, 0.45);
                break;
            case BladeKind::Elm: {
                const double base = 0.054 * (1 + side * (variant % 2 ? 1 : -1));
                const double t = sat((f - base) / (1 - base));
                outline = t > 0 ? 0.91 * pow(sin(kPi * t), 0.56) * (1.27 - 0.61 * t) : -0.05;
                break;
            }
            default:
                outline = 0.9 * pow(arch, 0.64);
                break;
            }
        }
        outline = (std::min)(0.94 - leaf.bend * arch, outline + tooth + 0.004 * (speck - 0.5));
        if (blade && blade->kind == BladeKind::SilverBirch) {
            const double shoulder = 0.274 + 0.022 * side + 0.011 * variant;
            const double rise = (std::min)(1.0, f / shoulder);
            const double taper = (std::max)(0.0, (f - shoulder) / (1 - shoulder));
            outline = 0.92 * pow(rise * (2 - rise), 0.66) * (1 - pow(taper, 1.55))
                * (1 - 0.58 * taper * taper);
            if (p.margin == "native") {
                outline += edgeOffset("double", f * 10 + 0.16 * side + 0.07 * variant, 0.108) * arch;
            }
        } else if (blade && blade->kind == BladeKind::Lobed) {
            const double phase = (f - 0.175 * x - 0.031 * side) * kPi * 2 * blade->lobes;
            const double dip = pow(0.5 + 0.5 * cos(phase + 0.54 + 0.25 * sin(18 * f + variant)),
                                   2.65);
            outline = 0.91 * pow(arch, 0.51) * (1 - blade->depth * dip);
        } else if (blade && blade->kind == BladeKind::RiverBirch) {
            outline = 0.92 * pow((std::min)(f / 0.53, (1 - f) / 0.47), 0.75);
        } else if (blade && blade->kind == BladeKind::Banksia) {
            outline = 0.92 * pow(arch, 0.32) * (0.52 + 0.81 * f);
        } else if (blade && blade->kind == BladeKind::PaperBirch) {
            outline = 0.89 * pow(arch, 0.5) * (1.23 - 0.46 * f) * (1 - 0.32 * pow(f, 6));
        } else if (blade && blade->kind == BladeKind::Beech) {
            outline = 0.9 * pow(arch, 0.57) * (1.13 - 0.26 * f) * (1 - 0.4 * pow(f, 7));
        } else if (blade && blade->kind == BladeKind::Fiddle) {
            outline = pow(arch, 0.41) * (0.72 + 0.43 * f - 0.37 * exp(-(f - 0.44) * (f - 0.44) * 48));
        }
        if (blade && blade->acuminate > 0) {
            outline *= 0.27 + 0.73 * smooth((1 - f) / blade->acuminate);
        }
    }
    if (p.margin != "native") {
        const double teeth = leaf.teeth ? leaf.teeth : 12.0;
        outline += edgeOffset(p.margin, f * teeth + 0.19 * side, p.toothDepth);
    }
    outline *= 1.0 + p.taper * (f - 0.5) + side * p.asymmetry * arch;
    if (p.apex > 0.0) {
        outline *= 1.0 - 0.91 * sat(((f - 1.0 + p.apex) * 2.0) / p.apex);
    }
    return (std::min)(0.974, outline);
}

// Four independently shaped and blemished leaves share an atlas.
void paintLeaves(const Recipe& p, const NoiseSource& source, Canvas& canvas) {
    const std::array<double, 3> tint = srgbTint(p.leaf), tip = srgbTint(p.tips);
    const LeafProfile leaf = leafProfile(p);
    const auto& profile = treeProfile(p.species);
    Recipe veins = p;
    if (profile.blade && profile.blade->arcuate && p.venation == "native") {
        veins.venation = "arcuate";
    }
    CompoundProfile leaflets{};
    if (profile.blade && profile.blade->compound) {
        leaflets = *profile.blade->compound;
        leaflets.pairs = static_cast<int>(p.leafPairs.value_or(leaflets.pairs));
        leaflets.pinnae = static_cast<int>(p.pinnae.value_or(leaflets.pinnae));
        leaflets.rise = p.needleRise.value_or(leaflets.rise);
        if (p.terminalLeaf != "native") {
            leaflets.terminal = p.terminalLeaf == "present";
        }
        if (p.margin == "entire") {
            leaflets.tooth = 0;
        }
        if (leaflets.pairs == 1) {
            leaflets.first = leaflets.last = 0.334;
        } else if (leaflets.last == 0) {
            leaflets.last = leaflets.terminal ? 0.671 : 0.799;
        }
        if (leaflets.terminalWidth == 0) {
            leaflets.terminalWidth = leaflets.pairs == 1 ? 0.309 : 0.176;
        }
    }
    const bool englishOak = profile.form == GrowthForm::Spreading && !profile.blade;
    const double season = smoothstep(p.autumn, 0.0, 0.32), ribs = leaf.ribs;
    const int n = canvas.n;
    Random random(p.seed);
    size_t i = 0;
    for (int row = 0; row < n; ++row) {
        if (canvas.cancelled()) return;
        for (int col = 0; col < n; ++col, ++i) {
            const double grain = random() - 0.5;
            double u = (col + 0.5) / n, v = (row + 0.5) / n;
            const int variant = static_cast<int>(std::floor(2.0 * u)) + 2 * static_cast<int>(std::floor(2.0 * v));
            const double mottled = source.noise(u, v, 25, 28), speck = source.noise(u, v, 151, 167),
                         mottling = source.noise(u, v, 64, 51);
            u = std::fmod(u * 2.0, 1.0);
            v = (std::fmod(v * 2.0, 1.0) - 0.021) / 0.958;
            const double across =
                2.0 * u - 1.0 +
                sin(v * kPi) * (0.035 * sin(v * 4.0 + variant * 3.0) + leaf.bend * (variant % 2 ? 1.0 : -1.0));
            const double x = fabs(across), side = across > 0.0 ? 1.0 : across < 0.0 ? -1.0 : 0.0;
            const double f = leaf.petiole ? sat((v - leaf.petiole) / (0.999 - leaf.petiole))
                                          : sat((v - 0.069) / 0.93);
            double lateral = f - x * (0.22 + 0.075 * variant) - 0.086 * x * x + 0.012 * side;
            const double outline = englishOak ? oakOutline(p, leaf, f, x, side, variant)
                : bladeOutline(p, leaf, f, side, variant, speck, profile.blade, x, v, lateral);
            const bool stem = x < (leaf.petiole ? 0.022 : 0.029) && v >= 0.0 && v < 0.49;
            bool solid = (f > 0.0 && f < 1.0 && x < outline) || stem;
            if (englishOak) {
                if (!stem && f < 0.042 * exp(-x * 7.0)) {
                    solid = false;
                }
                lateral = f - 0.12 * x + (0.17 * side + 0.083 * variant +
                    0.074 * sin(16.0 * f + variant)) / ribs;
            }
            const double rib = exp(-x * 66.0);
            const double dist = fabs(lateral * ribs - jsRound(lateral * ribs));
            const double network = fabs(sin(lateral * 142.0 - 31.0 * x + speck * 0.76 + 1.7 * mottling));
            double vein = rib + 0.73 * exp(-dist * 23.0) * (1.0 - 0.78 * x) + 0.23 * exp(-network * 9.0);

            if (profile.blade && profile.blade->compound) {
                const auto sample = sampleLeaflets(leaflets, x, v, side, variant);
                solid = sample.solid;
                vein = sample.vein;
            } else if (profile.blade && profile.blade->kind == BladeKind::Cordate) {
                const bool pointed = profile.blade->pointedHeart;
                const double vertical = (f - 0.24) * (pointed ? 1.46 : 1.27);
                const double a = std::atan2(across, vertical);
                const double radius = std::hypot(across, vertical);
                const double margin = profile.blade->petiole && p.margin != "native"
                    ? edgeOffset(p.margin, a * leaf.teeth / kPi, p.toothDepth)
                    : 0.024 * sin(a * leaf.teeth * 2);
                const double rim = pointed
                    ? 0.68 + 0.32 * std::cos(a) - 0.121 * std::cos(3 * a)
                        + 0.214 * exp(-x * 5) + margin * (1 - exp(-x * 8))
                    : 0.68 + 0.38 * std::cos(a) - 0.19 * std::cos(3 * a)
                        + 0.077 * exp(-x * 16) + margin;
                solid = stem || (f > 0.035 + 0.203 * exp(-x * 6) && f < 1 && radius < rim);
                vein = rib + 0.68 * exp(-fabs(sin(5 * a)) * radius * 30) + 0.2 * exp(-network * 9);
                if (p.apex > 0) {
                    const double narrow = 1 - 0.7 * p.apex;
                    const double lower = sat(f / narrow);
                    const double width = 0.92 * pow(sin(kPi * lower), 0.49)
                                       * (1.36 - 0.86 * lower) + 0.078 * f;
                    const double tipWidth = 0.078 * (1 - f) / (1 - narrow);
                    solid = stem || (f > 0.023 + 0.117 * exp(-x * 6) && x < (f < narrow ? width : tipWidth));
                }
            }
            if (!stem && f < p.basalNotch * exp(-x * 5.0)) solid = false;
            if (p.splitTip != 0.0 && f > 1.0 - p.splitTip * exp(-x * 5.0)) solid = false;
            if (veins.venation != "native") {
                vein = veinPattern(veins, across, f, outline, ribs, speck);
            } else if (p.veinWidth != 1.0) {
                vein = pow((std::max)(0.0, vein), 1.0 / p.veinWidth);
            }
            // A transparent texel at every edge keeps neighbouring tiles out of the alpha test.
            if (u < 2.0 / n || u > 1.0 - 2.0 / n || v <= 0.0 || v >= 1.0) solid = false;

            const double freckles = smooth((0.47 * mottled + 0.38 * mottling + 0.15 * speck - 0.69) * 12.0) * p.spots;
            const double edge = sat((x - outline + 0.065) * 14.0) * 0.08;
            vein *= p.veins;
            const double mottle =
                0.136 * (mottled - 0.5) + 0.092 * (mottling - 0.5) + 0.053 * (speck - 0.5) + 0.048 * grain;
            canvas.height[i] = static_cast<float>(0.093 * (1.0 - x) + 0.059 * vein + 0.165 * mottle -
                                                  0.031 * freckles + 0.01 * sin(45.0 * x + f * 15.0));
            const double t = sat(0.36 * v + 0.24 * vein + 0.07 * variant + 0.43 * mottle + edge);
            const double ao = 0.81 + 0.18 * f - 0.19 * freckles;
            const double rough = p.leafRoughness - 0.12 * vein + 0.12 * grain + 0.15 * freckles;
            const double value = 0.82 + 0.18 * f + mottle + 0.226 * vein - 0.25 * freckles;
            const double rust = freckles * 0.84;
            // Colour breaks unevenly between veins.
            const double age =
                season != 0.0 ? smooth(0.61 + mottle * 9.0 + (f - 0.65) * 0.67 + 0.38 * x - 1.65 * vein) : 0.0;
            // Subtle per-tile hue/value variation across the 4 atlas quadrants (zero mean drift).
            constexpr double kTileTint[4][3] = {
                { 1.055, 1.020, 0.935}, // warmer sunlit leaf
                { 1.000, 1.000, 1.000}, // neutral
                { 0.935, 0.975, 1.045}, // deeper cooler shade leaf
                { 1.010, 1.005, 1.020}, // slightly paler mature leaf
            };
            const double tileScale = p.variation;
            uint8_t* albedo = canvas.albedo + i * 4u;
            for (int c = 0; c < 3; ++c) {
                double colour = mix(tint[static_cast<size_t>(c)], tip[static_cast<size_t>(c)], t);
                if (leaf.youth != 0.0)
                    colour = mix(colour, c == 2 ? 0.13 : c == 1 ? 0.71 : 0.67, leaf.youth * 0.56);
                if (season != 0.0) {
                    constexpr double kParchment[3] = {0.94, 0.88, 0.69};
                    const double fade = c == 0 ? 0.91 + 0.12 * age : 1.19 - (c == 1 ? 0.46 : 0.61) * age;
                    colour = mix(colour, kParchment[c] * (0.93 + 0.17 * t + mottle) * fade, season);
                }
                colour = mix(colour, c == 0 ? 0.47 : c == 1 ? 0.25 : 0.106, rust);
                colour *= mix(1.0, kTileTint[variant & 3][c], tileScale);
                albedo[c] = toUint8Clamped(255.0 * value * colour);
            }
            albedo[3] = solid ? 255 : 0;
            uint8_t* orm = canvas.orm + i * 4u;
            orm[0] = toUint8Clamped(ao * 255.0);
            orm[1] = toUint8Clamped(rough * 255.0);
        }
    }
}

void bakeNormals(const Canvas& canvas, double strength, uint8_t* normal) {
    const int n = canvas.n;
    const auto at = [&](int x, int y) {
        return static_cast<double>(canvas.height[static_cast<size_t>(((y + n) % n) * n + (x + n) % n)]);
    };
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x, normal += 4) {
            const double dx = (at(x - 1, y) - at(x + 1, y)) * n * strength;
            const double dy = (at(x, y - 1) - at(x, y + 1)) * n * strength;
            const double f = 127.0 / jsHypot(dx, dy, 1.0);
            normal[0] = toUint8Clamped(128.0 + dx * f);
            normal[1] = toUint8Clamped(128.0 + dy * f);
            normal[2] = toUint8Clamped(128.0 + f);
            normal[3] = 255;
        }
}

} // namespace

bool paintMaterial(const Recipe& p, Slot slot, Material& out, const std::atomic<bool>* cancel) {
    const bool wood = slot == Slot::Bark;
    const auto size = static_cast<uint32_t>(wood && p.barkResolution != 0.0 ? p.barkResolution : p.resolution);
    const size_t texels = static_cast<size_t>(size) * size;
    out = {};
    out.slot = slot;
    for (Image* image : {&out.albedo, &out.normal, &out.orm}) {
        image->size = size;
        image->rgba.assign(texels * 4u, 0);
    }
    Canvas canvas{static_cast<int>(size), out.albedo.rgba.data(), out.orm.rgba.data(), std::vector<float>(texels),
                  cancel};
    const NoiseSource source(p.seed + 13.0);
    if (wood) {
        paintBark(p, source, canvas);
    } else if (treeProfile(p.species).form == GrowthForm::Conifer) {
        paintPine(p, canvas);
    } else {
        paintLeaves(p, source, canvas);
    }
    if (canvas.cancelled()) return false;
    bakeNormals(canvas, wood ? 0.008 : 0.009, out.normal.rgba.data());
    if (wood) {
        bakeCavities(canvas);
        out.repeat = true;
        return true;
    }
    for (size_t i = 0; i < texels; ++i) out.orm.rgba[i * 4u + 3u] = toUint8Clamped(255.0 * sat(canvas.height[i]));
    const Color underside = colorFromHex(p.underside);
    // Bake stable alpha coverage for both the editor and exported cutout
    // materials. Keep the reference cutoff and the opaque atlas unchanged.
    if (p.leafOpacity < 1.0) {
        for (size_t i = 0; i < texels; ++i) {
            uint32_t bits = static_cast<uint32_t>(i) + 1u;
            bits = (bits ^ (bits >> 16)) * 0x7feb352du;
            bits = (bits ^ (bits >> 15)) * 0x846ca68bu;
            bits ^= bits >> 16;
            if (double(bits) / 4294967296.0 >= p.leafOpacity) {
                out.albedo.rgba[4 * i + 3] = 0;
            }
        }
    }
    out.alphaCutoff = 0.43f;
    out.translucent = static_cast<float>(p.transmission);
    out.undersideMix = static_cast<float>(p.undersideMix);
    out.underside = {static_cast<float>(underside.r), static_cast<float>(underside.g),
                     static_cast<float>(underside.b)};
    return true;
}

} // namespace Vegetation::Ptt
