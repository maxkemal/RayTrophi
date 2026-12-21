// Growth stage: branching decisions only, no geometry.
// Ported from ProcThreeTree src/{grow,height}.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttGrow.h"
#include "TreeProfiles.h"
#include "Vegetation/PttCurve.h"
#include "Vegetation/PttGrowShared.h"
#include "Vegetation/PttRandom.h"

#include <memory>

namespace Vegetation::Ptt {

std::vector<Vec3> woodAxis(const Recipe& recipe, const GrowthTopology& tree,
                           const GrowthLimb& limb) {
    const auto* axis = tree.points.data() + limb.firstPoint;
    const int count = woodSegments(recipe, limb);
    if (count == limb.segments && limb.end == 1) {
        return {axis, axis + limb.segments + 1};
    }
    // Keep the original rings up to the saw line. Only the last ring moves,
    // interpolated on the visible mesh segment, even at reduced detail.
    std::vector<Vec3> points;
    const double stop = limb.end * count;
    for (int i = 0; i <= count; ++i) {
        const auto p = samplePath(axis, limb.segments + 1, double(i) / count);
        if (i > stop) {
            if (stop > i - 1) {
                points.push_back(Vec3(points.back()).lerp(p, stop - (i - 1)));
            }
            break;
        }
        points.push_back(p);
    }
    return points;
}

namespace {

struct HeightResponse {
    double lateral = 1.0, blade = 1.0, spacing = 1.0, buds = 0.0;
};

HeightResponse heightResponse(const Recipe& p) {
    HeightResponse out;
    if (p.heightMode != "natural") return out;
    Recipe preset;
    std::string error;
    if (!makeRecipe({{"species", p.species}}, preset, error)) return out;
    const double ratio = p.height / preset.height;
    if (ratio == 1.0) return out;
    out.lateral = (std::min)(1.65, std::pow(ratio, 0.51 - 1.0));
    out.blade = (std::min)(1.0 / ratio, 5.0);
    const double axes = p.branches * p.forks * treeProfile(p.species).shootsPerFork;
    const double capacity = (std::max)(1.0, (std::min)(3.4, 3600.0 / axes));
    out.spacing = (std::min)((std::min)(std::sqrt(capacity), 1.8), (std::max)(0.18, std::pow(ratio, 0.78)));
    out.buds = (std::max)(0.0, (std::min)((std::min)(1.0, capacity / out.spacing - 1.0), std::pow(ratio, 0.6) - 1.0));
    return out;
}

class Grower {
public:
    Grower(const Recipe& p, GrowthTopology& out) : p_(p), out_(out), main_(p.seed), rng_(&main_) {}

    bool run(const std::atomic<bool>* cancel);

private:
    double r() { return (*rng_)() * 2.0 - 1.0; }
    const Vec3* axis(int limb) const { return &out_.points[out_.limbs[static_cast<size_t>(limb)].firstPoint]; }
    Vec3 at(int limb, double t) const {
        return samplePath(axis(limb), out_.limbs[static_cast<size_t>(limb)].segments + 1, t);
    }
    int limb(LimbKind kind, int parent, double attach, std::string id, const Vec3& origin, const Vec3& delta,
             double radius, int segments, int sides, double arch);
    double socketRadius(const GrowthLimb& host, double t) const;
    void sprout(int index, double length, const BranchSpline& guide);
    void smooth(std::vector<Vec3>& points, int segments) const;
    std::vector<Vec3> resampleTrunk(const std::vector<Vec3>& points, int segments) const;

    const Recipe& p_;
    const TreeProfile& profile_ = treeProfile(p_.species);
    GrowthTopology& out_;
    Random main_;
    Random* rng_; // the main stream, or the stream of an added shoot
};

int Grower::limb(LimbKind kind, int parent, double attach, std::string id, const Vec3& origin, const Vec3& delta,
                 double radius, int segments, int sides, double arch) {
    const int level = kind == LimbKind::Trunk ? 0 : kind == LimbKind::Fork ? 2 : kind == LimbKind::Shoot ? 3 : 1;
    const bool closeup = p_.detail == "closeup";
    const uint64_t drawsBefore = rng_->draws();
    if (level == 1 && radius > 0.006 * p_.height) sides = (std::max)(sides, closeup ? 32 : 16);
    if (level == 2 && closeup && radius > 0.002 * p_.height) sides = (std::max)(sides, 16);
    sides = scaledSides(sides, p_.ringRes);

    const double rough = p_.twist * (level == 0 ? 0.017 : 0.075);
    const double length = delta.length();
    const double phase = r() * kPi;
    const Vec3 lateral = Vec3(delta).cross(kUp).normalize();
    const double noise = p_.trunkNoise * (level == 0 ? 1.0 : level == 1 ? 0.35 : 0.0);
    std::vector<Vec3> points{origin};
    for (int i = 1; i <= segments; ++i) {
        const double t = static_cast<double>(i) / segments;
        Vec3 pt = Vec3(origin).addScaledVector(delta, t);
        pt.y += length * arch * std::sin(t * kPi);
        pt.addScaledVector(lateral, length * rough * (std::sin(5.0 * t + phase) - std::sin(phase)) * 0.65);
        if (!level) pt.addScaledVector(radial(phase + 6.0 * t), length * p_.bend * 0.098 * t);
        const double f = (level ? 1.0 : p_.bend) * length * rough * 0.32;
        const double jx = r();
        const double jy = r();
        const double jz = r();
        pt.addScaledVector({jx, jy * 0.6, jz}, f);
        if (!level) pt.x += length * (std::sin(8.0 * t + phase) - std::sin(phase)) * 0.022 * p_.bend;
        if (noise != 0.0) {
            const double crook = length * noise * 0.085;
            const double u = t * p_.trunkNoiseScale;
            pt.addScaledVector(radial(phase + 11.0 * u), crook * std::sin(7.0 * u + phase));
            pt.addScaledVector(lateral, crook * 0.72 * (std::sin(13.0 * u + phase * 1.7) - std::sin(phase * 1.7)));
            pt.y += crook * 0.28 * std::sin(9.0 * u + phase * 0.6);
        }
        if (level == 3 && profile_.form == GrowthForm::Weeping) {
            pt.x += std::sin(t * 10.0 + phase) * length * 0.015;
        }
        points.push_back(pt);
    }
    // A root only hands its direction to the surface-root mesher.
    if (kind != LimbKind::Root) {
        if (level < 3 && p_.trunkSmooth > 0.0) smooth(points, segments);
        if (!level) {
            segments *= closeup ? 4 : 2;
            sides = scaledSides(closeup ? 104 : 64, p_.ringRes);
            points = resampleTrunk(points, segments);
        }
    }

    GrowthLimb limb;
    limb.kind = kind;
    limb.level = level;
    limb.parent = parent;
    limb.attach = attach;
    limb.id = std::move(id);
    limb.radius = radius;
    limb.phase = phase;
    limb.segments = segments;
    limb.sides = sides;
    limb.firstPoint = static_cast<uint32_t>(out_.points.size());
    limb.draws = static_cast<uint32_t>(rng_->draws() - drawsBefore);
    out_.points.insert(out_.points.end(), points.begin(), points.end());
    out_.limbs.push_back(std::move(limb));
    return static_cast<int>(out_.limbs.size()) - 1;
}

// Keeps both attachments in place.
void Grower::smooth(std::vector<Vec3>& points, int segments) const {
    const std::vector<Vec3> previous = points;
    for (int i = 1; i < segments; ++i) {
        const auto k = static_cast<size_t>(i);
        const Vec3 smoothed = Vec3(previous[k])
                                  .multiplyScalar(0.48)
                                  .addScaledVector(previous[k - 1u], 0.26)
                                  .addScaledVector(previous[k + 1u], 0.26);
        if (p_.trunkSmooth >= 1.0) points[k] = smoothed;
        else points[k].lerp(smoothed, p_.trunkSmooth);
    }
}

std::vector<Vec3> Grower::resampleTrunk(const std::vector<Vec3>& points, int segments) const {
    const std::vector<Vec3> curve = catmullRomPoints(points, segments);
    if (p_.trunkSmooth >= 1.0) return curve;
    std::vector<double> spans;
    double total = 0.0;
    for (size_t i = 1; i < points.size(); ++i) {
        spans.push_back(points[i].distanceTo(points[i - 1u]));
        total += spans.back();
    }
    std::vector<Vec3> rings;
    for (int i = 0; i <= segments; ++i) {
        const double target = total * (static_cast<double>(i) / segments);
        double walked = 0.0;
        size_t s = 0;
        while (s + 1u < spans.size() && walked + spans[s] < target) walked += spans[s++];
        const double span = spans[s] != 0.0 ? spans[s] : 1e-6;
        const double u = (std::min)(1.0, (std::max)(0.0, (target - walked) / span));
        Vec3 pt = Vec3(points[s]).lerp(points[s + 1u], u);
        if (p_.trunkSmooth > 0.0) pt.lerp(curve[static_cast<size_t>(i)], p_.trunkSmooth);
        rings.push_back(pt);
    }
    return rings;
}

#include "PttStroke.h"
#include "PttBranchEdits.h"

bool Grower::run(const std::atomic<bool>* cancel) {
    const auto cancelled = [cancel] { return cancel && cancel->load(std::memory_order_relaxed); };
    const Recipe& p = p_;
    const bool oak = profile_.form == GrowthForm::Spreading;
    const bool pine = profile_.form == GrowthForm::Conifer;
    const bool willow = profile_.form == GrowthForm::Weeping;
    const int shoots = profile_.shootsPerFork;
    const double h = p.height, scale = h / 10.0;
    const HeightResponse response = heightResponse(p);
    const double lateralHeight = h * response.lateral;
    const bool narrow = p.spread < 0.2; // before the height response
    const double spread = p.spread * response.lateral;
    out_.leafScale = response.blade;
    out_.leafSpacing = response.spacing;
    out_.spread = spread;

    const auto* crown = profile_.crown;
    const Vec3 leader{h * p.lean, h * (crown ? crown->stem : profile_.leader), 0.0};
    const int trunk = limb(LimbKind::Trunk, -1, 0.0, "t", {}, leader, p.radius, 36, 32, 0.0);

    constexpr int kRoots = 9;
    for (int a = 0; a < kRoots; ++a) {
        const double turn = r();
        const double d = ((a + 0.16 * turn) * kPi * 2.0) / kRoots;
        const double attach = 0.015 + 0.026 * (*rng_)();
        const double stretch = r();
        const Vec3 delta = radial(d)
                               .multiplyScalar(p.radius * 1.0 * (1.72 + p.flare + stretch * 0.48))
                               .addScaledVector(kUp, -p.radius * scale * 0.63);
        limb(LimbKind::Root, trunk, attach, "t/r" + std::to_string(a), at(trunk, attach), delta,
             p.radius * (0.24 + p.flare * 0.21), 8, 10, -0.06);
    }

    const double offset = r() * kPi;
    const int branches = static_cast<int>(p.branches), forks = static_cast<int>(p.forks);
    for (int i = 0; i < branches; ++i) {
        if (cancelled()) return false;
        const double ur = r();
        const double u = (i + 0.5 + ur * 0.32) / p.branches;
        const double ar = r();
        const double a = i * 2.39996 + offset + ar * 0.44;
        double level = u;
        if (crown && crown->tiers > 0) {
            const double tier = (std::floor(u * crown->tiers) + 0.45 + 0.17 * r()) /
                                crown->tiers;
            level = pine ? u + (tier - u) * 0.26 : tier;
        }
        const double t = p.start + (0.986 - p.start) * level;
        const Vec3 base = at(trunk, t);
        double profile = std::pow(1.0 - u, 0.47) * (0.84 + 0.27 * std::sin(kPi * u));
        if (!pine) {
            profile = willow ? 1.0 - 0.58 * u
                             : std::pow(1.0 - u, 0.43) * (0.99 + 0.195 * std::sin(kPi * u));
            profile *= profile_.crownLower + (profile_.crownUpper - profile_.crownLower) * u;
        }
        if (crown) {
            profile = crown->reach(u);
        }
        const double reachRandom = r();
        const double reach = h * spread * profile * (0.87 + (0.11 + 0.28 * p.irregularity) * reachRandom);
        const double genericRise = r();
        double rise = (h - base.y) * (p.lift * (0.71 + 0.27 * u) + 0.15 * u + 0.115 * genericRise);
        if (oak) {
            const double riseRandom = r();
            rise = (h - base.y) * (p.lift * (0.26 + 0.92 * u) + 0.1 * riseRandom);
        }
        if (crown && crown->lowerDrop != 0.0) {
            rise -= reach * crown->lowerDrop * ((1.0 - u) * (1.0 - u));
        }
        const double length = jsHypot(reach, rise * response.lateral);
        const double minFork = lateralHeight * 0.046;
        const Vec3 direction = radial(a).multiplyScalar(reach * 0.77).addScaledVector(kUp, rise * 0.83);
        const double radius = p.radius * (0.48 - 0.405 * u) * (oak ? 1.04 : 1.0);
        const double archRandom = willow ? 0.0 : r();
        const double arch = crown ? crown->arch * (1.0 - 0.55 * u) + 0.027 * archRandom
            : willow ? 0.24
            : (oak ? 0.094 - 0.123 * u : 0.0) - 0.012 + 0.087 * archRandom;
        const std::string branchId = "t/b" + std::to_string(i);
        const int main = limb(LimbKind::Branch, trunk, t, branchId, base, direction, radius, 12,
                              p.detail == "closeup" ? 24 : 16, arch);

        const double fallbackStart = willow ? 0.5 : pine ? 0.17 : 0.35;
        const double start = crown ? crown->forkStart.value_or(fallbackStart) : fallbackStart;
        for (int f = 0; f < forks; ++f) {
            const double vr = r();
            const double v = (f + 0.6 + vr * 0.31) / forks;
            const double forkAt = start + (1.0 - start) * v;
            const Vec3 anchor = at(main, forkAt);
            const double phiRandom = r();
            double turn = 0.32 + (1.0 - v) * 1.19 + phiRandom * 0.35;
            if (pine) {
                turn = f == forks - 1 ? phiRandom * 0.12
                                      : 0.48 + (1.0 - v) * 0.82 + phiRandom * 0.21;
            }
            const double phi = a + (f % 2 == 0 ? -1.0 : 1.0) * turn;
            const double extensionRandom = r();
            const double extension =
                (std::max)(minFork, length * (0.21 + 0.17 * (1.0 - v))) * (0.98 + 0.28 * extensionRandom);
            Vec3 forkDirection = radial(phi).multiplyScalar(extension * (narrow ? 0.42 : 0.87));
            const double genericLift = r();
            forkDirection.y = extension * (0.47 + p.lift * 0.55 + genericLift * 0.52);
            if (oak || willow) {
                const double liftRandom = r();
                forkDirection.y = willow ? extension * (0.33 + liftRandom * 0.54)
                    : extension * (0.15 + 0.68 * u + 0.54 * liftRandom * 0.95 + 0.17 * std::sin(v * kPi));
            }
            if (crown) {
                forkDirection.y *= crown->forkLift;
            }
            const double forkRadius = (std::min)(radius * (0.46 - 0.26 * v),
                                                 childOriginCap(taperRadius(radius, forkAt, 1, p.tipRadius)));
            const double forkNoise = willow ? 0.0 : r();
            const double forkArch = willow ? 0.23 : -0.047 + forkNoise * 0.13;
            const std::string forkId = branchId + "/f" + std::to_string(f);
            const int branch = limb(LimbKind::Fork, main, forkAt, forkId, anchor, forkDirection, forkRadius, 6, 7, forkArch);

            const Vec3 cluster = at(branch, 0.59);
            const double light = 0.68 + 0.39 * (*rng_)() + 0.27 * u;
            // A tall tree grows additional shoots. Each has its own streams, so the others do not move.
            const double seed = p.seed + 104729.0 * (i + 1) + 4441.0 * (f + 1);
            int extra = 0;
            if (response.buds != 0.0) {
                Random chance(static_cast<double>(static_cast<int32_t>(toUint32(seed) ^ 0x52ca2bu)));
                extra = static_cast<int>(std::floor(shoots * response.buds + chance()));
                out_.streams.push_back({static_cast<double>(static_cast<int32_t>(toUint32(seed) ^ 0x52ca2bu)), chance.draws()});
            }
            std::unique_ptr<Random> own;
            for (int m = 0; m < shoots + extra; ++m) {
                const bool added = m >= shoots;
                const int slot = added ? static_cast<int>(std::fmod((m - shoots) * 5.0 + seed, shoots)) : m;
                const double bud = seed + 199.0 * (m + 1);
                if (added) {
                    own = std::make_unique<Random>(bud);
                    rng_ = own.get();
                }
                const double alongRandom = r();
                const double along = (slot + (added ? 0.39 : 0.88) + alongRandom * 0.115) / shoots;
                const bool tip = m == shoots - 1;
                double q = along;
                if (pine) {
                    const double pair = std::floor(slot / 2.0) + (added ? 0.34 : 0.76);
                    q = tip ? 1.0 : 0.38 * along + (0.62 * pair) / std::ceil(shoots / 2.0);
                }
                const Vec3 origin = at(branch, q);
                const double headingRandom = r();
                double angle = 1.2 + headingRandom * 0.95;
                if (pine) {
                    angle = tip ? headingRandom * 0.12 : 0.62 + 0.46 * (1.0 - q) + headingRandom * 0.25;
                }
                const double heading = phi + (m % 2 ? -1.0 : 1.0) * angle;
                const double lengthRandom = r();
                const double len = (0.029 * lateralHeight + 0.28 * extension) * (1.0 + 0.42 * lengthRandom);
                Vec3 step = radial(heading).multiplyScalar(len * (narrow ? 0.56 : 1.0));
                const double stepRandom = r();
                step.y = len * (0.48 + 0.8 * stepRandom - p.droop * 1.8);
                if (pine) {
                    step.y *= 0.73;
                    step.y += len * (0.21 * q);
                } else if (willow) {
                    const double drop = (*rng_)();
                    step.y = -(std::min)(origin.y * 0.91,
                        h * p.droop * (0.17 + 0.4 * drop) * (0.5 + 0.52 * q));
                    step.x *= 0.48;
                    step.z *= 0.48;
                } else {
                    step.y += len * profile_.tip * (0.38 + 0.62 * v) * (1.0 - 0.63 * u);
                    step.y += len * (u * 0.39 - 0.175);
                }
                const double minimum = pine ? 0.009 * (std::min)(1.0, h / 13.0) : 0.0011 * scale;
                const double shootRadius = (std::min)((std::max)(minimum, radius * 0.061),
                                                      childOriginCap(taperRadius(forkRadius, q, 2, p.tipRadius)));
                const std::string shootId =
                    forkId + (added ? "/x" + std::to_string(m - shoots) : "/s" + std::to_string(m));
                const double shootArch = willow ? 0.024 : pine ? -0.055 : 0.16;
                const int shoot = limb(LimbKind::Shoot, branch, q, shootId, origin, step,
                                       shootRadius, willow ? 8 : 3, 3, shootArch);
                out_.shoots.push_back({shoot, cluster, light, added, added ? bud + 893.0 : 0.0});
                if (added) {
                    out_.streams.push_back({bud, own->draws()});
                    rng_ = &main_;
                }
            }
        }
    }
    // Append after native growth so authoring cannot shift the species RNG stream.
    for (const auto& guide : p.branchSplines) {
        if (guide.points.size() < 2 || guide.points.size() > 32 ||
            !(guide.attach >= 0.02 && guide.attach <= 0.98) || !(guide.radius > 0.0)) {
            return false;
        }
        auto findAxis = [&](const std::string& name) {
            return std::find_if(out_.limbs.begin(), out_.limbs.end(),
                [&](const GrowthLimb& axis) { return axis.id == name; });
        };
        auto parent = findAxis(guide.parent);
        if (parent == out_.limbs.end() && recoverableAxis(out_, guide.parent)) {
            // Match TreeGen's deepest surviving ancestor without rewriting
            // the original attachment. Restoring counts reconnects the stroke.
            auto name = guide.parent;
            while (parent == out_.limbs.end() && name != "t") {
                name.resize(name.rfind('/'));
                parent = findAxis(name);
            }
            out_.reattachedStrokes.push_back(guide.id);
        }
        if (parent == out_.limbs.end() || parent->kind == LimbKind::Root ||
            parent->kind == LimbKind::Shoot) {
            return false;
        }
        GrowthLimb branch;
        branch.parent = static_cast<int32_t>(parent - out_.limbs.begin());
        branch.kind = branch.parent == trunk ? LimbKind::Branch : LimbKind::Fork;
        branch.level = branch.parent == trunk ? 1 : 2;
        branch.attach = guide.attach;
        branch.id = "t/manual" + std::to_string(guide.id);
        const double socket = socketRadius(*parent, guide.attach);
        branch.radius = (std::min)(guide.radius, childOriginCap(socket));
        branch.sides = scaledSides(12, p.ringRes);
        branch.firstPoint = static_cast<uint32_t>(out_.points.size());
        const auto host = woodAxis(p, out_, *parent);
        const auto origin = samplePath(host.data(), int(host.size()), guide.attach);
        std::vector<Vec3> path;
        for (const auto& offset : guide.points) {
            path.push_back({origin.x + offset[0], origin.y + offset[1], origin.z + offset[2]});
        }
        if (!guide.brush && guide.smooth && path.size() > 2) {
            path = catmullRomPoints(path, std::clamp(int(path.size() - 1) * 4, 8, 48));
        }
        double length = 0;
        if (guide.brush) {
            path = spacedStroke(path, p.height, guide.smooth, length);
            const double support = parent->radius * (1 - 0.92 * guide.attach);
            const double want = guide.brush->width * (std::max)(p.height * 0.00065,
                (std::min)(support * 0.59, length * 0.032));
            // Even at 300% thickness, leave room for collar, fluting and bark.
            branch.radius = (std::min)({want, guide.radius, 0.59 * socket});
            branch.tip = guide.brush->taper;
            branch.sides = scaledSides(std::clamp(int(jsRound(7 + branch.radius / p.height * 640)),
                                                   7, 22), p.ringRes);
        }
        branch.segments = static_cast<int>(path.size()) - 1;
        out_.points.insert(out_.points.end(), path.begin(), path.end());
        const auto index = static_cast<int32_t>(out_.limbs.size());
        out_.limbs.push_back(std::move(branch));
        if (guide.brush) {
            sprout(index, length, guide);
        } else {
            out_.shoots.push_back({index, origin, 1.0, true, p.seed + 314159.0 + guide.id * 199.0});
        }
    }
    out_.streams.insert(out_.streams.begin(), {p.seed, main_.draws()});
    return !cancelled();
}

} // namespace

std::string unportedWoodFeature(const Recipe& p) {
    const auto* profile = findTreeProfile(p.species);
    if (!profile) {
        return "species: not ported yet: " + p.species;
    }
    if (profile->crown && profile->crown->spire) {
        return "species: spire branching is not ported yet";
    }
    if (p.habit != "natural") return "habit: not ported yet: " + p.habit;
    if (p.barkType != profile->bark) {
        return "barkType: not ported yet: " + p.barkType;
    }
    // A borrowed leaf family can change the branching, and these features replace shoots.
    if (p.shape != profile->shape) {
        return "shape: not ported yet: " + p.shape;
    }
    if (p.organ != "native" && p.organ != "none") return "organ: not ported yet: " + p.organ;
    if (p.branchCards != "off") return "branchCards: not ported yet: " + p.branchCards;
    return {};
}

bool growTree(const Recipe& recipe, GrowthTopology& out, const std::atomic<bool>* cancel) {
    out = {};
    if (!Grower(recipe, out).run(cancel)) {
        return false;
    }
    return recipe.branchEdits.empty() || applyBranchEdits(recipe, out);
}

} // namespace Vegetation::Ptt
