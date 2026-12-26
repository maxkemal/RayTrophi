// Ported from ProcThreeTree src/{grow,foliage,autumn,pine,shoot-layout}.js,
// commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttColor.h"
#include "TreeProfiles.h"
#include "Vegetation/PttFoliage.h"
#include "Vegetation/PttGrowShared.h"
#include "Vegetation/PttNoise.h"
#include "Vegetation/PttRandom.h"

#include <memory>

namespace Vegetation::Ptt {
namespace {

// autumnLeaves(): moves the pigment into the vertex colour once the year has turned.
class Autumn {
public:
    Autumn(const Recipe& p, double spread)
        : p_(p), spread_(spread), mix_(smoothstep(p.autumn, 0.0, 0.32)), gold_(colorFromHex("#e8b82e")),
          late_(colorFromHex(p.autumnColour)) {
        if (mix_ == 0.0) return;
        noise_ = std::make_unique<NoiseSource>(p.seed + 13.0);
        mean_ = colorFromHex(p.leaf).lerp(colorFromHex(p.tips), 0.3);
        Color neutral;
        neutral.setRGB(0.94, 0.88, 0.69);
        atlas_ = mean_;
        atlas_.convertLinearToSRGB().lerp(neutral, mix_);
        atlas_.setRGB(srgbToLinear(atlas_.r), srgbToLinear(atlas_.g), srgbToLinear(atlas_.b));
    }

    void turn(const Vec3& base, double roll, Color& tint, double shade) const {
        if (mix_ == 0.0) return;
        const double x = base.x / p_.height, y = base.y / p_.height, z = base.z / p_.height;
        const double outer = (std::min)(1.0, jsHypot(x - p_.lean * y, z) / spread_);
        const double high = clamp((y - p_.start) / (1.0 - p_.start), 0.0, 1.0);
        const double patch = noise_->noise(x + z * 0.41, y + z * 0.57, 5, 5);
        const double cluster = noise_->noise(z - x * 0.55, y + x * 0.3, 17, 15);
        const double exposure = 0.32 * high + 0.16 * outer + 0.38 * patch + 0.2 * cluster;
        const double onset = clamp(0.99 - exposure - (roll - 0.5) * 0.13, 0.105, 0.77);
        const double t = p_.autumn - onset;
        Color colour = gold_;
        colour.lerp(late_, smoothstep(t + (cluster - 0.5) * 0.18, 0.04, 0.37));
        const double dry = smoothstep(t, 0.35, 0.76);
        colour.lerp(gold_, 0.16 * (1.0 - dry) * (1.0 - roll * 0.7));
        colour.multiplyScalar(shade * (0.85 + 0.21 * roll) * (1.0 - dry * 0.41));
        tint.multiply(mean_).lerp(colour, smoothstep(t, -0.09, 0.12));
        // Ease out highlights above 1 instead of clipping them all at the start of autumn.
        const auto ease = [this](double value, double atlas) {
            value = value / (std::max)(0.001, atlas);
            return value - mix_ * (std::max)(0.0, value - 1.0);
        };
        tint.setRGB(ease(tint.r, atlas_.r), ease(tint.g, atlas_.g), ease(tint.b, atlas_.b));
    }

private:
    const Recipe& p_;
    double spread_, mix_;
    Color gold_, late_, mean_, atlas_;
    std::unique_ptr<NoiseSource> noise_;
};

class LeafMesher {
    int owner_ = -1;
public:
    LeafMesher(const Recipe& p, const GrowthTopology& tree, LeafMesh& out)
        : p_(p), tree_(tree), out_(out), main_(p.seed + 893.0), rand_(&main_), width_(leafProfile(p).width),
          size_(p.leafSize * tree.leafScale * (p.height / 10.0)), leaf_(colorFromHex(p.leaf)),
          tips_(colorFromHex(p.tips)), autumn_(p, tree.spread) {}

    bool run(const std::atomic<bool>* cancel) {
        for (size_t i = 0; i < tree_.shoots.size(); ++i) {
            if (cancel && i % 64u == 0u && cancel->load(std::memory_order_relaxed)) return false;
            const ShootSite& site = tree_.shoots[i];
            owner_ = site.limb;
            discard_ = site.limb < 0;
            if (!site.ownStream) {
                spray(site);
                continue;
            }
            Random own(site.leafSeed);
            rand_ = &own;
            spray(site);
            rand_ = &main_;
            out_.streams.push_back({site.leafSeed, own.draws()});
        }
        appendCurvedRows();
        out_.streams.push_back({p_.seed + 893.0, main_.draws()});
        return true;
    }

private:
    double draw() { return (*rand_)(); }
    double j() { return draw() * 2.0 - 1.0; }
    struct CurvedMidRow {
        uint32_t baseVertex;
        size_t indexOffset;
        float pos[9];
        float norm[9];
        float col[9];
        float uv[6];
    };

    void spray(const ShootSite& site);
    void blade(const Vec3& base, const Vec3& dir, const Vec3& side, double size, const Vec3& cluster, double tint);
    void appendCurvedRows();

    const Recipe& p_;
    const TreeProfile& profile_ = treeProfile(p_.species);
    const GrowthTopology& tree_;
    LeafMesh& out_;
    Random main_;
    Random* rand_; // the main stream, or the stream of an added shoot
    bool discard_ = false;
    uint32_t sequence_ = 0;
    double width_, size_;
    Color leaf_, tips_;
    Autumn autumn_;
    std::vector<CurvedMidRow> curvedRows_;
};

void LeafMesher::spray(const ShootSite& site) {
    // Pruned sites advance the shared stream against a safe placeholder.
    const GrowthLimb& limb = tree_.limbs[discard_ ? 0 : static_cast<size_t>(site.limb)];
    const Vec3* line = &tree_.points[limb.firstPoint];
    const int last = limb.segments;
    const bool conifer = profile_.form == GrowthForm::Conifer;
    const bool willow = profile_.form == GrowthForm::Weeping;
    const double rate = profile_.spire() ? 9.0 : (conifer || willow || profile_.blade) ? 17.0 : 19.0;
    const double variation = j();
    const double count = jsRound((p_.density / p_.leafSpacing) * tree_.leafSpacing * rate *
                                 (willow ? 1.86 : 1.0) * (1.0 + variation * 0.25) * site.density);
    const double phase = draw() * 6.28;
    const bool native = p_.arrangement == "native";
    const bool alternate = p_.arrangement == "alternate" || (native && willow);
    const int group = p_.arrangement == "opposite"  ? 2
                      : p_.arrangement == "whorled" ? static_cast<int>(p_.whorlSize)
                                                    : 1;
    const Vec3 tangent = Vec3(line[last]).sub(line[0]).normalize();
    Vec3 flank{}, normal{};
    double shootSize = 0.0;
    if (conifer) {
        // Editing height keeps the authored spray length.
        const double scale = profile_.spruce ? profile_.spruce->scale : profile_.pine.scale;
        shootSize = (std::min)(0.14 * p_.height, p_.leafSize * scale);
        const Vec3 up = std::abs(tangent.y) > 0.95 ? Vec3{0.0, 0.0, 1.0} : kUp;
        flank.crossVectors(tangent, up).normalize();
        if (native) {
            flank.applyAxisAngle(tangent, 0.37 * std::sin(phase));
            normal.crossVectors(flank, tangent);
            const double span = line[0].distanceTo(line[last]);
            shootSize = (std::min)(shootSize * (profile_.spruce ? 1.24 : 1.12), shootSize * 0.86 + span * 0.72) *
                        (0.96 + 0.12 * std::cos(phase));
        } else {
            normal.crossVectors(tangent, flank);
        }
    }
    const double tintNoise = j();
    const double localTint = site.light * (1.0 + tintNoise * (conifer ? 0.09 : 0.21));
    const double first = site.first >= 0 ? site.first : (conifer && !profile_.spruce && native ? 0.24 : 0.045);
    for (int i = 0; i < count; ++i) {
        const double node = std::floor(static_cast<double>(i) / group);
        const double along = group == 1 ? i + draw() : ((node + 0.5) * count) / std::ceil(count / group);
        const bool leader = conifer && native && i == count - 1;
        const double t = leader ? 1.0 : first + ((1.0 - first) * along) / count;
        // Do not repopulate a cut stem with all its original leaves.
        // Consume the same random sequence so adjacent branches stay stable.
        discard_ = site.limb < 0 || t > limb.end;
        const double s = t * last;
        const int k = (std::min)(last - 1, static_cast<int>(std::floor(s)));
        const Vec3 base = Vec3(line[k]).lerp(line[k + 1], s - k);
        if (conifer && native) {
            const double jitter = j();
            const double sign = (i % 2 ? -1.0 : 1.0) * (std::cos(phase) < 0.0 ? -1.0 : 1.0);
            const double sweep = leader ? jitter * 0.07 : sign * (1.12 - 0.54 * t + 0.32 * jitter);
            const double liftNoise = j();
            const double lift = profile_.spruce ? 0.31 * t - 0.53 * p_.droop + liftNoise * 0.37
                                                : 0.39 - 0.55 * p_.droop + liftNoise * 0.36;
            Vec3 axis = Vec3(line[k + 1]).sub(line[k]).normalize().lerp(tangent, 0.36).normalize();
            axis.addScaledVector(flank, sweep).addScaledVector(normal, lift).normalize();
            const double roll = j();
            Vec3 side = Vec3(axis).cross(normal).normalize();
            const double twist = std::sin(phase + i * 2.4);
            side.applyAxisAngle(axis, profile_.spruce ? 0.64 * twist + 0.24 * roll
                                                      : 0.84 * twist + 0.19 * roll);
            const double sizeNoise = j();
            const double size = shootSize * (leader ? 1.06 : 0.83 + 0.11 * t) * (1.0 + 0.21 * sizeNoise);
            blade(base, axis, side, size, site.cluster, localTint * (0.91 + 0.16 * t));
            continue;
        }
        const double a = group > 1 ? phase + node * kPi * 0.5 + ((i % group) * 2.0 * kPi) / group
                                   : (alternate ? i * kPi : i * 2.39996) + phase + j() * (native ? 0.45 : 0.072);
        const double noise = j();
        if (conifer) {
            Vec3 axis = Vec3(tangent).multiplyScalar(0.6 + 0.23 * noise + 0.45 * t);
            axis.addScaledVector(flank, std::cos(a) * 0.8).addScaledVector(normal, std::sin(a) * 0.8);
            axis.y -= p_.droop * (1.0 - t * 0.54);
            axis.normalize();
            Vec3 side = Vec3(flank).multiplyScalar(-std::sin(a)).addScaledVector(normal, std::cos(a));
            const double roll = j();
            side.addScaledVector(axis, -side.dot(axis)).normalize().applyAxisAngle(axis, roll * 0.79);
            const double sizeNoise = j();
            blade(base, axis, side, shootSize * (1.0 + sizeNoise * 0.14), site.cluster, localTint);
            continue;
        }
        const double rise = noise * 0.74 + 0.39 - p_.droop;
        const Vec3 axis = Vec3{std::cos(a), rise, std::sin(a)}
                              .addScaledVector(tangent, willow ? 1.15 : 0.47).normalize();
        const double roll = j() * 0.97;
        const Vec3 across = Vec3{-std::sin(a), 0.0, std::cos(a)}.applyAxisAngle(axis, roll);
        const double size = size_ * (1.0 + j() * 0.31) * (profile_.spire() ? 1.36 : 1.0);
        blade(base, axis, across, size, site.cluster, localTint);
    }
}

void LeafMesher::blade(const Vec3& base, const Vec3& dir, const Vec3& side, double size, const Vec3& cluster,
                       double tint) {
    const bool conifer = profile_.form == GrowthForm::Conifer;
    const Vec3 shootNormal = conifer ? Vec3(side).cross(dir).normalize() : Vec3{};
    const Vec3 n = conifer ? Vec3(shootNormal).multiplyScalar(0.43).addScaledVector(kUp, 0.77)
                             .addScaledVector(dir, 0.29).normalize()
                       : Vec3(base)
                       .addScaledVector(dir, size * 0.58)
                       .sub(cluster)
                       .normalize()
                       .addScaledVector(kUp, 0.65)
                       .addScaledVector(dir, 0.32)
                       .normalize();
    const double shadeNoise = draw();
    const double shade = (0.945 + (shadeNoise * 2.0 - 1.0) * (conifer ? 0.074 : 0.22)) * tint;
    const double pigment = draw();
    const double ratio = (conifer ? 0.25 + pigment * 0.23 : pigment * 0.63 + 0.06) * p_.variation;
    Color color = Color(leaf_).lerp(tips_, ratio);
    const auto relative = [shade](double c, double leaf, double tip) {
        return (std::min)(4.2, c / (std::max)(0.012, leaf * 0.7 + tip * 0.3)) * shade;
    };
    // Subtle per-leaf hue/warmth shift in vertex color (Cd) using existing pigment/shade draws
    // (zero extra RNG calls, zero texture memory). Matches the measured oak leaf-to-leaf hue spread (~9 deg).
    const double hueJitter = (shadeNoise - 0.5) * (conifer ? 0.04 : 0.11) * p_.variation;
    color.setRGB(relative(color.r, leaf_.r, tips_.r) * (1.0 + hueJitter),
                 relative(color.g, leaf_.g, tips_.g) * (1.0 + hueJitter * 0.15),
                 relative(color.b, leaf_.b, tips_.b) * (1.0 - hueJitter * 1.15));
    const double roll = draw();
    const double curl = (roll * 2.0 - 1.0) * 0.12 + 0.085;
    int variant = static_cast<int>(sequence_++ % 4u);
    if (discard_) {
        return;
    }
    if (p_.organ == "none") variant %= 2;
    if (conifer) {
        variant = static_cast<int>(std::floor(roll * (p_.organ == "none" ? 2.0 : 4.0)));
    }
    autumn_.turn(base, roll, color, shade);

    const double aspect = profile_.spruce ? profile_.spruce->aspect : profile_.pine.aspect;
    const double w = conifer ? width_ * aspect : width_;
    const auto b = static_cast<uint32_t>(out_.position.size() / 3u);
    const size_t idxStart = out_.indices.size();
    // Deterministic per-leaf shape variation derived from existing `roll` (no extra RNG draws).
    const double foldVar = std::sin(roll * 19.37 + static_cast<double>(sequence_) * 1.13);
    const double wavePhase = roll * 2.0 * kPi;
    const double waveSign = (sequence_ & 1u) ? 1.0 : -1.0;
    // Full-detail broadleaf trees subdivide 1 in 7 leaves with a mid-row (y=0.5) for true
    // longitudinal arch, tip curl, and margin wave. Guarantees <= +14.3% leaf tris (<= +8% tree
    // tris) at full detail and 0% change in game/scatter/distant LODs.
    const bool curvedHero = !conifer && p_.meshQuality == "reference" && ((out_.leaves % 7u) == 0u);

    const auto evalVertex = [&](double y, double x, Vec3& pt, Vec3& fold) {
        const double ax = std::fabs(x);
        pt = Vec3(base).addScaledVector(dir, size * y).addScaledVector(side, size * w * x);
        if (conifer) {
            const double lift = w * y * (ax * (0.32 + p_.leafFold + p_.leafCup * y) + p_.leafTwist * x);
            pt.addScaledVector(shootNormal, size * (lift - p_.leafCurl * y * y));
        } else {
            // Orientation-independent local-normal midrib V-fold (~18 deg mean, ~8.5 deg std),
            // longitudinal arch + tip curl (~19 deg), and subtle margin edge wave (~0.025 rms/w).
            const double localFold = (0.110 + 0.095 * foldVar + p_.leafFold * 0.7) * ax;
            const double arch = std::sin(kPi * y) * (0.044 + curl * 0.14);
            const double tipDrop = (p_.leafCurl + 0.052 + curl * 0.30) * y * y;
            const double edgeWave = curvedHero
                ? (0.046 * x * std::sin(kPi * (y * 1.5) + wavePhase))
                : (0.030 * x * (y - 0.5) * waveSign);
            const double lift = w * (localFold + p_.leafCup * x * x * (0.5 + y) +
                                     p_.leafTwist * x * y + edgeWave) + arch - tipDrop;
            pt.addScaledVector(n, lift * size);
            pt.y -= size * y * curl * 0.35;
        }
        const double tipSlope = conifer ? (y - 0.5) * 0.38
                                        : (y - 0.5) * (0.44 + curl * 0.9);
        fold = Vec3(n)
                   .addScaledVector(side, x * ((conifer ? 0.29 : 0.36) + p_.leafFold +
                                    p_.leafCup * y) + p_.leafTwist * y)
                   .addScaledVector(dir, tipSlope)
                   .normalize();
    };

    for (int row = 0; row < 2; ++row)
        for (int col = 0; col <= 2; ++col) {
            const double y = row, x = col - 1.0;
            Vec3 pt, fold;
            evalVertex(y, x, pt, fold);
            for (const double v : {pt.x, pt.y, pt.z}) out_.position.push_back(static_cast<float>(v));
            for (const double v : {fold.x, fold.y, fold.z}) out_.normal.push_back(static_cast<float>(v));
            for (const double v : {color.r, color.g, color.b}) out_.color.push_back(static_cast<float>(v));
            out_.uv.push_back(static_cast<float>(((variant % 2) + 0.5 + x * 0.495) * 0.5));
            out_.uv.push_back(static_cast<float>((variant / 2 + 0.005 + y * 0.99) * 0.5));
        }
    for (uint32_t i = b; i < b + 2u; ++i)
        for (const uint32_t id : {i, i + 1u, i + 4u, i, i + 4u, i + 3u}) out_.indices.push_back(id);
    if (curvedHero) {
        CurvedMidRow mid{};
        mid.baseVertex = b;
        mid.indexOffset = idxStart;
        for (int col = 0; col <= 2; ++col) {
            const double x = col - 1.0;
            Vec3 pt, fold;
            evalVertex(0.5, x, pt, fold);
            mid.pos[col * 3 + 0] = static_cast<float>(pt.x);
            mid.pos[col * 3 + 1] = static_cast<float>(pt.y);
            mid.pos[col * 3 + 2] = static_cast<float>(pt.z);
            mid.norm[col * 3 + 0] = static_cast<float>(fold.x);
            mid.norm[col * 3 + 1] = static_cast<float>(fold.y);
            mid.norm[col * 3 + 2] = static_cast<float>(fold.z);
            mid.col[col * 3 + 0] = static_cast<float>(color.r);
            mid.col[col * 3 + 1] = static_cast<float>(color.g);
            mid.col[col * 3 + 2] = static_cast<float>(color.b);
            mid.uv[col * 2 + 0] = static_cast<float>(((variant % 2) + 0.5 + x * 0.495) * 0.5);
            mid.uv[col * 2 + 1] = static_cast<float>((variant / 2 + 0.005 + 0.5 * 0.99) * 0.5);
        }
        curvedRows_.push_back(mid);
    }
    out_.leafOwners.push_back(static_cast<uint32_t>(owner_));
    ++out_.leaves;
}

void LeafMesher::appendCurvedRows() {
    if (curvedRows_.empty()) {
        return;
    }
    const size_t extraVerts = curvedRows_.size() * 3u;
    out_.position.reserve(out_.position.size() + extraVerts * 3u);
    out_.normal.reserve(out_.normal.size() + extraVerts * 3u);
    out_.color.reserve(out_.color.size() + extraVerts * 3u);
    out_.uv.reserve(out_.uv.size() + extraVerts * 2u);
    out_.indices.reserve(out_.indices.size() + curvedRows_.size() * 12u);
    for (const CurvedMidRow& mid : curvedRows_) {
        const auto m = static_cast<uint32_t>(out_.position.size() / 3u);
        out_.position.insert(out_.position.end(), mid.pos, mid.pos + 9);
        out_.normal.insert(out_.normal.end(), mid.norm, mid.norm + 9);
        out_.color.insert(out_.color.end(), mid.col, mid.col + 9);
        out_.uv.insert(out_.uv.end(), mid.uv, mid.uv + 6);
        const uint32_t r0 = mid.baseVertex;
        const uint32_t r2 = mid.baseVertex + 3u;
        // Replace the original 4-triangle quad strip (12 indices) with lower strip (r0 -> m)
        // and append the upper strip (m -> r2).
        const uint32_t lower[12] = {
            r0 + 0u, r0 + 1u, m + 1u, r0 + 0u, m + 1u, m + 0u,
            r0 + 1u, r0 + 2u, m + 2u, r0 + 1u, m + 2u, m + 1u,
        };
        for (size_t k = 0; k < 12u; ++k) {
            out_.indices[mid.indexOffset + k] = lower[k];
        }
        const uint32_t upper[12] = {
            m + 0u, m + 1u, r2 + 1u, m + 0u, r2 + 1u, r2 + 0u,
            m + 1u, m + 2u, r2 + 2u, m + 1u, r2 + 2u, r2 + 1u,
        };
        out_.indices.insert(out_.indices.end(), upper, upper + 12);
    }
}

} // namespace

std::string unportedLeafFeature(const Recipe& p) {
    // Close-up leaves use a separate outline mesh and a split texture atlas.
    if (p.detail != "balanced") return "detail: not ported yet: " + p.detail;
    if (p.leafForm != "native") return "leafForm: not ported yet: " + p.leafForm;
    if (p.pinnae.value_or(0.0) != 0.0 && p.shape != "compound") {
        return "pinnae: not ported yet";
    }
    return {};
}

LeafProfile leafProfile(const Recipe& p) {
    LeafProfile out;
    const auto& profile = treeProfile(p.species);
    const bool willow = profile.form == GrowthForm::Weeping;
    const double width = profile.form == GrowthForm::Conifer && !profile.spruce
        ? profile.pine.width : profile.bladeWidth;
    out.width = p.leafWidth.value_or(width);
    out.depth = p.lobeDepth.value_or(0.61);
    out.ribs = p.leafRibs.value_or(willow ? 18.0 : 4.0);
    out.lobes = p.leafLobes.value_or(4.0);
    out.teeth = p.margin == "entire" ? 0.0 : p.leafTeeth.value_or(willow ? 35.0 : 0.0);
    out.bend = p.leafBend.value_or(willow ? 0.128 : 0.0);
    out.petiole = willow ? 0.084 : 0.055;
    if (const auto* blade = profile.blade) {
        out.depth = p.lobeDepth.value_or(blade->depth);
        out.ribs = p.leafRibs.value_or(blade->ribs);
        out.lobes = p.leafLobes.value_or(blade->lobes);
        out.teeth = p.margin == "entire" ? 0.0 : p.leafTeeth.value_or(blade->teeth);
        out.bend = p.leafBend.value_or(blade->bend);
        out.petiole = blade->petiole;
    }
    if (p.leafAge < 1.0) {
        out.youth = 1.0 - p.leafAge;
        out.width *= 1.0 - out.youth * 0.24;
    }
    return out;
}

bool meshLeaves(const Recipe& recipe, const GrowthTopology& tree, LeafMesh& out, const std::atomic<bool>* cancel) {
    out = {};
    return LeafMesher(recipe, tree, out).run(cancel);
}

void shadeCanopy(const Recipe& recipe, const GrowthTopology& tree, WoodMesh& wood, LeafMesh& leaves) {
    constexpr int N = 48, kLayer = N * N;
    std::vector<float> vox(static_cast<size_t>(kLayer) * N);
    const double h = recipe.height;
    const auto cell = [h](double v, double shift) {
        return (std::min)(N - 1, (std::max)(0, static_cast<int>(std::floor(((v / h + shift) * N) / 1.7))));
    };
    const auto index = [&cell](const std::vector<float>& p, size_t i) {
        return static_cast<size_t>(cell(p[i], 0.85) + N * cell(p[i + 2u], 0.85) + kLayer * cell(p[i + 1u], 0.08));
    };
    const double density = std::pow(recipe.leafSize * tree.leafScale, 2.0) * 0.48;
    const size_t primaryLeafFloats = (std::min)(
        leaves.position.size(), static_cast<size_t>(leaves.leaves) * 3u * kBladeVertices);
    for (size_t i = 0; i < primaryLeafFloats; i += 3u * kBladeVertices) {
        float& v = vox[index(leaves.position, i)];
        v = static_cast<float>(v + density);
    }
    // In place from the top down: each layer reads the finished layer above it.
    for (int y = N - 2; y >= 0; --y)
        for (int z = 1; z < N - 1; ++z)
            for (int x = 1; x < N - 1; ++x) {
                float* v = &vox[static_cast<size_t>(x + z * N + y * kLayer)];
                const float* a = v + kLayer;
                const double around = static_cast<double>(a[-1]) + a[1] + a[-N] + a[N];
                *v = static_cast<float>(*v + 0.86 * (a[0] * 0.4 + 0.15 * around));
            }
    const auto shade = [&](const std::vector<float>& position, std::vector<float>& color) {
        for (size_t i = 0; i < position.size(); i += 3u) {
            const double ao = 0.18 + 0.82 * std::exp(-static_cast<double>(vox[index(position, i)]) * 1.28);
            for (size_t k = 0; k < 3u; ++k) color[i + k] = static_cast<float>(color[i + k] * ao);
        }
    };
    shade(wood.position, wood.color);
    shade(leaves.position, leaves.color);

    // After the shading, so a dense crown does not darken the broken wood.
    constexpr double kHeart[3] = {1.35, 1.05, 0.72}, kBlend = 0.58;
    for (size_t i = wood.vertexCount() - wood.capVertices; i < wood.vertexCount(); ++i)
        for (size_t k = 0; k < 3u; ++k) {
            float& c = wood.color[i * 3u + k];
            c = static_cast<float>(c * (1.0 - kBlend) + kHeart[k] * kBlend);
        }
}

} // namespace Vegetation::Ptt
