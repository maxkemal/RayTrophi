// Mesh stage: trunk, limbs, junction collars, surface roots and cut tips.
// Ported from ProcThreeTree src/{grow,junction,surface-roots}.js, commit
// 3f0e5cf63ac037567bad71b8d886efa21f92c377 (MIT, Copyright (c) 2026 SamG-Coder and contributors).
// Texts: assets/licenses/procthreetree.

#include "Vegetation/PttBark.h"
#include "TreeProfiles.h"
#include "Vegetation/PttColor.h"
#include "Vegetation/PttGrow.h"
#include "Vegetation/PttGrowShared.h"
#include "Vegetation/PttRandom.h"
#include "AustralianCrown.h"

#include <limits>
#include <optional>

namespace Vegetation::Ptt {
namespace {

constexpr double kTwoPi = 2.0 * kPi;

// Attributes are Float32Array upstream and are read back while the mesh grows.
class Batch {
public:
    explicit Batch(WoodMesh& mesh) : m_(mesh) {}

    uint32_t count() const { return m_.vertexCount(); }
    void vertex(const Vec3& p, const Vec3& n, double u, double v, const Vec3& c) {
        push(m_.position, p);
        push(m_.normal, n);
        push(m_.color, c);
        m_.uv.push_back(static_cast<float>(u));
        m_.uv.push_back(static_cast<float>(v));
        m_.joint.insert(m_.joint.end(), 3u, 0.0f);
        m_.youngSkin.push_back(0.0f);
    }
    void triangle(uint32_t a, uint32_t b, uint32_t c) { m_.indices.insert(m_.indices.end(), {a, b, c}); }
    void quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        triangle(a, b, c);
        triangle(a, c, d);
    }
    static Vec3 read(const std::vector<float>& data, size_t i) {
        return {data[i * 3u], data[i * 3u + 1u], data[i * 3u + 2u]};
    }
    static void write(std::vector<float>& data, size_t i, const Vec3& v) {
        data[i * 3u] = static_cast<float>(v.x);
        data[i * 3u + 1u] = static_cast<float>(v.y);
        data[i * 3u + 2u] = static_cast<float>(v.z);
    }

private:
    static void push(std::vector<float>& data, const Vec3& v) {
        data.insert(data.end(), {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)});
    }
    WoodMesh& m_;
};

// The trunk grid starts at vertex 0.
struct Trunk {
    std::vector<Vec3> path;
    int sides = 0;
    double loops = 0.0;
};

struct Surface {
    Vec3 position, normal, tint;
    double u = 0.0, v = 0.0;
};

struct TipCap {
    uint32_t rim = 0;
    int sides = 0;
    Vec3 direction, u, v, centre;
    double phase = 0.0, tileHeight = 0.0;
};

struct Junction {
    Vec3 tangent, out, across, origin, d;
    double rise = 0.0, pitch = 0.0, centre = 0.0, row = 0.0, r = 0.0, angle = 0.0;
    int k = 0;
};
constexpr int kCollarRows = 5;

class WoodMesher {
public:
    WoodMesher(const Recipe& p, const GrowthTopology& tree, WoodMesh& mesh)
        : p_(p), tree_(tree), mesh_(mesh), wood_(mesh), noise_(p.seed + 13.0), bark_(noise_, p),
          rootRng_(stream(0x4f1bbcddu)), rootRelief_(stream(0x221b1097u)), rootForks_(stream(0x2c359b1u)) {
        const Color young = colorFromHex(p.youngBark), old = colorFromHex(p.bark);
        young_ = {(std::min)(5.0, young.r / (std::max)(0.025, old.r)),
                  (std::min)(5.0, young.g / (std::max)(0.025, old.g)),
                  (std::min)(5.0, young.b / (std::max)(0.025, old.b))};
    }

    bool run(const std::atomic<bool>* cancel);

private:
    struct RootSection {
        Vec3 centre;
        double halfWidth = 0.0, height = 0.0;
    };

    double stream(uint32_t mask) const { return static_cast<double>(static_cast<int32_t>(toUint32(p_.seed) ^ mask)); }
    void limb(const GrowthLimb& limb, int parentGrid);

    Surface surface(double row, double col) const;
    std::optional<Junction> junction(double t, const std::vector<Vec3>& points, double radius) const;
    void fitJunction(const Junction& j, uint32_t start, int sides, const std::vector<Vec3>& points, double tileHeight);

    void root(const GrowthLimb& limb);
    double collar(Vec3& direction) const;
    void blendRoot(const Vec3& position, Vec3& normal, Color& colour, double startAngle, Vec3& joint) const;
    std::vector<RootSection> traceRoot(const Vec3& base, const Vec3& direction, double length, double width, bool low,
                                       double foot, bool fork);
    void peelBark();
    void capTips();

    const Recipe& p_;
    const TreeProfile& profile_ = treeProfile(p_.species);
    const GrowthTopology& tree_;
    WoodMesh& mesh_;
    Batch wood_;
    NoiseSource noise_;
    BarkField bark_;
    Trunk trunk_;
    std::vector<TipCap> tips_;
    Vec3 young_;
    Random rootRng_, rootRelief_, rootForks_;
    std::vector<Vec3> rim_;
    int rootIndex_ = 0, shallowRoot_ = 0;
};

// Tessellation changes neither the attachments nor the random streams.
void WoodMesher::limb(const GrowthLimb& limb, int parentGrid) {
    const int level = limb.level, sides = limb.sides;
    const double radius = limb.radius, phase = limb.phase, h = p_.height;
    const std::vector<Vec3> points = woodAxis(p_, tree_, limb);
    const int segments = static_cast<int>(points.size()) - 1;

    const auto* dense = Australian::profile(p_);
    const bool grounded = p_.species != "Mountain Cabbage Tree";
    const bool twistedTrunk = !level && p_.species.starts_with("Polylepis ");
    const double circumference = kTwoPi * radius;
    const double loops = (std::max)(1.0, jsRound(circumference / (0.91 * p_.barkScale)));
    const double tileHeight = (std::min)(1.14 * p_.barkScale, (std::max)(0.15, circumference * 1.6));
    if (!level) trunk_ = {points, sides, loops};
    const std::optional<Junction> join =
        level == 1 && parentGrid == 0 && limb.attach != 0.0
            ? junction(limb.attach, points, radius) : std::nullopt;
    const int extra = join ? kCollarRows : 0;
    const uint32_t start = wood_.count();
    const auto stride = static_cast<uint32_t>(sides + 1);
    mesh_.grids.push_back({segments, sides, level, parentGrid, limb.attach, extra});

    // Placeholder rows, positioned by fitJunction().
    for (int j = 0; j < extra; ++j)
        for (int s = 0; s <= sides; ++s) {
            const uint32_t a = wood_.count();
            wood_.vertex(points[0], kUp, 0.0, 0.0, kUp);
            if (s) wood_.quad(a - 1u, a, a + stride, a + stride - 1u);
        }

    const double tipFloor = limb.tip >= 0 ? limb.tip :
        (level ? clamp(p_.tipRadius, 0.01, 0.5) : 0.027);
    Vec3 axis{1.0, 0.0, 0.0};
    double distance = 0.0;
    for (int i = 0; i <= segments; ++i) {
        const Vec3& point = points[static_cast<size_t>(i)];
        const double t = limb.end < 1 ?
            (std::min)(limb.end, double(i) / woodSegments(p_, limb)) : double(i) / segments;
        Vec3 dir = Vec3(points[static_cast<size_t>((std::min)(i + 1, segments))])
                       .sub(points[static_cast<size_t>((std::max)(0, i - 1))]);
        if (dir.lengthSq() < 1e-12) dir.set(0.0, 1.0, 0.0);
        else dir.normalize();
        if (i) distance += point.distanceTo(points[static_cast<size_t>(i) - 1u]);
        if (std::fabs(axis.dot(dir)) > 0.98) axis = kUp;
        axis.addScaledVector(dir, -axis.dot(dir));
        if (axis.lengthSq() < 1e-12) axis.set(1.0, 0.0, 0.0);
        else axis.normalize();
        Vec3 other = Vec3(dir).cross(axis);
        if (other.lengthSq() < 1e-12) other.set(0.0, 0.0, 1.0);
        else other.normalize();
        const double collarScale = level && level < 3 ? 1.0 + 0.28 * std::exp(-t * 15.0) : 1.0;
        const double power = level ? 0.86 : profile_.trunkTaper;
        double rad = radius * collarScale * (tipFloor + (1.0 - tipFloor) * std::pow(1.0 - t, power));
        if (dense && !level) {
            rad = radius * Australian::boleRadius(*dense, p_.start, t);
        } else if (dense && level == 1 && limb.id.starts_with("t/arm")) {
            rad = radius * 0.095 + rad * (1 - 0.095);
        }
        if (p_.cutHeight > 0 && (!level || (level == 1 && limb.id.starts_with("t/cut")))) {
            const double ratio = level ? 0.84 :
                ((std::min)(p_.height, p_.cutHeight) < 0.6 ? 0.94 : 0.72);
            rad = radius * ratio + rad * (1.0 - ratio);
        }
        if (level == 3 && profile_.form == GrowthForm::Conifer) {
            rad = radius * 0.49 + rad * (1.0 - 0.49);
        }
        const double flare = level ? 0.0 : p_.flare * std::exp(-t * 20.0);

        for (int s = 0; s <= sides; ++s) {
            const double a = (s * 2 * kPi) / sides;
            const double ca = std::cos(a), sa = std::sin(a);
            Vec3 n = Vec3(axis).multiplyScalar(ca).addScaledVector(other, sa);
            const double fluting =
                0.029 * std::sin(13.0 * a + 5.0 * t + phase) + 0.019 * std::sin(9.0 * a - 6.0 * t + phase);
            const double ripple =
                level ? 0.0
                      : 0.012 * std::sin(23.0 * a + std::sin(9.0 * t + phase) * 2.0 + std::sin(41.0 * t)) +
                            0.007 * std::sin(29.0 * a + t * 25.0 + phase) + 0.003 * std::cos(a * 44.0 + 12.0 * t);
            const bool bands = !level && p_.barkType == "paper";
            double k = (bands ? 0.31 : 1.0) * (ripple + fluting)
                     + 1.0 + 0.056 * std::sin(5.0 * a + 3.0 * t)
                     + 0.035 * std::cos(3.0 * a - 2.0 * t)
                     + flare * (1.0 + (grounded ? 0.35 : 0.56) * std::cos(9.0 * a + 2.0 * t));
            if (twistedTrunk) {
                k += 0.16 * std::sin(6 * a + 12 * t) + 0.083 * std::cos(4 * a - 7 * t);
            }
            if (!level && t < 0.29 && profile_.crown && profile_.crown->buttress) {
                // ProcThreeTree grow.js blends seven root fins into the lower trunk.
                const double angle = 7 * a + 0.55 * std::sin(10 * t);
                const double ridge = std::pow(0.5 + 0.5 * std::cos(angle), 12);
                k += ridge * (1.6 + 2.25 * p_.flare) * std::pow(1 - t / 0.29, 2.6);
            }
            const double around = static_cast<double>(s) / sides;
            double u = around * loops + phase;
            double v = distance / tileHeight + phase;
            double reliefOffset = 0.0, stain = 0.0;
            if (!level) {
                const double drift = noise_.noise(around, t, 5, 11) - 0.5;
                u += 0.12 * drift + 0.14 * std::sin(9.0 * t + phase);
                v += (bands ? 0.055 : 0.78) * (0.16 * drift + 0.073 * std::cos(3.0 * a + 4.0 * t));
                if (bark_.displacesTrunk()) {
                    reliefOffset = (std::min)(0.019 * p_.barkScale, rad * 0.065)
                                 * bark_.sample(u, v).relief;
                }
                stain = noise_.noise(around, t, 8, 6) - 0.5;
            }
            const double upper = p_.barkTransition < 1.0
                                     ? smoothstep(point.y / h + 0.062 * stain, p_.barkTransition - 0.052,
                                                  p_.barkTransition + 0.074)
                                     : 0.0;
            const double age = (std::max)(upper, (std::min)(1.0, (level + t) * 0.44) * p_.twigSmooth);
            reliefOffset *= 1.0 - age;
            Vec3 ring = Vec3(point).addScaledVector(n, k * rad + reliefOffset);
            ring.y = grounded && !level && !i ? 0.0 : (std::max)(0.0, ring.y);
            const double clearance = ring.y;
            const double moss = p_.weathering * (std::max)(0.0, 1.0 - clearance / (h * 0.21)) *
                                (0.6 + 0.4 * std::sin(a * 4.0 + phase + t * 15.0));
            const double ao = (0.6 + 0.4 * (std::min)(1.0, t * 7.0)) *
                              (0.68 + 0.32 * (std::min)(1.0, clearance / (0.06 * h)));
            const double tint = ao * (1.0 + stain * 0.49);
            Vec3 c{tint * (1.0 - 0.52 * moss), tint * (1.0 + 0.09 * moss), tint * (1.0 - 0.45 * moss)};
            if (age > 0.0) {
                const double strength = upper > 0.001 ? 1.0 : 0.38;
                c.x *= 1.0 + (young_.x - 1.0) * age * strength;
                c.y *= 1.0 + (young_.y - 1.0) * age * strength;
                c.z *= 1.0 + (young_.z - 1.0) * age * strength;
            }
            const double slope = 0.12 * std::sin(5.0 * a + 3.0 * t) + 0.1 * std::cos(13.0 * a + 5.0 * t + phase) +
                                 flare * 0.39 * std::sin(9.0 * a + 2.0 * t);
            n.addScaledVector(axis, -slope * sa)
                .addScaledVector(other, slope * ca)
                .addScaledVector(dir, level ? 0.05 : 0.065 + flare * 0.38)
                .normalize();
            const uint32_t b = wood_.count();
            wood_.vertex(ring, n, u, v, c);
            mesh_.youngSkin[b] = static_cast<float>(age);
            if (i && s) wood_.quad(b - stride - 1u, b - stride, b, b - 1u);
        }
    }

    // Tip faces follow every grid, so their planar UVs leave the last bark ring alone.
    if ((!level && p_.cutHeight > 0) || (level && (tipFloor > 0.027 || limb.end < 1))) {
        TipCap tip;
        tip.rim = start + static_cast<uint32_t>(extra + segments) * stride;
        tip.sides = sides;
        tip.centre = points.back();
        tip.phase = phase;
        tip.tileHeight = tileHeight;
        tip.direction = Vec3(points.back()).sub(points[static_cast<size_t>((std::max)(0, segments - 1))]);
        if (tip.direction.lengthSq() < 1e-12) tip.direction.set(0.0, 1.0, 0.0);
        else tip.direction.normalize();
        tip.u = Vec3(axis).addScaledVector(tip.direction, -axis.dot(tip.direction));
        if (tip.u.lengthSq() < 1e-12) {
            tip.u = Vec3{1.0, 0.0, 0.0}.addScaledVector(tip.direction, -tip.direction.x);
            if (tip.u.lengthSq() < 1e-12) tip.u.set(0.0, 0.0, 1.0);
        }
        tip.u.normalize();
        tip.v = Vec3(tip.direction).cross(tip.u);
        if (tip.v.lengthSq() < 1e-12) tip.v.set(0.0, 1.0, 0.0);
        else tip.v.normalize();
        tips_.push_back(tip);
    }
    if (join) fitJunction(*join, start, sides, points, tileHeight);
}

// Samples the same two triangles as the trunk mesh. The column is unwrapped first, so a socket
// crossing the UV seam does not smear the grain.
Surface WoodMesher::surface(double row, double col) const {
    Surface out;
    if (!std::isfinite(row) || !std::isfinite(col)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        out.position = out.normal = out.tint = {nan, nan, nan};
        out.u = out.v = nan;
        return out;
    }
    const double turn = std::floor(col / trunk_.sides);
    col -= trunk_.sides * turn;
    const size_t stride = static_cast<size_t>(trunk_.sides) + 1u;
    const size_t a = static_cast<size_t>(std::floor(row)) * stride + static_cast<size_t>(std::floor(col));
    const double u = std::fmod(col, 1.0), v = std::fmod(row, 1.0);
    const size_t b = a + (u > v ? 1u : stride), c = a + stride + 1u;
    const double w0 = 1.0 - (std::max)(u, v), w1 = std::fabs(u - v), w2 = (std::min)(u, v);
    const auto read = [&](const std::vector<float>& data, size_t j, size_t n) {
        // Rounding can put the column on the seam, where c may lie past the mesh with zero weight.
        const auto value = [&](size_t i) {
            return i * n + j < data.size() ? static_cast<double>(data[i * n + j]) : 0.0;
        };
        return value(a) * w0 + value(b) * w1 + value(c) * w2;
    };
    const auto vec = [&](const std::vector<float>& data) {
        return Vec3{read(data, 0u, 3u), read(data, 1u, 3u), read(data, 2u, 3u)};
    };
    out.position = vec(mesh_.position);
    out.normal = vec(mesh_.normal).normalize();
    out.tint = vec(mesh_.color);
    out.u = read(mesh_.uv, 0u, 2u) + turn * trunk_.loops;
    out.v = read(mesh_.uv, 1u, 2u);
    return out;
}

// Finds the first ring of a branch that clears the trunk, in the trunk's own frame.
std::optional<Junction> WoodMesher::junction(double t, const std::vector<Vec3>& points, double radius) const {
    if (!(t > 0.05 && t < 0.97)) return std::nullopt;
    const std::vector<Vec3>& path = trunk_.path;
    const int sides = trunk_.sides, rows = static_cast<int>(path.size());
    Junction j;
    j.row = t * (rows - 1);
    const int i = (std::max)(1, (std::min)(rows - 2, static_cast<int>(jsRound(j.row))));
    const Vec3 &above = path[static_cast<size_t>(i) + 1u], &below = path[static_cast<size_t>(i) - 1u];
    j.tangent = Vec3(above).sub(below);
    if (j.tangent.lengthSq() < 1e-12) return std::nullopt;
    j.tangent.normalize();
    const auto spoke = [&](double s) {
        const auto index = static_cast<size_t>(i * (sides + 1) + static_cast<int>(jsRound(s)));
        return Batch::read(mesh_.position, index).sub(path[static_cast<size_t>(i)]);
    };
    Vec3 x = spoke(0.0);
    j.r = (x.length() + spoke(sides / 2.0).length() + spoke(sides / 4.0).length() +
           spoke((3.0 * sides) / 4.0).length()) /
          4.0;
    if (radius > 0.95 * j.r || radius < 0.06 * j.r) return std::nullopt;
    if (x.lengthSq() < 1e-12 || !std::isfinite(j.r)) return std::nullopt;
    x.normalize();
    Vec3 y = Vec3(j.tangent).cross(x);
    if (y.lengthSq() < 1e-12) return std::nullopt;
    y.normalize();
    for (int k = 1; k <= (static_cast<double>(points.size()) - 1.0) * 0.6; ++k) {
        Vec3 d = Vec3(points[static_cast<size_t>(k)]).sub(points[0]);
        Vec3 out = Vec3(d).addScaledVector(j.tangent, -d.dot(j.tangent));
        if (out.length() < j.r + 1.3 * radius) continue;
        out.normalize();
        d.normalize();
        const double sine = d.dot(out);
        if (sine < 0.27) return std::nullopt;
        j.rise = d.dot(j.tangent) / sine;
        j.pitch = above.distanceTo(below) / 2.0;
        j.centre = j.row + (j.r * j.rise) / j.pitch;
        if (j.centre + (1.7 * radius) / (j.pitch * sine) >= rows - 1) return std::nullopt;
        j.angle = std::atan2(out.dot(y), out.dot(x));
        j.across = Vec3(j.tangent).cross(out);
        j.out = out;
        j.origin = points[0];
        j.d = d;
        j.k = k;
        return j;
    }
    return std::nullopt;
}

void WoodMesher::fitJunction(const Junction& j, uint32_t start, int sides, const std::vector<Vec3>& points,
                             double tileHeight) {
    const int rows = j.k + kCollarRows;
    const double lastRow = static_cast<double>(trunk_.path.size()) - 1.001;
    const auto stride = static_cast<uint32_t>(sides + 1);
    for (int s = 0; s <= sides; ++s) {
        const uint32_t end = start + static_cast<uint32_t>(rows) * stride + static_cast<uint32_t>(s);
        const Vec3 tip = Batch::read(mesh_.position, end);
        const Vec3 offset = Vec3(tip).sub(points[static_cast<size_t>(j.k)]);

        // Footprint: the offset around the limb as fractional trunk rows and columns.
        const double vertical = offset.dot(j.tangent) - j.rise * offset.dot(j.out);
        const double bend = std::asin(clamp((1.47 * offset.dot(j.across)) / j.r, -0.96, 0.96));
        const double footRow = clamp(
            j.centre + (vertical * (vertical < 0.0 ? 1.68 : 1.38) - j.rise * j.r * (1.0 - std::cos(bend))) / j.pitch,
            0.0, lastRow);
        const Surface base = surface(footRow, ((j.angle + bend) * trunk_.sides) / kTwoPi);

        const Vec3 normal = Batch::read(mesh_.normal, end), tint = Batch::read(mesh_.color, end);
        // Start just under the bark and bend from the trunk's tangent plane into the branch.
        const double r = offset.length();
        const Vec3 root = Vec3(base.position).addScaledVector(base.normal, -0.09 * r);
        Vec3 a = Vec3(base.position).lerp(tip, 0.57);
        a.addScaledVector(base.normal, -Vec3(a).sub(base.position).dot(base.normal) + 0.09 * r);
        const double len = tip.distanceTo(root);
        const Vec3 b = Vec3(tip).addScaledVector(j.d, -(std::min)(0.38 * len, 1.22 * r));
        for (int row = 0; row <= rows; ++row) {
            const uint32_t id = start + static_cast<uint32_t>(row) * stride + static_cast<uint32_t>(s);
            const double t = static_cast<double>(row) / rows, f = 1.0 - t;
            const double w = smoothstep(t, 0.12, 0.93);
            const Vec3 point = Vec3(root)
                                   .multiplyScalar(f * f * f)
                                   .addScaledVector(a, 3.0 * t * f * f)
                                   .addScaledVector(b, 3.0 * t * t * f)
                                   .addScaledVector(tip, t * t * t);
            Batch::write(mesh_.position, id, point);
            Batch::write(mesh_.normal, id, Vec3(base.normal).lerp(normal, w).normalize());
            Batch::write(mesh_.color, id, Vec3(base.tint).lerp(tint, w));
            mesh_.uv[id * 2u] = mesh_.uv[end * 2u];
            mesh_.uv[id * 2u + 1u] =
                static_cast<float>(static_cast<double>(mesh_.uv[end * 2u + 1u]) - (f * len) / tileHeight);

            // Continue the trunk's bark over the lip instead of stretching one texel along it.
            const Vec3 from = Vec3(point).sub(j.origin);
            const double turn = std::atan2(from.dot(j.across), from.dot(j.out));
            const double distance = point.distanceTo(base.position);
            const double height = from.dot(j.tangent) - j.rise * j.r;
            const double side = from.dot(j.across);
            const double roll = (distance * 0.31) / (std::max)(0.001, jsHypot(side, height));
            const double v = clamp(j.row + (from.dot(j.tangent) - roll * height) / j.pitch, 0.0, lastRow);
            const double u = ((j.angle + turn - (roll * side) / j.r) * trunk_.sides) / kTwoPi;
            const Surface grain = surface(v, u);
            Batch::write(mesh_.joint, id, {grain.u, grain.v, 1.0 - smoothstep(t, 0.06, 0.55)});
        }
    }
}

// Turns the direction towards the strongest nearby buttress and returns the trunk radius there.
double WoodMesher::collar(Vec3& direction) const {
    double best = -std::numeric_limits<double>::infinity();
    const Vec3* foot = nullptr;
    for (const Vec3& v : rim_) {
        const double radius = v.length();
        const double alignment = direction.dot(v) / radius;
        if (alignment < 0.97) continue;
        const double score = radius + p_.radius * 5.0 * (alignment - 1.0);
        if (score > best) {
            best = score;
            foot = &v;
        }
    }
    if (!foot) return p_.radius;
    direction = Vec3(*foot).normalize();
    return foot->length();
}

void WoodMesher::blendRoot(const Vec3& position, Vec3& normal, Color& colour, double startAngle, Vec3& joint) const {
    const std::vector<Vec3>& path = trunk_.path;
    size_t i = 0;
    while (i + 2u < path.size() && path[i + 1u].y < position.y) ++i;
    const double t = clamp((position.y - path[i].y) / (std::max)(0.0001, path[i + 1u].y - path[i].y), 0.0, 0.999);
    const Vec3 centre = Vec3(path[i]).lerp(path[i + 1u], t);
    const double offset = std::atan2(centre.z - position.z, position.x - centre.x) - startAngle;
    const double angle = startAngle + std::atan2(std::sin(offset), std::cos(offset));
    const Surface base = surface(static_cast<double>(i) + t, (angle * trunk_.sides) / kTwoPi);
    const double mix = 1.0 - smoothstep(position.distanceTo(base.position) / p_.radius, 0.08, 0.94);
    if (mix == 0.0) return;
    joint = {base.u, base.v, mix};
    colour.lerp(Color{base.tint.x, base.tint.y, base.tint.z}, mix);
    normal.lerp(base.normal, mix).normalize();
}

std::vector<WoodMesher::RootSection> WoodMesher::traceRoot(const Vec3& base, const Vec3& direction, double length,
                                                           double width, bool low, double foot, bool fork) {
    Random& rng = fork ? rootForks_ : rootRng_;
    const double r = p_.radius;
    const Vec3 side = Vec3(direction).cross(kUp);
    const double phase = rng() * 2.0 * kPi;
    const double startAngle = std::atan2(-direction.z, direction.x);
    const double curve = (rng() - 0.5) * 0.24;
    const double drift = (rng() - 0.5) * 0.43;
    const bool compact = p_.surfaceRoots == 0.0, closeup = p_.detail == "closeup";
    const int segments = fork || compact ? 8 : closeup ? 24 : 16;
    const int sides = fork ? 8 : compact ? 10 : closeup ? 16 : 12;
    mesh_.grids.push_back({segments, sides, fork ? 2 : 1, -1, 0.0, 0});

    std::vector<RootSection> sections;
    for (int i = 0; i <= segments; ++i) {
        const double t = static_cast<double>(i) / segments;
        const double d = length * t;
        const double bend = t * (curve * std::sin(7.0 * t + phase) + drift * t + 0.018 * std::sin(14.0 * t - phase));
        const double taper = 0.008 + 0.992 * (1.0 - 0.49 * t) * std::sqrt(1.0 - std::pow(t, 5.0));
        const double swell = 1.0 + 0.136 * std::sin(11.0 * t + phase) + 0.064 * std::sin(19.0 * t - phase);
        const double shoulder = fork ? 0.0 : 1.0 - smoothstep(d, 0.0, foot + r * 1.2);
        // The open first ring stays buried inside its parent.
        const double inlet = i == 0 ? (fork ? 0.38 : 0.51) : 1.0;
        RootSection section;
        section.centre = Vec3(base).addScaledVector(direction, d).addScaledVector(side, length * bend);
        section.halfWidth = width * taper * swell * (1.0 + 0.59 * shoulder) * inlet;
        const double crest =
            low ? 0.25 + 0.065 * std::sin(13.0 * t + phase) : 0.94 + 0.16 * std::sin(8.0 * t + phase);
        section.height = section.halfWidth * (crest + (low ? 0.13 : 1.38) * shoulder) *
                         (1.0 - 0.99 * smoothstep(t, 0.54, 1.0));
        sections.push_back(section);
    }

    const auto stride = static_cast<uint32_t>(sides + 1);
    double distance = 0.0;
    for (int i = 0; i <= segments; ++i) {
        const double t = static_cast<double>(i) / segments;
        const RootSection& section = sections[static_cast<size_t>(i)];
        const RootSection& prev = sections[static_cast<size_t>((std::max)(0, i - 1))];
        const RootSection& next = sections[static_cast<size_t>((std::min)(segments, i + 1))];
        if (i) distance += section.centre.distanceTo(prev.centre);
        Vec3 tangent = Vec3(next.centre).sub(prev.centre);
        const double slope = (prev.height - next.height) / tangent.length();
        tangent.normalize();
        const Vec3 across = Vec3(tangent).cross(kUp);
        const double earth = (fork ? 1.0 : smoothstep((distance - foot) / r, -0.3, 1.9))
            * (p_.barkType == "paper" || p_.barkType == "scroll" ? 0.82 : 0.23);
        for (int j = 0; j <= sides; ++j) {
            const double a = (2.0 * kPi * j) / sides;
            const double ca = std::cos(a), sa = std::sin(a);
            // Only the top shows; the flat underside meets the ground.
            const double rise = (std::max)(0.0, -ca);
            const double ridge =
                1.0 + 0.046 * std::sin(5.0 * a + t * 5.0 + phase) + 0.034 * std::cos(3.0 * a - t * 8.0);
            Vec3 position = Vec3(section.centre).addScaledVector(across, -sa * section.halfWidth * ridge);
            position.y = section.height * rise * ridge;
            Vec3 normal = Vec3(across).multiplyScalar(-sa * section.height);
            normal.y = -ca * section.halfWidth;
            const double along = slope * rise * normal.y;
            normal.addScaledVector(tangent, along).normalize();
            const double shade = (0.24 + 0.65 * rise) * (1.0 - 0.36 * t);
            Color colour{1.0 - 0.88 * earth, 1.0 - earth, 1.0 - 1.065 * earth};
            colour.multiplyScalar(shade);
            Vec3 joint;
            if (!fork && distance < foot + r) blendRoot(position, normal, colour, startAngle, joint);
            const uint32_t b = wood_.count();
            wood_.vertex(position, normal, static_cast<double>(j) / sides + phase, distance / p_.barkScale + phase,
                         {colour.r, colour.g, colour.b});
            Batch::write(mesh_.joint, b, joint);
            if (i && j) wood_.quad(b - stride - 1u, b - stride, b, b - 1u);
        }
    }
    return sections;
}

// Uses the direction and reach of the grown limb, not its height: on a tall slender stem the
// original attachment would leave the root above ground.
void WoodMesher::root(const GrowthLimb& limb) {
    if (rim_.empty())
        for (int s = 0; s < trunk_.sides; ++s) {
            Vec3 v = Batch::read(mesh_.position, static_cast<size_t>(s));
            v.y = 0.0;
            rim_.push_back(v);
        }
    const double r = p_.radius, amount = p_.surfaceRoots;
    Vec3 direction = Vec3(tree_.points[limb.firstPoint + static_cast<uint32_t>(limb.segments)])
                         .sub(tree_.points[limb.firstPoint]);
    direction.y = 0.0;
    const double load = clamp(direction.length() / r, 1.0, 4.8);
    direction.normalize();
    const double radius = collar(direction);
    const double start = (std::min)(r * 0.38, radius * 0.35);
    const Vec3 base = Vec3(direction).multiplyScalar(start);
    const double foot = radius - start;
    if (rootIndex_ % 3 == 0) shallowRoot_ = rootIndex_ + static_cast<int>(std::floor(rootRelief_() * 3.0));
    const bool low = rootIndex_ == shallowRoot_;
    const bool major = rootIndex_++ % 2 == 0;
    const double reachRandom = rootRng_();
    const double reach = major ? 0.86 + reachRandom * 1.09 : 0.07 + reachRandom * 0.71;
    const double lengthRandom = rootRng_();
    const double length =
        foot + r * load * ((0.05 + lengthRandom * 0.17) * (std::min)(1.0, p_.flare) + amount * reach);
    const double widthRandom = rootRng_();
    const double width = r * (major ? 0.51 : 0.37) * (0.86 + widthRandom * 0.28) * (0.89 + 0.17 * p_.flare);
    const std::vector<RootSection> sections = traceRoot(base, direction, length, width, low, foot, false);
    if (!major || !(amount > 0.0)) return;
    const size_t mid = sections.size() >> 1u;
    const double handRandom = rootForks_();
    const double angleRandom = rootForks_();
    const double angle = (handRandom < 0.5 ? 1.0 : -1.0) * (0.43 + angleRandom * 0.58);
    const Vec3 branch =
        Vec3(sections[mid + 1u].centre).sub(sections[mid - 1u].centre).normalize().applyAxisAngle(kUp, angle);
    const double spanRandom = rootForks_();
    const double span = length * (0.23 + 0.245 * spanRandom) * (0.15 + 0.85 * amount);
    traceRoot(sections[mid].centre, branch, span, sections[mid].halfWidth * 0.73 * std::sqrt(amount), low, 0.0, true);
}

void WoodMesher::capTips() {
    for (const TipCap& tip : tips_) {
        const uint32_t first = wood_.count();
        for (int s = 0; s <= tip.sides; ++s) {
            const size_t source = tip.rim + static_cast<size_t>(s);
            const Vec3 position = Batch::read(mesh_.position, source), tint = Batch::read(mesh_.color, source);
            const float skin = mesh_.youngSkin[source];
            const Vec3 o = Vec3(position).sub(tip.centre);
            wood_.vertex(position, tip.direction, tip.phase + o.dot(tip.u) / tip.tileHeight,
                         tip.phase + o.dot(tip.v) / tip.tileHeight, tint);
            mesh_.youngSkin.back() = skin;
            ++mesh_.capVertices;
        }
        for (uint32_t s = 1; s + 1u < static_cast<uint32_t>(tip.sides); ++s)
            wood_.triangle(first, first + s, first + s + 1u);
    }
}

// ProcThreeTree peeling.js. Anchor each sheet to the finished trunk grid,
// after all limbs so peeling never changes a twig's index or random stream.
void WoodMesher::peelBark() {
    const auto& bark = p_.barkType;
    const bool paper = bark == "paper" || bark == "scroll";
    const bool shag = bark == "shaggy";
    const bool fibre = bark == "stringybark" || bark == "fibrous";
    if ((!paper && !shag && !fibre && bark != "ribbon") ||
        !p_.peelAmount || !p_.peelLift || mesh_.grids.empty()) {
        return;
    }
    const int cols = paper ? 5 : fibre ? 1 : 3;
    const int rows = paper ? 10 : 7;
    const int segments = mesh_.grids.front().segments;
    const int sides = mesh_.grids.front().sides;
    if (segments < 10 || sides < cols) {
        return;
    }
    Random rng(p_.seed + 80731);
    const int sheets = fibre ? 112 : paper ? 54 : 34;
    const int count = int(jsRound(p_.peelAmount * sheets * (p_.detail == "closeup" ? 1 : 0.57)));
    const double lengthScale = paper ? 0.59 : shag ? 1.9 : fibre ? 2.2 : 3.75;
    const double widthScale = fibre ? 0.19 : paper ? 0.89 : 0.66;
    const int stride = sides + 1;
    for (int i = 0; i < count; ++i) {
        const double t = p_.barkTransition < 1 ? p_.barkTransition * (0.5 + 0.54 * rng())
                                               : 0.19 + 0.56 * rng();
        const int row = std::clamp(int(jsRound(t * segments)), 2, segments - 1);
        const int a = row * stride + int(std::floor(rng() * (sides - cols)));
        const double roll = paper ? 3.6 + rng() * 1.72 : shag ? 1.35 : 0.47;
        const double len = (std::min)({p_.height * 0.21, p_.radius * (0.6 + rng()) * lengthScale,
                                       p_.height * t * 0.86});
        Vec3 axis = Batch::read(mesh_.position, a + stride);
        axis.sub(Batch::read(mesh_.position, a - stride)).normalize();
        const double fraction = widthScale * (0.69 + 0.3 * rng());
        const Vec3 shade = Vec3{1.16, 0.95, 0.73}.multiplyScalar(0.72 + rng() * 0.55);
        mesh_.grids.push_back({rows, cols, 4, 0, double(row) / segments, 0});
        for (int j = 0; j <= rows; ++j) {
            for (int k = 0; k <= cols; ++k) {
                const int b = a + k;
                const double z = double(j) / rows * (0.93 + 0.07 * std::sin(k * 5.3 + i));
                const double angle = z * roll;
                const double width = fraction * (1 - z * (0.23 + 0.1 * std::sin(j * 4 + i)));
                const auto from = [&](const std::vector<float>& data) -> Vec3 {
                    return Batch::read(data, a).lerp(Batch::read(data, b), width);
                };
                Vec3 normal = from(mesh_.normal).normalize();
                Vec3 point = from(mesh_.position);
                point.addScaledVector(axis, -len * std::sin(angle) / roll);
                const double curl = (1 - std::cos(angle)) / roll * (shag ? 0.45 : 1.0);
                point.addScaledVector(normal, p_.peelLift * len * (curl
                    + 0.09 * z + 0.042 * z * std::sin(kPi * k / cols)));
                if (p_.habit != "uprooted") {
                    point.y = (std::max)(0.001, point.y);
                }
                const double u0 = mesh_.uv[2 * a];
                const double u = u0 + width * (mesh_.uv[2 * b] - u0);
                const double v = mesh_.uv[2 * a + 1] - len * z / p_.barkScale;
                normal.multiplyScalar(std::cos(angle)).addScaledVector(axis, std::sin(angle)).normalize();
                const uint32_t cur = wood_.count();
                wood_.vertex(point, normal, u, v, shade);
                if (j && k) {
                    wood_.quad(cur - cols - 2, cur - 1, cur, cur - cols - 1);
                }
            }
        }
    }
}

bool WoodMesher::run(const std::atomic<bool>* cancel) {
    const auto rootDraws = [this] { return rootRng_.draws() + rootRelief_.draws() + rootForks_.draws(); };
    std::vector<int> gridOf(tree_.limbs.size(), -1);
    for (size_t i = 0; i < tree_.limbs.size(); ++i) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        const GrowthLimb& grown = tree_.limbs[i];
        const uint32_t first = wood_.count();
        const uint64_t before = rootDraws();
        mesh_.firstGrid.push_back(static_cast<uint32_t>(mesh_.grids.size()));
        gridOf[i] = static_cast<int>(mesh_.grids.size());
        if (grown.kind == LimbKind::Root && p_.species != "Mountain Cabbage Tree") {
            root(grown);
        } else {
            limb(grown, grown.parent < 0 ? 0 : gridOf[static_cast<size_t>(grown.parent)]);
        }
        mesh_.limbFirstVertex.push_back(first);
        mesh_.limbVertices.push_back(wood_.count() - first);
        mesh_.limbDraws.push_back(grown.draws + static_cast<uint32_t>(rootDraws() - before));
    }
    peelBark();
    capTips();
    mesh_.streams = {{p_.seed + 13.0, 65536u},
                     {stream(0x4f1bbcddu), rootRng_.draws()},
                     {stream(0x221b1097u), rootRelief_.draws()},
                     {stream(0x2c359b1u), rootForks_.draws()}};
    return true;
}

} // namespace

bool meshWood(const Recipe& recipe, const GrowthTopology& tree, WoodMesh& out, const std::atomic<bool>* cancel) {
    out = {};
    return WoodMesher(recipe, tree, out).run(cancel);
}

} // namespace Vegetation::Ptt
