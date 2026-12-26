#include "BirdRest.h"
#include "CreatureSkin.h"
#include "LiveWorld/EntityKey.h"

namespace Fauna::Authoring {
namespace {
using namespace Kit;

struct Proportions {
    const char *name;
    float length, span, chest, head, bill, leg, rise;
    Paint coat;
};

// Length and span use creature_reference.json. Shape ratios are design controls.
constexpr Proportions birds[] = {
    {"sparrow", .16f, .22f, .154f, .112f, .087f, .153f, .18f, {.54f, .39f, .26f}},
    {"crow", .49f, .92f, .146f, .102f, .135f, .184f, .19f, {.13f, .15f, .20f}},
    {"hawk", .55f, 1.28f, .159f, .098f, .089f, .171f, .18f, {.47f, .33f, .20f}},
    {"owl", .40f, .89f, .185f, .162f, .065f, .137f, .245f, {.62f, .49f, .37f}},
    {"duck", .58f, .90f, .160f, .092f, .148f, .119f, .205f, {.23f, .38f, .29f}},
    {"gull", .61f, 1.41f, .134f, .091f, .119f, .194f, .182f, {.77f, .80f, .83f}}};

struct Bird {
    CreatureSource source;
    SkinSettings skin;
    std::vector<SkinPart> parts;
    std::vector<Point> points;
    const Proportions &p;
    float y;

    explicit Bird(const Proportions &shape) : p(shape), y(p.leg + p.chest) {}

    uint16_t add(std::string name, int parent, Point at, std::string role) {
        const auto local = parent < 0 ? at : at - points[parent];
        points.push_back(at);
        return joint(source, std::move(name), parent, local * p.length, std::move(role));
    }

    void link(uint16_t from, uint16_t to, float r0, float r1, float flatten = 1) {
        parts.push_back({points[from] * p.length,
                         points[to] * p.length,
                         r0 * p.length,
                         r1 * p.length,
                         from,
                         uint16_t(skin.regions.size() - 1),
                         {1, 0, 0},
                         flatten});
    }

    // A tapered, slightly arched vane. Its local long axis follows the folded wing.
    // The thickness and rounded edges keep it visible from above and behind.
    void feather(Point a, Point b, Point lateral, float width, uint16_t bone, uint32_t material,
                 unsigned level) {
        auto &mesh = source.levels[level];
        const auto axis = unit(b - a);
        const auto normal = unit(cross(axis, lateral));
        const auto side = unit(cross(normal, axis));
        const unsigned rings = level == 0 ? 7 : 3;
        const unsigned sides = level == 0 ? 8 : 4;
        const auto first = uint32_t(mesh.vertices.size());
        for (unsigned i = 0; i <= rings; ++i) {
            const float t = float(i) / rings;
            const float radius = width * (.09f + .91f * std::sin(3.14159265f * std::pow(t, 1.32f)));
            const auto centre = a + (b - a) * t + normal * (width * .18f * t * (1 - t));
            for (unsigned j = 0; j < sides; ++j) {
                const float angle = 6.2831853f * j / sides;
                const float c = std::cos(angle), s = std::sin(angle);
                const auto q = centre + (side * c + normal * (s * .23f)) * radius;
                vertex(mesh, q * p.length, side * (c * .23f) + normal * s, float(j) / sides, t,
                       bone);
            }
        }
        for (unsigned i = 0; i < rings; ++i) {
            for (unsigned j = 0; j < sides; ++j) {
                const auto l = first + i * sides + j, r = first + i * sides + (j + 1) % sides;
                triangle(mesh, material, l, r, l + sides);
                triangle(mesh, material, r, r + sides, l + sides);
            }
        }
        for (unsigned k = 1; k + 1 < sides; ++k) {
            const auto last = first + rings * sides;
            triangle(mesh, material, first, first + k + 1, first + k);
            triangle(mesh, material, last, last + k, last + k + 1);
        }
    }

    bool generate(uint64_t seed, std::string &error) {
        source.materials.push_back({"body"});
        source.materials.push_back({"eye", -1, {.009f, .008f, .006f, 1}, .12f});
        source.materials.push_back({"bill", -1, {.38f, .22f, .063f, 1}});
        source.materials.push_back({"primary", -1, {.075f, .061f, .055f, 1}});
        source.materials.push_back({"coverts", -1, {.18f, .142f, .112f, 1}});
        skin.regions.push_back({"trunk", .035f * p.length, {1, 0, 0}});
        // Keep LOD 0 & LOD 1 legs intact in creatureSkin; LOD 2 (<= 60 tris) intentionally
        // omits sub-pixel legs and uses a clean distant silhouette built below.
        skin.triangles = {8200, 540, 420};
        auto root = add("Root", -1, {}, "root");
        auto pelvis = add("Pelvis", root, {0, y, -.102f}, "pelvis");
        auto spine = add("Spine", pelvis, {0, y + .015f, 0}, "spine.lower");
        auto chest = add("Chest", spine, {0, y + .041f, .114f}, "spine.upper");
        auto neck = add("Neck", chest, {0, y + p.rise * .6f, .172f}, "neck");
        auto head = add("Head", neck, {0, y + p.rise, .224f}, "head");
        auto crown = add("HeadEnd", head, points[head] + Point{0, .024f, .019f}, "head.tip");
        auto beak = add("Beak", head, points[head] + Point{0, -.009f, p.head * .73f}, "beak.base");
        auto tip = add("BeakEnd", beak, points[beak] + Point{0, -.014f, p.bill}, "beak.tip");
        link(pelvis, spine, p.chest * .77f, p.chest, .81f);
        link(spine, chest, p.chest, p.chest * .89f, .81f);
        link(chest, neck, p.chest * .78f, p.head * .78f);
        link(neck, head, p.head * .78f, p.head);
        link(head, crown, p.head, p.head * .87f);
        const auto tail = add("TailBase", pelvis, {0, y, -.19f}, "tail.base");
        const auto mid = add("TailMid", tail, {0, y + .02f, -.34f}, "tail.middle");
        const auto end = add("TailEnd", mid, {0, y + .065f, points[tip].z - 1.f}, "tail.tip");
        for (int side = 0; side < 2; ++side) {
            const float x = side ? -1.f : 1.f;
            const std::string label = side ? "Right" : "Left";
            const std::string role = side ? "right_leg." : "left_leg.";
            const float gap = .058f * x;
            auto thigh = add(label + "Thigh", pelvis, {gap, y, -.04f}, role + "upper");
            auto knee = add(label + "Knee", thigh, {gap, p.leg + .036f, .044f}, role + "knee");
            auto ankle = add(label + "Ankle", knee, {gap, p.leg * .53f, -.05f}, role + "ankle");
            auto toe = add(label + "Toe", ankle, {gap, 0, .017f}, role + "toe");
            auto toeEnd = add(label + "ToeEnd", toe, {gap, 0, .108f}, role + "toe_tip");
            skin.regions.push_back({label + "Leg", p.length * .008f, {1, 0, 0}});
            link(thigh, knee, .042f, .029f);
            link(knee, ankle, .021f, .015f);
            link(ankle, toe, .015f, .014f);
            parts.back().b.y = .014f * p.length;
            link(toe, toeEnd, .014f, .012f);
            parts.back().a.y = .014f * p.length;
            parts.back().b.y = .012f * p.length;
        }
        SkinReport report;
        if (!creatureSkin(source, parts, skin, error, &report)) {
            return false;
        }
        if (report.handles != 0) {
            error = "bird.rest: fused limbs";
            return false;
        }
        if (!paintSkin(
                source, 0, 512,
                [&](const SkinSample &v) {
                    float light = .88f + .12f * std::sin(v.position.z / p.length * 54);
                    float belly = .34f * (std::max)(0.f, -v.normal.y);
                    return Paint{p.coat.r * light + belly, p.coat.g * light + belly,
                                 p.coat.b * light + belly, 1};
                },
                error)) {
            return false;
        }
        const LiveWorld::EntityKey key{LiveWorld::sourceId(p.name), {}, 0};
        for (int side = 0; side < 2; ++side) {
            const float x = side ? -1.f : 1.f;
            const std::string label = side ? "Right" : "Left";
            const std::string role = side ? "right_wing." : "left_wing.";
            const float width = p.chest * .82f;
            auto shoulder = add(label + "WingShoulder", chest, {x * width * .74f, y + .09f, .098f},
                                role + "shoulder");
            auto elbow =
                add(label + "WingElbow", shoulder, {x * width, y + .08f, -.086f}, role + "elbow");
            auto wrist =
                add(label + "WingWrist", elbow, {x * width, y + .059f, .069f}, role + "wrist");
            auto wing = add(label + "WingTip", wrist, {x * width, y + .06f, -.21f}, role + "tip");
            add(label + "WingEnd", wing, {x * width * .53f, y + .08f, -.38f}, role + "end");
            for (unsigned i = 0; i < 14; ++i) {
                const bool covert = i >= 9;
                const float u = covert ? (i - 9) / 4.f : i / 8.f;
                const float jitter = .006f * LiveWorld::random01(seed, key, i);
                // Hug the chest/flank contour smoothly: roots tuck into the shoulder and tips
                // converge inward along the tapering rump/tail with no outward flare.
                const float rootX = x * width * (covert ? (.82f - .08f * u) : (.78f - .06f * u));
                const Point a{rootX, y + .108f - u * .088f, .105f - u * .048f};
                const float reach = covert ? .23f : .29f + .085f * p.span / p.length;
                const float tipX = x * width * (covert ? (.78f - .16f * u) : (.30f + .26f * u));
                const Point b{tipX, y + .106f - u * .126f,
                              a.z - reach * (1 - .28f * u) - jitter};
                const auto bone = add(label + "Feather" + std::to_string(i), covert ? elbow : wing,
                                      a, role + "feather" + std::to_string(i));
                for (unsigned lod = 0; lod < 2; ++lod) {
                    if (!lod || i == 0 || i == 4 || i == 8 || i == 11) {
                        feather(a, b, {0, 1, 0}, lod ? .048f : (covert ? .038f : .028f), bone,
                                covert ? 4 : 3, lod);
                    }
                }
            }
            for (unsigned lod = 0; lod < 2; ++lod) {
                const auto eye =
                    points[head] + Point{x * p.head * .865f, p.head * .205f, p.head * .38f};
                ellipsoid(source.levels[lod], 1, head, eye * p.length,
                          Point{.019f, .019f, .019f} * p.length, lod ? 5 : 10, lod ? 3 : 6);
            }
        }
        for (unsigned lod = 0; lod < 2; ++lod) {
            feather(points[beak], points[tip], {1, 0, 0}, .04f, beak, 2, lod);
            const int count = lod ? 1 : 7;
            for (int i = 0; i < count; ++i) {
                const float f = lod ? 0.f : (i - 3) / 3.f;
                feather(points[tail] + Point{.032f * f, 0, 0},
                        points[end] + Point{.073f * f, -f * f * .02f, 0}, {1, 0, 0},
                        lod ? .08f : .03f, mid, 3, lod);
            }
        }
        // Deliberate LOD 2 (<= 60 tris): distant flying/perched silhouette without sub-pixel legs.
        {
            auto &lod2 = source.levels[2];
            lod2.vertices.clear();
            lod2.indices.clear();
            lod2.slices.clear();
            const Point trunkC = (points[pelvis] + points[chest]) * (0.5f * p.length);
            const Point trunkR{p.chest * 0.85f * p.length, p.chest * 0.95f * p.length,
                               0.19f * p.length};
            ellipsoid(lod2, 0, spine, trunkC, trunkR, 6, 3); // 24 tris
            const Point headC = points[head] * p.length;
            const Point headR{p.head * 0.95f * p.length, p.head * 0.95f * p.length,
                              (p.head + p.bill * 0.55f) * p.length};
            ellipsoid(lod2, 0, head, headC, headR, 5, 3); // 20 tris
            // Tail wedge (4 tris, double-sided): total 48 tris <= 60.
            const Point tBase = points[tail] * p.length;
            const Point tTip = points[end] * p.length;
            const float tw = 0.06f * p.length;
            const uint32_t a = vertex(lod2, tBase + Point{-tw * 0.5f, 0, 0}, {0, 1, 0}, 0.2f, 0.2f, mid);
            const uint32_t b = vertex(lod2, tBase + Point{tw * 0.5f, 0, 0}, {0, 1, 0}, 0.8f, 0.2f, mid);
            const uint32_t c = vertex(lod2, tTip + Point{tw, 0, 0}, {0, 1, 0}, 0.8f, 0.8f, mid);
            const uint32_t d = vertex(lod2, tTip + Point{-tw, 0, 0}, {0, 1, 0}, 0.2f, 0.8f, mid);
            triangle(lod2, 3, a, b, c);
            triangle(lod2, 3, a, c, d);
            const uint32_t a2 = vertex(lod2, tBase + Point{-tw * 0.5f, 0, 0}, {0, -1, 0}, 0.2f, 0.2f, mid);
            const uint32_t b2 = vertex(lod2, tBase + Point{tw * 0.5f, 0, 0}, {0, -1, 0}, 0.8f, 0.2f, mid);
            const uint32_t c2 = vertex(lod2, tTip + Point{tw, 0, 0}, {0, -1, 0}, 0.8f, 0.8f, mid);
            const uint32_t d2 = vertex(lod2, tTip + Point{-tw, 0, 0}, {0, -1, 0}, 0.2f, 0.8f, mid);
            triangle(lod2, 3, a2, c2, b2);
            triangle(lod2, 3, a2, d2, c2);
        }
        return true;
    }
};
} // namespace

bool birdRest(const std::string &preset, uint64_t seed, CreatureSource &out, std::string &error) {
    for (const auto &shape : birds) {
        if (preset == shape.name) {
            Bird bird(shape);
            if (!bird.generate(seed, error)) {
                return false;
            }
            out = std::move(bird.source);
            error.clear();
            return true;
        }
    }
    error = "bird.preset: unknown";
    return false;
}
} // namespace Fauna::Authoring
