#include "PlantPath.h"
#include "Vec3.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace Vegetation {
namespace {
using Point = std::array<float, 6>;
using Color = std::array<float, 3>;
const Vec3 up(0, 1, 0);

Vec3 pos(const Point& p) {
    return Vec3(p[0], p[1], p[2]);
}

Vec3 outward(const Point& p) {
    return Vec3(p[3], p[4], p[5]).normalize();
}

Color mix(const PathParams& p, float t) {
    Color c = p.leafColor;
    for (int i = 0; i < 3; ++i) {
        c[i] += (p.tipColor[i] - c[i]) * t;
    }
    return c;
}

void triangle(Part& part, Vec3 a, Vec3 b, Vec3 c, const Color& color) {
    Vec3 n = (b - a).cross(c - a);
    if (n.length() < 1.e-9f) {
        return;
    }
    // Small petioles have cross products below Vec3::normalize's length cutoff.
    n = n * (1.f / n.length());
    for (const auto& v : {a, b, c}) {
        part.indices.push_back(uint32_t(part.position.size() / 3));
        part.position.insert(part.position.end(), {v.x, v.y, v.z});
        part.normal.insert(part.normal.end(), {n.x, n.y, n.z});
        part.color.insert(part.color.end(), color.begin(), color.end());
    }
    part.uv.insert(part.uv.end(), {0, 1, 1, 1, .5f, 0});
}

void stem(Part& bark, Vec3 a, Vec3 b, float radius, int sides) {
    const Vec3 axis = (b - a).normalize();
    const Vec3 x = axis.cross(std::abs(axis.y) < .9f ? up : Vec3(1, 0, 0)).normalize();
    const Vec3 y = axis.cross(x);
    const Color wood{.12f, .065f, .024f};
    Vec3 prev = x * radius;
    for (int i = 1; i <= sides; ++i) {
        const float angle = 6.2831853f * i / sides;
        const Vec3 next = (x * std::cos(angle) + y * std::sin(angle)) * radius;
        triangle(bark, a + prev, a + next, b + next, wood);
        triangle(bark, a + prev, b + next, b + prev, wood);
        prev = next;
    }
}

void blade(Part& leaf, Vec3 base, Vec3 axis, Vec3 normal, const Color& tint,
           bool lobed, bool low) {
    const Vec3 span = axis.cross(normal) * (lobed ? .63f : .38f);
    const Vec3 mid = base + axis * .43f + normal * (.09f * axis.length());
    for (float sign : {-1.f, 1.f}) {
        const Vec3 side = span * sign;
        Vec3 last = base;
        auto edge = [&](float t, float w) {
            const Vec3 next = base + axis * t + side * w;
            if (sign > 0) {
                triangle(leaf, mid, last, next, tint);
            } else {
                triangle(leaf, mid, next, last, tint);
            }
            last = next;
        };
        if (lobed) {
            edge(.08f, .82f);
            if (!low) {
                edge(.32f, .55f);
            }
            edge(.54f, 1);
            edge(.59f, .4f);
        } else {
            edge(.42f, 1);
            if (!low) {
                edge(.78f, .78f);
            }
        }
        edge(1, 0);
    }
}
} // namespace

PathParams pathPreset(bool ivy) {
    PathParams p;
    p.ivy = ivy;
    if (ivy) {
        p.path = {{0, 0, 0, 0, 0, 1}, {.2f, 1, 0, 0, 0, 1}, {0, 2, 0, 0, 0, 1}};
        p.width = .38f;
        p.leafSize = .14f;
        p.spacing = .065f;
        p.leafColor = {.014f, .075f, .03f};
        p.tipColor = {.14f, .32f, .09f};
    } else {
        p.path = {{0, 0, 0, 0, 1, 0}, {3, 0, 0, 0, 1, 0}};
        p.spacing = .072f;
        p.leafSize = .09f;
    }
    return p;
}

std::string validatePath(const PathParams& p) {
    if (p.path.size() < 2 || p.path.size() > 256) {
        return "path: expected 2 to 256 points";
    }
    float length = 0;
    Vec3 previous;
    for (size_t i = 0; i < p.path.size(); ++i) {
        const auto& point = p.path[i];
        for (float f : point) {
            if (!std::isfinite(f) || std::abs(f) > 10000) {
                return "path: invalid coordinate";
            }
        }
        if (Vec3(point[3], point[4], point[5]).length() < .001f) {
            return "path: zero normal";
        }
        if (!i) {
            continue;
        }
        const auto& start = p.path[i - 1];
        Vec3 delta = pos(point) - pos(start);
        const float d = delta.length();
        length += d;
        if (d <= .001f || length > 100.f) {
            return "path: minimum segment 1 mm, maximum total length 100 m";
        }
        const Vec3 axis = delta.normalize();
        const Vec3 n = p.ivy ? outward(point) : up;
        const Vec3 from = p.ivy ? outward(start) : up;
        const Vec3 side = axis.cross(n);
        if (side.length() < .1f || axis.cross(from).length() < .1f ||
            side.normalize().dot(axis.cross(from).normalize()) < -.5f ||
            (i > 1 && previous.dot(axis.cross(from).normalize()) < -.95f)) {
            return "path: avoid reversals and segments parallel to the surface normal";
        }
        previous = side.normalize();
    }
    if (!p.ivy) {
        if (p.path.size() >= 4 && (pos(p.path.front()) - pos(p.path.back())).length() < .001f) {
            const Vec3 outgoing = pos(p.path[1]) - pos(p.path.front());
            if (previous.dot(outgoing.normalize().cross(up).normalize()) < -.95f) {
                return "path: avoid reversing at the closing point";
            }
        }
        if (p.row != PathParams::Row::None) {
            if (std::ceil(length / p.spacing) > 95) {
                return "spacing: use at most 96 plants per row";
            }
            return {};
        }
        const float rows = 2 * std::clamp(p.height / p.spacing, 1.f, 32.f) +
                           std::clamp(p.width / p.spacing, 1.f, 32.f);
        if (std::ceil(length / p.spacing) * rows > 40000) {
            return "spacing: increase spacing or split the hedge into shorter sections";
        }
    }
    return {};
}

BuildResult buildPath(const PathParams& p) {
    BuildResult result;
    result.generatorVersion = p.ivy ? kIvyVersion : kHedgeVersion;
    result.error = validatePath(p);
    if (!result.ok()) {
        return result;
    }
    result.parts.resize(2);
    auto& bark = result.parts[0];
    auto& leaf = result.parts[1];
    leaf.slot = Slot::Leaf;
    const bool low = p.detail == PathParams::Detail::Low;
    const int sides = low ? 3 : 6;
    std::mt19937 random(p.seed);
    auto unit = [&]() { return float(random() >> 8) / 16777216.f; };
    const float pitch = p.spacing * (low ? 1.55f : 1.f);
    float next = 0;
    int index = 0;
    const bool closed = !p.ivy && p.path.size() >= 4 &&
                        (pos(p.path.front()) - pos(p.path.back())).length() < .001f;
    std::array<Vec3, 4> seam{};
    std::array<Vec3, 4> ring{};
    for (size_t i = 1; i < p.path.size(); ++i) {
        const auto& a = p.path[i - 1];
        const auto& b = p.path[i];
        const Vec3 delta = pos(b) - pos(a);
        const float len = delta.length();
        const Vec3 dir = delta.normalize();
        const Vec3 left = dir.cross(up).normalize();
        const Vec3 root = pos(a) + outward(a) * p.offset;
        const Vec3 end = pos(b) + outward(b) * p.offset;
        std::array<Vec3, 4> section{};
        if (p.ivy) {
            stem(bark, root, end, .008f, sides);
        } else {
            // Share the bisector section between adjoining spans, including on slopes.
            auto profile = [&](Vec3 center, Vec3 across) {
                const Vec3 side = across * (.5f * p.width);
                const Vec3 top = center + up * p.height;
                return std::array<Vec3, 4>{center - side, center + side, top + side, top - side};
            };
            if (i == 1) {
                Vec3 first = left;
                if (closed) {
                    const Vec3 incoming = pos(a) - pos(p.path[p.path.size() - 2]);
                    Vec3 before = incoming.normalize().cross(up).normalize();
                    first = (before + left).normalize();
                }
                ring = profile(pos(a), first);
                seam = ring;
            }
            Vec3 across = left;
            if (i + 1 < p.path.size()) {
                Vec3 after = (pos(p.path[i + 1]) - pos(b)).normalize().cross(up).normalize();
                across = (left + after).normalize();
            }
            section = closed && i + 1 == p.path.size() ? seam : profile(pos(b), across);
            for (int j = 0; j < 4; ++j) {
                const int k = (j + 1) % 4;
                auto tint = mix(p, j == 2 ? .38f : .08f);
                triangle(leaf, ring[j], section[j], section[k], tint);
                triangle(leaf, ring[j], section[k], ring[k], tint);
            }
            if (!closed && i == 1) {
                triangle(leaf, ring[0], ring[1], ring[2], p.leafColor);
                triangle(leaf, ring[0], ring[2], ring[3], p.leafColor);
            }
            if (!closed && i + 1 == p.path.size()) {
                triangle(leaf, section[2], section[1], section[0], p.leafColor);
                triangle(leaf, section[3], section[2], section[0], p.leafColor);
            }
        }
        for (; next < len; next += pitch, ++index) {
            const float t = next / len;
            if (p.ivy) {
                Vec3 n = (outward(a) * (1 - t) + outward(b) * t).normalize();
                Vec3 side = dir.cross(n).normalize() * (index % 2 ? -1.f : 1.f);
                Vec3 along = n.cross(dir.cross(n)).normalize();
                Vec3 base = root + (end - root) * t;
                const float extent = p.width * (.16f + .32f * unit());
                const float advance = pitch * unit();
                Vec3 branch = side * extent + along * advance + n * (.025f * unit());
                stem(bark, base, base + branch, .003f, sides);
                for (int j = 0; j < (low ? 1 : 2); ++j) {
                    Vec3 axis = (side + along * (j ? -.9f : .65f)).normalize();
                    const float size = p.leafSize * (.7f + .5f * unit());
                    blade(leaf, base + branch * (j ? .38f : 1.f),
                          axis * size, n,
                          mix(p, unit() * .85f), true, low);
                    ++result.leaves;
                }
            } else {
                Vec3 center = pos(a) + delta * t;
                stem(bark, center, center + up * (p.height * .8f), .014f, sides);
                for (int j : {1, 2, 3}) {
                    int k = (j + 1) % 4;
                    Vec3 start = ring[j] + (section[j] - ring[j]) * t;
                    Vec3 finish = ring[k] + (section[k] - ring[k]) * t;
                    Vec3 n = j == 2 ? up : left * (j == 1 ? 1.f : -1.f);
                    int count = std::clamp(int((finish - start).length() / pitch), 1, 32);
                    for (int m = 0; m < count; ++m) {
                        const float jitter = (unit() - .5f) * std::min(len, pitch);
                        const float u = std::clamp(t + jitter / len, 0.f, 1.f);
                        Vec3 edge = ring[j] + (section[j] - ring[j]) * u;
                        Vec3 farEdge = ring[k] + (section[k] - ring[k]) * u;
                        Vec3 base = edge + (farEdge - edge) * ((m + unit()) / count);
                        Vec3 axis = (dir * (unit() - .5f) + n * .45f +
                                     (finish - start).normalize() * (j == 3 ? -.7f : .7f));
                        blade(leaf, base, axis.normalize() * p.leafSize, n,
                              mix(p, .2f + unit() * .8f), false, low);
                        ++result.leaves;
                    }
                }
            }
        }
        next -= len;
        ring = section;
    }
    return result;
}
} // namespace Vegetation
