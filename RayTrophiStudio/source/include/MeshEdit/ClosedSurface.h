#pragma once

// A closed triangle surface with float positions, and the repair that keeps it closed. Shared by
// the model compiler and the mesh boolean; include only from sources built with Manifold.
#include "manifold/common.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <vector>

namespace MeshEdit {

namespace la = linalg;
using vec3 = manifold::vec3;

using Float3 = std::array<float, 3>;
inline vec3 wide(const Float3& p) { return {p[0], p[1], p[2]}; }

// Corner needs `uint32_t v` (index into points) and `static Corner between(a, b, t, v)`.
template <typename Corner>
struct ClosedSurface {
    struct Triangle {
        Corner c[3];
        int part = 0;
        bool dead = false;
    };
    std::vector<Float3> points;
    std::vector<Triangle> tris;

    vec3 cross(const Triangle& t) const {
        const vec3 a = wide(points[t.c[0].v]);
        return la::cross(wide(points[t.c[1].v]) - a, wide(points[t.c[2].v]) - a);
    }
    // Judged on the float positions that will be stored: solids that are clean in double precision
    // still collapse thin triangles when rounded.
    bool thin(const Triangle& t) const {
        double longest = 0, size = 0;
        for (int k = 0; k < 3; ++k) {
            const vec3 a = wide(points[t.c[k].v]);
            longest = std::max(longest, la::length(a - wide(points[t.c[(k + 1) % 3].v])));
            size = std::max(size, la::maxelem(la::abs(a)));
        }
        return !(la::length(cross(t)) > longest * std::max(longest * 1e-6, size * 2.4e-7));
    }
};

inline uint64_t edgeKey(uint32_t a, uint32_t b) { return uint64_t(a) << 32 | b; }

// Removes thin triangles without opening the surface: short edges are collapsed, needles are
// flipped into their neighbour. Returns how many could not be removed.
template <typename Corner>
size_t removeThin(ClosedSurface<Corner>& s) {
    using Triangle = typename ClosedSurface<Corner>::Triangle;
    size_t left = 0;
    for (int pass = 0; pass < 24; ++pass) {
        std::vector<uint32_t> bad;
        for (uint32_t i = 0; i < s.tris.size(); ++i)
            if (s.thin(s.tris[i])) bad.push_back(i);
        if (bad.empty()) return 0;
        if (pass > 8 && bad.size() >= left) return bad.size();
        left = bad.size();

        std::unordered_map<uint64_t, uint32_t> edge;
        std::unordered_map<uint32_t, std::vector<uint32_t>> around;
        std::set<uint32_t> near;
        for (uint32_t i : bad)
            for (const Corner& c : s.tris[i].c) near.insert(c.v);
        edge.reserve(s.tris.size() * 3);
        for (uint32_t i = 0; i < s.tris.size(); ++i)
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = s.tris[i].c[k].v;
                edge[edgeKey(v, s.tris[i].c[(k + 1) % 3].v)] = i * 3 + k;
                if (near.count(v)) around[v].push_back(i);
            }
        std::set<uint32_t> touched;
        for (uint32_t i : bad) {
            Triangle& t = s.tris[i];
            if (touched.count(i)) continue;
            double len[3];
            for (int k = 0; k < 3; ++k) len[k] = la::length(wide(s.points[t.c[k].v]) - wide(s.points[t.c[(k + 1) % 3].v]));
            const int shortest = int(std::min_element(len, len + 3) - len), longest = int(std::max_element(len, len + 3) - len);

            const auto collapse = [&] {
                const uint32_t keep = t.c[shortest].v, drop = t.c[(shortest + 1) % 3].v;
                std::set<uint32_t> ring, na, nb;
                for (uint32_t j : around[keep]) ring.insert(j);
                for (uint32_t j : around[drop]) ring.insert(j);
                for (uint32_t j : ring) {
                    if (touched.count(j)) return false;
                    bool hasA = false, hasB = false;
                    for (const Corner& c : s.tris[j].c) hasA |= c.v == keep, hasB |= c.v == drop;
                    for (const Corner& c : s.tris[j].c) {
                        if (c.v == keep || c.v == drop) continue;
                        if (hasA) na.insert(c.v);
                        if (hasB) nb.insert(c.v);
                    }
                }
                size_t shared = 0;
                for (uint32_t v : na) shared += nb.count(v);
                if (shared != 2) return false; // anything else would pinch the surface
                for (uint32_t j : around[drop]) {
                    const Triangle& old = s.tris[j];
                    Triangle moved = old;
                    bool goes = false;
                    for (Corner& c : moved.c) {
                        goes |= c.v == keep;
                        if (c.v == drop) c.v = keep;
                    }
                    if (!goes && !s.thin(old) && la::dot(s.cross(old), s.cross(moved)) <= 0) return false;
                }
                for (uint32_t j : around[drop]) {
                    for (Corner& c : s.tris[j].c) {
                        if (c.v == keep) s.tris[j].dead = true;
                    }
                    for (Corner& c : s.tris[j].c)
                        if (c.v == drop) c.v = keep;
                }
                touched.insert(ring.begin(), ring.end());
                return true;
            };
            const auto flip = [&] {
                const Corner a = t.c[longest], b = t.c[(longest + 1) % 3], c = t.c[(longest + 2) % 3];
                const auto it = edge.find(edgeKey(b.v, a.v));
                if (it == edge.end()) return false;
                const uint32_t j = it->second / 3, k = it->second % 3;
                if (j == i || touched.count(j)) return false;
                const Triangle n = s.tris[j];
                const Corner nb = n.c[k], na = n.c[(k + 1) % 3], d = n.c[(k + 2) % 3];
                if (c.v == d.v || edge.count(edgeKey(c.v, d.v)) || edge.count(edgeKey(d.v, c.v))) return false;
                // The sliver has no usable attributes of its own; it takes over the neighbour's.
                const vec3 pa = wide(s.points[a.v]), ab = wide(s.points[b.v]) - pa;
                const double along = la::dot(ab, ab) > 0 ? la::dot(wide(s.points[c.v]) - pa, ab) / la::dot(ab, ab) : 0.5;
                const Corner mid = Corner::between(na, nb, std::clamp(along, 0.0, 1.0), c.v);
                const Triangle one{{na, d, mid}, n.part}, two{{d, nb, mid}, n.part};
                const vec3 face = s.cross(n);
                if (!s.thin(n) && (la::dot(face, s.cross(one)) < 0 || la::dot(face, s.cross(two)) < 0)) return false;
                s.tris[i] = one;
                s.tris[j] = two;
                touched.insert({i, j});
                return true;
            };
            if (len[shortest] < 0.05 * len[longest]) {
                if (!collapse()) flip();
            } else if (!flip()) {
                collapse();
            }
        }
        std::erase_if(s.tris, [](const Triangle& t) { return t.dead; });
    }
    return left;
}

template <typename Corner>
bool closed(const ClosedSurface<Corner>& s) {
    std::unordered_map<uint64_t, int> edge;
    edge.reserve(s.tris.size() * 3);
    for (const auto& t : s.tris)
        for (int k = 0; k < 3; ++k)
            if (++edge[edgeKey(t.c[k].v, t.c[(k + 1) % 3].v)] > 1) return false;
    return std::all_of(edge.begin(), edge.end(), [&](const auto& e) { return edge.count(e.first << 32 | e.first >> 32) > 0; });
}

} // namespace MeshEdit
