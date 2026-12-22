#include "WearInternal.h"

#include <cstring>
#include <map>
#include <numeric>
#include <unordered_map>

namespace Wear {
namespace {

constexpr size_t kMaxTriangles = 24000; // dents stop dividing here
constexpr uint16_t kFresh = 0x8000;

struct Key3 {
    uint32_t v[3];
    bool operator==(const Key3&) const = default;
};
struct Key3Hash {
    size_t operator()(const Key3& k) const {
        uint64_t h = 0xCBF29CE484222325ull;
        for (uint32_t x : k.v) h = (h ^ x) * 0x100000001B3ull;
        return size_t(h ^ h >> 29);
    }
};

struct Site {
    V3 p, inward;
    float radius, depth;
};

float segmentDistance(V3 p, V3 a, V3 b) {
    const V3 d = b - a;
    const float l = dot(d, d);
    return length(p - (a + d * (l > 0 ? std::clamp(dot(p - a, d) / l, 0.0f, 1.0f) : 0.0f)));
}

uint32_t addMiddle(Mesh& m, uint32_t a, uint32_t b) {
    const auto mix = [&](std::vector<float>& v, int n) {
        for (int k = 0; k < n; ++k) v.push_back((v[a * size_t(n) + k] + v[b * size_t(n) + k]) * 0.5f);
    };
    mix(m.positions, 3);
    mix(m.normals, 3);
    const uint32_t i = uint32_t(m.materials.size());
    const V3 n = unit(at(m.normals, i));
    m.normals[3 * size_t(i)] = n.x, m.normals[3 * size_t(i) + 1] = n.y, m.normals[3 * size_t(i) + 2] = n.z;
    mix(m.uvs, 2);
    m.materials.push_back(m.materials[a]);
    return i;
}

// Divides long edges near the dents. The choice depends on the edge alone, so both of its triangles
// divide it in the same place and a closed mesh stays closed.
void refine(Mesh& m, const std::vector<Site>& sites) {
    for (int pass = 0; pass < 10; ++pass) {
        const std::vector<uint32_t> id = weld(m);
        std::unordered_map<uint64_t, bool> split;
        const auto divide = [&](uint32_t a, uint32_t b) {
            const uint32_t i = std::min(id[a], id[b]), j = std::max(id[a], id[b]);
            const auto [it, fresh] = split.emplace(uint64_t(i) << 32 | j, false);
            if (fresh) {
                const V3 p = at(m.positions, i), q = at(m.positions, j);
                const float l = length(q - p);
                for (const Site& s : sites)
                    if (l > s.radius * 0.36f && segmentDistance(s.p, p, q) < s.radius) {
                        it->second = true;
                        break;
                    }
            }
            return it->second;
        };
        std::unordered_map<uint64_t, uint32_t> middles;
        const auto middle = [&](uint32_t a, uint32_t b) {
            const auto [it, fresh] = middles.emplace(uint64_t(std::min(a, b)) << 32 | std::max(a, b), 0);
            // Seam copies are added in the same order of ends, so their positions are bit-identical.
            if (fresh) it->second = id[a] < id[b] ? addMiddle(m, a, b) : addMiddle(m, b, a);
            return it->second;
        };
        std::vector<uint32_t> out;
        out.reserve(m.indices.size() * 2);
        bool changed = false;
        for (size_t t = 0; t < m.indices.size(); t += 3) {
            const uint32_t v[3] = {m.indices[t], m.indices[t + 1], m.indices[t + 2]};
            const bool s[3] = {divide(v[0], v[1]), divide(v[1], v[2]), divide(v[2], v[0])};
            const int n = s[0] + s[1] + s[2];
            changed |= n > 0;
            if (n == 0) {
                out.insert(out.end(), v, v + 3);
            } else if (n == 3) {
                const uint32_t a = middle(v[0], v[1]), b = middle(v[1], v[2]), c = middle(v[2], v[0]);
                out.insert(out.end(), {v[0], a, c, a, v[1], b, c, b, v[2], a, b, c});
            } else if (n == 1) {
                const int k = s[0] ? 0 : s[1] ? 1 : 2;
                const uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3], mid = middle(a, b);
                out.insert(out.end(), {a, mid, c, mid, b, c});
            } else {
                const int k = !s[0] ? 0 : !s[1] ? 1 : 2; // the edge that stays whole
                const uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3], p = middle(b, c), q = middle(c, a);
                out.insert(out.end(), {c, q, p});
                if (length(at(m.positions, a) - at(m.positions, p)) < length(at(m.positions, b) - at(m.positions, q)))
                    out.insert(out.end(), {a, p, q, a, b, p});
                else
                    out.insert(out.end(), {a, b, q, b, p, q});
            }
        }
        m.indices = std::move(out);
        if (!changed || m.indices.size() / 3 > kMaxTriangles) return;
    }
}

void push(Mesh& m, const std::vector<Site>& sites) {
    for (size_t v = 0; v < m.materials.size(); ++v) {
        V3 p = at(m.positions, uint32_t(v)), n = at(m.normals, uint32_t(v)), move, turn;
        for (const Site& s : sites) {
            const V3 d = p - s.p;
            const float q = dot(d, d) / (s.radius * s.radius);
            if (q >= 1) continue;
            const float w = (1 - q) * (1 - q);
            move = move + s.inward * (s.depth * w);
            // Normals follow the inverse transpose of (1 + inward * gradient), exact for one dent.
            const V3 gradient = d * (-4 * (1 - q) * s.depth / (s.radius * s.radius));
            turn = turn - gradient * (dot(s.inward, n) / std::max(0.2f, 1 + dot(gradient, s.inward)));
        }
        p = p + move;
        n = unit(n + turn);
        const float out[6] = {p.x, p.y, p.z, n.x, n.y, n.z};
        std::copy(out, out + 3, m.positions.begin() + 3 * v);
        std::copy(out + 3, out + 6, m.normals.begin() + 3 * v);
    }
}

// A lump with 20 flat faces, longer along the edge it breaks.
void addLump(Mesh& m, V3 centre, V3 along, V3 outward, float radius, float stretch, uint16_t material, Random& r) {
    constexpr float g = 1.618034f;
    static constexpr float P[12][3] = {{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g},
                                       {0, -1, -g}, {0, 1, -g}, {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}};
    static constexpr int F[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
                                     {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
                                     {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    const V3 side = cross(along, outward);
    const float spin = r.range(0, 6.2831853f), c = std::cos(spin), s = std::sin(spin);
    V3 p[12];
    for (int i = 0; i < 12; ++i) {
        const V3 u = unit({P[i][0], P[i][1], P[i][2]}) * (radius * r.range(0.78f, 1.0f));
        p[i] = centre + along * (u.x * stretch) + outward * (u.y * c - u.z * s) + side * (u.y * s + u.z * c);
    }
    for (const auto& f : F) {
        V3 n = unit(cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]]));
        for (int k = 0; k < 3; ++k) {
            const V3 v = p[f[k]];
            m.indices.push_back(uint32_t(m.materials.size()));
            m.positions.insert(m.positions.end(), {v.x, v.y, v.z});
            m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
            m.uvs.insert(m.uvs.end(), {0, 0});
            m.materials.push_back(material);
        }
    }
}

size_t pieces(const Mesh& m) {
    const std::vector<uint32_t> id = weld(m);
    std::vector<uint32_t> up(id.size());
    std::iota(up.begin(), up.end(), 0u);
    const auto root = [&](uint32_t v) {
        while (up[v] != v) v = up[v] = up[up[v]];
        return v;
    };
    for (size_t t = 0; t < m.indices.size(); ++t) up[root(id[m.indices[t]])] = root(id[m.indices[t - t % 3]]);
    size_t n = 0;
    std::vector<char> seen(id.size(), 0);
    for (uint32_t i : m.indices)
        if (const uint32_t r = root(id[i]); !seen[r]) seen[r] = 1, ++n;
    return n;
}

} // namespace

std::vector<uint32_t> weld(const Mesh& mesh) {
    const size_t n = mesh.positions.size() / 3;
    std::vector<uint32_t> id(n);
    std::unordered_map<Key3, uint32_t, Key3Hash> places;
    places.reserve(n);
    for (size_t v = 0; v < n; ++v) {
        Key3 k;
        for (int i = 0; i < 3; ++i) {
            const float x = mesh.positions[3 * v + i] + 0.0f;
            std::memcpy(&k.v[i], &x, 4);
        }
        id[v] = places.emplace(k, uint32_t(v)).first->second;
    }
    return id;
}

std::vector<Edge> findEdges(const Mesh& m, float minAngle, std::vector<uint32_t>* materialVertex) {
    const std::vector<uint32_t> id = weld(m);
    struct Side { uint32_t face, vertex; bool forward; };
    std::unordered_map<uint64_t, std::pair<Side, int>> open;
    open.reserve(m.indices.size());
    std::vector<V3> normal(m.indices.size() / 3);
    std::vector<Edge> edges;
    const auto opposite = [&](const Side& s, uint32_t a, uint32_t b) {
        for (int k = 0; k < 3; ++k)
            if (const uint32_t v = id[m.indices[size_t(s.face) * 3 + k]]; v != a && v != b) return at(m.positions, v);
        return at(m.positions, a);
    };
    for (size_t f = 0; f < normal.size(); ++f) {
        const uint32_t* t = &m.indices[f * 3];
        const V3 p = at(m.positions, t[0]);
        normal[f] = unit(cross(at(m.positions, t[1]) - p, at(m.positions, t[2]) - p));
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = id[t[k]], b = id[t[(k + 1) % 3]];
            if (a == b) continue;
            const uint64_t key = uint64_t(std::min(a, b)) << 32 | std::max(a, b);
            const Side side{uint32_t(f), t[k], a < b};
            const auto [it, fresh] = open.emplace(key, std::pair{side, 1});
            if (fresh || it->second.second != 1) continue;
            it->second.second = 2;
            const Side other = it->second.first;
            const V3 n0 = normal[other.face], n1 = normal[f];
            const float bend = std::acos(std::clamp(dot(n0, n1), -1.0f, 1.0f));
            if (bend < minAngle) continue;
            const bool outside = dot(n0, opposite(side, a, b) - at(m.positions, a)) < 0;
            edges.push_back({at(m.positions, a), at(m.positions, b), n0, n1, outside ? bend : -bend});
            if (materialVertex) materialVertex->push_back(side.vertex);
        }
    }
    return edges;
}

Bounds bounds(const Mesh& m) {
    Bounds b{{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}, 0};
    for (uint32_t i : m.indices) {
        const V3 p = at(m.positions, i);
        b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)};
        b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)};
    }
    b.diagonal = m.indices.empty() ? 0 : length(b.hi - b.lo);
    return b;
}

void damage(Mesh& mesh, std::vector<uint8_t>& fresh, const Settings& set, bool keepUvs,
            const std::vector<std::pair<uint16_t, std::string>>& presetOf, DamageReport& report) {
    fresh.assign(mesh.materials.size(), 0);
    const Bounds box = bounds(mesh);
    if (box.diagonal <= 0) return;
    const auto preset = [&](uint16_t material) -> const Preset& {
        for (const auto& [id, name] : presetOf)
            if (id == material) return presetByName(name);
        return presetByName("painted_metal");
    };
    const float scale = 0.6f * std::pow(box.diagonal, 0.85f) * set.size; // small things keep small marks, large things do not get huge ones

    // Dents first: they divide and move the clean mesh.
    if (const float strength = std::clamp(set.dents * set.amount, 0.0f, 2.0f); strength > 0) {
        const RayTree tree(mesh);
        Random r(uint64_t(set.seed) * 31 + 7);
        std::vector<double> sum;
        double area = 0;
        for (size_t t = 0; t < mesh.indices.size(); t += 3) {
            const V3 p = at(mesh.positions, mesh.indices[t]);
            const double a = length(cross(at(mesh.positions, mesh.indices[t + 1]) - p, at(mesh.positions, mesh.indices[t + 2]) - p));
            sum.push_back(area += a * preset(mesh.materials[mesh.indices[t]]).dents);
        }
        std::vector<Site> sites;
        const int wanted = area > 0 ? int(std::lround(strength * 14)) : 0;
        for (int tries = 0; tries < wanted * 8 && int(sites.size()) < wanted; ++tries) {
            const size_t f = std::min(size_t(std::lower_bound(sum.begin(), sum.end(), r.unit() * area) - sum.begin()), sum.size() - 1);
            const uint32_t* t = &mesh.indices[f * 3];
            float u = r.unit(), v = r.unit();
            if (u + v > 1) u = 1 - u, v = 1 - v;
            const V3 a = at(mesh.positions, t[0]), e1 = at(mesh.positions, t[1]) - a, e2 = at(mesh.positions, t[2]) - a;
            const V3 c = cross(e1, e2);
            if (length(c) <= 0) continue;
            Site s{a + e1 * u + e2 * v, unit(c) * -1.0f, scale * r.range(0.06f, 0.14f), 0};
            s.depth = s.radius * r.range(0.10f, 0.20f) * std::min(1.0f, 0.5f + strength * 0.5f);
            const float lift = box.diagonal * 1e-5f;
            const float wall = tree.cast(s.p + s.inward * lift, s.inward, box.diagonal);
            // A dent is smaller than the part it is in, or blades and legs would bend instead.
            V3 q, w;
            frame(s.inward, q, w);
            const V3 inside = s.p + s.inward * (std::min(wall, s.radius) * 0.5f);
            float half = box.diagonal;
            for (int k = 0; k < 4; ++k) {
                const V3 dir = q * std::cos(k * 0.7853982f) + w * std::sin(k * 0.7853982f);
                half = std::min(half, (tree.cast(inside, dir, box.diagonal) + tree.cast(inside, dir * -1.0f, box.diagonal)) * 0.5f);
            }
            if (half * 0.65f < s.radius * 0.35f) continue; // too small to see, and costs as many triangles
            if (half * 0.65f < s.radius) s.depth *= half * 0.65f / s.radius, s.radius = half * 0.65f;
            // A thin sheet moves as a whole. Something thicker is only pressed in on this side.
            if (wall > s.radius * 0.35f) s.depth = std::min(s.depth, wall * 0.22f);
            bool apart = true;
            for (const Site& o : sites) apart &= length(o.p - s.p) > (o.radius + s.radius) * 0.8f;
            if (apart) sites.push_back(s);
        }
        // Needle triangles can turn over when their points move. The dents that do that are left out.
        for (int round = 0; round < 10 && !sites.empty() && mesh.indices.size() / 3 < kMaxTriangles; ++round) {
            Mesh dented = mesh;
            refine(dented, sites);
            // A dense or finely cut mesh can grow many times over; fewer dents are worth more than that.
            if (sites.size() > 1 && dented.indices.size() / 3 > std::max<size_t>(8000, mesh.indices.size())) {
                sites.resize(sites.size() / 2);
                continue;
            }
            const std::vector<float> flat = dented.positions;
            push(dented, sites);
            std::vector<char> bad(sites.size(), 0);
            size_t turned = 0;
            for (size_t t = 0; t < dented.indices.size(); t += 3) {
                const uint32_t* v = &dented.indices[t];
                const auto normal = [&](const std::vector<float>& p) { return cross(at(p, v[1]) - at(p, v[0]), at(p, v[2]) - at(p, v[0])); };
                const V3 n = normal(dented.positions);
                const double area = length(n), edges = double(length(at(dented.positions, v[1]) - at(dented.positions, v[0]))) * length(at(dented.positions, v[2]) - at(dented.positions, v[0]));
                if (dot(normal(flat), n) > 0 && area > 2e-6 * edges) continue;
                for (size_t i = 0; i < sites.size(); ++i)
                    for (int k = 0; k < 3; ++k)
                        if (!bad[i] && length(at(flat, v[k]) - sites[i].p) < sites[i].radius) bad[i] = 1, ++turned;
            }
            if (!turned) {
                mesh = std::move(dented);
                report.dents = int(sites.size());
                break;
            }
            size_t kept = 0;
            for (size_t i = 0; i < sites.size(); ++i)
                if (!bad[i]) sites[kept++] = sites[i];
            sites.resize(kept);
        }
        fresh.assign(mesh.materials.size(), 0);
    }

    const float strength = std::clamp(set.chips * set.amount, 0.0f, 2.0f);
    if (strength <= 0) return;
    float most = 0;
    for (const uint16_t m : mesh.materials) {
        most = std::max(most, preset(m).chips);
        if (m >= kFresh) return; // the mark would collide with a real material
    }
    if (most <= 0) return;
    if (keepUvs) {
        report.warnings.push_back("edges were not chipped: the object uses its own texture, and broken surfaces have no place in it");
        return;
    }
    std::vector<uint32_t> owner;
    std::vector<Edge> edges = findEdges(mesh, 0.6f, &owner);
    std::vector<double> sum;
    double total = 0;
    for (size_t i = 0; i < edges.size(); ++i)
        sum.push_back(total += edges[i].angle > 0 ? double(length(edges[i].b - edges[i].a)) * preset(mesh.materials[owner[i]]).chips : 0);
    if (total <= 0) return;
    const size_t before = pieces(mesh);
    const RayTree tree(mesh);
    const float base = scale * 0.022f;
    std::string error;
    for (float shrink : {1.0f, 0.6f}) {
        Random r(uint64_t(set.seed) * 131 + 3);
        Mesh cutter;
        std::vector<std::pair<V3, float>> taken;
        const int wanted = std::clamp(int(std::lround(strength * std::min(40.0, total / (base * 10)))), 1, 60);
        for (int tries = 0; tries < wanted * 10 && int(taken.size()) < wanted; ++tries) {
            const size_t i = std::min(size_t(std::lower_bound(sum.begin(), sum.end(), r.unit() * total) - sum.begin()), sum.size() - 1);
            const Edge& e = edges[i];
            if (e.angle <= 0) continue;
            const float span = length(e.b - e.a);
            if (span <= 0) continue;
            // Corners break more often than the middle of an edge.
            const float along = r.unit() < 0.3f ? (r.unit() < 0.5f ? 0.0f : 1.0f) : r.unit();
            const V3 p = e.a + (e.b - e.a) * along, out = unit(e.n0 + e.n1);
            const float lift = box.diagonal * 1e-5f;
            float wall = box.diagonal;
            for (const V3 dir : {out * -1.0f, unit(e.n0 * -1.0f - e.n1 * 0.35f), unit(e.n1 * -1.0f - e.n0 * 0.35f)})
                wall = std::min(wall, tree.cast(p - out * lift, dir, box.diagonal));
            const float skew = r.unit();
            float radius = base * (0.45f + 1.5f * skew * skew) * shrink;
            radius = std::min(radius, wall * 0.35f);
            if (radius < base * 0.2f) continue;
            const float stretch = r.range(1.0f, 2.2f), reach = radius * stretch;
            bool apart = true;
            for (const auto& [q, o] : taken) apart &= length(q - p) > (o + reach) * 1.1f;
            if (!apart) continue;
            taken.emplace_back(p, reach);
            addLump(cutter, p + out * (radius * r.range(0.35f, 0.6f)), unit(e.b - e.a), out, radius, stretch,
                    uint16_t(mesh.materials[owner[i]] | kFresh), r);
        }
        if (taken.empty()) return;
        Mesh result;
        MeshEdit::BooleanReport cut;
        if (!MeshEdit::meshBoolean(mesh, cutter, MeshEdit::BooleanOperation::Difference, result, cut, error)) break;
        if (cut.pieces > before) {
            error = "a part would break off";
            continue;
        }
        mesh = std::move(result);
        report.chips = int(taken.size());
        fresh.resize(mesh.materials.size());
        for (size_t v = 0; v < fresh.size(); ++v) {
            fresh[v] = mesh.materials[v] >= kFresh;
            mesh.materials[v] &= uint16_t(~kFresh);
        }
        return;
    }
    report.warnings.push_back("edges were not chipped: " + error);
}

} // namespace Wear
