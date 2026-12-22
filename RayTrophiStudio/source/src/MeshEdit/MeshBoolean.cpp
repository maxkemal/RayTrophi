// Mesh boolean on top of Manifold. Everything engine meshes do that a solid modeller refuses
// (split vertices, collapsed pole triangles, reversed winding) is handled on the way in; what
// cannot be a solid is refused with a reason instead of producing a broken mesh.
#include "MeshEdit/MeshBoolean.h"
#include "MeshEdit/ClosedSurface.h"

#include "manifold/manifold.h"

#include <cmath>
#include <cstring>
#include <map>
#include <numeric>

namespace MeshEdit {
namespace {

using manifold::Manifold;
using manifold::MeshGL64;

constexpr size_t kMaxTriangles = 4'000'000;
constexpr size_t kProps = 8; // position, normal, uv

struct Corner {
    uint32_t v = 0;
    vec3 n{0, 0, 0};
    double uv[2] = {0, 0};

    static Corner between(const Corner& a, const Corner& b, double t, uint32_t v) {
        const vec3 mix = a.n * (1 - t) + b.n * t;
        return {v, la::length(mix) > 0 ? la::normalize(mix) : a.n,
                {a.uv[0] * (1 - t) + b.uv[0] * t, a.uv[1] * (1 - t) + b.uv[1] * t}};
    }
};
using Surface = ClosedSurface<Corner>;

struct Solid {
    Manifold body;
    double volume = 0;
    bool insideOut = false; // faces and normals both point inwards
};

struct PointHash {
    size_t operator()(const std::array<uint32_t, 3>& p) const {
        uint64_t h = 0;
        for (uint32_t x : p) h = (h ^ x) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
        return size_t(h);
    }
};

struct OpenEdges {
    size_t open = 0;     // a face is missing
    size_t reversed = 0; // both faces are there but one is turned around
};

OpenEdges openEdges(const std::vector<uint32_t>& id, const std::vector<uint64_t>& tris) {
    std::unordered_map<uint64_t, std::array<int, 2>> edges;
    edges.reserve(tris.size());
    for (size_t t = 0; t < tris.size(); t += 3)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = id[tris[t + k]], b = id[tris[t + (k + 1) % 3]];
            ++edges[a < b ? edgeKey(a, b) : edgeKey(b, a)][a < b ? 0 : 1];
        }
    OpenEdges out;
    for (const auto& e : edges) {
        const int there = e.second[0], back = e.second[1];
        if (there == back) continue;
        ++((there + back) % 2 ? out.open : out.reversed);
    }
    return out;
}

void dropCollapsed(const std::vector<uint32_t>& id, std::vector<uint64_t>& tris) {
    size_t kept = 0;
    for (size_t t = 0; t < tris.size(); t += 3) {
        const uint32_t a = id[tris[t]], b = id[tris[t + 1]], c = id[tris[t + 2]];
        if (a == b || b == c || c == a) continue;
        for (int k = 0; k < 3; ++k) tris[kept++] = tris[t + k];
    }
    tris.resize(kept);
}

// Turns faces so neighbours agree. Some generators (the engine's own cylinder) wind their sides and
// caps in opposite ways; the renderer does not mind, a solid does. Every connected part takes the
// direction its stored normals speak for, which also keeps the walls of cavities facing the cavity.
template <typename FaceVote>
void agreeOnWinding(const std::vector<uint32_t>& id, std::vector<uint64_t>& tris, const FaceVote& vote) {
    const size_t count = tris.size() / 3;
    std::unordered_map<uint64_t, std::array<uint32_t, 2>> sides;
    std::unordered_map<uint64_t, uint32_t> uses;
    sides.reserve(tris.size());
    uses.reserve(tris.size());
    const auto corner = [&](size_t t, int k) { return id[tris[t * 3 + k % 3]]; };
    const auto edge = [](uint32_t a, uint32_t b) { return a < b ? edgeKey(a, b) : edgeKey(b, a); };
    for (size_t t = 0; t < count; ++t)
        for (int k = 0; k < 3; ++k) {
            const uint64_t e = edge(corner(t, k), corner(t, k + 1));
            if (uint32_t& n = uses[e]; n++ < 2) sides[e][n - 1] = uint32_t(t);
        }
    std::vector<char> done(count, 0);
    std::vector<uint32_t> part;
    for (size_t first = 0; first < count; ++first) {
        if (done[first]) continue;
        part.assign(1, uint32_t(first));
        done[first] = 1;
        double agree = 0;
        for (size_t i = 0; i < part.size(); ++i) {
            const uint32_t t = part[i];
            agree += vote(t);
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = corner(t, k), b = corner(t, k + 1);
                const uint64_t e = edge(a, b);
                if (uses[e] != 2) continue; // no single neighbour to ask
                const uint32_t other = sides[e][0] == t ? sides[e][1] : sides[e][0];
                if (done[other]) continue;
                done[other] = 1;
                for (int j = 0; j < 3; ++j)
                    if (corner(other, j) == a && corner(other, j + 1) == b) {
                        std::swap(tris[other * 3 + 1], tris[other * 3 + 2]);
                        break;
                    }
                part.push_back(other);
            }
        }
        if (agree < 0)
            for (uint32_t t : part) std::swap(tris[t * 3 + 1], tris[t * 3 + 2]);
    }
}

bool toSolid(const BooleanMesh& m, const std::string& who, std::map<uint32_t, uint16_t>& materialOf,
             Solid& out, std::string& error) {
    const size_t n = m.positions.size() / 3;
    if (n == 0 || m.indices.empty()) return error = who + " has no geometry", false;
    if (m.indices.size() < 12) return error = who + " is not closed: it has only " + std::to_string(m.indices.size() / 3) + " triangles; planes and open shells cannot be used", false;
    if (m.normals.size() != n * 3 || m.uvs.size() != n * 2 || m.materials.size() != n || m.indices.size() % 3 != 0)
        return error = who + " has incomplete vertex data", false;
    if (m.indices.size() / 3 > kMaxTriangles) return error = who + " has more than 4 million triangles", false;
    for (float x : m.positions)
        if (!std::isfinite(x)) return error = who + " has vertices that are not finite numbers", false;
    for (uint32_t i : m.indices)
        if (i >= n) return error = who + " has triangles that point at missing vertices", false;

    // UV and normal seams store one place several times with identical bits.
    std::vector<uint32_t> id(n);
    {
        std::unordered_map<std::array<uint32_t, 3>, uint32_t, PointHash> places;
        places.reserve(n);
        for (size_t v = 0; v < n; ++v) {
            std::array<uint32_t, 3> bits;
            for (int k = 0; k < 3; ++k) {
                const float x = m.positions[v * 3 + k] + 0.0f; // -0 becomes 0
                std::memcpy(&bits[k], &x, 4);
            }
            id[v] = places.emplace(bits, uint32_t(v)).first->second;
        }
    }
    std::vector<uint64_t> tris(m.indices.begin(), m.indices.end());
    dropCollapsed(id, tris);

    MeshGL64 g;
    g.numProp = kProps;
    g.vertProperties.reserve(n * kProps);
    vec3 lo(INFINITY), hi(-INFINITY);
    for (size_t v = 0; v < n; ++v) {
        const vec3 p(m.positions[v * 3], m.positions[v * 3 + 1], m.positions[v * 3 + 2]);
        lo = la::min(lo, p), hi = la::max(hi, p);
        g.vertProperties.insert(g.vertProperties.end(), {p.x, p.y, p.z});
        for (int k = 0; k < 3; ++k) {
            const float x = m.normals[v * 3 + k];
            g.vertProperties.push_back(std::isfinite(x) ? x : 0.0);
        }
        for (int k = 0; k < 2; ++k) {
            const float x = m.uvs[v * 2 + k];
            g.vertProperties.push_back(std::isfinite(x) ? x : 0.0);
        }
    }
    const auto writeMerges = [&] {
        g.mergeFromVert.clear();
        g.mergeToVert.clear();
        for (size_t v = 0; v < n; ++v)
            if (id[v] != v) g.mergeFromVert.push_back(v), g.mergeToVert.push_back(id[v]);
    };
    writeMerges();

    OpenEdges gaps = openEdges(id, tris);
    if (gaps.open) {
        // Copies of one place that differ in the last digits, such as sphere poles. Only vertices
        // on open edges move together, so a healthy surface is never touched.
        g.triVerts = tris;
        const MeshGL64 merged = g.Merge(la::length(hi - lo) * 1e-5);
        std::iota(id.begin(), id.end(), 0u);
        const auto root = [&](uint32_t v) {
            while (id[v] != v) v = id[v] = id[id[v]];
            return v;
        };
        for (size_t i = 0; i < merged.mergeFromVert.size(); ++i) {
            const uint32_t a = root(uint32_t(merged.mergeFromVert[i])), b = root(uint32_t(merged.mergeToVert[i]));
            id[std::max(a, b)] = std::min(a, b);
        }
        for (size_t v = 0; v < n; ++v) id[v] = root(uint32_t(v));
        dropCollapsed(id, tris);
        writeMerges();
        gaps = openEdges(id, tris);
    }
    if (gaps.open)
        return error = who + " is not closed: " + std::to_string(gaps.open) + " edges have a missing face. Close the holes first; planes and open shells cannot be used", false;
    const auto at = [&](uint64_t v) { return vec3(g.vertProperties[v * kProps], g.vertProperties[v * kProps + 1], g.vertProperties[v * kProps + 2]); };
    const auto normalVote = [&](size_t t) {
        const vec3 a = at(tris[t * 3]), cross = la::cross(at(tris[t * 3 + 1]) - a, at(tris[t * 3 + 2]) - a);
        double sum = 0;
        for (int k = 0; k < 3; ++k) {
            const double* p = &g.vertProperties[tris[t * 3 + k] * kProps + 3];
            sum += la::dot(cross, vec3(p[0], p[1], p[2]));
        }
        return sum;
    };
    if (gaps.reversed) {
        agreeOnWinding(id, tris, normalVote);
        gaps = openEdges(id, tris);
    }
    if (gaps.reversed)
        return error = who + " has faces turned the wrong way along " + std::to_string(gaps.reversed) + " edges. Recalculate its normals first", false;
    if (tris.empty()) return error = who + " has no solid geometry", false;

    // Winding decides what is inside; stored normals are judged on their own, because a mirrored
    // transform reverses one and not the other.
    double volume = 0, agree = 0;
    const vec3 middle = (lo + hi) * 0.5;
    for (size_t t = 0; t < tris.size(); t += 3) {
        const vec3 a = at(tris[t]) - middle, cross = la::cross(at(tris[t + 1]) - middle - a, at(tris[t + 2]) - middle - a);
        volume += la::dot(a, cross) / 6;
        agree += normalVote(t / 3);
    }
    const vec3 size = hi - lo;
    if (!(std::fabs(volume) > 1e-9 * size.x * size.y * size.z) || !(std::fabs(volume) > 0))
        return error = who + " encloses no volume", false;
    out.insideOut = volume < 0 && agree > 0;
    if (volume < 0) {
        for (size_t t = 0; t < tris.size(); t += 3) std::swap(tris[t + 1], tris[t + 2]);
        agree = -agree;
    }
    if (agree < 0) {
        for (size_t v = 0; v < n; ++v)
            for (int k = 3; k < 6; ++k) g.vertProperties[v * kProps + k] *= -1;
    }

    // One run per material: the result says which run every triangle came from.
    std::map<uint16_t, std::vector<uint64_t>> byMaterial;
    for (size_t t = 0; t < tris.size(); t += 3) {
        auto& list = byMaterial[m.materials[tris[t]]];
        list.insert(list.end(), tris.begin() + t, tris.begin() + t + 3);
    }
    uint32_t run = Manifold::ReserveIDs(uint32_t(byMaterial.size()));
    g.triVerts.clear();
    g.runIndex = {0};
    for (const auto& [material, list] : byMaterial) {
        g.triVerts.insert(g.triVerts.end(), list.begin(), list.end());
        g.runIndex.push_back(g.triVerts.size());
        g.runOriginalID.push_back(run);
        g.runFlags.push_back(2); // carries normals; Manifold turns them around when a side is cut away
        materialOf[run++] = material;
    }
    out.body = Manifold(g);
    if (out.body.Status() != Manifold::Error::NoError || out.body.IsEmpty())
        return error = who + " could not be read as a solid", false;
    out.volume = std::fabs(volume);
    return true;
}

bool readSurface(const Manifold& solid, const std::map<uint32_t, uint16_t>& materialOf, Surface& s, std::string& error) {
    const MeshGL64 g = solid.GetMeshGL64();
    if (g.numProp != kProps) return error = "internal: vertex data was lost", false;
    if (g.NumTri() > kMaxTriangles) return error = "the result needs more than 4 million triangles", false;
    std::vector<uint32_t> id(g.NumVert());
    std::iota(id.begin(), id.end(), 0u);
    for (size_t i = 0; i < g.mergeFromVert.size(); ++i) id[g.mergeFromVert[i]] = uint32_t(g.mergeToVert[i]);
    s.points.resize(id.size());
    for (size_t i = 0; i < id.size(); ++i)
        for (int k = 0; k < 3; ++k) s.points[i][k] = float(g.vertProperties[i * kProps + k]);
    for (size_t r = 0; r < g.runOriginalID.size(); ++r) {
        const auto material = materialOf.find(g.runOriginalID[r]);
        if (material == materialOf.end()) return error = "internal: a surface lost its material", false;
        for (size_t t = g.runIndex[r]; t < g.runIndex[r + 1]; t += 3) {
            Surface::Triangle tri;
            tri.part = material->second;
            for (int k = 0; k < 3; ++k) {
                const size_t v = g.triVerts[t + k];
                const double* p = &g.vertProperties[v * kProps];
                tri.c[k] = {id[v], vec3(p[3], p[4], p[5]), {p[6], p[7]}};
            }
            s.tris.push_back(tri);
        }
    }
    return true;
}

} // namespace

const char* booleanOperationName(BooleanOperation operation) {
    return operation == BooleanOperation::Union ? "union" : operation == BooleanOperation::Difference ? "difference" : "intersection";
}

bool parseBooleanOperation(const std::string& text, BooleanOperation& out) {
    for (const auto o : {BooleanOperation::Union, BooleanOperation::Difference, BooleanOperation::Intersection})
        if (text == booleanOperationName(o)) return out = o, true;
    return false;
}

bool meshBoolean(const BooleanMesh& target, const BooleanMesh& cutter, BooleanOperation operation,
                 BooleanMesh& out, BooleanReport& report, std::string& error) {
    report = {};
    std::map<uint32_t, uint16_t> materialOf;
    Solid a, b;
    if (!toSolid(target, "the target", materialOf, a, error) || !toSolid(cutter, "the cutter", materialOf, b, error)) return false;

    const Manifold solid = a.body.Boolean(b.body, operation == BooleanOperation::Union       ? manifold::OpType::Add
                                                  : operation == BooleanOperation::Difference ? manifold::OpType::Subtract
                                                                                              : manifold::OpType::Intersect);
    if (solid.Status() != Manifold::Error::NoError) return error = "the operation could not be computed", false;
    const double before = a.body.Volume(), after = solid.Volume();
    if (solid.IsEmpty() || after <= before * 1e-9)
        return error = operation == BooleanOperation::Intersection ? "the objects do not overlap; nothing would be left"
                                                                   : "the cutter covers the whole target; nothing would be left", false;
    if (operation == BooleanOperation::Difference && before - after <= std::min(before, b.volume) * 1e-9)
        return error = "the objects do not overlap; nothing would be cut", false;

    // A cut that misses a row of vertices by a few nanometres leaves strips that are flat once
    // rounded to float. The local repair cannot always remove those, so the solid itself is then
    // simplified by about a millionth of its size. Ordinary results never get here twice.
    Surface s;
    size_t thinLeft = 0;
    bool whole = false;
    const auto bounds = solid.BoundingBox();
    const double extent = la::length(bounds.max - bounds.min);
    for (const double tolerance : {0.0, 1e-6, 1e-5}) {
        if (tolerance > 0 && whole && !thinLeft) break;
        Surface next;
        if (!readSurface(tolerance > 0 ? solid.Simplify(extent * tolerance) : solid, materialOf, next, error)) return false;
        const size_t left = removeThin(next);
        const bool good = closed(next);
        if (tolerance > 0 && (!good || (whole && left >= thinLeft))) continue;
        s = std::move(next);
        thinLeft = left;
        whole = good;
    }
    if (!whole) return error = "internal: the result is not closed", false;
    if (thinLeft) report.warnings.push_back(std::to_string(thinLeft) + " very thin triangles remain");

    struct Key {
        uint32_t v;
        uint16_t material;
        std::array<float, 5> data;
        bool operator==(const Key&) const = default;
    };
    struct Hash {
        size_t operator()(const Key& k) const {
            uint64_t h = (uint64_t(k.v) << 16 | k.material) * 0x9E3779B97F4A7C15ull;
            for (float x : k.data) {
                uint32_t bits;
                x += 0.0f;
                std::memcpy(&bits, &x, 4);
                h = (h ^ bits) * 0x100000001B3ull;
            }
            return size_t(h ^ h >> 32);
        }
    };
    BooleanMesh m;
    std::unordered_map<Key, uint32_t, Hash> seen;
    std::vector<uint32_t> up(s.points.size());
    std::iota(up.begin(), up.end(), 0u);
    const auto root = [&](uint32_t v) {
        while (up[v] != v) v = up[v] = up[up[v]];
        return v;
    };
    std::vector<char> used(s.points.size(), 0);
    const float sign = a.insideOut ? -1.0f : 1.0f;
    for (const Surface::Triangle& t : s.tris) {
        const vec3 cross = s.cross(t);
        for (int k = 0; k < 3; ++k) {
            // A target that was modelled inside out stays that way.
            const Corner& c = t.c[a.insideOut && k ? 3 - k : k];
            up[root(c.v)] = root(t.c[0].v);
            used[c.v] = 1;
            const double length = la::length(c.n), face = la::length(cross);
            const vec3 normal = length > 1e-6 ? c.n / length : face > 0 ? cross / face : vec3(0, 1, 0);
            const Key key{c.v, uint16_t(t.part), {float(normal.x) * sign, float(normal.y) * sign, float(normal.z) * sign, float(c.uv[0]), float(c.uv[1])}};
            const auto [it, fresh] = seen.emplace(key, uint32_t(m.materials.size()));
            m.indices.push_back(it->second);
            if (!fresh) continue;
            const Float3& p = s.points[c.v];
            m.positions.insert(m.positions.end(), p.begin(), p.end());
            m.normals.insert(m.normals.end(), key.data.begin(), key.data.begin() + 3);
            m.uvs.insert(m.uvs.end(), key.data.begin() + 3, key.data.end());
            m.materials.push_back(key.material);
        }
    }
    for (uint32_t v = 0; v < up.size(); ++v)
        if (used[v] && root(v) == v) ++report.pieces;
    if (report.pieces > 1) report.warnings.push_back("the result has " + std::to_string(report.pieces) + " separate surfaces");
    if (a.insideOut) report.warnings.push_back("the target is inside out; its shape was used and its direction kept");
    if (operation == BooleanOperation::Union && a.volume + b.volume - after <= std::min(a.volume, b.volume) * 1e-9 && report.pieces > 1)
        report.warnings.push_back("the objects do not overlap; they were only joined into one object");
    report.volume_before = before;
    report.volume_after = after;
    out = std::move(m);
    return true;
}

} // namespace MeshEdit
