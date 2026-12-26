// Hierarchical foliage wind -- offline pivot bake. See Viewport/FoliageWindBake.h.

#include "Viewport/FoliageWindBake.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace FoliageWindBake {

namespace {

F3 sub(const F3& a, const F3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
F3 add(const F3& a, const F3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
F3 mul(const F3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(const F3& a, const F3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
float len(const F3& a) { return std::sqrt(dot(a, a)); }
F3 norm(const F3& a) {
    const float l = len(a);
    return l > 1e-12f ? mul(a, 1.0f / l) : F3{0.0f, 1.0f, 0.0f};
}

F3 xformPoint(const Affine& a, const F3& p) {
    return {a.m[0] * p.x + a.m[1] * p.y + a.m[2] * p.z + a.m[3],
            a.m[4] * p.x + a.m[5] * p.y + a.m[6] * p.z + a.m[7],
            a.m[8] * p.x + a.m[9] * p.y + a.m[10] * p.z + a.m[11]};
}
F3 xformDir(const Affine& a, const F3& d) {
    return {a.m[0] * d.x + a.m[1] * d.y + a.m[2] * d.z,
            a.m[4] * d.x + a.m[5] * d.y + a.m[6] * d.z,
            a.m[8] * d.x + a.m[9] * d.y + a.m[10] * d.z};
}

bool invert(const Affine& a, Affine& out) {
    const float* m = a.m;
    const float c00 = m[5] * m[10] - m[6] * m[9];
    const float c01 = m[6] * m[8] - m[4] * m[10];
    const float c02 = m[4] * m[9] - m[5] * m[8];
    const float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!(std::fabs(det) > 1e-20f)) return false;
    const float id = 1.0f / det;
    float r[9];
    r[0] = c00 * id;
    r[1] = (m[2] * m[9] - m[1] * m[10]) * id;
    r[2] = (m[1] * m[6] - m[2] * m[5]) * id;
    r[3] = c01 * id;
    r[4] = (m[0] * m[10] - m[2] * m[8]) * id;
    r[5] = (m[2] * m[4] - m[0] * m[6]) * id;
    r[6] = c02 * id;
    r[7] = (m[1] * m[8] - m[0] * m[9]) * id;
    r[8] = (m[0] * m[5] - m[1] * m[4]) * id;
    const F3 t{m[3], m[7], m[11]};
    out.m[0] = r[0]; out.m[1] = r[1]; out.m[2] = r[2];
    out.m[4] = r[3]; out.m[5] = r[4]; out.m[6] = r[5];
    out.m[8] = r[6]; out.m[9] = r[7]; out.m[10] = r[8];
    out.m[3] = -(r[0] * t.x + r[1] * t.y + r[2] * t.z);
    out.m[7] = -(r[3] * t.x + r[4] * t.y + r[5] * t.z);
    out.m[11] = -(r[6] * t.x + r[7] * t.y + r[8] * t.z);
    return true;
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

struct UnionFind {
    std::vector<uint32_t> p;
    explicit UnionFind(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
    uint32_t find(uint32_t x) {
        while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
        return x;
    }
    void unite(uint32_t a, uint32_t b) {
        a = find(a); b = find(b);
        if (a != b) p[(std::max)(a, b)] = (std::min)(a, b);
    }
};

size_t triangleCount(const MeshIn& m) {
    return m.indices ? m.indexCount / 3u : m.vertexCount / 3u;
}
void triangle(const MeshIn& m, size_t t, uint32_t& a, uint32_t& b, uint32_t& c) {
    if (m.indices) {
        a = m.indices[3 * t]; b = m.indices[3 * t + 1]; c = m.indices[3 * t + 2];
    } else {
        a = static_cast<uint32_t>(3 * t); b = a + 1; c = a + 2;
    }
}

// Welds coincident positions (UV/normal seams split vertices) so islands
// follow geometry, not attribute seams. Returns a representative per vertex.
std::vector<uint32_t> weld(const std::vector<F3>& p, float cell) {
    std::vector<uint32_t> rep(p.size());
    std::unordered_map<uint64_t, uint32_t> map;
    map.reserve(p.size());
    const float inv = 1.0f / (std::max)(cell, 1e-9f);
    for (size_t i = 0; i < p.size(); ++i) {
        const int64_t qx = static_cast<int64_t>(std::llround(p[i].x * inv));
        const int64_t qy = static_cast<int64_t>(std::llround(p[i].y * inv));
        const int64_t qz = static_cast<int64_t>(std::llround(p[i].z * inv));
        uint64_t k = static_cast<uint64_t>(qx) * 0x9E3779B97F4A7C15ull;
        k ^= static_cast<uint64_t>(qy) * 0xC2B2AE3D27D4EB4Full + (k << 6) + (k >> 2);
        k ^= static_cast<uint64_t>(qz) * 0x165667B19E3779F9ull + (k << 6) + (k >> 2);
        auto it = map.find(k);
        if (it == map.end()) {
            map.emplace(k, static_cast<uint32_t>(i));
            rep[i] = static_cast<uint32_t>(i);
        } else {
            rep[i] = it->second;
        }
    }
    return rep;
}

struct Island {
    std::vector<uint32_t> verts;
    F3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    F3 centroid;
    double area = 0.0;
    bool leaf = false;
    bool anchored = false;
    float diag() const { return len(sub(hi, lo)); }
};

// PttWood::traceRoot lays a flat underside along the full root, including
// forks. A grass blade or a hanging twig only touches ground at one end.
// Check this before using island size as a leaf proxy, also on reduced meshes.
bool surfaceRoot(const Island& is, const std::vector<F3>& points, float height) {
    if (height < 1.2f || is.verts.size() < 6 || is.hi.y > .22f * height ||
        is.lo.y > .001f * height || is.lo.y < -.005f * height) {
        return false;
    }
    const float span = std::max(is.hi.x - is.lo.x, is.hi.z - is.lo.z);
    if (span < .003f * height) {
        return false;
    }
    size_t contacts = 0;
    float x0 = is.hi.x, x1 = is.lo.x, z0 = is.hi.z, z1 = is.lo.z;
    for (uint32_t v : is.verts) {
        const F3& point = points[v];
        if (std::abs(point.y) <= .0002f * height) {
            ++contacts;
            x0 = std::min(x0, point.x);
            x1 = std::max(x1, point.x);
            z0 = std::min(z0, point.z);
            z1 = std::max(z1, point.z);
        }
    }
    return contacts >= 3 && contacts * 5 >= is.verts.size() &&
           std::max(x1 - x0, z1 - z0) >= .7f * span;
}

void pinRoot(const Island& is, std::vector<uint32_t>& words) {
    for (uint32_t v : is.verts) {
        words[v] = packVertex(3u, kNoBranch, 0.f, 0.f, 0u);
    }
}

// Islands of one mesh (in plant-space positions). islandOf[v] = island index.
std::vector<Island> islands(const MeshIn& mesh, const std::vector<F3>& p, float cell,
                            std::vector<uint32_t>& islandOf, std::vector<uint32_t>& rep) {
    rep = weld(p, cell);
    UnionFind uf(p.size());
    const size_t tris = triangleCount(mesh);
    for (size_t t = 0; t < tris; ++t) {
        uint32_t a, b, c;
        triangle(mesh, t, a, b, c);
        if (a >= p.size() || b >= p.size() || c >= p.size()) continue;
        uf.unite(rep[a], rep[b]);
        uf.unite(rep[a], rep[c]);
    }
    std::vector<Island> out;
    std::unordered_map<uint32_t, uint32_t> rootToIsland;
    islandOf.assign(p.size(), 0u);
    for (size_t v = 0; v < p.size(); ++v) {
        const uint32_t root = uf.find(rep[v]);
        auto it = rootToIsland.find(root);
        uint32_t id;
        if (it == rootToIsland.end()) {
            id = static_cast<uint32_t>(out.size());
            rootToIsland.emplace(root, id);
            out.emplace_back();
        } else {
            id = it->second;
        }
        islandOf[v] = id;
        Island& is = out[id];
        is.verts.push_back(static_cast<uint32_t>(v));
        is.lo = {(std::min)(is.lo.x, p[v].x), (std::min)(is.lo.y, p[v].y), (std::min)(is.lo.z, p[v].z)};
        is.hi = {(std::max)(is.hi.x, p[v].x), (std::max)(is.hi.y, p[v].y), (std::max)(is.hi.z, p[v].z)};
    }
    for (size_t t = 0; t < tris; ++t) {
        uint32_t a, b, c;
        triangle(mesh, t, a, b, c);
        if (a >= p.size() || b >= p.size() || c >= p.size()) continue;
        const F3 e1 = sub(p[b], p[a]);
        const F3 e2 = sub(p[c], p[a]);
        const F3 cr{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
        out[islandOf[a]].area += 0.5 * len(cr);
    }
    for (auto& is : out) {
        F3 s;
        for (uint32_t v : is.verts) s = add(s, p[v]);
        is.centroid = mul(s, 1.0f / static_cast<float>((std::max<size_t>)(is.verts.size(), 1)));
    }
    return out;
}

float segDist(const F3& v, const Branch& b, float* tOut) {
    const F3 d = sub(v, b.pivot);
    float t = b.length > 1e-9f ? dot(d, b.axis) / b.length : 0.0f;
    t = (std::min)(1.0f, (std::max)(0.0f, t));
    if (tOut) *tOut = t;
    return len(sub(d, mul(b.axis, t * b.length)));
}

uint32_t nearestBranch(const std::vector<Branch>& br, const F3& v, float* distOut) {
    uint32_t best = kNoBranch;
    float bestD = 1e30f;
    for (size_t i = 0; i < br.size(); ++i) {
        const float d = segDist(v, br[i], nullptr);
        if (d < bestD) { bestD = d; best = static_cast<uint32_t>(i); }
    }
    if (distOut) *distOut = bestD;
    return best;
}

float radial(const F3& v, const F3& base) {
    const float dx = v.x - base.x, dz = v.z - base.z;
    return std::sqrt(dx * dx + dz * dz);
}

void finishBranchParams(Branch& b, float H, uint32_t seed) {
    b.k = b.length > 0.22f * H ? 1u : 2u;
    b.phase8 = hash32(seed * 2654435761u + 0x51ED27u) & 255u;
    float flex = 0.7f + 0.8f * (b.length / (std::max)(H, 1e-6f));
    flex = (std::min)(1.5f, (std::max)(0.6f, flex));
    b.flex8 = static_cast<uint32_t>(flex / 2.0f * 255.0f + 0.5f) & 255u;
}

// A wood island that neither stands on the ground nor runs up the axis is a
// limb modelled as its own shell. It moves whole, also where it lies within
// the trunk core: testing its vertices against the core froze the sprays next
// to the trunk of an asset whose bark and limbs are separate shells.
bool detachedLimb(const Island& is, float baseY, float height) {
    if (is.leaf || is.anchored || is.lo.y < baseY + 0.04f * height) return false;
    const float span = (std::max)(is.hi.x - is.lo.x, is.hi.z - is.lo.z);
    return span > 0.5f * (is.hi.y - is.lo.y);
}

// Leaf island -> vertex words against a branch.
void encodeLeafIsland(const Island& is, uint32_t islandSeed, const std::vector<F3>& p,
                      const std::vector<Branch>& br, uint32_t bi, std::vector<uint32_t>& words) {
    const Branch& b = br[bi];
    uint32_t attach = is.verts.front();
    float best = 1e30f;
    for (uint32_t v : is.verts) {
        const float d = segDist(p[v], b, nullptr);
        if (d < best) { best = d; attach = v; }
    }
    const float diag = (std::max)(is.diag(), 1e-6f);
    const uint32_t phase = hash32(islandSeed) & 63u;
    for (uint32_t v : is.verts) {
        float t = 0.0f;
        segDist(p[v], b, &t);
        const float w = len(sub(p[v], p[attach])) / diag;
        words[v] = packVertex(2u, bi, t, w, phase);
    }
}

} // namespace

Skeleton build(const std::vector<MeshIn>& meshes) {
    const auto t0 = std::chrono::steady_clock::now();
    Skeleton s;
    Report& rep = s.report;
    rep.meshes = meshes.size();

    std::vector<std::vector<F3>> P(meshes.size());
    F3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    for (size_t m = 0; m < meshes.size(); ++m) {
        const MeshIn& mi = meshes[m];
        P[m].resize(mi.positions ? mi.vertexCount : 0u);
        for (size_t v = 0; v < P[m].size(); ++v) {
            const F3 q = xformPoint(mi.toPlant, {mi.positions[3 * v], mi.positions[3 * v + 1],
                                                 mi.positions[3 * v + 2]});
            P[m][v] = q;
            lo = {(std::min)(lo.x, q.x), (std::min)(lo.y, q.y), (std::min)(lo.z, q.z)};
            hi = {(std::max)(hi.x, q.x), (std::max)(hi.y, q.y), (std::max)(hi.z, q.z)};
        }
        rep.vertices += P[m].size();
        s.vertexWords.emplace_back(P[m].size(), packVertex(0u, kNoBranch, 0.0f, 0.0f, 0u));
    }
    if (rep.vertices == 0) return s;
    const bool assetOrigin = meshes.front().assetOrigin;
    if (assetOrigin) lo.y = 0.f; // underground roots do not lengthen the wind lever
    const float H = hi.y - lo.y;
    if (!(H > 1e-5f)) return s;
    s.height = H;
    const float diagAll = len(sub(hi, lo));

    // Preserve the authored pivot for the whole bark + leaf assembly.
    if (assetOrigin) s.base = {0.f, 0.f, 0.f};
    else {
        double sx = 0, sz = 0;
        size_t n = 0;
        const float band = lo.y + 0.04f * H;
        for (const auto& pm : P)
            for (const F3& q : pm)
                if (q.y <= band) { sx += q.x; sz += q.z; ++n; }
        if (n >= 3) s.base = {static_cast<float>(sx / n), lo.y, static_cast<float>(sz / n)};
        else s.base = {0.5f * (lo.x + hi.x), lo.y, 0.5f * (lo.z + hi.z)};
    }
    const float cell = (std::max)(diagAll * 1e-5f, 1e-7f);

    struct LeafRef { uint32_t mesh, island; };
    std::vector<std::vector<Island>> isl(meshes.size());
    std::vector<std::vector<uint32_t>> islandOf(meshes.size()), weldRep(meshes.size());
    std::vector<LeafRef> leaves;
    double leafAreaH = 0.0;

    for (size_t m = 0; m < meshes.size(); ++m) {
        isl[m] = islands(meshes[m], P[m], cell, islandOf[m], weldRep[m]);
        rep.islands += isl[m].size();
        for (size_t i = 0; i < isl[m].size(); ++i) {
            Island& is = isl[m][i];
            if (assetOrigin && surfaceRoot(is, P[m], H)) {
                is.anchored = true;
                pinRoot(is, s.vertexWords[m]);
                ++rep.woodIslands;
                continue;
            }
            is.leaf = is.diag() < 0.18f * H;
            if (is.leaf) {
                leaves.push_back({static_cast<uint32_t>(m), static_cast<uint32_t>(i)});
                ++rep.leafIslands;
                leafAreaH += is.area * ((is.centroid.y - lo.y) / H);
            } else {
                ++rep.woodIslands;
            }
        }
    }

    // Trunk radius: median radial distance in the lowest 12%, over the wood that
    // stands on the ground. Low hanging foliage is not trunk; counting it made
    // the radius of a skirted conifer hit the cap, and no branch was found.
    {
        std::vector<float> standing, all;
        const float band = lo.y + 0.12f * H;
        for (size_t m = 0; m < meshes.size(); ++m) {
            for (size_t v = 0; v < P[m].size(); ++v) {
                const F3& q = P[m][v];
                if (q.y > band || (assetOrigin && q.y < 0.f)) continue;
                const Island& is = isl[m][islandOf[m][v]];
                const float r = radial(q, s.base);
                all.push_back(r);
                if (!is.leaf && !is.anchored && is.lo.y <= lo.y + 0.04f * H &&
                    is.hi.y - is.lo.y > 0.4f * H) {
                    standing.push_back(r);
                }
            }
        }
        std::vector<float>& rs = standing.size() >= 3 ? standing : all;
        float med = 0.02f * H;
        if (!rs.empty()) {
            std::nth_element(rs.begin(), rs.begin() + rs.size() / 2, rs.end());
            med = rs[rs.size() / 2];
        }
        s.trunkRadius = (std::min)(0.12f * H, (std::max)(0.01f * H, med * 1.25f));
    }
    const float coreR = 1.6f * s.trunkRadius;
    const float outerMinY = lo.y + 0.08f * H;

    // ---- wood branches: connected components outside the trunk core -------
    struct Comp { uint32_t mesh; std::vector<uint32_t> verts; };
    std::vector<Comp> comps;
    for (size_t m = 0; m < meshes.size(); ++m) {
        const auto& pm = P[m];
        const auto& rp = weldRep[m];
        std::vector<uint8_t> outer(pm.size(), 0);
        bool any = false;
        for (size_t v = 0; v < pm.size(); ++v) {
            const auto& island = isl[m][islandOf[m][v]];
            if (island.leaf || island.anchored) {
                continue;
            }
            if (detachedLimb(island, lo.y, H) ||
                (radial(pm[v], s.base) > coreR && pm[v].y > outerMinY)) {
                outer[v] = 1;
                any = true;
            }
        }
        if (!any) continue;
        UnionFind uf(pm.size());
        const size_t tris = triangleCount(meshes[m]);
        for (size_t t = 0; t < tris; ++t) {
            uint32_t a, b, c;
            triangle(meshes[m], t, a, b, c);
            if (a >= pm.size() || b >= pm.size() || c >= pm.size()) continue;
            if (outer[a] && outer[b]) uf.unite(rp[a], rp[b]);
            if (outer[b] && outer[c]) uf.unite(rp[b], rp[c]);
            if (outer[a] && outer[c]) uf.unite(rp[a], rp[c]);
        }
        std::unordered_map<uint32_t, uint32_t> rootToComp;
        for (size_t v = 0; v < pm.size(); ++v) {
            if (!outer[v]) continue;
            const uint32_t root = uf.find(rp[v]);
            auto it = rootToComp.find(root);
            if (it == rootToComp.end()) {
                rootToComp.emplace(root, static_cast<uint32_t>(comps.size()));
                comps.push_back({static_cast<uint32_t>(m), {static_cast<uint32_t>(v)}});
            } else {
                comps[it->second].verts.push_back(static_cast<uint32_t>(v));
            }
        }
    }

    struct WoodBranch { Branch b; uint32_t comp; };
    std::vector<WoodBranch> wood;
    for (size_t ci = 0; ci < comps.size(); ++ci) {
        const auto& pm = P[comps[ci].mesh];
        uint32_t piv = comps[ci].verts.front();
        float minR = 1e30f;
        for (uint32_t v : comps[ci].verts) {
            const float r = radial(pm[v], s.base);
            if (r < minR || (r == minR && pm[v].y < pm[piv].y)) { minR = r; piv = v; }
        }
        uint32_t tip = piv;
        float maxD = 0.0f;
        for (uint32_t v : comps[ci].verts) {
            const float d = len(sub(pm[v], pm[piv]));
            if (d > maxD) { maxD = d; tip = v; }
        }
        if (maxD < 0.06f * H) continue;  // bark relief, not a branch
        Branch b;
        b.pivot = pm[piv];
        b.axis = norm(sub(pm[tip], pm[piv]));
        b.length = maxD;
        wood.push_back({b, static_cast<uint32_t>(ci)});
    }
    if (wood.size() > kMaxBranches) {
        std::sort(wood.begin(), wood.end(),
                  [](const WoodBranch& a, const WoodBranch& b) { return a.b.length > b.b.length; });
    }
    const size_t keptWood = (std::min<size_t>)(wood.size(), kMaxBranches);
    for (size_t i = 0; i < keptWood; ++i) {
        finishBranchParams(wood[i].b, H, static_cast<uint32_t>(i));
        s.branches.push_back(wood[i].b);
    }
    // Wood vertices: own branch (or the nearest kept one past the cap).
    for (size_t i = 0; i < wood.size(); ++i) {
        const Comp& c = comps[wood[i].comp];
        const auto& pm = P[c.mesh];
        uint32_t bi = static_cast<uint32_t>(i);
        if (i >= keptWood) bi = nearestBranch(s.branches, wood[i].b.pivot, nullptr);
        for (uint32_t v : c.verts) {
            float t = 0.0f;
            segDist(pm[v], s.branches[bi], &t);
            s.vertexWords[c.mesh][v] = packVertex(1u, bi, t, 0.0f, 0u);
        }
    }
    rep.branches = keptWood;

    // ---- leaves: nearest wood branch, else synthetic clusters -------------
    std::vector<LeafRef> orphan;
    for (const LeafRef& lr : leaves) {
        const Island& is = isl[lr.mesh][lr.island];
        float d = 1e30f;
        const uint32_t bi = s.branches.empty() ? kNoBranch : nearestBranch(s.branches, is.centroid, &d);
        if (bi == kNoBranch || d > 0.35f * H) { orphan.push_back(lr); continue; }
        encodeLeafIsland(is, lr.mesh * 7919u + lr.island, P[lr.mesh], s.branches, bi,
                         s.vertexWords[lr.mesh]);
    }
    if (!orphan.empty()) {
        // 8 azimuth sectors x 3 height bands over the canopy.
        constexpr int kSectors = 8, kBands = 3;
        struct Cell { double w = 0; F3 c; std::vector<LeafRef> members; };
        std::vector<Cell> cells(kSectors * kBands);
        const float canopyLo = lo.y + 0.15f * H;
        for (const LeafRef& lr : orphan) {
            const Island& is = isl[lr.mesh][lr.island];
            const float ang = std::atan2(is.centroid.z - s.base.z, is.centroid.x - s.base.x);
            int sec = static_cast<int>(std::floor((ang + 3.14159265f) / 6.2831853f * kSectors));
            sec = (std::min)(kSectors - 1, (std::max)(0, sec));
            float hf = (is.centroid.y - canopyLo) / (std::max)(hi.y - canopyLo, 1e-6f);
            int band = static_cast<int>(std::floor(hf * kBands));
            band = (std::min)(kBands - 1, (std::max)(0, band));
            Cell& c = cells[band * kSectors + sec];
            const double w = (std::max)(is.area, 1e-9);
            c.c = add(c.c, mul(is.centroid, static_cast<float>(w)));
            c.w += w;
            c.members.push_back(lr);
        }
        for (Cell& c : cells) {
            if (c.members.empty()) continue;
            const F3 cen = mul(c.c, static_cast<float>(1.0 / c.w));
            const float horiz = radial(cen, s.base);
            Branch b;
            b.synthetic = true;
            b.pivot = {s.base.x, (std::max)(lo.y + 0.2f * H, cen.y - 0.35f * horiz), s.base.z};
            if (b.pivot.y > cen.y) b.pivot.y = cen.y;
            const F3 dir = sub(cen, b.pivot);
            b.axis = len(dir) > 1e-6f ? norm(dir) : F3{0.0f, 1.0f, 0.0f};
            b.length = (std::max)(len(dir) * 1.25f, 0.05f * H);
            finishBranchParams(b, H, static_cast<uint32_t>(s.branches.size()) + 0x9000u);
            const uint32_t bi = static_cast<uint32_t>(s.branches.size());
            s.branches.push_back(b);
            ++rep.syntheticBranches;
            for (const LeafRef& lr : c.members)
                encodeLeafIsland(isl[lr.mesh][lr.island], lr.mesh * 7919u + lr.island, P[lr.mesh],
                                 s.branches, bi, s.vertexWords[lr.mesh]);
        }
    }

    for (const auto& words : s.vertexWords)
        for (uint32_t w : words) {
            const uint32_t level = w & 3u;
            if (level == 0u || level == 3u) ++rep.trunkVertices;
            else if (level == 1u) ++rep.branchVertices;
            else ++rep.leafVertices;
        }

    s.flags = (keptWood > 0 ? kFlagTopology : 0u) | (rep.syntheticBranches > 0 ? kFlagSynthetic : 0u);
    rep.mode = keptWood > 0 ? (rep.syntheticBranches > 0 ? "mixed" : "topology")
                            : (rep.syntheticBranches > 0 ? "synthetic" : "trunk_only");
    // Canopy load: leaf area, weighted by height (lever arm), vs H^2.
    s.canopyFactor = rep.leafIslands > 0
        ? (std::min)(1.4f, (std::max)(0.55f, 0.55f + 0.9f * std::sqrt(static_cast<float>(leafAreaH) / (H * H))))
        : 0.6f;
    s.valid = true;
    rep.height = H;
    rep.trunkRadius = s.trunkRadius;
    rep.canopyFactor = s.canopyFactor;
    rep.buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return s;
}

std::vector<uint32_t> encodeNearest(const Skeleton& skel, const MeshIn& mesh) {
    std::vector<uint32_t> words;
    if (!skel.valid || !mesh.positions || mesh.vertexCount == 0) return words;
    std::vector<F3> p(mesh.vertexCount);
    F3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    for (size_t v = 0; v < p.size(); ++v) {
        p[v] = xformPoint(mesh.toPlant, {mesh.positions[3 * v], mesh.positions[3 * v + 1],
                                         mesh.positions[3 * v + 2]});
        lo = {(std::min)(lo.x, p[v].x), (std::min)(lo.y, p[v].y), (std::min)(lo.z, p[v].z)};
        hi = {(std::max)(hi.x, p[v].x), (std::max)(hi.y, p[v].y), (std::max)(hi.z, p[v].z)};
    }
    words.assign(p.size(), packVertex(0u, kNoBranch, 0.0f, 0.0f, 0u));
    const float H = skel.height;
    std::vector<uint32_t> islandOf, rep;
    const auto isl = islands(mesh, p, (std::max)(len(sub(hi, lo)) * 1e-5f, 1e-7f), islandOf, rep);
    const float coreR = 1.6f * skel.trunkRadius;
    const float outerMinY = skel.base.y + 0.08f * H;
    for (size_t i = 0; i < isl.size(); ++i) {
        const Island& is = isl[i];
        if (mesh.assetOrigin && surfaceRoot(is, p, H)) {
            pinRoot(is, words);
            continue;
        }
        if (skel.branches.empty()) {
            continue;
        }
        if (is.diag() < 0.18f * H) {
            const uint32_t bi = nearestBranch(skel.branches, is.centroid, nullptr);
            encodeLeafIsland(is, static_cast<uint32_t>(i) * 104729u, p, skel.branches, bi, words);
            continue;
        }
        if (detachedLimb(is, skel.base.y, H)) {
            // One shell, one branch: per-vertex picks would tear it.
            const uint32_t bi = nearestBranch(skel.branches, is.centroid, nullptr);
            for (uint32_t v : is.verts) {
                float t = 0.0f;
                segDist(p[v], skel.branches[bi], &t);
                words[v] = packVertex(1u, bi, t, 0.0f, 0u);
            }
            continue;
        }
        for (uint32_t v : is.verts) {
            if (!(radial(p[v], skel.base) > coreR && p[v].y > outerMinY)) continue;
            float d = 0.0f;
            const uint32_t bi = nearestBranch(skel.branches, p[v], &d);
            if (bi == kNoBranch || d > 0.2f * H) continue;
            float t = 0.0f;
            segDist(p[v], skel.branches[bi], &t);
            words[v] = packVertex(1u, bi, t, 0.0f, 0u);
        }
    }
    return words;
}

std::vector<uint32_t> makeRecord(const Skeleton& skel, const Affine& toPlant,
                                 const std::vector<uint32_t>& vertexWords) {
    std::vector<uint32_t> out;
    if (!skel.valid) return out;
    Affine inv;
    if (!invert(toPlant, inv)) return out;
    const uint32_t nb = static_cast<uint32_t>(skel.branches.size());
    out.assign(kHeaderWords + nb * kBranchWords + vertexWords.size(), 0u);
    const F3 base = xformPoint(inv, skel.base);
    const F3 upL = xformDir(inv, {0.0f, 1.0f, 0.0f});
    const float upScale = len(upL);
    const F3 up = norm(upL);
    // Mean linear scale plant -> local, for radii.
    const float sAvg = (len(xformDir(inv, {1, 0, 0})) + upScale + len(xformDir(inv, {0, 0, 1}))) / 3.0f;
    out[0] = static_cast<uint32_t>(vertexWords.size());
    out[1] = nb;
    out[2] = fbits(base.x); out[3] = fbits(base.y); out[4] = fbits(base.z);
    out[5] = fbits(up.x); out[6] = fbits(up.y); out[7] = fbits(up.z);
    out[8] = fbits(skel.height * upScale);
    out[9] = fbits(skel.trunkRadius * sAvg);
    out[10] = skel.flags | (vertexWords.empty() ? kFlagHeaderOnly : 0u);
    for (uint32_t i = 0; i < nb; ++i) {
        const Branch& b = skel.branches[i];
        uint32_t* w = out.data() + kHeaderWords + i * kBranchWords;
        const F3 pv = xformPoint(inv, b.pivot);
        const F3 axL = xformDir(inv, b.axis);
        const F3 ax = norm(axL);
        w[0] = fbits(pv.x); w[1] = fbits(pv.y); w[2] = fbits(pv.z);
        w[3] = fbits(b.length * len(axL));
        w[4] = fbits(ax.x); w[5] = fbits(ax.y); w[6] = fbits(ax.z);
        w[7] = (b.phase8 & 255u) | ((b.k & 3u) << 8) | ((b.flex8 & 255u) << 10);
    }
    std::copy(vertexWords.begin(), vertexWords.end(), out.begin() + kHeaderWords + nb * kBranchWords);
    return out;
}

std::vector<uint32_t> makeHeaderOnlyRecord(const float bboxMin[3], const float bboxMax[3]) {
    std::vector<uint32_t> out(kHeaderWords, 0u);
    const float H = (std::max)(bboxMax[1] - bboxMin[1], 1e-4f);
    const float rx = bboxMax[0] - bboxMin[0], rz = bboxMax[2] - bboxMin[2];
    out[2] = fbits(0.5f * (bboxMin[0] + bboxMax[0]));
    out[3] = fbits(bboxMin[1]);
    out[4] = fbits(0.5f * (bboxMin[2] + bboxMax[2]));
    out[5] = fbits(0.0f); out[6] = fbits(1.0f); out[7] = fbits(0.0f);
    out[8] = fbits(H);
    out[9] = fbits((std::max)(0.01f * H, 0.05f * (std::min)(rx, rz)));
    out[10] = kFlagHeaderOnly;
    return out;
}

} // namespace FoliageWindBake
