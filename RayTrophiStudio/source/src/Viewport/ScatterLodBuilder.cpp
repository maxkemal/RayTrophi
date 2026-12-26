#include "Viewport/ScatterLodBuilder.h"
#include "Viewport/ScatterLodSimplifier.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace ScatterLodBuilder {
namespace {

std::uint32_t hash32(std::uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

struct UnionFind {
    std::vector<std::uint32_t> parent;
    explicit UnionFind(std::size_t n) : parent(n) {
        std::iota(parent.begin(), parent.end(), 0u);
    }
    std::uint32_t find(std::uint32_t a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    }
    void unite(std::uint32_t a, std::uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[(std::max)(a, b)] = (std::min)(a, b);
    }
};

bool fail(std::string* why, const std::string& text) {
    if (why) *why = text;
    return false;
}

// Run QEM independently on each substantial support. A failed collapse
// keeps that entire island. Never hand a collection of twigs to global QEM.
template<class Components>
void simplifyTreeIslands(Output& out, const Components& comps,
                         const std::vector<uint32_t>& triComp, float keep) {
    std::vector<std::vector<uint32_t>> islands(comps.size());
    size_t offset = 0;
    for (auto id : triComp) {
        if (comps[id].kept) {
            islands[id].insert(islands[id].end(), out.indices.begin() + offset,
                               out.indices.begin() + offset + 3);
            offset += 3;
        }
    }
    Output merged;
    std::vector<uint32_t> local(out.positions.size() / 3, UINT32_MAX);
    for (const auto& ids : islands) {
        if (ids.empty()) {
            continue;
        }
        Output part;
        for (auto i : ids) {
            if (local[i] == UINT32_MAX) {
                local[i] = uint32_t(part.positions.size() / 3);
                const auto copy = [i](auto& dst, const auto& src, size_t stride) {
                    if (!src.empty()) {
                        const auto it = src.begin() + i * stride;
                        dst.insert(dst.end(), it, it + stride);
                    }
                };
                copy(part.positions, out.positions, 3);
                copy(part.normals, out.normals, 3);
                copy(part.uvs, out.uvs, 2);
                copy(part.matIds, out.matIds, 1);
            }
            part.indices.push_back(local[i]);
        }
        if (ids.size() >= kMinSourceTriangles * 3) {
            Input wood{part.positions.data(), part.normals.data(),
                       part.uvs.empty() ? nullptr : part.uvs.data(),
                       part.matIds.empty() ? nullptr : part.matIds.data(),
                       part.positions.size() / 3, part.indices.data(), part.indices.size()};
            Output reduced;
            float error = 0;
            if (ScatterLodSimplifier::simplify(wood, std::max(keep, 0.4f), reduced,
                                               nullptr, &error) && reduced.triangles >= 4) {
                part = std::move(reduced);
            }
        }
        const auto base = uint32_t(merged.positions.size() / 3);
        for (auto i : part.indices) {
            merged.indices.push_back(base + i);
        }
        const auto append = [](auto& dst, const auto& src) {
            dst.insert(dst.end(), src.begin(), src.end());
        };
        append(merged.positions, part.positions);
        append(merged.normals, part.normals);
        append(merged.uvs, part.uvs);
        append(merged.matIds, part.matIds);
    }
    out.positions.swap(merged.positions);
    out.normals.swap(merged.normals);
    out.uvs.swap(merged.uvs);
    out.matIds.swap(merged.matIds);
    out.indices.swap(merged.indices);
    out.triangles = out.indices.size() / 3;
}

// allowGlobalQem = false: the mesh is a tree, never collapse it as one piece.
bool buildLevel(const Input& in, float keep, std::uint32_t seed, Output& out, std::string* why,
                bool allowGlobalQem) {
    out = Output{};
    if (!in.positions || in.vertexCount == 0) return fail(why, "no_positions");
    const std::size_t cornerCount = in.indices ? in.indexCount : in.vertexCount;
    const std::size_t triCount = cornerCount / 3u;
    out.sourceTriangles = triCount;
    if (triCount < kMinSourceTriangles) return fail(why, "too_few_triangles");
    if (!(keep > 0.0f) || keep >= 1.0f) return fail(why, "keep_out_of_range");

    auto corner = [&](std::size_t c) -> std::uint32_t {
        return in.indices ? in.indices[c] : static_cast<std::uint32_t>(c);
    };
    for (std::size_t c = 0; c < triCount * 3u; ++c) {
        if (corner(c) >= in.vertexCount) return fail(why, "index_out_of_range");
    }

    // --- 1. weld by position --------------------------------------------
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (std::size_t v = 0; v < in.vertexCount; ++v) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = (std::min)(lo[k], in.positions[v * 3 + k]);
            hi[k] = (std::max)(hi[k], in.positions[v * 3 + k]);
        }
    }
    const float diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) +
                                 (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                 (hi[2] - lo[2]) * (hi[2] - lo[2]));
    const float cell = (std::max)(diag * 1e-5f, 1e-7f);
    std::vector<std::uint32_t> weld(in.vertexCount);
    std::uint32_t weldCount = 0;
    {
        std::unordered_map<std::uint64_t, std::uint32_t> cells;
        cells.reserve(in.vertexCount);
        for (std::size_t v = 0; v < in.vertexCount; ++v) {
            std::uint64_t key = 1469598103934665603ull;
            for (int k = 0; k < 3; ++k) {
                const auto q = static_cast<std::int64_t>(
                    std::floor((in.positions[v * 3 + k] - lo[k]) / cell + 0.5f));
                key = (key ^ static_cast<std::uint64_t>(q)) * 1099511628211ull;
            }
            auto [it, inserted] = cells.try_emplace(key, static_cast<std::uint32_t>(cells.size()));
            weld[v] = it->second;
        }
        weldCount = static_cast<std::uint32_t>(cells.size());
    }

    // --- 2. components ----------------------------------------------------
    UnionFind uf(weldCount);
    for (std::size_t t = 0; t < triCount; ++t) {
        const std::uint32_t a = weld[corner(t * 3 + 0)];
        uf.unite(a, weld[corner(t * 3 + 1)]);
        uf.unite(a, weld[corner(t * 3 + 2)]);
    }
    std::vector<std::uint32_t> compOfRoot(weldCount, UINT32_MAX);
    std::vector<std::uint32_t> triComp(triCount);
    struct Comp {
        size_t faces = 0;
        double area = 0.0;
        double cx = 0.0, cy = 0.0, cz = 0.0;
        float scale = 1.0f;
        float bottom = 1e30f, top = -1e30f;
        bool anchor = false;
        bool kept = false;
    };
    std::vector<Comp> comps;
    double totalArea = 0.0;
    for (std::size_t t = 0; t < triCount; ++t) {
        const std::uint32_t root = uf.find(weld[corner(t * 3 + 0)]);
        if (compOfRoot[root] == UINT32_MAX) {
            compOfRoot[root] = static_cast<std::uint32_t>(comps.size());
            comps.emplace_back();
        }
        const std::uint32_t ci = compOfRoot[root];
        triComp[t] = ci;
        const float* p0 = in.positions + corner(t * 3 + 0) * 3u;
        const float* p1 = in.positions + corner(t * 3 + 1) * 3u;
        const float* p2 = in.positions + corner(t * 3 + 2) * 3u;
        const double ex = p1[0] - p0[0], ey = p1[1] - p0[1], ez = p1[2] - p0[2];
        const double fx = p2[0] - p0[0], fy = p2[1] - p0[1], fz = p2[2] - p0[2];
        const double nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;
        // A degenerate triangle still belongs to its piece; give it a tiny
        // weight so a zero-area component keeps a defined centroid.
        const double area = (std::max)(0.5 * std::sqrt(nx * nx + ny * ny + nz * nz), 1e-12);
        Comp& c = comps[ci];
        c.bottom = (std::min)({c.bottom, p0[1], p1[1], p2[1]});
        c.top = (std::max)({c.top, p0[1], p1[1], p2[1]});
        ++c.faces;
        c.area += area;
        c.cx += area * (p0[0] + p1[0] + p2[0]) / 3.0;
        c.cy += area * (p0[1] + p1[1] + p2[1]) / 3.0;
        c.cz += area * (p0[2] + p1[2] + p2[2]) / 3.0;
        totalArea += area;
    }
    out.components = comps.size();
    if (!in.foliage && comps.size() != 1)
        return fail(why, "rigid_islands");
    if (in.tree && comps.size() < kMinComponents) {
        return fail(why, "tree_no_cards");
    }
    if (comps.size() < kMinComponents) {
        if (ScatterLodSimplifier::simplify(in, keep, out, why)) {
            out.components = comps.size();
            out.usedSimplifier = true;
            return true;
        }
        return fail(why, "too_few_components");
    }
    for (Comp& c : comps) {
        c.cx /= c.area; c.cy /= c.area; c.cz /= c.area;
    }

    // --- 3. selection -------------------------------------------------------
    double thinnableArea = 0.0;
    std::vector<std::uint32_t> order;
    order.reserve(comps.size());
    for (std::uint32_t i = 0; i < comps.size(); ++i) {
        // A narrow trunk can account for very little of a dense canopy's
        // area. Protect the root and tall connected sections at both levels.
        const float height = hi[1]-lo[1];
        const bool structural = triCount >= 8000 && height > cell &&
            (comps[i].bottom <= lo[1]+cell || comps[i].top-comps[i].bottom >= height*0.25f);
        // Only simple cards can be dropped. Closed tubes and complex islands
        // are retained even if the bark shares a material with the leaves.
        comps[i].anchor = (in.tree && comps[i].faces > 4) ||
            structural || comps[i].area >= kAnchorAreaShare * totalArea;
        if (comps[i].anchor) {
            comps[i].kept = true;
        } else {
            thinnableArea += comps[i].area;
            order.push_back(i);
        }
    }
    if (in.tree && (order.empty() || thinnableArea <= 0)) {
        return fail(why, "tree_no_cards");
    }
    if (!in.tree && (order.size() < kMinComponents || thinnableArea < 0.3 * totalArea)) {
        if (allowGlobalQem && ScatterLodSimplifier::simplify(in, keep, out, why)) {
            out.components = comps.size();
            out.usedSimplifier = true;
            return true;
        }
        return fail(why, "mostly_one_piece");
    }
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        const std::uint32_t ha = hash32(a ^ seed), hb = hash32(b ^ seed);
        return ha != hb ? ha < hb : a < b;
    });
    double keptArea = 0.0;
    const double targetArea = (in.tree ? std::max(0.32, double(keep)) : double(keep)) *
                              thinnableArea;
    for (std::uint32_t i : order) {
        if (keptArea >= targetArea && keptArea > 0.0) break;
        comps[i].kept = true;
        keptArea += comps[i].area;
    }
    out.keptAreaShare = static_cast<float>(keptArea / thinnableArea);
    out.widen = (std::min)(kMaxWiden,
                           std::pow(1.0f / (std::max)(out.keptAreaShare, 1e-3f), kWidenExponent));
    if (in.tree) {
        out.widen = std::sqrt(1.f / out.keptAreaShare);
    }
    if (out.widen < 1.0f) out.widen = 1.0f;

    std::size_t keptTris = 0;
    for (std::size_t t = 0; t < triCount; ++t) keptTris += comps[triComp[t]].kept ? 1u : 0u;
    if (!in.tree && keptTris > static_cast<std::size_t>(kMaxTriangleRatio * float(triCount)))
        return fail(why, "no_saving");
    for (const Comp& c : comps) out.keptComponents += c.kept ? 1u : 0u;

    // --- 4. output: compact vertices, widen thinnable pieces -----------------
    // Connectivity is final. Reuse the weld table as scratch and then as the
    // output remap. Each original index belongs to exactly one component.
    auto& remap = weld;
    std::fill(remap.begin(), remap.end(), UINT32_MAX);
    out.indices.reserve(keptTris * 3u);
    // Bound compensation by the original crown at each height. Use one
    // scale for a whole connected piece so cards stay planar and UVs intact.
    constexpr int bands = 16;
    constexpr int directions[][2] = {
        {1,0},{2,1},{1,1},{1,2},{0,1},{-1,2},{-1,1},{-2,1},
        {-1,0},{-2,-1},{-1,-1},{-1,-2},{0,-1},{1,-2},{1,-1},{2,-1}
    };
    constexpr int sides = sizeof(directions) / sizeof(directions[0]);
    double hull[bands][sides];
    for (auto& band : hull) for (double& d : band) d = -1e100;
    const double invHeight = bands / (std::max)(1e-12, double(hi[1])-lo[1]);
    auto bandOf = [&](float y) {
        return (std::min)(bands-1, int((double(y)-lo[1])*invHeight));
    };
    std::size_t keptVertices = 0;
    for (std::size_t i = 0; i < triCount * 3u; ++i) {
        const auto vertex = corner(i);
        if (remap[vertex] != UINT32_MAX) {
            continue;
        }
        remap[vertex] = 0;
        if (comps[triComp[i / 3]].kept) {
            ++keptVertices;
        }
        const float* p = in.positions + vertex * 3u;
        auto& limits = hull[bandOf(p[1])];
        for (int j = 0; j < sides; ++j) {
            const auto& n = directions[j];
            limits[j] = (std::max)(limits[j], double(p[0])*n[0] + double(p[2])*n[1]);
        }
    }
    for (Comp& c : comps) if (!c.anchor) c.scale = out.widen;
    for (std::size_t i = 0; i < triCount*3; ++i) {
        const auto vertex = corner(i);
        if (remap[vertex] == UINT32_MAX) {
            continue;
        }
        remap[vertex] = UINT32_MAX;
        Comp& c = comps[triComp[i / 3]];
        if (!c.kept || c.scale <= 1.0f) {
            continue;
        }
        const float* p = in.positions + vertex * 3u;
        const auto& limits = hull[bandOf(p[1])];
        for (int j = 0; j < sides; ++j) {
            const auto& n = directions[j];
            const double delta = (p[0]-c.cx)*n[0] + (p[2]-c.cz)*n[1];
            if (delta <= 0.0) continue;
            const double margin = limits[j] - (double(p[0])*n[0] + double(p[2])*n[1]);
            if (margin < delta*(c.scale-1.0))
                c.scale = static_cast<float>(1.0 + margin/delta);
        }
    }
    out.positions.reserve(3 * keptVertices);
    out.normals.reserve(3 * keptVertices);
    if (in.uvs) {
        out.uvs.reserve(2 * keptVertices);
    }
    if (in.matIds) {
        out.matIds.reserve(keptVertices);
    }
    for (std::size_t t = 0; t < triCount; ++t) {
        const Comp& c = comps[triComp[t]];
        if (!c.kept) continue;
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t v = corner(t * 3 + k);
            if (remap[v] == UINT32_MAX) {
                remap[v] = static_cast<std::uint32_t>(out.positions.size() / 3u);
                const float* p = in.positions + v * 3u;
                const float s = c.scale;
                out.positions.push_back(static_cast<float>(c.cx + (p[0] - c.cx) * s));
                out.positions.push_back(p[1]);
                out.positions.push_back(static_cast<float>(c.cz + (p[2] - c.cz) * s));
                if (in.normals) {
                    // Normals transform by the inverse scale.
                    const float* n = in.normals + v * 3u;
                    float nx = n[0] / s, ny = n[1], nz = n[2] / s;
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-6f) { nx /= len; ny /= len; nz /= len; }
                    out.normals.insert(out.normals.end(), {nx, ny, nz});
                } else {
                    out.normals.insert(out.normals.end(), {0.0f, 1.0f, 0.0f});
                }
                if (in.uvs) out.uvs.insert(out.uvs.end(), {in.uvs[v * 2u], in.uvs[v * 2u + 1u]});
                if (in.matIds) out.matIds.push_back(in.matIds[v]);
            }
            out.indices.push_back(remap[v]);
        }
    }
    out.triangles = keptTris;
    if (in.tree) {
        simplifyTreeIslands(out, comps, triComp, keep);
        if (out.triangles > kMaxTriangleRatio * triCount) {
            return fail(why, "no_saving");
        }
    }
    return true;
}

} // namespace

bool build(const Input& in, float keep, std::uint32_t seed, Output& out, std::string* why) {
    std::string reason;
    if (buildLevel(in, keep, seed, out, &reason, true)) return true;
    // Some trees are made of branch cards with more than four faces, so the tree rule
    // keeps every piece and saves nothing. Thin whole pieces by area there: without a
    // level, each such tree is drawn in full until its card distance.
    if (in.tree && (reason == "no_saving" || reason == "tree_no_cards")) {
        Input pieces = in;
        pieces.tree = false;
        const std::size_t components = out.components;
        if (components >= kMinComponents &&
            buildLevel(pieces, keep, seed, out, nullptr, false)) return true;
        out.components = components;
    }
    return fail(why, reason);
}

} // namespace ScatterLodBuilder
