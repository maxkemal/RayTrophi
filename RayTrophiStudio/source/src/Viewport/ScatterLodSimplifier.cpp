#include "Viewport/ScatterLodSimplifier.h"
#include "PlantTintWord.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ScatterLodSimplifier {
namespace {

struct Quadric {
    // Symmetric 4x4 matrix stored as 10 doubles:
    // [0] a00  [1] a01  [2] a02  [3] a03
    //          [4] a11  [5] a12  [6] a13
    //                   [7] a22  [8] a23
    //                            [9] a33
    double q[10] = {0.0};

    void addPlane(double a, double b, double c, double d, double weight = 1.0) {
        q[0] += weight * a * a;
        q[1] += weight * a * b;
        q[2] += weight * a * c;
        q[3] += weight * a * d;
        q[4] += weight * b * b;
        q[5] += weight * b * c;
        q[6] += weight * b * d;
        q[7] += weight * c * c;
        q[8] += weight * c * d;
        q[9] += weight * d * d;
    }

    Quadric operator+(const Quadric& o) const {
        Quadric r;
        for (int i = 0; i < 10; ++i) {
            r.q[i] = q[i] + o.q[i];
        }
        return r;
    }

    void operator+=(const Quadric& o) {
        for (int i = 0; i < 10; ++i) {
            q[i] += o.q[i];
        }
    }

    double evaluate(double x, double y, double z) const {
        const double v = q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x +
                         q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y +
                         q[7] * z * z + 2.0 * q[8] * z + q[9];
        return v > 0.0 ? v : 0.0;
    }

    // Attempts to solve the 3x3 linear system for the optimal vertex position.
    bool solveOptimal(double outPos[3]) const {
        const double a00 = q[0], a01 = q[1], a02 = q[2];
        const double a11 = q[4], a12 = q[5];
        const double a22 = q[7];
        const double det = a00 * (a11 * a22 - a12 * a12) -
                           a01 * (a01 * a22 - a12 * a02) +
                           a02 * (a01 * a12 - a11 * a02);
        if (std::abs(det) < 1e-12) {
            return false;
        }
        const double invDet = 1.0 / det;
        const double c00 = (a11 * a22 - a12 * a12) * invDet;
        const double c01 = (a02 * a12 - a01 * a22) * invDet;
        const double c02 = (a01 * a12 - a02 * a11) * invDet;
        const double c11 = (a00 * a22 - a02 * a02) * invDet;
        const double c12 = (a01 * a02 - a00 * a12) * invDet;
        const double c22 = (a00 * a11 - a01 * a01) * invDet;

        const double b0 = -q[3], b1 = -q[6], b2 = -q[8];
        outPos[0] = c00 * b0 + c01 * b1 + c02 * b2;
        outPos[1] = c01 * b0 + c11 * b1 + c12 * b2;
        outPos[2] = c02 * b0 + c12 * b1 + c22 * b2;
        return std::isfinite(outPos[0]) && std::isfinite(outPos[1]) && std::isfinite(outPos[2]);
    }
};

struct Vertex {
    double pos[3] = {0.0, 0.0, 0.0};
    double normal[3] = {0.0, 1.0, 0.0};
    float uv[2] = {0.0f, 0.0f};
    std::uint32_t matId = 0;
    Quadric q;
    std::vector<std::uint32_t> tris;
    std::uint32_t version = 0;
    bool alive = true;
    bool boundary = false;
    bool seam = false;
};

struct Tri {
    std::uint32_t v[3] = {0, 0, 0};
    double normal[3] = {0.0, 1.0, 0.0};
    std::uint32_t matId = 0;
    bool alive = true;
};

struct EdgeCandidate {
    double cost = 0.0;
    std::uint32_t u = 0;
    std::uint32_t v = 0;
    std::uint32_t verU = 0;
    std::uint32_t verV = 0;
    double target[3] = {0.0, 0.0, 0.0};

    bool operator>(const EdgeCandidate& o) const {
        return cost > o.cost;
    }
};

bool fail(std::string* why, const std::string& text) {
    if (why) {
        *why = text;
    }
    return false;
}

std::uint64_t edgeKey(std::uint32_t a, std::uint32_t b) {
    if (a > b) {
        std::swap(a, b);
    }
    return (static_cast<std::uint64_t>(a) << 32u) | static_cast<std::uint64_t>(b);
}

bool computeTriNormal(const double p0[3], const double p1[3], const double p2[3],
                      double outN[3], double& outArea) {
    const double ex = p1[0] - p0[0], ey = p1[1] - p0[1], ez = p1[2] - p0[2];
    const double fx = p2[0] - p0[0], fy = p2[1] - p0[1], fz = p2[2] - p0[2];
    const double nx = ey * fz - ez * fy;
    const double ny = ez * fx - ex * fz;
    const double nz = ex * fy - ey * fx;
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    outArea = 0.5 * len;
    if (len < 1e-14) {
        outN[0] = 0.0;
        outN[1] = 1.0;
        outN[2] = 0.0;
        return false;
    }
    outN[0] = nx / len;
    outN[1] = ny / len;
    outN[2] = nz / len;
    return true;
}

bool evaluateCollapse(const std::vector<Vertex>& verts,
                      std::uint32_t u,
                      std::uint32_t v,
                      double diagSq,
                      EdgeCandidate& out) {
    const Vertex& vu = verts[u];
    const Vertex& vv = verts[v];
    if (!vu.alive || !vv.alive || u == v) {
        return false;
    }
    // Preserve material boundaries cleanly.
    if (PlantVertexTint::material(vu.matId) != PlantVertexTint::material(vv.matId)) {
        return false;
    }

    const Quadric q = vu.q + vv.q;
    double bestPos[3] = {
        0.5 * (vu.pos[0] + vv.pos[0]),
        0.5 * (vu.pos[1] + vv.pos[1]),
        0.5 * (vu.pos[2] + vv.pos[2]),
    };
    double bestCost = q.evaluate(bestPos[0], bestPos[1], bestPos[2]);

    const double costU = q.evaluate(vu.pos[0], vu.pos[1], vu.pos[2]);
    if (costU < bestCost) {
        bestCost = costU;
        bestPos[0] = vu.pos[0];
        bestPos[1] = vu.pos[1];
        bestPos[2] = vu.pos[2];
    }
    const double costV = q.evaluate(vv.pos[0], vv.pos[1], vv.pos[2]);
    if (costV < bestCost) {
        bestCost = costV;
        bestPos[0] = vv.pos[0];
        bestPos[1] = vv.pos[1];
        bestPos[2] = vv.pos[2];
    }

    // For interior non-seam edges, also try the analytic optimal point.
    if (!vu.boundary && !vv.boundary && !vu.seam && !vv.seam) {
        double opt[3];
        if (q.solveOptimal(opt)) {
            const double dx = opt[0] - 0.5 * (vu.pos[0] + vv.pos[0]);
            const double dy = opt[1] - 0.5 * (vu.pos[1] + vv.pos[1]);
            const double dz = opt[2] - 0.5 * (vu.pos[2] + vv.pos[2]);
            const double edgeDx = vu.pos[0] - vv.pos[0];
            const double edgeDy = vu.pos[1] - vv.pos[1];
            const double edgeDz = vu.pos[2] - vv.pos[2];
            const double edgeLenSq = edgeDx * edgeDx + edgeDy * edgeDy + edgeDz * edgeDz;
            // Clamp wild extrapolations from near-singular quadrics.
            if (dx * dx + dy * dy + dz * dz <= (std::max)(edgeLenSq * 4.0, diagSq * 1e-4)) {
                const double optCost = q.evaluate(opt[0], opt[1], opt[2]);
                if (optCost < bestCost) {
                    bestCost = optCost;
                    bestPos[0] = opt[0];
                    bestPos[1] = opt[1];
                    bestPos[2] = opt[2];
                }
            }
        }
    }

    // Penalize boundary and seam collapses so silhouettes & UV charts survive longer.
    if (vu.boundary || vv.boundary) {
        bestCost = bestCost * 4.0 + diagSq * 1e-7;
    } else if (vu.seam || vv.seam) {
        bestCost = bestCost * 2.0 + diagSq * 1e-8;
    }

    out.cost = bestCost;
    out.u = u;
    out.v = v;
    out.verU = vu.version;
    out.verV = vv.version;
    out.target[0] = bestPos[0];
    out.target[1] = bestPos[1];
    out.target[2] = bestPos[2];
    return true;
}

bool wouldFlipNormals(const std::vector<Vertex>& verts,
                      const std::vector<Tri>& tris,
                      std::uint32_t u,
                      std::uint32_t v,
                      const double target[3]) {
    auto checkVertex = [&](std::uint32_t moving, std::uint32_t other) -> bool {
        for (std::uint32_t ti : verts[moving].tris) {
            const Tri& t = tris[ti];
            if (!t.alive) {
                continue;
            }
            if (t.v[0] == other || t.v[1] == other || t.v[2] == other) {
                continue; // This triangle will be removed by the collapse.
            }
            const double* p[3] = {
                t.v[0] == moving ? target : verts[t.v[0]].pos,
                t.v[1] == moving ? target : verts[t.v[1]].pos,
                t.v[2] == moving ? target : verts[t.v[2]].pos,
            };
            double newN[3];
            double newArea = 0.0;
            if (!computeTriNormal(p[0], p[1], p[2], newN, newArea)) {
                return true; // Degenerate fold.
            }
            const double dot = newN[0] * t.normal[0] + newN[1] * t.normal[1] + newN[2] * t.normal[2];
            if (dot < 0.2) {
                return true;
            }
        }
        return false;
    };
    return checkVertex(u, v) || checkVertex(v, u);
}

// Reject stale queue edges and pinches. An interior manifold edge has two
// incident triangles and only their opposite corners as common neighbors.
bool regionEdgeIsValid(const std::vector<Vertex>& verts, const std::vector<Tri>& tris,
                       std::uint32_t u, std::uint32_t v) {
    std::uint32_t opposite[2]{};
    unsigned count = 0;
    for (auto ti : verts[u].tris) {
        const auto& face = tris[ti];
        if (!face.alive) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            if (face.v[k] == v) {
                if (count == 2) {
                    return false;
                }
                const auto a = face.v[(k + 1) % 3];
                opposite[count++] = a == u ? face.v[(k + 2) % 3] : a;
            }
        }
    }
    if (count != 2 || opposite[0] == opposite[1]) {
        return false;
    }
    for (auto ti : verts[v].tris) {
        const auto& face = tris[ti];
        if (!face.alive) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const auto w = face.v[k];
            if (w == v || w == u || w == opposite[0] || w == opposite[1]) {
                continue;
            }
            for (auto other : verts[u].tris) {
                const auto& f = tris[other];
                if (f.alive && (f.v[0] == w || f.v[1] == w || f.v[2] == w)) {
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

bool simplify(const ScatterLodBuilder::Input& in,
              float keep,
              ScatterLodBuilder::Output& out,
              std::string* why,
              float* regionError, std::vector<std::uint32_t>* boundaryIds) {
    if (boundaryIds) boundaryIds->clear();
    // Regional DAG builds supply already indexed, seam-separated vertices.
    // Never weld those boundaries or move their endpoints.
    if (regionError) {
        *regionError = 0.0f;
    }
    out = ScatterLodBuilder::Output{};
    if (!in.positions || in.vertexCount == 0) {
        return fail(why, "no_positions");
    }
    const std::size_t cornerCount = in.indices ? in.indexCount : in.vertexCount;
    const std::size_t triCount = cornerCount / 3u;
    out.sourceTriangles = triCount;
    if (triCount < ScatterLodBuilder::kMinSourceTriangles) {
        return fail(why, "too_few_triangles");
    }
    if (!(keep > 0.0f) || keep >= 1.0f) {
        return fail(why, "keep_out_of_range");
    }

    auto corner = [&](std::size_t c) -> std::uint32_t {
        return in.indices ? in.indices[c] : static_cast<std::uint32_t>(c);
    };
    for (std::size_t c = 0; c < triCount * 3u; ++c) {
        if (corner(c) >= in.vertexCount) {
            return fail(why, "index_out_of_range");
        }
    }

    // --- 1. Compute bounds & weld vertices by position + material -----------
    double lo[3] = {1e30, 1e30, 1e30};
    double hi[3] = {-1e30, -1e30, -1e30};
    for (std::size_t v = 0; v < in.vertexCount; ++v) {
        for (int k = 0; k < 3; ++k) {
            const double p = static_cast<double>(in.positions[v * 3u + k]);
            lo[k] = (std::min)(lo[k], p);
            hi[k] = (std::max)(hi[k], p);
        }
    }
    const double dx = hi[0] - lo[0];
    const double dy = hi[1] - lo[1];
    const double dz = hi[2] - lo[2];
    const double diagSq = (std::max)(dx * dx + dy * dy + dz * dz, 1e-12);
    const double diag = std::sqrt(diagSq);
    const double cell = (std::max)(diag * 1e-5, 1e-7);

    std::vector<std::uint32_t> weld(in.vertexCount, 0u);
    std::vector<Vertex> verts;
    verts.reserve(in.vertexCount);
    {
        std::unordered_map<std::uint64_t, std::uint32_t> cells;
        cells.reserve(in.vertexCount);
        for (std::size_t v = 0; v < in.vertexCount; ++v) {
            const std::uint32_t matId = in.matIds ? in.matIds[v] : 0u;
            std::uint64_t key = 1469598103934665603ull;
            for (int k = 0; k < 3; ++k) {
                const auto q = static_cast<std::int64_t>(
                    std::floor((static_cast<double>(in.positions[v * 3u + k]) - lo[k]) / cell + 0.5));
                key = (key ^ static_cast<std::uint64_t>(q)) * 1099511628211ull;
            }
            key = (key ^ PlantVertexTint::material(matId)) * 1099511628211ull;

            if (regionError) {
                key = v;
            }
            auto [it, inserted] = cells.try_emplace(key, static_cast<std::uint32_t>(verts.size()));
            weld[v] = it->second;
            if (inserted) {
                Vertex nv;
                nv.pos[0] = in.positions[v * 3u + 0];
                nv.pos[1] = in.positions[v * 3u + 1];
                nv.pos[2] = in.positions[v * 3u + 2];
                if (in.normals) {
                    nv.normal[0] = in.normals[v * 3u + 0];
                    nv.normal[1] = in.normals[v * 3u + 1];
                    nv.normal[2] = in.normals[v * 3u + 2];
                }
                if (in.uvs) {
                    nv.uv[0] = in.uvs[v * 2u + 0];
                    nv.uv[1] = in.uvs[v * 2u + 1];
                }
                nv.matId = matId;
                verts.push_back(std::move(nv));
            } else if (in.uvs) {
                Vertex& existing = verts[it->second];
                const float du = existing.uv[0] - in.uvs[v * 2u + 0];
                const float dv = existing.uv[1] - in.uvs[v * 2u + 1];
                if (du * du + dv * dv > 1e-6f) {
                    existing.seam = true;
                }
            }
        }
    }

    // --- 2. Build triangles, adjacency & initial plane quadrics -------------
    std::vector<Tri> tris;
    tris.reserve(triCount);
    std::unordered_map<std::uint64_t, std::uint32_t> edgeUseCount;
    edgeUseCount.reserve(triCount * 2u);

    for (std::size_t t = 0; t < triCount; ++t) {
        const std::uint32_t a = weld[corner(t * 3u + 0)];
        const std::uint32_t b = weld[corner(t * 3u + 1)];
        const std::uint32_t c = weld[corner(t * 3u + 2)];
        if (a == b || b == c || c == a) {
            continue;
        }
        Tri tri;
        tri.v[0] = a;
        tri.v[1] = b;
        tri.v[2] = c;
        tri.matId = verts[a].matId;

        double area = 0.0;
        if (computeTriNormal(verts[a].pos, verts[b].pos, verts[c].pos, tri.normal, area)) {
            const double d = -(tri.normal[0] * verts[a].pos[0] +
                               tri.normal[1] * verts[a].pos[1] +
                               tri.normal[2] * verts[a].pos[2]);
            const double weight = (std::max)(area, 1e-10);
            verts[a].q.addPlane(tri.normal[0], tri.normal[1], tri.normal[2], d, weight);
            verts[b].q.addPlane(tri.normal[0], tri.normal[1], tri.normal[2], d, weight);
            verts[c].q.addPlane(tri.normal[0], tri.normal[1], tri.normal[2], d, weight);
        }

        const std::uint32_t ti = static_cast<std::uint32_t>(tris.size());
        verts[a].tris.push_back(ti);
        verts[b].tris.push_back(ti);
        verts[c].tris.push_back(ti);
        ++edgeUseCount[edgeKey(a, b)];
        ++edgeUseCount[edgeKey(b, c)];
        ++edgeUseCount[edgeKey(c, a)];
        tris.push_back(tri);
    }

    if (tris.size() < ScatterLodBuilder::kMinSourceTriangles) {
        return fail(why, "too_few_valid_triangles");
    }

    // Add perpendicular boundary-plane quadrics along open edges.
    for (const Tri& tri : tris) {
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t a = tri.v[e];
            const std::uint32_t b = tri.v[(e + 1) % 3];
            auto it = edgeUseCount.find(edgeKey(a, b));
            if (it != edgeUseCount.end() &&
                (it->second == 1u || (regionError && it->second != 2u))) {
                verts[a].boundary = true;
                verts[b].boundary = true;
                const double ex = verts[b].pos[0] - verts[a].pos[0];
                const double ey = verts[b].pos[1] - verts[a].pos[1];
                const double ez = verts[b].pos[2] - verts[a].pos[2];
                // Normal perpendicular to both edge and triangle normal.
                double bx = ey * tri.normal[2] - ez * tri.normal[1];
                double by = ez * tri.normal[0] - ex * tri.normal[2];
                double bz = ex * tri.normal[1] - ey * tri.normal[0];
                const double blen = std::sqrt(bx * bx + by * by + bz * bz);
                if (blen > 1e-12) {
                    bx /= blen;
                    by /= blen;
                    bz /= blen;
                    const double bd = -(bx * verts[a].pos[0] + by * verts[a].pos[1] + bz * verts[a].pos[2]);
                    const double edgeLen = std::sqrt(ex * ex + ey * ey + ez * ez);
                    const double bWeight = edgeLen * edgeLen * 10.0;
                    verts[a].q.addPlane(bx, by, bz, bd, bWeight);
                    verts[b].q.addPlane(bx, by, bz, bd, bWeight);
                }
            }
        }
    }

    // --- 3. Seed priority queue with all unique edges -----------------------
    std::priority_queue<EdgeCandidate, std::vector<EdgeCandidate>, std::greater<EdgeCandidate>> heap;
    for (const auto& [ek, count] : edgeUseCount) {
        const std::uint32_t u = static_cast<std::uint32_t>(ek >> 32u);
        const std::uint32_t v = static_cast<std::uint32_t>(ek & 0xFFFFFFFFull);
        EdgeCandidate cand;
        if (evaluateCollapse(verts, u, v, diagSq, cand)) {
            heap.push(cand);
        }
    }

    const std::size_t targetTris = (std::max)(
        std::size_t(12),
        static_cast<std::size_t>(std::floor(static_cast<double>(triCount) * static_cast<double>(keep))));
    const double maxAllowedCost = diagSq * 0.04;
    std::size_t aliveTris = tris.size();

    // --- 4. Iterative QEM edge collapse -------------------------------------
    std::vector<std::uint32_t> neighbors;
    neighbors.reserve(32);

    while (aliveTris > targetTris && !heap.empty()) {
        const EdgeCandidate top = heap.top();
        heap.pop();

        if (top.cost > maxAllowedCost) {
            break;
        }
        const std::uint32_t u = top.u;
        const std::uint32_t v = top.v;
        if (!verts[u].alive || !verts[v].alive ||
            verts[u].version != top.verU || verts[v].version != top.verV) {
            continue;
        }
        if (regionError && (verts[u].boundary || verts[v].boundary ||
                            !regionEdgeIsValid(verts, tris, u, v))) {
            continue;
        }
        if (wouldFlipNormals(verts, tris, u, v, top.target)) {
            continue;
        }

        if (regionError) {
            // QEM residual in local length units, not a Hausdorff bound.
            const float residual = static_cast<float>(std::sqrt((std::max)(0.0, top.cost)));
            *regionError = (std::max)(*regionError, residual);
        }

        // Collapse v into u.
        Vertex& vu = verts[u];
        Vertex& vv = verts[v];
        const double oldUx = vu.pos[0], oldUy = vu.pos[1], oldUz = vu.pos[2];
        const double oldVx = vv.pos[0], oldVy = vv.pos[1], oldVz = vv.pos[2];
        const double edx = oldVx - oldUx;
        const double edy = oldVy - oldUy;
        const double edz = oldVz - oldUz;
        const double edgeLenSq = edx * edx + edy * edy + edz * edz;
        double tLerp = 0.5;
        if (edgeLenSq > 1e-14) {
            tLerp = ((top.target[0] - oldUx) * edx +
                     (top.target[1] - oldUy) * edy +
                     (top.target[2] - oldUz) * edz) / edgeLenSq;
            tLerp = (std::max)(0.0, (std::min)(1.0, tLerp));
        }

        vu.matId = PlantVertexTint::interpolate(vu.matId, vv.matId, tLerp);
        vu.pos[0] = top.target[0];
        vu.pos[1] = top.target[1];
        vu.pos[2] = top.target[2];
        vu.normal[0] = vu.normal[0] * (1.0 - tLerp) + vv.normal[0] * tLerp;
        vu.normal[1] = vu.normal[1] * (1.0 - tLerp) + vv.normal[1] * tLerp;
        vu.normal[2] = vu.normal[2] * (1.0 - tLerp) + vv.normal[2] * tLerp;
        const double nLen = std::sqrt(vu.normal[0] * vu.normal[0] +
                                      vu.normal[1] * vu.normal[1] +
                                      vu.normal[2] * vu.normal[2]);
        if (nLen > 1e-12) {
            vu.normal[0] /= nLen;
            vu.normal[1] /= nLen;
            vu.normal[2] /= nLen;
        }
        if (!vu.seam && !vv.seam) {
            vu.uv[0] = static_cast<float>(vu.uv[0] * (1.0 - tLerp) + vv.uv[0] * tLerp);
            vu.uv[1] = static_cast<float>(vu.uv[1] * (1.0 - tLerp) + vv.uv[1] * tLerp);
        }
        vu.q += vv.q;
        vu.boundary = vu.boundary || vv.boundary;
        vu.seam = vu.seam || vv.seam;
        ++vu.version;
        vv.alive = false;

        // Rewire triangles incident to v onto u, killing degenerate ones.
        for (std::uint32_t ti : vv.tris) {
            Tri& tri = tris[ti];
            if (!tri.alive) {
                continue;
            }
            bool hasU = false;
            for (int k = 0; k < 3; ++k) {
                if (tri.v[k] == v) {
                    tri.v[k] = u;
                } else if (tri.v[k] == u) {
                    hasU = true;
                }
            }
            if (hasU || tri.v[0] == tri.v[1] || tri.v[1] == tri.v[2] || tri.v[2] == tri.v[0]) {
                tri.alive = false;
                if (aliveTris > 0) {
                    --aliveTris;
                }
            } else {
                vu.tris.push_back(ti);
            }
        }
        vv.tris.clear();

        // Compact u's triangle list, refresh normals, and collect unique neighbors.
        neighbors.clear();
        std::size_t writeIdx = 0;
        for (std::size_t i = 0; i < vu.tris.size(); ++i) {
            const std::uint32_t ti = vu.tris[i];
            Tri& tri = tris[ti];
            if (!tri.alive) {
                continue;
            }
            double area = 0.0;
            computeTriNormal(verts[tri.v[0]].pos, verts[tri.v[1]].pos, verts[tri.v[2]].pos,
                             tri.normal, area);
            vu.tris[writeIdx++] = ti;
            for (int k = 0; k < 3; ++k) {
                if (tri.v[k] != u && verts[tri.v[k]].alive) {
                    neighbors.push_back(tri.v[k]);
                }
            }
        }
        vu.tris.resize(writeIdx);

        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
        for (std::uint32_t nb : neighbors) {
            EdgeCandidate cand;
            if (evaluateCollapse(verts, u, nb, diagSq, cand)) {
                heap.push(cand);
            }
        }
    }

    if (aliveTris == 0 ||
        aliveTris > static_cast<std::size_t>(ScatterLodBuilder::kMaxTriangleRatio *
                                             static_cast<float>(triCount))) {
        return fail(why, "qem_no_saving");
    }

    // --- 5. Compact surviving vertices & triangles into Output --------------
    std::vector<std::uint32_t> remap(verts.size(), UINT32_MAX);
    out.indices.reserve(aliveTris * 3u);
    std::size_t emittedTris = 0;
    for (const Tri& tri : tris) {
        if (!tri.alive) {
            continue;
        }
        if (tri.v[0] == tri.v[1] || tri.v[1] == tri.v[2] || tri.v[2] == tri.v[0]) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t vi = tri.v[k];
            if (remap[vi] == UINT32_MAX) {
                remap[vi] = static_cast<std::uint32_t>(out.positions.size() / 3u);
                const Vertex& vt = verts[vi];
                // In region mode the weld is identity. Preserve only locked
                // source IDs so two newly coincident interiors never weld.
                if (boundaryIds) boundaryIds->push_back(regionError && vt.boundary ? vi : UINT32_MAX);
                out.positions.push_back(static_cast<float>(vt.pos[0]));
                out.positions.push_back(static_cast<float>(vt.pos[1]));
                out.positions.push_back(static_cast<float>(vt.pos[2]));
                out.normals.push_back(static_cast<float>(vt.normal[0]));
                out.normals.push_back(static_cast<float>(vt.normal[1]));
                out.normals.push_back(static_cast<float>(vt.normal[2]));
                if (in.uvs) {
                    out.uvs.push_back(vt.uv[0]);
                    out.uvs.push_back(vt.uv[1]);
                }
                if (in.matIds) {
                    out.matIds.push_back(vt.matId);
                }
            }
            out.indices.push_back(remap[vi]);
        }
        ++emittedTris;
    }

    if (emittedTris == 0 ||
        emittedTris > static_cast<std::size_t>(ScatterLodBuilder::kMaxTriangleRatio *
                                               static_cast<float>(triCount))) {
        out = ScatterLodBuilder::Output{};
        return fail(why, "qem_no_saving");
    }

    out.triangles = emittedTris;
    out.components = 1;
    out.keptComponents = 1;
    out.keptAreaShare = static_cast<float>(emittedTris) / static_cast<float>(triCount);
    out.widen = 1.0f;
    return true;
}

} // namespace ScatterLodSimplifier
