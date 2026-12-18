#include "Fluid/MatterGrainColliderBvh.h"
#include "MatterGrainTopology.h"
#include "Fluid/MatterGrain.h"
#include "SurfaceMeshCache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <unordered_map>

namespace RayTrophiSim::Fluid {
namespace {
float component(const Vec3& v, int axis) {
    return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
}
bool finite(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// IDs are assigned in input order. Never use hash iteration order to pick
// between coincident vertices, adjacent patches or competing weld candidates.
struct CoordinateHash {
    template<class T>
    std::size_t operator()(const std::array<T, 3>& key) const noexcept {
        uint64_t h = uint64_t(key[0]) * 0x9e3779b185ebca87ull;
        h ^= uint64_t(key[1]) * 0xc2b2ae3d27d4eb4full;
        h ^= uint64_t(key[2]) * 0x165667b19e3779f9ull;
        h = (h ^ (h >> 33)) * 0xff51afd7ed558ccdull;
        return static_cast<std::size_t>(h ^ (h >> 33));
    }
};

uint64_t edgeKey(uint32_t a, uint32_t b) {
    return (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
}

std::vector<uint32_t> surfacePatches(const std::vector<SurfaceMeshTriangle>& triangles) {
    std::vector<uint32_t> parents(triangles.size());
    std::vector<std::vector<uint32_t>> members(triangles.size());
    std::iota(parents.begin(), parents.end(), 0u);
    for (uint32_t face = 0; face < triangles.size(); ++face) {
        members[face].push_back(face);
    }
    auto root = [&](uint32_t index) {
        while (parents[index] != index) {
            parents[index] = parents[parents[index]];
            index = parents[index];
        }
        return index;
    };
    std::unordered_map<std::array<uint32_t, 3>, uint32_t, CoordinateHash> vertices;
    std::unordered_map<uint64_t, std::vector<uint32_t>> edges;
    vertices.reserve(triangles.size());
    edges.reserve(2 * triangles.size());
    for (uint32_t face = 0; face < triangles.size(); ++face) {
        const auto& t = triangles[face];
        uint32_t ids[3];
        const Vec3 points[] = {t.p0, t.p1, t.p2};
        for (int corner = 0; corner < 3; ++corner) {
            std::array<uint32_t, 3> key{};
            for (int axis = 0; axis < 3; ++axis) {
                // Normalize signed zero so coincident flat vertices join.
                const float value = component(points[corner], axis) == 0.0f
                    ? 0.0f : component(points[corner], axis);
                std::memcpy(&key[axis], &value, sizeof(float));
            }
            const auto inserted = vertices.try_emplace(key, static_cast<uint32_t>(vertices.size()));
            ids[corner] = inserted.first->second;
        }
        Vec3 normal = (t.p1 - t.p0).cross(t.p2 - t.p0);
        normal = normal / normal.length();
        for (int edge = 0; edge < 3; ++edge) {
            const auto a = ids[edge], b = ids[(edge + 1) % 3];
            auto& adjacent = edges[edgeKey(a, b)];
            for (const auto other : adjacent) {
                const auto& o = triangles[other];
                Vec3 on = (o.p1 - o.p0).cross(o.p2 - o.p0);
                on = on / on.length();
                const float alignment = normal.x * on.x + normal.y * on.y + normal.z * on.z;
                if (std::abs(alignment) >= .99999f) {
                    const auto ra = root(face), rb = root(other);
                    if (ra == rb) {
                        continue;
                    }
                    // Union by size: the smaller group joins the larger and is
                    // the one tested. Joining by index re-tested a whole flat
                    // ground plane on every merge, O(faces^2) once colliders
                    // were no longer capped at 4096 faces.
                    const bool ra_larger = members[ra].size() > members[rb].size() ||
                        (members[ra].size() == members[rb].size() && ra < rb);
                    const auto low = ra_larger ? ra : rb, high = ra_larger ? rb : ra;
                    const auto& seed = triangles[low];
                    Vec3 base = (seed.p1 - seed.p0).cross(seed.p2 - seed.p0);
                    base = base / base.length();
                    bool planar = true;
                    // Test the entire joining group against the canonical plane;
                    // pairwise normal similarity alone chains curved surfaces.
                    for (const auto member : members[high]) {
                        const auto& joined = triangles[member];
                        for (const auto& point : {joined.p0, joined.p1, joined.p2}) {
                            const auto delta = point - seed.p0;
                            const auto distance = base.x * delta.x + base.y * delta.y +
                                base.z * delta.z;
                            if (std::abs(distance) > 1e-5f) {
                                planar = false;
                                break;
                            }
                        }
                        if (!planar) {
                            break;
                        }
                    }
                    if (planar) {
                        parents[high] = low;
                        members[low].insert(members[low].end(), members[high].begin(),
                            members[high].end());
                        members[high].clear();
                    }
                }
            }
            adjacent.push_back(face);
        }
    }
    for (uint32_t face = 0; face < parents.size(); ++face) {
        parents[face] = root(face);
    }
    return parents;
}

// ★ Which faces bound a SOLID (closed, consistently wound) shell, and which way
// is out. The grain contact is otherwise two-sided: n = (p - q) / d flips as a
// crushed grain's centre crosses the face, the grain is pulled into the body
// and shot out of it (2026-11-07: keyframed sphere driven into a sand bed,
// 12-24 m/s "jet", collider overlap 0.99999). A shell is closed when every
// position-welded edge is used by exactly two of its faces in opposite
// directions; its winding is outward when the signed volume is positive.
// Open sheets (ground planes, thin walls) stay two-sided.
double weldTolerance(const std::vector<SurfaceMeshTriangle>& triangles) {
    // ★ Weld with a TOLERANCE, not by float bits: a UV sphere's seam vertices
    // come from sin/cos(0) and sin/cos(2 pi) and differ by a few ULP, so an
    // exact weld left every seam edge single-used and the closed sphere read
    // as open (closed_collider_faces = 0, 2026-11-07 live). Tolerance 1e-5 of
    // the collider extent; neighbouring cells are searched so a vertex pair
    // straddling a cell boundary still joins.
    Vec3 low = triangles[0].p0, high = triangles[0].p0;
    for (const auto& t : triangles) {
        low = Vec3::min(low, Vec3::min(t.p0, Vec3::min(t.p1, t.p2)));
        high = Vec3::max(high, Vec3::max(t.p0, Vec3::max(t.p1, t.p2)));
    }
    return std::max(1e-7, 1e-5 * double((high - low).length()));
}

std::vector<uint32_t> closedShellFlags(const std::vector<SurfaceMeshTriangle>& triangles,
                                      double tolerance) {
    const std::size_t count = triangles.size();
    std::vector<uint32_t> flags(count, 0u);
    if (count < 4) {
        return flags;
    }
    using Cell = std::array<int64_t, 3>;
    std::unordered_map<Cell, std::vector<uint32_t>, CoordinateHash> cells;
    cells.reserve(count);
    std::vector<Vec3> welded;
    welded.reserve(count);
    auto weld = [&](const Vec3& p) -> uint32_t {
        std::array<int64_t, 3> key{};
        for (int axis = 0; axis < 3; ++axis) {
            key[axis] = static_cast<int64_t>(std::floor(double(component(p, axis)) / tolerance));
        }
        // Only an actual representative is safe to reuse. Its insertion found
        // no match, and any later candidate within range would itself weld
        // instead of being inserted. A non-representative point can acquire
        // an earlier match as cells fill up, so keep the full scan for it.
        const auto own = cells.find(key);
        if (own != cells.end()) {
            for (const uint32_t id : own->second) {
                const auto& q = welded[id];
                if (q.x == p.x && q.y == p.y && q.z == p.z) {
                    return id;
                }
            }
        }
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto found = cells.find({key[0] + dx, key[1] + dy, key[2] + dz});
                    if (found == cells.end()) {
                        continue;
                    }
                    for (const uint32_t id : found->second) {
                        if (double((welded[id] - p).length()) <= tolerance) {
                            return id;
                        }
                    }
                }
            }
        }
        const auto id = static_cast<uint32_t>(welded.size());
        welded.push_back(p);
        cells[key].push_back(id);
        return id;
    };
    std::vector<std::array<uint32_t, 3>> ids(count);
    for (std::size_t face = 0; face < count; ++face) {
        const auto& t = triangles[face];
        ids[face] = {weld(t.p0), weld(t.p1), weld(t.p2)};
    }
    // Release the weld table before allocating the scene-wide edge index.
    cells.clear();
    cells.rehash(0);
    std::vector<uint32_t> parent(count);
    std::iota(parent.begin(), parent.end(), 0u);
    const auto root = [&](uint32_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    // Join each incident face to the first immediately. Only the second
    // opposite use closes an edge. Any further use breaks the whole component.
    struct EdgeUse {
        uint32_t first;
        bool forward;
        bool paired = false;
        bool invalid = false;
    };
    std::unordered_map<uint64_t, EdgeUse> edges;
    edges.reserve(2 * count);
    for (uint32_t face = 0; face < count; ++face) {
        const auto& corners = ids[face];
        if (corners[0] == corners[1] || corners[1] == corners[2] || corners[2] == corners[0]) {
            continue;
        }
        for (int edge = 0; edge < 3; ++edge) {
            const auto a = corners[edge], b = corners[(edge + 1) % 3];
            auto [it, inserted] = edges.try_emplace(edgeKey(a, b), EdgeUse{face, a < b});
            if (inserted) {
                continue;
            }
            auto& use = it->second;
            use.invalid = use.invalid || use.paired || use.forward == (a < b);
            use.paired = true;
            parent[root(face)] = root(use.first);
        }
    }
    std::vector<uint8_t> broken(count, 0u);
    for (const auto& entry : edges) {
        const auto& use = entry.second;
        if (!use.paired || use.invalid) {
            broken[root(use.first)] = 1u;
        }
    }
    std::vector<double> volume(count, 0.0);
    for (uint32_t face = 0; face < count; ++face) {
        const auto& t = triangles[face];
        volume[root(face)] += double(t.p0.x) * (double(t.p1.y) * t.p2.z - double(t.p1.z) * t.p2.y) -
            double(t.p0.y) * (double(t.p1.x) * t.p2.z - double(t.p1.z) * t.p2.x) +
            double(t.p0.z) * (double(t.p1.x) * t.p2.y - double(t.p1.y) * t.p2.x);
    }
    for (uint32_t face = 0; face < count; ++face) {
        const uint32_t r = root(face);
        if (broken[r] || volume[r] == 0.0 || !std::isfinite(volume[r])) continue;
        flags[face] = kMatterGrainPatchClosed | (volume[r] < 0.0 ? kMatterGrainPatchInward : 0u);
    }
    return flags;
}
} // namespace

uint64_t matterGrainColliderFingerprint(const std::vector<SurfaceMeshTriangle>& triangles,
                                        const std::vector<Vec3>* velocities) {
    // Cache key only, never serialized. Process independent coordinate streams
    // instead of twelve dependent byte multiplications per point. Hash the
    // actual float bits, never padding, normals, UVs or a scene-wide revision.
    constexpr uint64_t prime = 0x9e3779b185ebca87ull;
    uint64_t x = prime;
    uint64_t y = 0xc2b2ae3d27d4eb4full;
    uint64_t z = 0x165667b19e3779f9ull;
    const auto lane = [](uint64_t h, float component) {
        uint32_t bits;
        std::memcpy(&bits, &component, sizeof(bits));
        h ^= uint64_t(bits) * 0xc2b2ae3d27d4eb4full;
        return ((h << 31) | (h >> 33)) * 0x9e3779b185ebca87ull;
    };
    const auto mix = [&](const Vec3& p) {
        x = lane(x, p.x);
        y = lane(y, p.y);
        z = lane(z, p.z);
    };
    for (const auto& t : triangles) {
        mix(t.p0);
        mix(t.p1);
        mix(t.p2);
    }
    if (velocities) {
        for (const auto& v : *velocities) {
            mix(v);
        }
    }
    uint64_t hash = ((x * prime + y) * prime + z) ^ (triangles.size() * prime);
    if (velocities) {
        hash ^= (velocities->size() + 1) * 0x165667b19e3779f9ull;
    }
    hash = (hash ^ (hash >> 33)) * 0xff51afd7ed558ccdull;
    hash = (hash ^ (hash >> 33)) * 0xc4ceb9fe1a85ec53ull;
    return hash ^ (hash >> 33);
}

static bool buildTree(const std::vector<SurfaceMeshTriangle>& triangles,
    MatterGrainColliderBvh& result, std::string& error,
    const std::vector<Vec3>* velocities, float sweep_seconds, double tolerance,
    bool deferShells = false) {
    if (triangles.size() > kMatterGrainMaxColliderFaces) {
        error = "grain collider BVH exceeds the 30-bit contact patch id";
        return false;
    }
    if (velocities && velocities->size() != 3 * triangles.size()) {
        error = "grain collider BVH: one velocity per triangle vertex expected";
        return false;
    }
    MatterGrainColliderBvh candidate;
    if (triangles.empty()) {
        result = std::move(candidate);
        error.clear();
        return true;
    }
    std::vector<Vec3> lower, upper, centers;
    lower.reserve(triangles.size());
    upper.reserve(triangles.size());
    centers.reserve(triangles.size());
    for (const auto& t : triangles) {
        const auto cross = (t.p1 - t.p0).cross(t.p2 - t.p0);
        const auto area = cross.length();
        if (!finite(t.p0) || !finite(t.p1) || !finite(t.p2) ||
            !finite(cross) || !std::isfinite(area) || area < 1e-10f) {
            error = "grain collider BVH received nonfinite/degenerate geometry";
            return false;
        }
        Vec3 lo = Vec3::min(t.p0, Vec3::min(t.p1, t.p2));
        Vec3 hi = Vec3::max(t.p0, Vec3::max(t.p1, t.p2));
        if (velocities) {
            // The triangle sweeps from end - v * sweep to end during the frame.
            const std::size_t face = lower.size();
            const Vec3 points[] = {t.p0, t.p1, t.p2};
            for (int corner = 0; corner < 3; ++corner) {
                const Vec3& v = (*velocities)[3 * face + corner];
                if (!finite(v)) {
                    error = "grain collider BVH received a nonfinite vertex velocity";
                    return false;
                }
                const Vec3 start = points[corner] - v * sweep_seconds;
                lo = Vec3::min(lo, start);
                hi = Vec3::max(hi, start);
            }
        }
        lower.push_back(lo);
        upper.push_back(hi);
        centers.push_back(lo * .5f + hi * .5f);
    }
    std::vector<uint32_t> order(triangles.size());
    std::iota(order.begin(), order.end(), 0u);
    std::function<uint32_t(std::size_t, std::size_t)> build =
        [&](std::size_t start, std::size_t end) -> uint32_t {
        const auto index = static_cast<uint32_t>(candidate.nodes.size());
        candidate.nodes.emplace_back();
        Vec3 lo = lower[order[start]], hi = upper[order[start]];
        for (std::size_t i = start + 1; i < end; ++i) {
            lo = Vec3::min(lo, lower[order[i]]);
            hi = Vec3::max(hi, upper[order[i]]);
        }
        MatterGrainBvhNode node;
        for (int axis = 0; axis < 3; ++axis) {
            node.low[axis] = component(lo, axis);
            node.high[axis] = component(hi, axis);
        }
        if (end - start <= 4) {
            node.first = 0x80000000u | static_cast<uint32_t>(start);
            node.second = static_cast<uint32_t>(end - start);
        } else {
            const Vec3 size = hi - lo;
            const int axis = size.y > size.x ? (size.z > size.y ? 2 : 1) :
                (size.z > size.x ? 2 : 0);
            const auto middle = start + (end - start) / 2;
            std::nth_element(order.begin() + start, order.begin() + middle, order.begin() + end,
                [&](uint32_t a, uint32_t b) {
                    const auto ca = component(centers[a], axis);
                    const auto cb = component(centers[b], axis);
                    return ca == cb ? a < b : ca < cb;
                });
            node.first = build(start, middle);
            node.second = build(middle, end);
        }
        candidate.nodes[index] = node;
        return index;
    };
    build(0, triangles.size());
    const auto patches = surfacePatches(triangles);
    const auto shells = deferShells ? std::vector<uint32_t>{} :
        closedShellFlags(triangles, tolerance > 0.0 ? tolerance : weldTolerance(triangles));
    for (const auto face : order) {
        const auto& t = triangles[face];
        candidate.vertices.insert(candidate.vertices.end(), {t.p0, t.p1, t.p2});
        candidate.source_faces.push_back(face);
        // Patch id in bits 0-29 (kMatterGrainMaxColliderFaces), shell flags above.
        const auto flags = deferShells ? 0u : shells[face];
        candidate.surface_patches.push_back(patches[face] | flags);
        if (flags & kMatterGrainPatchClosed) {
            ++candidate.closed_faces;
        }
        if (velocities) {
            candidate.velocities.insert(candidate.velocities.end(), {(*velocities)[3 * face],
                (*velocities)[3 * face + 1], (*velocities)[3 * face + 2]});
        }
    }
    result = std::move(candidate);
    error.clear();
    return true;
}

bool buildGrainObjectTree(const std::vector<SurfaceMeshTriangle>& triangles,
    MatterGrainColliderBvh& result, std::string& error) {
    return buildTree(triangles, result, error, nullptr, 0.0f, 0.0, true);
}

std::vector<uint32_t> grainReferenceShells(const std::vector<SurfaceMeshTriangle>& triangles) {
    if (triangles.empty()) {
        return {};
    }
    return closedShellFlags(triangles, weldTolerance(triangles));
}

void assignGrainShells(MatterGrainColliderBvh& tree, uint32_t first,
                       const std::vector<uint32_t>& shells) {
    tree.closed_faces = 0;
    for (std::size_t i = 0; i < tree.source_faces.size(); ++i) {
        const auto flags = shells[first + tree.source_faces[i]];
        tree.surface_patches[i] = (tree.surface_patches[i] & (kMatterGrainPatchClosed - 1u))
            | flags;
        if (flags & kMatterGrainPatchClosed) {
            ++tree.closed_faces;
        }
    }
}

bool buildMatterGrainColliderBvh(const std::vector<SurfaceMeshTriangle>& triangles,
    MatterGrainColliderBvh& result, std::string& error,
    const std::vector<Vec3>* velocities, float sweep_seconds) {
    return buildTree(triangles, result, error, velocities, sweep_seconds, 0.0);
}

namespace {
constexpr uint32_t leafBit = 0x80000000u;

bool samePoint(const Vec3& a, const Vec3& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

// A shared weld could change the global shell winding or join two patches.
// Query the static tree before splitting, including near-coincident seams.
bool touchesVertex(const MatterGrainColliderBvh& tree, uint32_t index,
                   const Vec3& p, double tolerance) {
    const auto& node = tree.nodes[index];
    for (int axis = 0; axis < 3; ++axis) {
        const double coord = component(p, axis);
        if (coord < node.low[axis] - tolerance || coord > node.high[axis] + tolerance) {
            return false;
        }
    }
    if (!(node.first & leafBit)) {
        return touchesVertex(tree, node.first, p, tolerance) ||
            touchesVertex(tree, node.second, p, tolerance);
    }
    const auto start = std::size_t(node.first & ~leafBit) * 3;
    for (std::size_t k = start; k < start + 3 * node.second; ++k) {
        if ((tree.vertices[k] - p).length() <= tolerance) {
            return true;
        }
    }
    return false;
}

void rebaseNodes(MatterGrainColliderBvh& tree, uint32_t nodes, uint32_t faces) {
    for (auto& node : tree.nodes) {
        if (node.first & leafBit) {
            node.first += faces;
        } else {
            node.first += nodes;
            node.second += nodes;
        }
    }
}

void restoreSourceIds(MatterGrainColliderBvh& tree, const std::vector<uint32_t>& ids) {
    for (auto& id : tree.source_faces) {
        id = ids[id];
    }
    for (auto& patch : tree.surface_patches) {
        const uint32_t mask = kMatterGrainPatchClosed - 1u;
        patch = (patch & ~mask) | ids[patch & mask];
    }
}
} // namespace

bool prepareMatterGrainColliders(const std::vector<SurfaceMeshTriangle>& triangles,
    const std::vector<Vec3>* velocities, float dt,
    const std::shared_ptr<const MatterGrainStaticTree>& resident,
    MatterGrainColliderUpdate& update, std::string& error) {
    update = {};
    const auto full = [&]() {
        return buildMatterGrainColliderBvh(triangles, update.data, error, velocities, dt);
    };
    if (!velocities || triangles.empty() || triangles.size() > kMatterGrainMaxColliderFaces ||
        velocities->size() != 3 * triangles.size()) {
        return full();
    }

    const auto& speed = *velocities;
    const auto moving = [&](std::size_t f) {
        for (std::size_t k = 3 * f; k < 3 * f + 3; ++k) {
            if (!samePoint(speed[k], Vec3(0.0f))) {
                return true;
            }
        }
        return false;
    };
    std::vector<uint32_t> mobile;
    for (uint32_t f = 0; f < triangles.size(); ++f) {
        if (moving(f)) {
            mobile.push_back(f);
        }
    }
    if (mobile.empty() || mobile.size() == triangles.size()) {
        return full();
    }

    const double tolerance = weldTolerance(triangles);
    const auto fixedCount = static_cast<uint32_t>(triangles.size() - mobile.size());
    bool hit = resident && resident->weld_tolerance == tolerance &&
        resident->tree.source_faces.size() == fixedCount;
    // Compare actual positions and membership, including edits with zero speed.
    // Together with the count this proves the entire complement is unchanged.
    for (std::size_t i = 0; hit && i < fixedCount; ++i) {
        const auto& tree = resident->tree;
        const auto f = tree.source_faces[i];
        hit = f < triangles.size() && !moving(f) &&
            samePoint(tree.vertices[3 * i], triangles[f].p0) &&
            samePoint(tree.vertices[3 * i + 1], triangles[f].p1) &&
            samePoint(tree.vertices[3 * i + 2], triangles[f].p2);
    }
    auto fixed = resident;
    if (!hit) {
        auto candidate = std::make_shared<MatterGrainStaticTree>();
        candidate->weld_tolerance = tolerance;
        std::vector<uint32_t> ids;
        std::vector<SurfaceMeshTriangle> faces;
        ids.reserve(fixedCount);
        faces.reserve(fixedCount);
        for (uint32_t f = 0; f < triangles.size(); ++f) {
            if (!moving(f)) {
                ids.push_back(f);
                faces.push_back(triangles[f]);
            }
        }
        if (!buildTree(faces, candidate->tree, error, nullptr, 0, tolerance)) {
            return false;
        }
        restoreSourceIds(candidate->tree, ids);
        fixed = std::move(candidate);
    }

    const auto& base = fixed->tree;
    std::vector<SurfaceMeshTriangle> faces;
    std::vector<Vec3> motion;
    faces.reserve(mobile.size());
    motion.reserve(3 * mobile.size());
    for (const auto f : mobile) {
        const auto& t = triangles[f];
        for (const auto& p : {t.p0, t.p1, t.p2}) {
            if (!finite(p)) {
                error = "grain collider BVH received nonfinite geometry";
                return false;
            }
            if (touchesVertex(base, 0, p, tolerance * 1.000001)) {
                return full();
            }
        }
        faces.push_back(t);
        motion.insert(motion.end(), speed.begin() + 3ull * f, speed.begin() + 3ull * (f + 1));
    }
    auto& data = update.data;
    if (!buildTree(faces, data, error, &motion, dt, tolerance)) {
        return false;
    }
    restoreSourceIds(data, mobile);
    auto& root = update.root;
    root.first = 1;
    root.second = 1 + static_cast<uint32_t>(base.nodes.size());
    for (int axis = 0; axis < 3; ++axis) {
        root.low[axis] = std::min(base.nodes[0].low[axis], data.nodes[0].low[axis]);
        root.high[axis] = std::max(base.nodes[0].high[axis], data.nodes[0].high[axis]);
    }
    rebaseNodes(data, root.second, fixedCount);
    data.closed_faces += base.closed_faces;
    if (!hit) {
        auto prefix = base;
        rebaseNodes(prefix, 1, 0);
        data.nodes.insert(data.nodes.begin(), prefix.nodes.begin(), prefix.nodes.end());
        data.nodes.insert(data.nodes.begin(), root);
        data.vertices.insert(data.vertices.begin(), base.vertices.begin(), base.vertices.end());
        data.velocities.insert(data.velocities.begin(), base.vertices.size(), Vec3(0.0f));
        data.surface_patches.insert(data.surface_patches.begin(),
            base.surface_patches.begin(), base.surface_patches.end());
        data.source_faces.insert(data.source_faces.begin(),
            base.source_faces.begin(), base.source_faces.end());
    }
    update.fixed = std::move(fixed);
    update.partial = hit;
    return true;
}

} // namespace RayTrophiSim::Fluid
