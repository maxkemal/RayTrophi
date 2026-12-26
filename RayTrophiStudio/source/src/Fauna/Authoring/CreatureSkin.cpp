#include "CreatureSkin.h"

#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <thread>
#include <unordered_map>

namespace Fauna::Authoring::Kit {
namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr size_t kMaxSamples = 24'000'000;
constexpr int kBlock = 8;

float length(Point p) { return std::sqrt(dot(p, p)); }
float mix(float a, float b, float t) { return a + (b - a) * t; }
bool finite(Point p) { return std::isfinite(dot(p, p)); }

// Smooth union that adds at most blend / 4 of material.
float join(float a, float b, float blend) {
    const float overlap = (std::max)(0.f, blend - std::abs(a - b));
    return (std::min)(a, b) - overlap * overlap / (4 * blend);
}

struct Shape { // a part, prepared for distance queries
    Point a, axis, flat;
    float length2, radiusA, radiusB, squeeze; // squeeze = 1 / flatten - 1

    explicit Shape(const SkinPart& p)
        : a(p.a), axis(p.b - p.a), flat(unit(p.flat)), radiusA(p.radiusA), radiusB(p.radiusB),
          squeeze(1 / p.flatten - 1) {
        axis = axis + flat * (dot(axis, flat) * squeeze);
        length2 = dot(axis, axis);
    }

    // Never more than the true distance; exact sign.
    float distance(Point p) const {
        Point d = p - a;
        d = d + flat * (dot(d, flat) * squeeze);
        float value;
        const float dr = radiusA - radiusB;
        if (length2 <= dr * dr) { // one end ball contains the other
            const Point e = d - axis;
            value = (std::min)(length(d) - radiusA, length(e) - radiusB);
        } else {
            const float len = std::sqrt(length2);
            const float along = dot(d, axis) / len;
            const float away = std::sqrt((std::max)(0.f, dot(d, d) - along * along));
            const float slope = dr / len, rise = std::sqrt(1 - slope * slope);
            const float k = along * rise - away * slope; // position between the tangent circles
            if (k < 0) {
                value = length(d) - radiusA;
            } else if (k > len * rise) {
                value = length(d - axis) - radiusB;
            } else {
                value = away * rise + along * slope - radiusA;
            }
        }
        return value / (1 + squeeze);
    }
};

struct Field {
    std::span<const SkinPart> parts;
    std::span<const SkinRegion> regions;
    std::vector<Shape> shapes;
    float maxBlend = 0;

    Field(std::span<const SkinPart> p, std::span<const SkinRegion> r) : parts(p), regions(r) {
        for (const auto& part : parts) shapes.emplace_back(part);
        for (const auto& region : regions) maxBlend = (std::max)(maxBlend, region.blend);
    }

    // Limbs melt into the trunk but never into each other.
    // `list` is sorted by region; `nearest` receives the limb region that shapes this point.
    float value(Point p, std::span<const uint16_t> list, uint16_t* nearest = nullptr) const {
        constexpr float none = (std::numeric_limits<float>::max)();
        float trunk = none, result = none, own = none, limb = none;
        uint16_t region = 0, best = 0;
        auto finish = [&] {
            if (own == none) return;
            if (region == 0) {
                trunk = result = own;
            } else {
                if (own < limb) {
                    limb = own;
                    best = region;
                }
                result = (std::min)(result, trunk == none
                                                ? own : join(trunk, own, regions[region].blend));
            }
        };
        for (const auto i : list) {
            if (parts[i].region != region) {
                finish();
                region = parts[i].region;
                own = none;
            }
            const float d = shapes[i].distance(p);
            own = own == none ? d : join(own, d, regions[region].blend);
        }
        finish();
        if (nearest) *nearest = limb < trunk ? best : 0;
        return result;
    }

    Point gradient(Point p, std::span<const uint16_t> list, float h) const {
        const auto diff = [&](Point o) { return value(p + o, list) - value(p - o, list); };
        return Point{diff({h, 0, 0}), diff({0, h, 0}), diff({0, 0, h})} * (0.5f / h);
    }
};

struct Triangle3 { std::array<uint32_t, 3> v; };
struct Mesh {
    std::vector<Point> points;
    std::vector<Triangle3> faces;
};

struct Grid {
    Point low{};
    float cell = 0;
    std::array<int, 3> size{}; // samples per axis, a multiple of kBlock plus one
    size_t index(int x, int y, int z) const {
        return x + size_t(size[0]) * (y + size_t(size[1]) * z);
    }
    Point at(int x, int y, int z) const {
        return low + Point{x * cell, y * cell, z * cell};
    }
};

// Marching tetrahedra: every surface edge has exactly two faces whatever the samples are.
Mesh extract(const Field& field, const Grid& grid) {
    constexpr float unset = (std::numeric_limits<float>::max)();
    std::vector<float> samples(size_t(grid.size[0]) * grid.size[1] * grid.size[2], unset);
    std::unordered_map<uint64_t, uint32_t> edges;
    Mesh mesh;
    std::vector<uint16_t> all(field.parts.size()), list;
    std::iota(all.begin(), all.end(), uint16_t(0));
    std::vector<float> distances(all.size());
    const float half = grid.cell * kBlock * 0.8660254f;

    constexpr int paths[6][2] = {{1, 3}, {3, 2}, {2, 6}, {6, 4}, {4, 5}, {5, 1}};
    std::array<int, 8> dx, dy, dz;
    for (int i = 0; i < 8; ++i) {
        dx[i] = i & 1;
        dy[i] = (i >> 1) & 1;
        dz[i] = i >> 2;
    }
    for (int bz = 0; bz + kBlock < grid.size[2]; bz += kBlock)
    for (int by = 0; by + kBlock < grid.size[1]; by += kBlock)
    for (int bx = 0; bx + kBlock < grid.size[0]; bx += kBlock) {
        const Point centre = grid.at(bx, by, bz) + Point{1, 1, 1} * (grid.cell * kBlock * 0.5f);
        float nearest = unset;
        for (size_t i = 0; i < all.size(); ++i) {
            distances[i] = field.shapes[i].distance(centre);
            nearest = (std::min)(nearest, distances[i]);
        }
        // Distances change by at most one metre per metre, and blending lowers them a little.
        if (nearest > half + field.maxBlend) continue;
        list.clear();
        for (size_t i = 0; i < all.size(); ++i) {
            if (distances[i] <= nearest + 2 * half + 2 * field.maxBlend) list.push_back(all[i]);
        }
        if (std::abs(field.value(centre, list)) > half + field.maxBlend) continue;
        for (int z = bz; z <= bz + kBlock; ++z)
        for (int y = by; y <= by + kBlock; ++y)
        for (int x = bx; x <= bx + kBlock; ++x) {
            float& s = samples[grid.index(x, y, z)];
            if (s == unset) s = field.value(grid.at(x, y, z), list);
        }
        for (int z = bz; z < bz + kBlock; ++z)
        for (int y = by; y < by + kBlock; ++y)
        for (int x = bx; x < bx + kBlock; ++x) {
            float corner[8];
            int inside = 0;
            for (int i = 0; i < 8; ++i) {
                corner[i] = samples[grid.index(x + dx[i], y + dy[i], z + dz[i])];
                inside += corner[i] < 0;
            }
            if (inside == 0 || inside == 8) continue;
            const auto cut = [&](int from, int to) {
                if (from > to) std::swap(from, to); // corner numbers grow along every edge
                const auto base = grid.index(x + dx[from], y + dy[from], z + dz[from]);
                const auto [it, fresh] =
                    edges.try_emplace(uint64_t(base) * 8 + (to - from), uint32_t(mesh.points.size()));
                if (fresh) {
                    const float t = std::clamp(corner[from] / (corner[from] - corner[to]), 0.04f, 0.96f);
                    const Point p = grid.at(x + dx[from], y + dy[from], z + dz[from]);
                    const Point q = grid.at(x + dx[to], y + dy[to], z + dz[to]);
                    mesh.points.push_back(p + (q - p) * t);
                }
                return it->second;
            };
            for (const auto& path : paths) {
                const int tet[4] = {0, path[0], path[1], 7};
                int in[4], out[4], ni = 0, no = 0;
                for (const int c : tet) (corner[c] < 0 ? in[ni++] : out[no++]) = c;
                if (!ni || !no) continue;
                Point outward{};
                for (int i = 0; i < no; ++i) {
                    outward = outward + Point{float(dx[out[i]]), float(dy[out[i]]), float(dz[out[i]])} * (1.f / no);
                }
                for (int i = 0; i < ni; ++i) {
                    outward = outward - Point{float(dx[in[i]]), float(dy[in[i]]), float(dz[in[i]])} * (1.f / ni);
                }
                const auto add = [&](uint32_t a, uint32_t b, uint32_t c) {
                    const Point n = cross(mesh.points[b] - mesh.points[a], mesh.points[c] - mesh.points[a]);
                    if (dot(n, outward) < 0) std::swap(b, c);
                    mesh.faces.push_back({{a, b, c}});
                };
                if (ni == 2) {
                    const auto a = cut(in[0], out[0]), b = cut(in[0], out[1]);
                    const auto c = cut(in[1], out[1]), d = cut(in[1], out[0]);
                    add(a, b, c);
                    add(a, c, d);
                } else {
                    const int tip = ni == 1 ? in[0] : out[0];
                    const int* base = ni == 1 ? out : in;
                    add(cut(tip, base[0]), cut(tip, base[1]), cut(tip, base[2]));
                }
            }
        }
    }
    return mesh;
}

// Every edge used once in each direction and everything connected. Returns the handle count, or
// -1 with `stray` on a vertex of the wrong piece.
int topology(const Mesh& mesh, uint32_t& stray) {
    stray = 0;
    if (mesh.faces.empty()) return -1;
    std::vector<uint32_t> parent(mesh.points.size());
    std::iota(parent.begin(), parent.end(), 0u);
    const auto root = [&](uint32_t i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    std::vector<uint64_t> edges;
    edges.reserve(mesh.faces.size() * 3);
    for (const auto& f : mesh.faces) {
        for (int i = 0; i < 3; ++i) {
            const auto a = f.v[i], b = f.v[(i + 1) % 3];
            edges.push_back(uint64_t(a) << 32 | b);
            parent[root(a)] = root(b);
        }
    }
    std::sort(edges.begin(), edges.end());
    if (std::adjacent_find(edges.begin(), edges.end()) != edges.end()) return -1;
    for (const auto e : edges) {
        if (!std::binary_search(edges.begin(), edges.end(), e << 32 | e >> 32)) return -1;
    }
    std::vector<uint32_t> count(mesh.points.size());
    for (uint32_t i = 0; i < parent.size(); ++i) ++count[root(i)];
    const auto main = uint32_t(std::max_element(count.begin(), count.end()) - count.begin());
    for (uint32_t i = 0; i < parent.size(); ++i) {
        if (root(i) != main) {
            stray = i;
            return -1;
        }
    }
    const auto euler = int64_t(mesh.points.size()) - int64_t(edges.size() / 2) + int64_t(mesh.faces.size());
    return int((2 - euler) / 2);
}

// Splits independent per-point work. The result does not depend on the thread count.
template<class Work> void parallel(size_t count, const Work& work) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency() / 2, 1, 8);
    if (count < 2000 || threads == 1) {
        for (size_t i = 0; i < count; ++i) work(i);
        return;
    }
    std::vector<std::jthread> pool;
    for (size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (size_t i = count * t / threads; i < count * (t + 1) / threads; ++i) work(i);
        });
    }
}

struct Quadric { // symmetric 4x4: xx xy xz xw yy yz yw zz zw ww
    std::array<double, 10> m{};
    void plane(Point n, Point p, double w) {
        const double v[4] = {n.x, n.y, n.z, -double(dot(n, p))};
        for (int i = 0, k = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) m[k++] += w * v[i] * v[j];
        }
    }
    Quadric operator+(const Quadric& o) const {
        Quadric r = *this;
        for (int i = 0; i < 10; ++i) r.m[i] += o.m[i];
        return r;
    }
    double error(Point p) const {
        const double x = p.x, y = p.y, z = p.z;
        return m[0] * x * x + 2 * m[1] * x * y + 2 * m[2] * x * z + 2 * m[3] * x + m[4] * y * y +
               2 * m[5] * y * z + 2 * m[6] * y + m[7] * z * z + 2 * m[8] * z + m[9];
    }
    bool best(Point& p) const {
        const double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[7];
        const double A = d * f - e * e, B = c * e - b * f, C = b * e - c * d;
        const double det = a * A + b * B + c * C, trace = a + d + f;
        if (!(det > 1e-5 * trace * trace * trace)) return false;
        const double x = -m[3], y = -m[6], z = -m[8];
        p = {float((A * x + B * y + C * z) / det),
             float((B * x + (a * f - c * c) * y + (b * c - a * e) * z) / det),
             float((C * x + (b * c - a * e) * y + (a * d - b * b) * z) / det)};
        return true;
    }
};

// Garland-Heckbert collapse that keeps a closed two-sided surface closed.
class Reducer {
  public:
    Reducer(Mesh mesh, const std::vector<float>& detail) : mesh_(std::move(mesh)) {
        const auto n = mesh_.points.size();
        quadrics_.resize(n);
        stamp_.assign(n, 0);
        mark_.assign(n, 0);
        around_.resize(n);
        for (auto& list : around_) list.reserve(8);
        live_ = mesh_.faces.size();
        dead_.assign(live_, 0);
        for (uint32_t f = 0; f < live_; ++f) {
            const auto& v = mesh_.faces[f].v;
            const Point c = cross(mesh_.points[v[1]] - mesh_.points[v[0]],
                                  mesh_.points[v[2]] - mesh_.points[v[0]]);
            const float area = length(c) * 0.5f;
            for (const auto i : v) {
                around_[i].push_back(f);
                quadrics_[i].plane(unit(c), mesh_.points[i], area * detail[i] * detail[i]);
            }
        }
        // Long thin triangles bend badly under skinning: every point also pulls a little on its own.
        for (uint32_t i = 0; i < n; ++i) {
            const auto& m = quadrics_[i].m;
            const double w = 0.002 * (m[0] + m[4] + m[7]);
            for (const Point axis : {Point{1, 0, 0}, Point{0, 1, 0}, Point{0, 0, 1}}) {
                quadrics_[i].plane(axis, mesh_.points[i], w);
            }
        }
        std::vector<std::array<uint32_t, 2>> edges;
        edges.reserve(live_ * 3 / 2);
        for (const auto& f : mesh_.faces) {
            for (int i = 0; i < 3; ++i) {
                if (f.v[i] < f.v[(i + 1) % 3]) edges.push_back({f.v[i], f.v[(i + 1) % 3]});
            }
        }
        std::vector<Entry> entries(edges.size());
        parallel(edges.size(), [&](size_t i) { entries[i] = entry(edges[i][0], edges[i][1]); });
        queue_ = std::priority_queue<Entry>({}, std::move(entries));
    }

    void reduce(size_t target) {
        while (live_ > target && !queue_.empty()) {
            const Entry e = queue_.top();
            queue_.pop();
            if (e.stampA == stamp_[e.a] && e.stampB == stamp_[e.b]) collapse(e);
        }
    }

    Mesh result() const {
        Mesh out;
        std::vector<uint32_t> map(mesh_.points.size(), UINT32_MAX);
        for (uint32_t f = 0; f < mesh_.faces.size(); ++f) {
            if (dead_[f]) continue;
            Triangle3 face = mesh_.faces[f];
            for (auto& i : face.v) {
                if (map[i] == UINT32_MAX) {
                    map[i] = uint32_t(out.points.size());
                    out.points.push_back(mesh_.points[i]);
                }
                i = map[i];
            }
            out.faces.push_back(face);
        }
        return out;
    }

  private:
    struct Entry {
        double cost = 0;
        uint32_t a = 0, b = 0, stampA = 0, stampB = 0;
        Point target;
        bool operator<(const Entry& o) const { // the queue pops the largest: cheapest, then lowest index
            if (cost != o.cost) return cost > o.cost;
            return a != o.a ? a > o.a : b > o.b;
        }
    };

    Entry entry(uint32_t a, uint32_t b) const {
        const Quadric q = quadrics_[a] + quadrics_[b];
        const Point p = mesh_.points[a], r = mesh_.points[b], middle = (p + r) * 0.5f;
        Point target;
        if (!q.best(target) || dot(target - middle, target - middle) > dot(p - r, p - r)) {
            target = middle;
            for (const Point end : {p, r}) {
                if (q.error(end) < q.error(target)) target = end;
            }
        }
        return {(std::max)(0.0, q.error(target)), a, b, stamp_[a], stamp_[b], target};
    }

    bool flips(uint32_t moved, uint32_t other, Point target) const {
        for (const auto f : around_[moved]) {
            const auto& v = mesh_.faces[f].v;
            if (v[0] == other || v[1] == other || v[2] == other) continue;
            Point before[3], after[3];
            for (int i = 0; i < 3; ++i) {
                before[i] = mesh_.points[v[i]];
                after[i] = v[i] == moved ? target : before[i];
            }
            const Point n = cross(before[1] - before[0], before[2] - before[0]);
            const Point m = cross(after[1] - after[0], after[2] - after[0]);
            if (dot(n, m) <= 0.2f * length(n) * length(m)) return true;
        }
        return false;
    }

    void collapse(const Entry& e) {
        // Link condition: exactly the two faces of the edge may share neighbours.
        ++tick_;
        for (const auto f : around_[e.a]) for (const auto i : mesh_.faces[f].v) mark_[i] = tick_;
        const uint32_t seen = tick_++;
        unsigned common = 0;
        for (const auto f : around_[e.b]) {
            for (const auto i : mesh_.faces[f].v) {
                if (i != e.a && i != e.b && mark_[i] == seen) {
                    ++common;
                    mark_[i] = tick_;
                }
            }
        }
        if (common != 2 || live_ <= 4 || flips(e.a, e.b, e.target) || flips(e.b, e.a, e.target)) return;

        for (const auto f : around_[e.b]) {
            auto& v = mesh_.faces[f].v;
            if (v[0] == e.a || v[1] == e.a || v[2] == e.a) {
                dead_[f] = 1;
                --live_;
                for (const auto i : v) {
                    if (i != e.b) std::erase(around_[i], f);
                }
            } else {
                std::replace(v.begin(), v.end(), e.b, e.a);
                around_[e.a].push_back(f);
            }
        }
        around_[e.b].clear();
        mesh_.points[e.a] = e.target;
        quadrics_[e.a] = quadrics_[e.a] + quadrics_[e.b];
        ++stamp_[e.a];
        ++stamp_[e.b];
        ++tick_;
        mark_[e.a] = tick_;
        for (const auto f : around_[e.a]) {
            for (const auto i : mesh_.faces[f].v) {
                if (mark_[i] != tick_) {
                    mark_[i] = tick_;
                    queue_.push(entry((std::min)(i, e.a), (std::max)(i, e.a)));
                }
            }
        }
    }

    Mesh mesh_;
    std::vector<Quadric> quadrics_;
    std::vector<std::vector<uint32_t>> around_;
    std::vector<uint32_t> stamp_, mark_;
    std::vector<uint8_t> dead_;
    std::priority_queue<Entry> queue_;
    size_t live_ = 0;
    uint32_t tick_ = 0;
};

struct Influence {
    std::array<uint16_t, 4> joint{};
    std::array<float, 4> weight{};
    float fur = 0, detail = 1;
};

// Joints that touch the point. The other limbs never pull on it, however close they are.
Influence influence(const Field& field, std::span<const uint16_t> all, Point p) {
    uint16_t region;
    field.value(p, all, &region);
    float nearest = (std::numeric_limits<float>::max)(), radius = 0;
    for (const auto i : all) {
        const auto& part = field.parts[i];
        if (part.region != 0 && part.region != region) continue;
        const float d = field.shapes[i].distance(p);
        if (d < nearest) {
            nearest = d;
            radius = (std::max)(part.radiusA, part.radiusB) * part.flatten;
        }
    }
    const float reach = radius * 0.6f + field.regions[region].blend;
    std::map<uint16_t, float> scores;
    float sum = 0, fur = 0, detail = 0;
    for (const auto i : all) {
        const auto& part = field.parts[i];
        if (part.region != 0 && part.region != region) continue;
        float w = (std::max)(0.f, 1 - (field.shapes[i].distance(p) - nearest) / reach);
        w *= w;
        scores[part.joint] += w;
        sum += w;
        fur += w * part.fur;
        detail += w * part.detail;
    }
    std::vector<std::pair<float, uint16_t>> order;
    for (const auto& [joint, score] : scores) order.emplace_back(-score, joint);
    std::sort(order.begin(), order.end());
    Influence out;
    float kept = 0;
    for (size_t i = 0; i < (std::min<size_t>)(4, order.size()); ++i) kept -= order[i].first;
    for (size_t i = 0; i < (std::min<size_t>)(4, order.size()); ++i) {
        out.weight[i] = -order[i].first / kept;
        out.joint[i] = out.weight[i] > 0 ? order[i].second : uint16_t(0);
    }
    out.fur = fur / sum;
    // Bending needs triangles too.
    out.detail = detail / sum * (1 + 0.6f * (1 - out.weight[0]));
    return out;
}

// A limb unrolled along its bones: u = metres along, v = angle times radius. Planes through the
// joints, halfway between both bones, divide the limb, so the inside of a bend never folds over.
// The round ends are flat charts of their own, otherwise a snout would be smeared across the width.
struct Unroll {
    struct Node {
        Point at, normal, front; // normal of the dividing plane, seam opposite of front
        float along, radius;
    };
    const Field& field;
    std::vector<std::vector<Node>> chains;
    std::vector<uint16_t> tips; // last part of each region

    explicit Unroll(const Field& f) : field(f), chains(f.regions.size()), tips(f.regions.size()) {
        std::vector<const SkinPart*> last(chains.size());
        for (uint16_t i = 0; i < f.parts.size(); ++i) {
            const auto& p = f.parts[i];
            if (p.muscle) continue;
            tips[p.region] = i;
            auto& chain = chains[p.region];
            if (chain.empty()) {
                chain.push_back({p.a, {}, {}, 0, p.radiusA});
            } else { // the parts need not touch: the joint is halfway
                chain.back().at = (chain.back().at + p.a) * 0.5f;
                chain.back().radius = (chain.back().radius + p.radiusA) * 0.5f;
            }
            chain.push_back({p.b, {}, {}, 0, p.radiusB});
        }
        for (size_t r = 0; r < chains.size(); ++r) {
            auto& c = chains[r];
            const Point wanted = field.regions[r].front;
            for (size_t i = 1; i < c.size();) { // a ball adds no length
                if (length(c[i].at - c[i - 1].at) < 1e-3f * c[i].radius) c.erase(c.begin() + i);
                else ++i;
            }
            if (c.size() == 1) {
                const Point axis = unit(cross(cross(wanted, Point{0.3f, 0.5f, 0.8f}), wanted));
                c.push_back({c[0].at + axis * (0.1f * c[0].radius), {}, {}, 0, c[0].radius});
            }
            for (size_t i = 0; i < c.size(); ++i) {
                const Point before = i ? unit(c[i].at - c[i - 1].at) : Point{};
                const Point after = i + 1 < c.size() ? unit(c[i + 1].at - c[i].at) : Point{};
                c[i].normal = unit(before + after);
                if (dot(c[i].normal, c[i].normal) < 0.5f) c[i].normal = before; // folded back on itself
                c[i].front = unit(wanted - c[i].normal * dot(wanted, c[i].normal));
                if (i) c[i].along = c[i - 1].along + length(c[i].at - c[i - 1].at);
            }
        }
    }

    struct Coordinates { float along, angle, radius; };
    Coordinates at(Point p, uint16_t region) const {
        const auto& c = chains[region];
        size_t best = 0;
        float bestScore = (std::numeric_limits<float>::max)();
        for (size_t i = 0; i + 1 < c.size(); ++i) {
            const Point axis = c[i + 1].at - c[i].at;
            const float t = std::clamp(dot(p - c[i].at, axis) / dot(axis, axis), 0.f, 1.f);
            const float past = (std::max)(i ? -dot(p - c[i].at, c[i].normal) : 0.f,
                                          i + 2 < c.size() ? dot(p - c[i + 1].at, c[i + 1].normal) : 0.f);
            const float score = length(p - c[i].at - axis * t) + 4 * (std::max)(0.f, past);
            if (score < bestScore) {
                bestScore = score;
                best = i;
            }
        }
        const Node &a = c[best], &b = c[best + 1];
        const float in = dot(p - a.at, a.normal), out = dot(b.at - p, b.normal);
        const float len = b.along - a.along;
        float s = in + out > 1e-6f * len ? std::clamp(in / (in + out), 0.f, 1.f) : 0.5f;
        float extra = 0;
        if (best == 0 && in < 0) extra = in;
        if (best + 2 == c.size() && out < 0) {
            extra = -out;
            s = 1;
        }
        const Point axis = unit(a.normal * (1 - s) + b.normal * s);
        Point front = a.front * (1 - s) + b.front * s;
        front = unit(front - axis * dot(front, axis));
        const Point d = p - a.at - (b.at - a.at) * s;
        return {a.along + s * len + extra, std::atan2(dot(d, cross(axis, front)), dot(d, front)),
                mix(a.radius, b.radius, s)};
    }

    const Node& cap(uint16_t region, unsigned end) const {
        return end == 1 ? chains[region].front() : chains[region].back();
    }

    // 0 = side, 1 = root end (trunk only), 2 = tip
    unsigned end(Point p, Point normal, uint16_t region) const {
        const Node &tip = cap(region, 2), &root = cap(region, 1);
        if (dot(p - tip.at, tip.normal) > 0 && dot(normal, tip.normal) > 0.65f) return 2;
        if (region == 0 && dot(p - root.at, root.normal) < 0 && dot(normal, root.normal) < -0.65f) return 1;
        return 0;
    }
};

struct Rect { float x0, y0, x1, y1, atX, atY; };

// Shelves, tallest first. Returns false when the charts do not fit the square.
bool shelve(std::vector<Rect*>& charts, float side, float gap) {
    float x = gap, y = gap, row = 0;
    for (auto* c : charts) {
        const float w = c->x1 - c->x0, h = c->y1 - c->y0;
        if (x + w + gap > side) {
            x = gap;
            y += row + gap;
            row = 0;
        }
        if (x + w + gap > side || y + h + gap > side) return false;
        c->atX = x;
        c->atY = y;
        x += w + gap;
        row = (std::max)(row, h);
    }
    return true;
}
} // namespace

bool creatureSkin(CreatureSource& dst, std::span<const SkinPart> given,
                  const SkinSettings& settings, std::string& error, SkinReport* report) {
    const auto fail = [&](const std::string& message) {
        error = "creatureSkin." + message;
        return false;
    };
    const auto& regions = settings.regions;
    if (regions.empty() || regions.size() > 64 || given.empty() || given.size() > 512) {
        return fail("regions: 1..64 regions and 1..512 parts are needed");
    }
    if (settings.material >= dst.materials.size()) return fail("material");
    for (const auto& r : regions) {
        if (!(r.blend > 0 && std::isfinite(r.blend)) || !(finite(r.front) && dot(r.front, r.front) > 0)) {
            return fail(r.name + ": blend or front");
        }
    }
    for (const auto n : settings.triangles) {
        if (n < 60 || n > 60000) return fail("triangles: 60..60000");
    }
    std::vector<SkinPart> parts(given.begin(), given.end());
    std::stable_sort(parts.begin(), parts.end(),
                     [](const auto& a, const auto& b) { return a.region < b.region; });
    Point low = parts.front().a, high = low;
    float thin = (std::numeric_limits<float>::max)();
    std::string thinName;
    std::vector<bool> used(regions.size());
    for (const auto& p : parts) {
        if (p.region >= regions.size()) return fail("part.region");
        const auto& name = regions[p.region].name;
        if (!p.muscle) used[p.region] = true;
        if (p.joint >= dst.joints.size()) return fail(name + ": joint");
        if (!finite(p.a) || !finite(p.b) || !finite(p.flat) || !(dot(p.flat, p.flat) > 0) ||
            !(p.radiusA > 0 && p.radiusB > 0 && std::isfinite(p.radiusA + p.radiusB)) ||
            !(p.flatten >= 0.1f && p.flatten <= 1) || !(p.fur >= 0 && std::isfinite(p.fur)) ||
            !(p.detail >= 0.25f && p.detail <= 8)) {
            return fail(name + ": radius, flatten, fur or detail");
        }
        const Point axis = unit(p.b - p.a), front = unit(regions[p.region].front);
        if (!p.muscle && std::abs(dot(axis, front)) > 0.985f) return fail(name + ": front runs along the limb");
        const float r = (std::max)(p.radiusA, p.radiusB) + regions[p.region].blend;
        for (const Point q : {p.a, p.b}) {
            low = {(std::min)(low.x, q.x - r), (std::min)(low.y, q.y - r), (std::min)(low.z, q.z - r)};
            high = {(std::max)(high.x, q.x + r), (std::max)(high.y, q.y + r), (std::max)(high.z, q.z + r)};
        }
        const float t = (std::min)(p.radiusA, p.radiusB) * p.flatten;
        if (t < thin) {
            thin = t;
            thinName = name;
        }
    }
    for (size_t i = 0; i < used.size(); ++i) {
        if (!used[i]) return fail(regions[i].name + ": no parts");
    }

    const Point span = high - low;
    const Field field(parts, regions);
    std::vector<uint16_t> all(parts.size());
    std::iota(all.begin(), all.end(), uint16_t(0));
    Mesh fine;
    Grid grid;
    int handles = -1;
    for (const float scale : {settings.draft ? 1.9f : 1.1f, 1.1f}) { // a draft may miss an ear: retry
        grid.cell = (std::min)(thin * scale, (std::max)({span.x, span.y, span.z}) / 90);
        grid.low = low - Point{1, 1, 1} * (2 * grid.cell);
        double samples = 1;
        const float edge[] = {span.x, span.y, span.z};
        for (int i = 0; i < 3; ++i) {
            const double blocks = std::ceil((edge[i] / grid.cell + 4) / kBlock);
            samples *= blocks * kBlock + 1;
            grid.size[i] = blocks < 4096 ? int(blocks) * kBlock + 1 : 0;
        }
        if (samples > double(kMaxSamples)) {
            return fail(thinName + ": too thin for a body this size, make it a separate piece");
        }
        fine = extract(field, grid);
        uint32_t stray;
        handles = topology(fine, stray);
        if (handles == 0 || (handles > 0 && !settings.draft)) break;
        if (handles < 0 && scale == 1.1f) {
            uint16_t region = 0;
            if (!fine.points.empty()) field.value(fine.points[stray], all, &region);
            return fail(regions[region].name + ": not attached to the trunk");
        }
    }
    const auto fineCount = unsigned(fine.faces.size());

    std::vector<float> detail(fine.points.size());
    parallel(fine.points.size(), [&](size_t i) {
        auto& p = fine.points[i];
        const Point g = field.gradient(p, all, grid.cell * 0.1f);
        const float slope2 = dot(g, g);
        if (slope2 > 0.04f) { // onto the surface, never further than a quarter cell
            const float move = std::clamp(field.value(p, all) / std::sqrt(slope2),
                                          -0.25f * grid.cell, 0.25f * grid.cell);
            p = p - unit(g) * move;
        }
        detail[i] = influence(field, all, p).detail;
    });

    std::array<Mesh, 3> meshes;
    std::array<size_t, 3> order{0, 1, 2};
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return settings.triangles[a] > settings.triangles[b];
    });
    const Unroll unroll(field);
    Reducer reducer(std::move(fine), detail);
    for (const auto level : order) {
        reducer.reduce(settings.triangles[level]);
        Mesh& mesh = meshes[level] = reducer.result();
        const auto name = "levels[" + std::to_string(level) + "]: ";
        if (mesh.faces.size() > settings.triangles[level]) return fail(name + "too few triangles for this shape");
        uint32_t stray;
        if (topology(mesh, stray) != handles) return fail(name + "surface broke");
        for (uint16_t r = 0; r < regions.size(); ++r) { // no limb may quietly vanish or shrink
            const auto& tip = parts[unroll.tips[r]];
            const Point axis = unroll.cap(r, 2).normal;
            const float size = tip.radiusB;
            float reach = -(std::numeric_limits<float>::max)();
            for (const Point p : mesh.points) {
                const Point d = p - tip.b;
                if (dot(d, d) < 9 * size * size) reach = (std::max)(reach, dot(d, axis));
            }
            if (reach < size * tip.flatten * 0.3f) return fail(name + regions[r].name + " lost its tip, raise triangles");
        }
    }

    struct Corner { uint32_t point, chart; float u, v; };
    std::array<std::vector<Corner>, 3> corners;
    std::array<std::vector<Point>, 3> normals;
    constexpr float big = (std::numeric_limits<float>::max)();
    std::vector<Rect> charts(regions.size() * 3, Rect{big, big, -big, -big, 0, 0});
    for (size_t level = 0; level < 3; ++level) {
        const Mesh& mesh = meshes[level];
        normals[level].reserve(mesh.points.size());
        std::vector<Point> faceSum(mesh.points.size());
        for (const auto& f : mesh.faces) {
            const Point n = cross(mesh.points[f.v[1]] - mesh.points[f.v[0]],
                                  mesh.points[f.v[2]] - mesh.points[f.v[0]]);
            for (const auto i : f.v) faceSum[i] = faceSum[i] + n;
        }
        for (size_t i = 0; i < mesh.points.size(); ++i) {
            // The smooth shape's normal, unless the coarse surface has moved away from it.
            const Point n = unit(field.gradient(mesh.points[i], all, grid.cell * 0.5f)), own = unit(faceSum[i]);
            normals[level].push_back(dot(n, own) > 0.3f ? n : own);
        }
        for (const auto& f : mesh.faces) {
            const Point p[3] = {mesh.points[f.v[0]], mesh.points[f.v[1]], mesh.points[f.v[2]]};
            const Point centre = (p[0] + p[1] + p[2]) * (1.f / 3);
            const Point normal = unit(cross(p[1] - p[0], p[2] - p[0]));
            uint16_t region;
            field.value(centre, all, &region);
            const unsigned end = unroll.end(centre, normal, region);
            const uint32_t chart = region * 3u + end;
            Rect& box = charts[chart];
            const float middle = unroll.at(centre, region).angle;
            const auto& cap = unroll.cap(region, end);
            const Point side = cross(cap.normal, cap.front);
            for (int i = 0; i < 3; ++i) {
                float u, v;
                if (end) {
                    u = dot(p[i], side);
                    v = dot(p[i], cap.front);
                } else {
                    const auto c = unroll.at(p[i], region);
                    float turn = c.angle - middle;
                    turn -= 2 * kPi * std::round(turn / (2 * kPi));
                    u = c.along;
                    v = (middle + turn) * c.radius;
                }
                box.x0 = (std::min)(box.x0, u);
                box.y0 = (std::min)(box.y0, v);
                box.x1 = (std::max)(box.x1, u);
                box.y1 = (std::max)(box.y1, v);
                corners[level].push_back({f.v[i], chart, u, v});
            }
        }
    }
    std::vector<Rect*> packed;
    double area = 0;
    for (auto& c : charts) {
        if (c.x1 < c.x0) continue;
        packed.push_back(&c);
        area += double(c.x1 - c.x0) * (c.y1 - c.y0);
    }
    std::stable_sort(packed.begin(), packed.end(), [](const Rect* a, const Rect* b) {
        return a->y1 - a->y0 > b->y1 - b->y0;
    });
    float edgeM = float(std::sqrt(area));
    while (!shelve(packed, edgeM, edgeM / 128)) edgeM *= 1.02f;

    for (size_t level = 0; level < 3; ++level) {
        Level& target = dst.levels[level];
        const Mesh& mesh = meshes[level];
        std::vector<Influence> skins;
        skins.reserve(mesh.points.size());
        for (const Point p : mesh.points) skins.push_back(influence(field, all, p));
        std::map<std::tuple<uint32_t, uint32_t, float, float>, uint32_t> shared;
        std::array<uint32_t, 3> face{};
        for (size_t i = 0; i < corners[level].size(); ++i) {
            const auto& c = corners[level][i];
            const Rect& box = charts[c.chart];
            const float u = (c.u - box.x0 + box.atX) / edgeM, v = (c.v - box.y0 + box.atY) / edgeM;
            const auto [it, fresh] = shared.try_emplace({c.point, c.chart, u, v}, 0u);
            if (fresh) {
                const auto& s = skins[c.point];
                it->second = vertex(target, mesh.points[c.point], normals[level][c.point], u, v, 0);
                auto& out = target.vertices.back();
                std::copy(s.joint.begin(), s.joint.end(), out.joint);
                std::copy(s.weight.begin(), s.weight.end(), out.weight);
                out.furMetres = s.fur;
            }
            face[i % 3] = it->second;
            if (i % 3 == 2) triangle(target, settings.material, face[0], face[1], face[2]);
        }
    }
    if (report) *report = {grid.cell, edgeM, fineCount, handles};
    error.clear();
    return true;
}

bool paintSkin(CreatureSource& dst, uint32_t material, unsigned size,
               const std::function<Paint(const SkinSample&)>& colour, std::string& error) {
    if (material >= dst.materials.size() || size < 16 || size > 4096 || !colour) {
        error = "paintSkin.settings";
        return false;
    }
    Image image{size, size, std::vector<uint8_t>(size_t(size) * size * 4)};
    std::vector<uint8_t> filled(size_t(size) * size);
    const Level& level = dst.levels[0];
    for (const auto& slice : level.slices) {
        if (slice.material != material) continue;
        for (uint32_t at = slice.first; at < slice.first + slice.count; at += 3) {
            const SkinVertex* v[3];
            float x[3], y[3];
            for (int i = 0; i < 3; ++i) {
                v[i] = &level.vertices[level.indices[at + i]];
                x[i] = v[i]->uv[0] * size - 0.5f;
                y[i] = v[i]->uv[1] * size - 0.5f;
            }
            const float area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
            if (area == 0) continue;
            const int top = int(size) - 1;
            const int x0 = std::clamp(int(std::floor((std::min)({x[0], x[1], x[2]}))), 0, top);
            const int x1 = std::clamp(int(std::ceil((std::max)({x[0], x[1], x[2]}))), 0, top);
            const int y0 = std::clamp(int(std::floor((std::min)({y[0], y[1], y[2]}))), 0, top);
            const int y1 = std::clamp(int(std::ceil((std::max)({y[0], y[1], y[2]}))), 0, top);
            for (int py = y0; py <= y1; ++py)
            for (int px = x0; px <= x1; ++px) {
                float w[3];
                w[0] = ((x[1] - px) * (y[2] - py) - (x[2] - px) * (y[1] - py)) / area;
                w[1] = ((x[2] - px) * (y[0] - py) - (x[0] - px) * (y[2] - py)) / area;
                w[2] = 1 - w[0] - w[1];
                if ((std::min)({w[0], w[1], w[2]}) < -1e-4f) continue;
                SkinSample s{{}, {}, v[0]->joint[0], 0};
                float strongest = 0;
                for (int i = 0; i < 3; ++i) {
                    s.position = s.position + Point{v[i]->position[0], v[i]->position[1], v[i]->position[2]} * w[i];
                    s.normal = s.normal + Point{v[i]->normal[0], v[i]->normal[1], v[i]->normal[2]} * w[i];
                    s.fur += v[i]->furMetres * w[i];
                    if (w[i] * v[i]->weight[0] > strongest) {
                        strongest = w[i] * v[i]->weight[0];
                        s.joint = v[i]->joint[0];
                    }
                }
                s.normal = unit(s.normal);
                const Paint c = colour(s);
                const size_t texel = size_t(py) * size + px;
                const float channels[4] = {c.r, c.g, c.b, c.a};
                for (int k = 0; k < 4; ++k) {
                    image.rgba[texel * 4 + k] = uint8_t(std::lround(std::clamp(channels[k], 0.f, 1.f) * 255));
                }
                filled[texel] = 1;
            }
        }
    }
    if (std::find(filled.begin(), filled.end(), uint8_t(1)) == filled.end()) {
        error = "paintSkin.material: no triangles";
        return false;
    }
    // Grow the colours over the empty texels, so smaller mips never show the background.
    std::vector<uint32_t> front, next;
    for (uint32_t i = 0; i < filled.size(); ++i) if (filled[i]) front.push_back(i);
    while (!front.empty()) {
        next.clear();
        for (const auto i : front) {
            const uint32_t x = i % size, y = i / size;
            const auto spread = [&](uint32_t to) {
                if (filled[to]) return;
                filled[to] = 1;
                std::copy_n(&image.rgba[size_t(i) * 4], 4, &image.rgba[size_t(to) * 4]);
                next.push_back(to);
            };
            if (x) spread(i - 1);
            if (x + 1 < size) spread(i + 1);
            if (y) spread(i - size);
            if (y + 1 < size) spread(i + size);
        }
        front.swap(next);
    }
    dst.materials[material].image = int32_t(dst.images.size());
    dst.images.push_back(std::move(image));
    error.clear();
    return true;
}
} // namespace Fauna::Authoring::Kit
