#include "WearInternal.h"

#include <atomic>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace Wear {
namespace {

constexpr float kPi = 3.14159265f;

// exposed colour, own, brighten, rough, metal | edges scratches rust dirt dust stains | chips dents
const Preset kPresets[] = {
    {"painted_metal", {0.38f, 0.37f, 0.36f}, 0.0f, 1.0f, 0.42f, 1.0f, 1.0f, 0.8f, 0.9f, 0.8f, 0.6f, 0.6f, 0.0f, 1.0f},
    {"bare_metal", {0.70f, 0.69f, 0.67f}, 0.6f, 1.25f, 0.24f, 1.0f, 0.7f, 1.0f, 0.7f, 0.7f, 0.4f, 0.7f, 0.12f, 0.45f},
    {"brass", {0.80f, 0.58f, 0.28f}, 0.85f, 1.25f, 0.28f, 1.0f, 0.7f, 0.9f, 0.55f, 0.8f, 0.5f, 0.6f, 0.05f, 0.6f, true},
    {"wood", {0.46f, 0.31f, 0.18f}, 0.55f, 1.35f, 0.82f, 0.0f, 1.0f, 0.7f, 0.0f, 0.9f, 0.7f, 1.0f, 1.0f, 0.3f},
    {"stone", {0.52f, 0.50f, 0.46f}, 0.7f, 1.35f, 0.92f, 0.0f, 0.8f, 0.2f, 0.0f, 1.0f, 0.7f, 1.0f, 1.0f, 0.0f},
    {"plastic", {0.80f, 0.80f, 0.78f}, 0.7f, 1.25f, 0.70f, 0.0f, 0.6f, 1.0f, 0.0f, 0.8f, 0.9f, 0.5f, 0.15f, 0.25f},
    {"ceramic", {0.72f, 0.68f, 0.62f}, 0.0f, 1.0f, 0.85f, 0.0f, 0.55f, 0.35f, 0.0f, 0.8f, 0.9f, 0.5f, 0.7f, 0.0f},
    {"leather", {0.42f, 0.29f, 0.18f}, 0.35f, 1.3f, 0.78f, 0.0f, 1.0f, 0.6f, 0.0f, 0.7f, 0.6f, 0.9f, 0.0f, 0.5f},
    {"fabric", {0.60f, 0.57f, 0.52f}, 0.7f, 1.3f, 0.97f, 0.0f, 0.7f, 0.0f, 0.0f, 0.8f, 0.7f, 1.0f, 0.0f, 0.0f},
    {"glass", {0.8f, 0.8f, 0.8f}, 1.0f, 1.0f, 0.3f, 0.0f, 0.0f, 0.0f, 0.0f, 0.6f, 0.8f, 0.0f, 0.0f, 0.0f},
};

uint32_t hash(int x, int y, int z, uint32_t seed) {
    uint32_t h = uint32_t(x) * 0x8da6b343u ^ uint32_t(y) * 0xd8163841u ^ uint32_t(z) * 0xcb1ab31fu ^ seed * 0x9E3779B1u;
    h ^= h >> 15, h *= 0x85ebca6bu, h ^= h >> 13, h *= 0xc2b2ae35u;
    return h ^ h >> 16;
}

float srgb(float x) { return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1 / 2.4f) - 0.055f; }
uint8_t byte(float x) { return uint8_t(std::clamp(x, 0.0f, 1.0f) * 255 + 0.5f); }

// Things with a position and a size, found by the place they reach. Lists are stored back to back.
class Grid {
public:
    Grid(float cell) : cell(cell) {}
    void add(uint32_t item, V3 a, V3 b, float reach) {
        const V3 d = b - a;
        const int steps = std::max(1, int(std::ceil(length(d) / (cell * 0.5f))));
        std::vector<uint64_t> keys;
        for (int s = 0; s <= steps; ++s) {
            const V3 p = a + d * (float(s) / steps);
            const int lo[3] = {index(p.x - reach), index(p.y - reach), index(p.z - reach)};
            const int hi[3] = {index(p.x + reach), index(p.y + reach), index(p.z + reach)};
            for (int x = lo[0]; x <= hi[0]; ++x)
                for (int y = lo[1]; y <= hi[1]; ++y)
                    for (int z = lo[2]; z <= hi[2]; ++z) keys.push_back(key(x, y, z));
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (uint64_t k : keys) cells[k].push_back(item);
    }
    const std::vector<uint32_t>* around(V3 p) const {
        const auto it = cells.find(key(index(p.x), index(p.y), index(p.z)));
        return it == cells.end() ? nullptr : &it->second;
    }

private:
    int index(float x) const { return int(std::floor(x / cell)); }
    static uint64_t key(int x, int y, int z) { return uint64_t(x & 0x1FFFFF) << 42 | uint64_t(y & 0x1FFFFF) << 21 | uint64_t(z & 0x1FFFFF); }
    float cell;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
};

struct Scratch {
    V3 a, b, normal;
    float width, strength;
};

struct Texel {
    V3 p, n;
    uint32_t face = UINT32_MAX;
    float fresh = 0;
};

} // namespace

float noise(V3 p, uint32_t seed) {
    const int x = int(std::floor(p.x)), y = int(std::floor(p.y)), z = int(std::floor(p.z));
    float f[3] = {p.x - x, p.y - y, p.z - z};
    for (float& t : f) t = t * t * (3 - 2 * t);
    float sum = 0;
    for (int k = 0; k < 8; ++k) {
        const int i = k & 1, j = k >> 1 & 1, l = k >> 2;
        sum += float(hash(x + i, y + j, z + l, seed) & 0xFFFFFF) / 16777215.0f * (i ? f[0] : 1 - f[0]) * (j ? f[1] : 1 - f[1]) * (l ? f[2] : 1 - f[2]);
    }
    return sum;
}

float fractal(V3 p, uint32_t seed, int octaves) {
    float sum = 0, weight = 1, total = 0;
    for (int o = 0; o < octaves; ++o) {
        sum += noise(p, seed + uint32_t(o) * 101) * weight;
        total += weight;
        weight *= 0.55f;
        p = p * 2.03f + V3{7.1f, 3.7f, 5.3f};
    }
    // Averaged noise gathers around one half; stretching it back keeps thresholds meaningful.
    return std::clamp(0.5f + (sum / total - 0.5f) * 1.7f, 0.0f, 1.0f);
}

void parallel(int count, const std::function<void(int)>& work) {
    std::atomic<int> next{0};
    const auto run = [&] {
        for (int i; (i = next.fetch_add(1)) < count;) work(i);
    };
    std::vector<std::thread> threads;
    const int extra = std::min(count, int(std::max(1u, std::thread::hardware_concurrency()))) - 1;
    for (int i = 0; i < extra; ++i) threads.emplace_back(run);
    run();
    for (std::thread& t : threads) t.join();
}

const std::vector<std::string>& presets() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> n;
        for (const Preset& p : kPresets) n.push_back(p.name);
        return n;
    }();
    return names;
}
bool knownPreset(const std::string& name) {
    return name == "auto" || std::find(presets().begin(), presets().end(), name) != presets().end();
}
const Preset& presetByName(const std::string& name) {
    for (const Preset& p : kPresets)
        if (name == p.name) return p;
    return kPresets[0];
}

std::string presetFor(const Look& look) {
    if (look.transmission > 0.5f) return "glass";
    if (look.metallic > 0.5f) return look.color[0] > look.color[2] * 1.7f && look.color[1] > look.color[2] * 1.15f ? "brass" : "bare_metal"; // copper, brass, gold
    std::string name = look.name;
    for (char& c : name) c = char(c >= 'A' && c <= 'Z' ? c + 32 : c);
    const std::pair<const char*, const char*> words[] = {
        {"wood", "wood"}, {"plank", "wood"}, {"ahsap", "wood"}, {"stone", "stone"}, {"rock", "stone"}, {"brick", "stone"},
        {"concrete", "stone"}, {"beton", "stone"}, {"leather", "leather"}, {"deri", "leather"}, {"plastic", "plastic"}, {"plastik", "plastic"},
        {"ceramic", "ceramic"}, {"seramik", "ceramic"}, {"porcelain", "ceramic"}, {"glaze", "ceramic"}, {"fabric", "fabric"}, {"cloth", "fabric"}, {"kumas", "fabric"}};
    for (const auto& [word, preset] : words)
        if (name.find(word) != std::string::npos) return preset;
    const auto [r, g, b] = look.color;
    const float high = std::max({r, g, b}), low = std::min({r, g, b});
    const float colour = high > 0 ? (high - low) / high : 0;
    if (r > g && g > b && colour > 0.3f && g > r * 0.35f) return "wood"; // browns
    for (const char* word : {"chair", "sofa", "couch", "pillow", "cushion", "curtain", "carpet", "koltuk"})
        if (look.textured && name.find(word) != std::string::npos) return "fabric";
    if (look.roughness >= 0.7f) return colour < 0.12f || r >= b ? "stone" : "fabric";
    if (look.roughness < 0.3f) return "ceramic";
    return look.textured ? "plastic" : "painted_metal"; // a texture says nothing of metal below; rust would be a guess
}

double materialArea(const Mesh& m, uint16_t material) {
    double area = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        if (m.materials[m.indices[t]] != material) continue;
        const V3 p = at(m.positions, m.indices[t]);
        area += length(cross(at(m.positions, m.indices[t + 1]) - p, at(m.positions, m.indices[t + 2]) - p)) * 0.5;
    }
    return area;
}

bool uvsUsable(const Mesh& m, uint16_t material) {
    constexpr int N = 512;
    std::vector<uint8_t> hits(size_t(N) * N, 0);
    size_t covered = 0, twice = 0;
    double whole = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        if (m.materials[m.indices[t]] != material) continue;
        float x[3], y[3];
        for (int k = 0; k < 3; ++k) {
            const float u = m.uvs[2 * size_t(m.indices[t + k])], v = m.uvs[2 * size_t(m.indices[t + k]) + 1];
            if (!(u > -1e-4f && u < 1.0001f && v > -1e-4f && v < 1.0001f)) return false;
            x[k] = u * N, y[k] = v * N;
        }
        const float area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        whole += std::fabs(area);
        if (area == 0) continue;
        const int x0 = std::max(0, int(std::min({x[0], x[1], x[2]}))), x1 = std::min(N - 1, int(std::max({x[0], x[1], x[2]})));
        const int y0 = std::max(0, int(std::min({y[0], y[1], y[2]}))), y1 = std::min(N - 1, int(std::max({y[0], y[1], y[2]})));
        for (int j = y0; j <= y1; ++j)
            for (int i = x0; i <= x1; ++i) {
                const float px = i + 0.5f, py = j + 0.5f;
                bool in = true;
                for (int k = 0; k < 3 && in; ++k) {
                    const int n = (k + 1) % 3;
                    in = ((x[n] - x[k]) * (py - y[k]) - (y[n] - y[k]) * (px - x[k])) / area > 1e-4f;
                }
                if (!in) continue;
                uint8_t& h = hits[size_t(j) * N + i];
                covered += h == 0, twice += h == 1;
                h = uint8_t(std::min(2, h + 1));
            }
    }
    return whole > 1 && twice <= covered / 200;
}

RayTree::RayTree(const Mesh& m) {
    const uint32_t n = uint32_t(m.indices.size() / 3);
    std::vector<V3> centres(n), raw(size_t(n) * 3);
    order.resize(n);
    for (uint32_t t = 0; t < n; ++t) {
        for (int k = 0; k < 3; ++k) raw[size_t(t) * 3 + k] = at(m.positions, m.indices[size_t(t) * 3 + k]);
        centres[t] = (raw[size_t(t) * 3] + raw[size_t(t) * 3 + 1] + raw[size_t(t) * 3 + 2]) * (1 / 3.0f);
        order[t] = t;
    }
    if (n == 0) return;
    corner = raw;
    nodes.reserve(size_t(n) * 2);
    nodes.push_back({});
    build(0, 0, n, centres);
    std::vector<V3> sorted(raw.size());
    for (uint32_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) sorted[size_t(i) * 3 + k] = raw[size_t(order[i]) * 3 + k];
    corner = std::move(sorted);
}

void RayTree::build(uint32_t node, uint32_t first, uint32_t count, std::vector<V3>& centres) {
    V3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY}, cl = lo, ch = hi;
    const auto grow = [](V3& a, V3& b, V3 p) {
        a = {std::min(a.x, p.x), std::min(a.y, p.y), std::min(a.z, p.z)};
        b = {std::max(b.x, p.x), std::max(b.y, p.y), std::max(b.z, p.z)};
    };
    for (uint32_t i = first; i < first + count; ++i) {
        for (int k = 0; k < 3; ++k) grow(lo, hi, corner[size_t(order[i]) * 3 + k]);
        grow(cl, ch, centres[order[i]]);
    }
    nodes[node] = {lo, hi, first, count};
    if (count <= 4) return;
    const V3 d = ch - cl;
    const int axis = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2;
    const uint32_t half = count / 2;
    std::nth_element(order.begin() + first, order.begin() + first + half, order.begin() + first + count,
                     [&](uint32_t a, uint32_t b) { return centres[a][axis] != centres[b][axis] ? centres[a][axis] < centres[b][axis] : a < b; });
    const uint32_t child = uint32_t(nodes.size());
    nodes.push_back({});
    nodes.push_back({});
    nodes[node].first = child;
    nodes[node].count = 0;
    build(child, first, half, centres);
    build(child + 1, first + half, count - half, centres);
}

float RayTree::cast(V3 o, V3 dir, float limit, bool any) const {
    if (nodes.empty()) return limit;
    const V3 inv{1 / (dir.x != 0 ? dir.x : 1e-30f), 1 / (dir.y != 0 ? dir.y : 1e-30f), 1 / (dir.z != 0 ? dir.z : 1e-30f)};
    uint32_t stack[64];
    int top = 0;
    stack[top++] = 0;
    float best = limit;
    while (top) {
        const Node& n = nodes[stack[--top]];
        const float x0 = (n.lo.x - o.x) * inv.x, x1 = (n.hi.x - o.x) * inv.x;
        const float y0 = (n.lo.y - o.y) * inv.y, y1 = (n.hi.y - o.y) * inv.y;
        const float z0 = (n.lo.z - o.z) * inv.z, z1 = (n.hi.z - o.z) * inv.z;
        const float enter = std::max({std::min(x0, x1), std::min(y0, y1), std::min(z0, z1), 0.0f});
        const float leave = std::min({std::max(x0, x1), std::max(y0, y1), std::max(z0, z1), best});
        if (enter > leave * 1.00001f) continue;
        if (n.count == 0) {
            if (top < 62) stack[top++] = n.first, stack[top++] = n.first + 1;
            continue;
        }
        for (uint32_t i = n.first; i < n.first + n.count; ++i) {
            const V3 a = corner[size_t(i) * 3], e1 = corner[size_t(i) * 3 + 1] - a, e2 = corner[size_t(i) * 3 + 2] - a;
            const V3 p = cross(dir, e2);
            const float det = dot(e1, p);
            if (det == 0) continue;
            const V3 s = o - a;
            const float u = dot(s, p) / det;
            if (u < 0 || u > 1) continue;
            const V3 q = cross(s, e1);
            const float v = dot(dir, q) / det;
            if (v < 0 || u + v > 1) continue;
            const float t = dot(e2, q) / det;
            if (t > 0 && t < best) {
                best = t;
                if (any) return best;
            }
        }
    }
    return best;
}

void RayTree::pack(Rays& out) const {
    const auto bits = [](uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; };
    out.nodes.clear();
    out.triangles.clear();
    out.nodes.reserve(nodes.size() * 8);
    out.triangles.reserve(corner.size() * 4);
    for (const Node& n : nodes) out.nodes.insert(out.nodes.end(), {n.lo.x, n.lo.y, n.lo.z, bits(n.first), n.hi.x, n.hi.y, n.hi.z, bits(n.count)});
    for (size_t i = 0; i + 2 < corner.size(); i += 3)
        for (const V3 v : {corner[i], corner[i + 1] - corner[i], corner[i + 2] - corner[i]}) out.triangles.insert(out.triangles.end(), {v.x, v.y, v.z, 0});
}

struct Painter::Data {
    const Mesh& mesh;
    const std::vector<uint8_t>& fresh;
    Settings set;
    Bounds box;
    float reach, shade; // width of worn borders; how far crevices are felt
    std::vector<Edge> edges;
    RayTree tree;
    Grid edgeGrid;

    Data(const Mesh& m, const std::vector<uint8_t>& f, const Settings& s)
        : mesh(m), fresh(f), set(s), box(bounds(m)),
          reach(std::max(1e-6f, 0.010f * std::pow(std::max(box.diagonal, 1e-4f), 0.8f) * s.size)), shade(box.diagonal * 0.12f),
          edges(findEdges(m, 0.02f)), tree(m), edgeGrid(reach) {
        limitReach();
        for (uint32_t i = 0; i < edges.size(); ++i) edgeGrid.add(i, edges[i].a, edges[i].b, reach);
    }

    // The border of an outside corner is no wider than the step it belongs to: a board with 14 mm
    // grooves wears along the grooves, not all over. The step ends at an inside corner that runs
    // alongside and shares a face. Corners without one keep the full width and stay in one piece.
    void limitReach() {
        Grid insideGrid(reach);
        bool any = false;
        for (Edge& e : edges) e.reach = reach;
        for (uint32_t i = 0; i < edges.size(); ++i)
            if (edges[i].angle < 0) insideGrid.add(i, edges[i].a, edges[i].b, reach), any = true;
        if (!any) return;

        const auto widthAt = [&](const Edge& e, V3 along, V3 p) {
            const auto* list = insideGrid.around(p);
            if (!list) return reach;
            float bend = 0, nearest = reach;
            for (uint32_t i : *list) {
                const Edge& other = edges[i];
                const V3 d = other.b - other.a, o = other.a - p;
                const float a = dot(d, d);
                if (a <= 0 || std::fabs(dot(d, along)) < 0.85f * std::sqrt(a)) continue;
                const float b = dot(o, d), k = b * b - a * (dot(o, o) - reach * reach);
                if (k <= 0) continue;
                const float root = std::sqrt(k), t0 = std::max(0.0f, (-b - root) / a), t1 = std::min(1.0f, (-b + root) / a);
                if (t1 <= t0) continue;
                const V3 to = o + d * std::clamp(-b / a, t0, t1);
                const float distance = length(to);
                bool shared = false;
                for (const V3 n : {e.n0, e.n1})
                    for (const V3 m : {other.n0, other.n1}) shared |= dot(n, m) > 0.5f && std::fabs(dot(to, n)) < 0.75f * distance;
                if (!shared) continue;
                // Measured like bend(), so one long corner and many short pieces weigh the same,
                // and the small creases of a dent do not count.
                bend += -other.angle * (t1 - t0) * std::sqrt(a) / (2 * reach) / (kPi / 2);
                nearest = std::min(nearest, distance);
            }
            const float t = std::clamp((bend - 0.15f) / 0.25f, 0.0f, 1.0f);
            return std::max(reach * 0.05f, reach + (nearest - reach) * t * t * (3 - 2 * t));
        };
        std::vector<Edge> out;
        out.reserve(edges.size());
        for (const Edge& e : edges) {
            const V3 d = e.b - e.a;
            const float size = length(d);
            if (e.angle <= 0 || size <= 0) {
                out.push_back(e);
                continue;
            }
            const int pieces = std::clamp(int(std::ceil(size / reach)), 1, 256);
            std::vector<float> width(pieces);
            bool limited = false;
            for (int i = 0; i < pieces; ++i) {
                width[i] = widthAt(e, d * (1 / size), e.a + d * ((i + 0.5f) / pieces));
                limited |= width[i] < reach;
            }
            if (!limited) {
                out.push_back(e);
                continue;
            }
            for (int i = 0, end; i < pieces; i = end) {
                for (end = i + 1; end < pieces && std::fabs(width[end] - width[i]) < reach * 0.01f;) ++end;
                Edge piece = e;
                piece.a = e.a + d * (float(i) / pieces);
                piece.b = e.a + d * (float(end) / pieces);
                piece.reach = width[i];
                out.push_back(piece);
            }
        }
        edges = std::move(out);
    }

    // How much the surface bends within `reach`: the angle of every edge inside that ball times its
    // length there. It does not change when an edge is divided, so coarse boxes and dense meshes
    // give the same border. A straight 90 degree edge gives 1 on the edge and 0 at `reach`.
    void bend(V3 p, V3 n, float& out, float& in) const {
        out = in = 0;
        const auto* list = edgeGrid.around(p);
        if (!list) return;
        for (uint32_t i : *list) {
            const Edge& e = edges[i];
            if (std::max(dot(e.n0, n), dot(e.n1, n)) < 0.1f) continue; // the far side of a thin wall
            const V3 d = e.b - e.a, o = e.a - p;
            const float a = dot(d, d), b = dot(o, d), c = dot(o, o) - e.reach * e.reach, k = b * b - a * c;
            if (a <= 0 || k <= 0) continue;
            const float root = std::sqrt(k), t0 = std::max(0.0f, (-b - root) / a), t1 = std::min(1.0f, (-b + root) / a);
            if (t1 <= t0) continue;
            const float value = e.angle * (t1 - t0) * std::sqrt(a) / (2 * e.reach) / (kPi / 2);
            (value > 0 ? out : in) += std::fabs(value);
        }
    }

    // Share of the sky that is free nearby: 1 in the open, 0 in a deep gap.
    static float turnOf(uint32_t salt) { return float(salt & 0xFFFF) / 65536.0f; }
    float lift() const { return box.diagonal * 2e-5f; }
    float open(V3 p, V3 n, float turn) const {
        constexpr int kRays = 16;
        V3 a, b;
        frame(n, a, b);
        float sum = 0;
        for (int i = 0; i < kRays; ++i) {
            const float r2 = (i + 0.5f) / kRays, spin = i * 0.6180340f + turn, phi = 2 * kPi * (spin - std::floor(spin)), r = std::sqrt(r2);
            const V3 dir = a * (r * std::cos(phi)) + b * (r * std::sin(phi)) + n * std::sqrt(1 - r2);
            sum += tree.cast(p + n * lift(), dir, shade) / shade;
        }
        return sum / kRays;
    }
};

Painter::Painter(const Mesh& mesh, const std::vector<uint8_t>& fresh, const Settings& settings) : d(std::make_unique<Data>(mesh, fresh, settings)) {}
Painter::~Painter() = default;
float Painter::detail() const { return d->reach; }

Painter::Probe Painter::probe(const std::array<float, 3>& p, const std::array<float, 3>& n) const {
    Probe out{};
    const V3 point{p[0], p[1], p[2]}, normal{n[0], n[1], n[2]};
    d->bend(point, normal, out.edge, out.crevice);
    out.open = d->open(point, normal, Data::turnOf(1));
    return out;
}

struct Painter::Canvas {
    Look look;
    int size = 0;
    float step = 0; // metres per texel
    std::vector<Texel> texels;
    std::vector<uint32_t> faces;
    Rays rays;
    std::vector<uint32_t> rayOf; // the point in `rays` that speaks for a texel
};

namespace {

struct Levels {
    float edges, scratches, rust, dirt, dust, stains;
    Levels(const Preset& p, const Settings& s) {
        const auto level = [&](float weight, float user) { return std::clamp(weight * user * s.amount, 0.0f, 1.0f); };
        edges = level(p.edges, s.edges), scratches = level(p.scratches, s.scratches), rust = level(p.rust, s.rust);
        dirt = level(p.dirt, s.dirt), dust = level(p.dust, s.dust), stains = level(p.stains, s.stains);
    }
    bool wantsSky() const { return dirt > 0 || dust > 0 || rust > 0; }
};

const Preset& presetOf(const Settings& set, const Look& look) { return presetByName(set.preset == "auto" ? presetFor(look) : set.preset); }

} // namespace

std::shared_ptr<Painter::Canvas> Painter::begin(uint16_t material, const Look& look, int N) const {
    const auto canvas = std::make_shared<Canvas>();
    canvas->look = look;
    canvas->size = N;
    const Mesh& m = d->mesh;
    const size_t total = size_t(N) * N;

    // Which place on the surface every texel shows.
    std::vector<Texel>& texels = canvas->texels;
    std::vector<uint32_t>& faces = canvas->faces;
    texels.resize(total);
    for (uint32_t f = 0; f < m.indices.size() / 3; ++f)
        if (m.materials[m.indices[size_t(f) * 3]] == material) faces.push_back(f);
    double worldArea = 0, texelArea = 0;
    for (uint32_t f : faces) {
        const uint32_t* t = &m.indices[size_t(f) * 3];
        float x[3], y[3];
        V3 p[3], n[3];
        for (int k = 0; k < 3; ++k) {
            x[k] = m.uvs[2 * size_t(t[k])] * N, y[k] = (1 - m.uvs[2 * size_t(t[k]) + 1]) * N;
            p[k] = at(m.positions, t[k]), n[k] = at(m.normals, t[k]);
        }
        const float area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        if (area == 0 || !std::isfinite(area)) continue;
        worldArea += length(cross(p[1] - p[0], p[2] - p[0])) * 0.5;
        texelArea += std::fabs(area) * 0.5;
        const V3 face = unit(cross(p[1] - p[0], p[2] - p[0]));
        const auto put = [&](int i, int j, float a, float b, float c) {
            Texel& out = texels[size_t(j) * N + i];
            out.p = p[0] * a + p[1] * b + p[2] * c;
            out.n = n[0] * a + n[1] * b + n[2] * c;
            out.n = length(out.n) > 1e-4f ? unit(out.n) : face;
            out.face = f;
            out.fresh = d->fresh.empty() ? 0.0f : float(d->fresh[t[0]]);
        };
        const int x0 = std::max(0, int(std::floor(std::min({x[0], x[1], x[2]}) - 0.5f))), x1 = std::min(N - 1, int(std::max({x[0], x[1], x[2]})));
        const int y0 = std::max(0, int(std::floor(std::min({y[0], y[1], y[2]}) - 0.5f))), y1 = std::min(N - 1, int(std::max({y[0], y[1], y[2]})));
        bool any = false;
        for (int j = y0; j <= y1; ++j)
            for (int i = x0; i <= x1; ++i) {
                const float px = i + 0.5f, py = j + 0.5f;
                const float a = ((x[1] - px) * (y[2] - py) - (x[2] - px) * (y[1] - py)) / area;
                const float b = ((x[2] - px) * (y[0] - py) - (x[0] - px) * (y[2] - py)) / area;
                const float c = 1 - a - b;
                if (a < -1e-5f || b < -1e-5f || c < -1e-5f) continue;
                put(i, j, a, b, c);
                any = true;
            }
        if (!any) { // smaller than a texel: it still needs its own colour
            const int i = std::clamp(int((x[0] + x[1] + x[2]) / 3), 0, N - 1), j = std::clamp(int((y[0] + y[1] + y[2]) / 3), 0, N - 1);
            if (texels[size_t(j) * N + i].face == UINT32_MAX) put(i, j, 1 / 3.0f, 1 / 3.0f, 1 / 3.0f);
        }
    }
    if (faces.empty() || texelArea <= 0) return canvas;
    canvas->step = float(std::sqrt(worldArea / texelArea));
    if (!Levels(presetOf(d->set, look), d->set).wantsSky()) return canvas;

    // Open sky is measured once for every 2x2 texels of one face and shared.
    Rays& rays = canvas->rays;
    canvas->rayOf.assign(total, UINT32_MAX);
    for (int y0 = 0; y0 < N; y0 += 2)
        for (int x0 = 0; x0 < N; x0 += 2) {
            uint32_t face = UINT32_MAX;
            for (int k = 0; k < 4; ++k) {
                const int x = x0 + (k & 1), y = y0 + (k >> 1);
                if (x >= N || y >= N) continue;
                const Texel& t = texels[size_t(y) * N + x];
                if (t.face == UINT32_MAX) continue;
                if (t.face != face) {
                    face = t.face;
                    rays.points.insert(rays.points.end(), {t.p.x, t.p.y, t.p.z, Data::turnOf(hash(x, y, 0, 5)), t.n.x, t.n.y, t.n.z, 0});
                }
                canvas->rayOf[size_t(y) * N + x] = uint32_t(rays.count() - 1);
            }
        }
    d->tree.pack(rays);
    rays.lift = d->lift();
    rays.limit = d->shade;
    return canvas;
}

Rays& Painter::rays(Canvas& canvas) const { return canvas.rays; }

void Painter::trace(Canvas& canvas) const {
    Rays& rays = canvas.rays;
    rays.open.resize(rays.count());
    constexpr size_t kBatch = 1024;
    parallel(int((rays.count() + kBatch - 1) / kBatch), [&](int batch) {
        for (size_t i = size_t(batch) * kBatch; i < std::min(rays.count(), size_t(batch + 1) * kBatch); ++i) {
            const float* p = &rays.points[i * 8];
            rays.open[i] = d->open({p[0], p[1], p[2]}, {p[4], p[5], p[6]}, p[3]);
        }
    });
}

std::vector<Layer> Painter::paint(uint16_t material, const Look& look, int resolution) const {
    const auto canvas = begin(material, look, resolution);
    trace(*canvas);
    return finish(*canvas);
}

std::vector<Layer> Painter::finish(Canvas& canvas) const {
    if (canvas.step <= 0) return {};
    const Settings& set = d->set;
    const Mesh& m = d->mesh;
    const Look& look = canvas.look;
    const Preset& preset = presetOf(set, look);
    const Levels level(preset, set);
    const float edges = level.edges, scratches = level.scratches, rust = level.rust, dirt = level.dirt, dust = level.dust, stains = level.stains;
    const float relief = std::clamp(set.relief, 0.0f, 2.0f), step = canvas.step;
    const int N = canvas.size;
    const size_t total = size_t(N) * N;
    const std::vector<Texel>& texels = canvas.texels;
    const std::vector<uint32_t>& faces = canvas.faces;

    // Scratches lie in the surface where they start and fade where it curves away.
    std::vector<Scratch> lines;
    if (scratches > 0) {
        Random r(uint64_t(set.seed) * 977 + 11);
        std::vector<double> sum;
        double area = 0;
        for (uint32_t f : faces) {
            const uint32_t* t = &m.indices[size_t(f) * 3];
            sum.push_back(area += length(cross(at(m.positions, t[1]) - at(m.positions, t[0]), at(m.positions, t[2]) - at(m.positions, t[0]))) * 0.5);
        }
        const double spacing = double(d->reach) * 5;
        const int count = std::clamp(int(2 * scratches * area / (spacing * spacing)), 3, 2500);
        const float sweep = r.range(0, 2 * kPi);
        for (int i = 0; i < count && area > 0; ++i) {
            const size_t k = std::min(size_t(std::lower_bound(sum.begin(), sum.end(), r.unit() * area) - sum.begin()), sum.size() - 1);
            const uint32_t* t = &m.indices[size_t(faces[k]) * 3];
            float u = r.unit(), v = r.unit();
            if (u + v > 1) u = 1 - u, v = 1 - v;
            const V3 a = at(m.positions, t[0]), e1 = at(m.positions, t[1]) - a, e2 = at(m.positions, t[2]) - a;
            const V3 normal = unit(cross(e1, e2)), start = a + e1 * u + e2 * v;
            V3 s, q;
            frame(normal, s, q);
            const float angle = r.unit() < 0.6f ? sweep + r.range(-0.4f, 0.4f) : r.range(0, 2 * kPi), l = d->reach * r.range(1.5f, 9) * (r.unit() < 0.1f ? 2.5f : 1.0f);
            const V3 half = (s * std::cos(angle) + q * std::sin(angle)) * (l * 0.5f);
            lines.push_back({start - half, start + half, normal, d->reach * r.range(0.02f, 0.07f), r.range(0.35f, 1.0f)});
        }
    }
    Grid lineGrid(d->reach);
    for (uint32_t i = 0; i < lines.size(); ++i) lineGrid.add(i, lines[i].a, lines[i].b, std::max(lines[i].width, step) * 1.01f);

    std::vector<float> open(total, 1.0f);
    if (level.wantsSky() && canvas.rays.open.size() == canvas.rays.count()) {
        for (size_t o = 0; o < total; ++o)
            if (canvas.rayOf[o] != UINT32_MAX) open[o] = canvas.rays.open[canvas.rayOf[o]];
        // Sixteen rays are grainy; neighbours on the same smooth surface share theirs.
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<float> next = open;
            parallel(N, [&](int y) {
                for (int x = 0; x < N; ++x) {
                    const Texel& t = texels[size_t(y) * N + x];
                    if (t.face == UINT32_MAX) continue;
                    float sum = 0, count = 0;
                    for (int j = -2; j <= 2; ++j)
                        for (int i = -2; i <= 2; ++i) {
                            if (x + i < 0 || y + j < 0 || x + i >= N || y + j >= N) continue;
                            const size_t o = size_t(y + j) * N + x + i;
                            if (texels[o].face == UINT32_MAX || dot(texels[o].n, t.n) < 0.9f || length(texels[o].p - t.p) > step * 5) continue;
                            sum += open[o], ++count;
                        }
                    next[size_t(y) * N + x] = count > 0 ? sum / count : open[size_t(y) * N + x];
                }
            });
            open = std::move(next);
        }
    }

    enum Effect { Stains, Scratches, Edges, Rust, Dirt, Dust, EffectCount };
    static constexpr const char* kNames[EffectCount] = {"Stains", "Scratches", "Edges", "Rust", "Dirt", "Dust"};
    const float levels[EffectCount] = {stains, scratches, edges, rust, dirt, dust};
    // Two layers by default: what was taken off, and what has settled on it.
    std::vector<std::vector<int>> groups;
    std::vector<std::string> names;
    if (set.separate) {
        for (int e = 0; e < EffectCount; ++e)
            if (levels[e] > 0 || e == Edges) groups.push_back({e}), names.push_back(kNames[e]);
    } else {
        groups = {{Stains, Scratches, Edges, Rust}, {Dirt, Dust}};
        names = {"Surface", "Dirt"};
    }
    std::vector<Layer> layers(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) {
        layers[g].name = kLayerPrefix + names[g];
        for (int c : {int(BaseColor), int(Roughness), int(Metallic)}) layers[g].pixels[c].assign(total, {0, 0, 0, 0});
    }
    std::vector<float> height(relief > 0 ? total : 0, 0.0f);

    const std::array<float, 3> base = look.color;
    std::array<float, 3> bare;
    for (int c = 0; c < 3; ++c) bare[c] = std::min(1.0f, preset.exposed[c] * (1 - preset.own) + base[c] * preset.brighten * preset.own + (preset.own > 0 ? 0.01f : 0.0f));
    const float grain = 1 / d->reach;
    const uint32_t seed = set.seed * 7919;
    const float tall = std::max(1e-6f, d->box.hi.y - d->box.lo.y);
    std::vector<uint8_t> painted(groups.size(), 0);

    parallel(N, [&](int y) {
        for (int x = 0; x < N; ++x) {
            const size_t o = size_t(y) * N + x;
            const Texel& t = texels[o];
            if (t.face == UINT32_MAX) continue;
            float out, in;
            d->bend(t.p, t.n, out, in);
            const V3 g = t.p * grain;
            const float coarse = fractal(g * 0.16f, seed + 1, 3), mid = fractal(g * 0.7f, seed + 2, 3), fine = fractal(g * 3.1f, seed + 3, 2);
            const float gap = std::clamp((1 - open[o]) * 1.5f, 0.0f, 1.0f), up = std::max(0.0f, t.n.y);
            const float ground = 1 - smooth(0.0f, 0.28f, (t.p.y - d->box.lo.y) / tall);

            struct Paint { float cover = 0; std::array<float, 3> color{}; float roughness = 0, metallic = 0; } paint[EffectCount];
            const auto tint = [](std::array<float, 3> c, float k) { for (float& v : c) v = std::clamp(v * k, 0.0f, 1.0f); return c; };

            if (stains > 0) {
                // Long marks run down upright faces.
                const V3 s{g.x * 0.9f, g.y * 0.09f, g.z * 0.9f};
                const float drip = std::fabs(t.n.y) < 0.6f ? smooth(0.58f, 0.85f, fractal(s, seed + 4, 3)) : 0.0f;
                const float patch = smooth(0.35f, 0.8f, coarse);
                paint[Stains] = {stains * std::max(patch * 0.42f, drip * 0.5f), tint(base, 0.42f + 0.35f * mid), std::min(1.0f, look.roughness + 0.18f), look.metallic};
            }
            float scratch = 0;
            if (!lines.empty())
                if (const auto* list = lineGrid.around(t.p))
                    for (uint32_t i : *list) {
                        const Scratch& l = lines[i];
                        const V3 dir = l.b - l.a;
                        const float s = std::clamp(dot(t.p - l.a, dir) / dot(dir, dir), 0.0f, 1.0f);
                        const float width = std::max(l.width, step * 0.7f), away = length(t.p - l.a - dir * s);
                        if (away >= width || dot(l.normal, t.n) < 0.6f) continue;
                        const float taper = std::min(1.0f, 5 * std::min(s, 1 - s));
                        scratch = std::max(scratch, (1 - away / width) * taper * l.strength * std::min(1.0f, l.width / width * 1.6f));
                    }
            if (scratches > 0) paint[Scratches] = {scratch * std::min(1.0f, 0.35f + scratches), bare, preset.roughness, preset.metallic};

            // The border is wide where the noise is high and missing where it is low.
            const float limit = 1.2f - 0.92f * edges;
            float worn = edges > 0 && out > 0.03f ? smooth(limit, limit + 0.16f, std::min(out, 1.3f) + (coarse - 0.5f) * 0.9f + (mid - 0.5f) * 0.6f + (fine - 0.5f) * 0.4f) : 0.0f;
            worn = std::max(worn, t.fresh);
            paint[Edges] = {worn, tint(bare, 0.82f + 0.32f * fine), std::clamp(preset.roughness + (fine - 0.5f) * 0.2f, 0.0f, 1.0f), preset.metallic};

            if (rust > 0) {
                const float likely = worn * 0.30f + std::min(1.0f, out) * 0.12f + gap * 0.28f + ground * 0.20f + (mid - 0.5f) * 0.95f + (fine - 0.5f) * 0.35f;
                const float edge = 0.92f - 0.75f * rust;
                const float cover = smooth(edge, edge + 0.22f, likely);
                const float shadeOf = fractal(g * 1.7f, seed + 6, 3);
                paint[Rust] = {cover, preset.patina ? std::array<float, 3>{0.05f + 0.10f * shadeOf, 0.12f + 0.20f * shadeOf, 0.09f + 0.15f * shadeOf}
                                                   : std::array<float, 3>{0.085f + 0.25f * shadeOf, 0.030f + 0.085f * shadeOf, 0.012f + 0.018f * shadeOf}, 0.86f + 0.1f * fine, 0.0f};
            }
            if (dirt > 0) {
                const float likely = gap * 0.75f + std::min(1.0f, in) * 0.45f + ground * 0.42f + (mid - 0.5f) * 0.5f;
                const float edge = 0.78f - 0.62f * dirt;
                paint[Dirt] = {smooth(edge, edge + 0.45f, likely) * (0.55f + 0.4f * dirt), tint({0.105f, 0.082f, 0.058f}, 0.6f + 0.8f * coarse), 0.93f, 0.0f};
            }
            if (dust > 0)
                paint[Dust] = {std::min(0.75f, dust * smooth(0.35f, 0.95f, up) * (0.35f + 0.75f * smooth(0.25f, 0.8f, coarse) * (0.6f + 0.4f * fine))),
                               {0.40f, 0.365f, 0.31f}, 0.97f, 0.0f};

            for (size_t gi = 0; gi < groups.size(); ++gi) {
                Paint sum;
                for (int e : groups[gi]) {
                    const Paint& p = paint[e];
                    if (p.cover <= 0) continue;
                    const float whole = p.cover + sum.cover * (1 - p.cover), k = p.cover / whole;
                    for (int c = 0; c < 3; ++c) sum.color[c] += (p.color[c] - sum.color[c]) * k;
                    sum.roughness += (p.roughness - sum.roughness) * k;
                    sum.metallic += (p.metallic - sum.metallic) * k;
                    sum.cover = whole;
                }
                const uint8_t a = byte(sum.cover), rough = byte(sum.roughness), metal = byte(sum.metallic);
                if (!a) continue;
                painted[gi] = 1; // only ever set to 1
                layers[gi].pixels[BaseColor][o] = {byte(srgb(sum.color[0])), byte(srgb(sum.color[1])), byte(srgb(sum.color[2])), a};
                layers[gi].pixels[Roughness][o] = {rough, rough, rough, a};
                layers[gi].pixels[Metallic][o] = {metal, metal, metal, a};
            }
            if (!height.empty())
                height[o] = -0.55f * (worn - t.fresh) - 0.8f * paint[Scratches].cover + paint[Rust].cover * (0.25f + 0.7f * fine) + paint[Dirt].cover * 0.25f * mid
                            + t.fresh * (fine - 0.5f) * 0.9f;
        }
    });

    if (!height.empty()) {
        Layer bump;
        bump.name = std::string(kLayerPrefix) + "Relief";
        Pixels& out = bump.pixels[Normal];
        out.assign(total, {0, 0, 0, 0});
        parallel(N, [&](int y) {
            for (int x = 0; x < N; ++x) {
                const size_t o = size_t(y) * N + x;
                const Texel& t = texels[o];
                if (t.face == UINT32_MAX) continue;
                // A neighbour texel can belong to another place on the surface.
                const auto look = [&](int i, int j) {
                    if (i < 0 || j < 0 || i >= N || j >= N) return height[o];
                    const Texel& q = texels[size_t(j) * N + i];
                    return q.face != UINT32_MAX && length(q.p - t.p) < step * 4 ? height[size_t(j) * N + i] : height[o];
                };
                const float dx = (look(x + 1, y) - look(x - 1, y)) * 0.5f * relief, dy = (look(x, y + 1) - look(x, y - 1)) * 0.5f * relief;
                if (std::fabs(dx) < 0.004f && std::fabs(dy) < 0.004f) continue;
                const V3 n = unit({-dx, -dy, 1}); // same direction as the paint tool's height bake
                out[o] = {byte(n.x * 0.5f + 0.5f), byte(n.y * 0.5f + 0.5f), byte(n.z * 0.5f + 0.5f), 255};
            }
        });
        layers.push_back(std::move(bump));
        painted.push_back(1);
    }

    // Colours are carried past the island borders, so filtering and mip maps do not pull in
    // unpainted texels.
    std::vector<uint32_t> from(total);
    for (size_t o = 0; o < total; ++o) from[o] = texels[o].face == UINT32_MAX ? UINT32_MAX : uint32_t(o);
    for (int pass = 0; pass < std::max(4, N / 128); ++pass) {
        std::vector<uint32_t> next = from;
        parallel(N, [&](int y) {
            for (int x = 0; x < N; ++x) {
                const size_t o = size_t(y) * N + x;
                if (from[o] != UINT32_MAX) continue;
                for (const auto& [i, j] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}) {
                    if (x + i < 0 || y + j < 0 || x + i >= N || y + j >= N) continue;
                    if (const uint32_t q = from[size_t(y + j) * N + x + i]; q != UINT32_MAX) {
                        next[o] = q;
                        break;
                    }
                }
            }
        });
        from = std::move(next);
    }
    std::vector<Layer> used;
    for (size_t g = 0; g < layers.size(); ++g) {
        if (!painted[g]) continue;
        for (Pixels& p : layers[g].pixels)
            if (!p.empty())
                for (size_t o = 0; o < total; ++o)
                    if (from[o] != UINT32_MAX && from[o] != o) p[o] = p[from[o]];
        used.push_back(std::move(layers[g]));
    }
    return used;
}

} // namespace Wear
