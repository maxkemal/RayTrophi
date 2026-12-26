#pragma once

#include "Wear/WearCore.h"

#include <algorithm>
#include <cmath>
#include <functional>

namespace Wear {

struct V3 {
    float x = 0, y = 0, z = 0;
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 unit(V3 a) { const float l = length(a); return l > 0 ? a * (1 / l) : V3{0, 1, 0}; }
inline V3 at(const std::vector<float>& v, uint32_t i) { return {v[3 * size_t(i)], v[3 * size_t(i) + 1], v[3 * size_t(i) + 2]}; }
inline float smooth(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}
inline void frame(V3 n, V3& a, V3& b) {
    a = unit(cross(std::fabs(n.x) < 0.7f ? V3{1, 0, 0} : V3{0, 1, 0}, n));
    b = cross(n, a);
}

// Same numbers on every machine; the standard distributions differ between libraries.
struct Random {
    uint64_t state;
    explicit Random(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull) {}
    uint32_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return uint32_t((z ^ (z >> 31)) >> 32);
    }
    float unit() { return float(next() >> 8) / 16777216.0f; }
    float range(float a, float b) { return a + (b - a) * unit(); }
};

// Vertices at one place share a number, whatever their normals and UVs are.
std::vector<uint32_t> weld(const Mesh& mesh);

struct Edge {
    V3 a, b, n0, n1; // face normals on both sides
    float angle;     // radians; positive outside corners, negative inside corners
    float reach = 0; // width of its worn border, set by the painter
};
std::vector<Edge> findEdges(const Mesh& mesh, float minAngle, std::vector<uint32_t>* materialVertex = nullptr);

struct Bounds { V3 lo, hi; float diagonal; };
Bounds bounds(const Mesh& mesh);

class RayTree {
public:
    explicit RayTree(const Mesh& mesh);
    // Distance to the first surface, or `limit`.
    float cast(V3 origin, V3 direction, float limit, bool any = false) const;
    void pack(Rays& out) const;

private:
    struct Node { V3 lo, hi; uint32_t first, count; };
    void build(uint32_t node, uint32_t first, uint32_t count, std::vector<V3>& centres);
    std::vector<Node> nodes;
    std::vector<uint32_t> order;
    std::vector<V3> corner; // three per triangle, in `order`
};

struct Preset {
    const char* name;
    std::array<float, 3> exposed; // linear colour under the surface
    float own;                    // how much of the surface colour the exposed colour keeps
    float brighten;               // of that kept part
    float roughness, metallic;    // of the exposed surface
    float edges, scratches, rust, dirt, dust, stains, chips, dents;
    bool patina = false; // corrodes green instead of red
};
const Preset& presetByName(const std::string& name);

float noise(V3 p, uint32_t seed);              // 0..1, about 0.5 on average
float fractal(V3 p, uint32_t seed, int octaves); // 0..1
void parallel(int count, const std::function<void(int)>& work);

} // namespace Wear
