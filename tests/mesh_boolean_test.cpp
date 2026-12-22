// Standalone checks for MeshEdit::meshBoolean. No scene, no GPU.
// Build and run: scripts/test/build_mesh_boolean_test.bat
#include "MeshEdit/MeshBoolean.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>

using namespace MeshEdit;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}
bool near(double a, double b, double rel = 1e-4) { return std::fabs(a - b) <= rel * std::max(1e-12, std::fabs(b)); }

using V = std::array<double, 3>;
V sub(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V cross(V a, V b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V pos(const BooleanMesh& m, uint32_t i) { return {m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]}; }
V nor(const BooleanMesh& m, uint32_t i) { return {m.normals[3 * i], m.normals[3 * i + 1], m.normals[3 * i + 2]}; }

void vertex(BooleanMesh& m, V p, V n, double u, double v, uint16_t mat) {
    for (double x : p) m.positions.push_back(float(x));
    for (double x : n) m.normals.push_back(float(x));
    m.uvs.push_back(float(u));
    m.uvs.push_back(float(v));
    m.materials.push_back(mat);
}

// Split vertices like engine boxes: 24 of them, uv 0..1 on every face.
BooleanMesh box(V at, V half, uint16_t mat = 0) {
    BooleanMesh m;
    for (int axis = 0; axis < 3; ++axis)
        for (int side : {-1, 1}) {
            const int u = (axis + 1) % 3, w = (axis + 2) % 3;
            const uint32_t base = uint32_t(m.materials.size());
            for (int k = 0; k < 4; ++k) {
                const int a = k == 1 || k == 2, b = k >= 2;
                V p = at, n{0, 0, 0};
                p[axis] += side * half[axis];
                p[u] += (a ? 1 : -1) * half[u];
                p[w] += (b ? 1 : -1) * half[w];
                n[axis] = side;
                vertex(m, p, n, a, b, mat);
            }
            for (int k : side > 0 ? std::array<int, 6>{0, 1, 2, 0, 2, 3} : std::array<int, 6>{0, 2, 1, 0, 3, 2}) m.indices.push_back(base + k);
        }
    return m;
}

// UV sphere with a seam and sin(pi) poles that are not bit-identical.
BooleanMesh sphere(V at, double r, int seg, uint16_t mat = 0) {
    BooleanMesh m;
    for (int i = 0; i <= seg; ++i)
        for (int j = 0; j <= 2 * seg; ++j) {
            const double t = 3.14159265358979 * i / seg, f = 3.14159265358979 * j / seg;
            const float st = std::sin(float(t)), ct = std::cos(float(t)), sf = std::sin(float(f)), cf = std::cos(float(f));
            const V n{st * cf, ct, st * sf};
            vertex(m, {at[0] + r * n[0], at[1] + r * n[1], at[2] + r * n[2]}, n, double(j) / (2 * seg), double(i) / seg, mat);
        }
    for (int i = 0; i < seg; ++i)
        for (int j = 0; j < 2 * seg; ++j) {
            const uint32_t a = i * (2 * seg + 1) + j, b = a + 2 * seg + 1;
            for (uint32_t k : {a, a + 1, b, a + 1, b + 1, b}) m.indices.push_back(k);
        }
    return m;
}

void transform(BooleanMesh& m, const std::function<V(V)>& f, const std::function<V(V)>& fn) {
    for (uint32_t i = 0; i < m.materials.size(); ++i) {
        const V p = f(pos(m, i)), n = fn(nor(m, i));
        for (int k = 0; k < 3; ++k) m.positions[3 * i + k] = float(p[k]), m.normals[3 * i + k] = float(n[k]);
    }
}

double volume(const BooleanMesh& m) {
    double v = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) v += dot(pos(m, m.indices[t]), cross(pos(m, m.indices[t + 1]), pos(m, m.indices[t + 2]))) / 6;
    return v;
}

bool closed(const BooleanMesh& m) {
    std::map<V, uint32_t> place;
    std::map<std::pair<uint32_t, uint32_t>, int> edge;
    for (size_t t = 0; t < m.indices.size(); t += 3)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = place.emplace(pos(m, m.indices[t + k]), uint32_t(place.size())).first->second;
            const uint32_t b = place.emplace(pos(m, m.indices[t + (k + 1) % 3]), uint32_t(place.size())).first->second;
            ++edge[{a, b}], --edge[{b, a}];
        }
    return std::all_of(edge.begin(), edge.end(), [](const auto& e) { return e.second == 0; });
}

// The engine's own rule (MeshEdit::validateFlatMesh).
size_t degenerate(const BooleanMesh& m) {
    size_t bad = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const V a = pos(m, m.indices[t]), e1 = sub(pos(m, m.indices[t + 1]), a), e2 = sub(pos(m, m.indices[t + 2]), a), c = cross(e1, e2);
        bad += !(dot(c, c) > 1e-12 * dot(e1, e1) * dot(e2, e2));
    }
    return bad;
}

// Smallest agreement between stored normals and faces.
double worstNormal(const BooleanMesh& m) {
    double worst = 1;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const V a = pos(m, m.indices[t]), c = cross(sub(pos(m, m.indices[t + 1]), a), sub(pos(m, m.indices[t + 2]), a));
        for (int k = 0; k < 3; ++k) worst = std::min(worst, dot(c, nor(m, m.indices[t + k])) / std::sqrt(dot(c, c)));
    }
    return worst;
}

size_t trianglesOf(const BooleanMesh& m, uint16_t mat) {
    size_t n = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) n += m.materials[m.indices[t]] == mat;
    return n;
}

BooleanMesh run(const BooleanMesh& a, const BooleanMesh& b, BooleanOperation op, const std::string& what, double expected, double rel = 1e-4, double normals = 0.999) {
    BooleanMesh out;
    BooleanReport r;
    std::string error;
    const bool ok = meshBoolean(a, b, op, out, r, error);
    check(ok, what + (ok ? "" : ": " + error));
    if (!ok) return out;
    check(near(volume(out), expected, rel), what + ": volume " + std::to_string(volume(out)) + " expected " + std::to_string(expected));
    check(closed(out) && degenerate(out) == 0, what + ": closed, no degenerate triangles");
    check(worstNormal(out) > normals, what + ": normals face outwards, worst " + std::to_string(worstNormal(out)));
    for (const std::string& w : r.warnings) std::printf("      warning: %s\n", w.c_str());
    return out;
}

std::string refused(const BooleanMesh& a, const BooleanMesh& b, BooleanOperation op) {
    BooleanMesh out;
    BooleanReport r;
    std::string error;
    return meshBoolean(a, b, op, out, r, error) ? "" : error;
}

} // namespace

int main() {
    const auto U = BooleanOperation::Union, D = BooleanOperation::Difference, I = BooleanOperation::Intersection;
    const BooleanMesh a = box({0, 0, 0}, {1, 1, 1}, 3), b = box({1, 1, 1}, {1, 1, 1}, 7);

    run(a, b, U, "union", 15);
    const BooleanMesh cut = run(a, b, D, "difference", 7);
    run(a, b, I, "intersection", 1);
    check(trianglesOf(cut, 3) + trianglesOf(cut, 7) == cut.indices.size() / 3 && trianglesOf(cut, 7) >= 6, "cut faces carry the cutter's material, the rest the target's");

    // On the target's +X face uv is ((y+1)/2, (z+1)/2); new vertices must be interpolated.
    double worst = 0;
    size_t seen = 0;
    for (uint32_t i = 0; i < cut.materials.size(); ++i)
        if (cut.materials[i] == 3 && nor(cut, i)[0] > 0.9) {
            const V p = pos(cut, i);
            worst = std::max({worst, std::fabs(cut.uvs[2 * i] - (p[1] + 1) / 2), std::fabs(cut.uvs[2 * i + 1] - (p[2] + 1) / 2)});
            ++seen;
        }
    check(seen >= 5 && worst < 1e-5, "uv stays on the surface where it is cut");

    run(a, box({0, 0, 0}, {0.3, 2, 0.3}), D, "through hole", 8 - 0.36 * 2);
    run(a, box({2, 0, 0}, {1, 1, 1}), U, "touching boxes join", 16);
    run(a, box({0, 0.5, 0}, {1, 0.5, 1}), D, "flush faces", 4);

    // Smooth surface: poles and seam are split, normals are averaged.
    const BooleanMesh ball = sphere({0, 0, 0}, 1, 24, 1);
    const double ballVolume = volume(ball);
    const BooleanMesh dome = run(ball, box({0, -1, 0}, {2, 1, 2}, 2), D, "half sphere", ballVolume / 2, 1e-3, 0.95);
    run(dome, box({0, 1, 0}, {0.2, 2, 0.2}, 4), D, "cut the result again", volume(dome) - 0, 0.2, 0.9);
    double off = 0;
    for (uint32_t i = 0; i < dome.materials.size(); ++i)
        if (dome.materials[i] == 1) off = std::max(off, 1 - dot(pos(dome, i), nor(dome, i)));
    check(off < 0.01, "the sphere keeps its smooth normals");
    const BooleanMesh pit = run(a, sphere({0, 1, 0}, 0.5, 16, 9), D, "spherical pit", 8 - volume(sphere({0, 0, 0}, 0.5, 16)) / 2, 1e-3, 0.9);
    off = 0;
    for (uint32_t i = 0; i < pit.materials.size(); ++i)
        if (pit.materials[i] == 9) off = std::max(off, 1 + dot(sub(pos(pit, i), {0, 1, 0}), nor(pit, i)) / 0.5);
    check(off < 0.01, "the pit's normals point into the pit");

    // Cuts along the vertex rows of the engine's own sphere (scene.add_primitive). cos(pi/2) is not
    // quite zero there, so the plane misses a whole row of vertices by a few nanometres.
    for (const double r : {0.25, 0.5, 3.0}) {
        BooleanMesh round;
        const float pi = 3.14159265358979323846f;
        for (int i = 0; i <= 20; ++i)
            for (int j = 0; j <= 32; ++j) {
                const float p = pi * i / 20.0f, t = 2.0f * pi * j / 32.0f;
                const V n{std::sin(p) * std::cos(t), std::cos(p), std::sin(p) * std::sin(t)};
                vertex(round, {float(r) * float(n[0]), float(r) * float(n[1]), float(r) * float(n[2])}, n, j / 32.0, 1 - i / 20.0, 1);
            }
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 32; ++j) {
                const uint32_t a0 = i * 33 + j, b0 = a0 + 33;
                for (uint32_t k : {a0, b0, a0 + 1, b0, b0 + 1, a0 + 1}) round.indices.push_back(k);
            }
        const double all = std::fabs(volume(round));
        for (int axis = 0; axis < 3; ++axis)
            for (int side : {-1, 1}) {
                V at{0, 0, 0};
                at[axis] = side * 2 * r;
                const std::string what = "engine sphere r=" + std::to_string(r) + " halved along " + "xyz"[axis] + (side > 0 ? "+" : "-");
                run(round, box(at, {2 * r, 2 * r, 2 * r}, 2), D, what, all / 2, 1e-3, 0.9);
                run(round, box(at, {2 * r, 2 * r, 2 * r}, 2), I, what + ", other half", all / 2, 1e-3, 0.9);
            }
        run(round, box({2 * r, 0, 2 * r}, {2 * r, 2 * r, 2 * r}, 2), D, "engine sphere, quarter removed", all * 3 / 4, 1e-3, 0.9);
        run(round, box({2 * r, 2 * r, 2 * r}, {2 * r, 2 * r, 2 * r}, 2), D, "engine sphere, eighth removed", all * 7 / 8, 1e-3, 0.9);
        run(round, box({0, 0, 0}, {r * 0.25, 2 * r, r * 0.25}, 2), D, "engine sphere, square hole", all * 0.88, 0.05, 0.9);
    }

    // Mirrored cutter: reversed winding, normals still outward.
    BooleanMesh mirrored = box({1, 1, 1}, {1, 1, 1}, 7);
    for (size_t t = 0; t < mirrored.indices.size(); t += 3) std::swap(mirrored.indices[t + 1], mirrored.indices[t + 2]);
    run(a, mirrored, D, "mirrored cutter", 7);

    // The engine's cylinder (scene.add_primitive): sides wound inwards, caps outwards.
    BooleanMesh cylinder;
    const int slices = 32;
    const auto rim = [&](int i, double y, bool side) {
        const float t = 2.0f * 3.14159265f * i / slices, c = std::cos(t), s = std::sin(t);
        vertex(cylinder, {0.5f * c, y, 0.5f * s}, side ? V{c, 0, s} : V{0, y > 0 ? 1.0 : -1.0, 0}, 0, 0, 5);
    };
    for (int i = 0; i <= slices; ++i) rim(i, -0.5, true), rim(i, 0.5, true);
    for (uint32_t i = 0; i < slices; ++i)
        for (uint32_t k : {0, 2, 1, 1, 2, 3}) cylinder.indices.push_back(2 * i + k);
    for (int cap : {1, -1}) {
        const uint32_t middle = uint32_t(cylinder.materials.size());
        vertex(cylinder, {0, 0.5 * cap, 0}, {0, double(cap), 0}, 0, 0, 5);
        for (int i = 0; i <= slices; ++i) rim(i, 0.5 * cap, false);
        for (uint32_t i = 0; i < slices; ++i)
            for (uint32_t k : {0u, cap > 0 ? i + 2 : i + 1, cap > 0 ? i + 1 : i + 2}) cylinder.indices.push_back(middle + k);
    }
    const double disc = slices / 2.0 * std::sin(2 * 3.14159265358979 / slices) * 0.25;
    run(cylinder, box({0, 1, 0}, {1, 1, 1}, 2), D, "engine cylinder cut in half", disc / 2, 1e-3, 0.99);
    run(a, cylinder, D, "engine cylinder as cutter, leaves a cavity", 8 - disc, 1e-3, 0.99);
    BooleanMesh hollow = run(a, box({0, 0, 0}, {0.5, 0.5, 0.5}), D, "cavity", 7);
    std::swap(hollow.indices[1], hollow.indices[2]);
    run(hollow, box({1, 0, 0}, {0.2, 0.2, 0.2}), D, "a repaired mesh keeps its cavity", 7 - 0.4 * 0.4 * 0.2, 1e-3);

    // Inside-out room: result is still inside out.
    BooleanMesh room = a;
    for (size_t t = 0; t < room.indices.size(); t += 3) std::swap(room.indices[t + 1], room.indices[t + 2]);
    for (float& x : room.normals) x = -x;
    run(room, b, D, "inside-out room", -7);

    // Rotated by an awkward angle, far from the origin, small.
    for (double scale : {0.01, 1.0, 100.0}) {
        BooleanMesh r = box({0, 0, 0}, {1, 1, 1}), q = box({2, 0, 0}, {1, 1, 1});
        const double c = std::cos(0.7371), s = std::sin(0.7371);
        const auto rot = [&](V p) { return V{c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]}; };
        const auto move = [&](V p) { p = rot(p); return V{p[0] * scale + 20 * scale, p[1] * scale, p[2] * scale - 7 * scale}; };
        transform(r, move, rot);
        transform(q, move, rot);
        run(r, q, U, "rotated touching boxes, scale " + std::to_string(scale), 16 * scale * scale * scale, 1e-3, 0.99);
    }

    // Refusals.
    BooleanMesh open = a;
    open.indices.resize(open.indices.size() - 6);
    std::string e = refused(open, b, D);
    check(e.find("the target is not closed: 4 edges") != std::string::npos, "open mesh: " + e);
    e = refused(a, open, D);
    check(e.find("the cutter is not closed") != std::string::npos, "open cutter: " + e);
    BooleanMesh turned = a;
    std::swap(turned.indices[1], turned.indices[2]);
    run(turned, b, D, "one face turned around is repaired", 7);
    e = refused(a, box({5, 0, 0}, {1, 1, 1}), D);
    check(e.find("do not overlap") != std::string::npos, "far cutter: " + e);
    e = refused(a, box({5, 0, 0}, {1, 1, 1}), I);
    check(e.find("do not overlap") != std::string::npos, "far intersection: " + e);
    e = refused(a, box({0, 0, 0}, {2, 2, 2}), D);
    check(e.find("nothing would be left") != std::string::npos, "swallowed target: " + e);
    e = refused(a, a, D);
    check(e.find("nothing would be left") != std::string::npos, "same mesh: " + e);
    e = refused(BooleanMesh{}, b, D);
    check(!e.empty(), "empty mesh: " + e);
    BooleanMesh bad = a;
    bad.positions[4] = NAN;
    check(!refused(bad, b, D).empty(), "non-finite vertex");

    const auto start = std::chrono::steady_clock::now();
    const BooleanMesh big = sphere({0, 0, 0}, 1, 350), other = sphere({0.6, 0.3, 0.1}, 0.8, 350);
    BooleanMesh out;
    BooleanReport r;
    std::string error;
    const bool ok = meshBoolean(big, other, D, out, r, error);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(ok && closed(out) && degenerate(out) == 0, "two spheres of " + std::to_string(big.indices.size() / 3) + " triangles, " + std::to_string(int(ms)) + " ms " + error);

    std::printf("\n%d failed\n", failures);
    return failures != 0;
}
