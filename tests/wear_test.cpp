// Ages library models outside the engine and checks the shape and the paint.
// Build and run: scripts\test\build_wear_test.bat [sheet folder]
#include "../RayTrophiStudio/source/src/Wear/WearInternal.h"
#include "ModelGen/ModelGen.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>

using namespace Wear;

static int failures = 0;
static bool check(bool ok, const std::string& what) {
    if (!ok) std::printf("FAIL  %s\n", what.c_str());
    failures += !ok;
    return ok;
}
static double ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static bool closed(const Mesh& m) {
    const std::vector<uint32_t> id = weld(m);
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (size_t t = 0; t < m.indices.size(); t += 3)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = id[m.indices[t + k]], b = id[m.indices[t + (k + 1) % 3]];
            if (a != b) ++edges[{a, b}];
        }
    for (const auto& [e, n] : edges)
        if (const auto it = edges.find({e.second, e.first}); it == edges.end() || it->second != n) return false;
    return true;
}
static double volume(const Mesh& m) {
    double v = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3)
        v += dot(at(m.positions, m.indices[t]), cross(at(m.positions, m.indices[t + 1]), at(m.positions, m.indices[t + 2]))) / 6.0;
    return v;
}
static size_t facingAway(const Mesh& m) { // normals that point against their own triangle
    size_t n = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const V3 p = at(m.positions, m.indices[t]), c = cross(at(m.positions, m.indices[t + 1]) - p, at(m.positions, m.indices[t + 2]) - p);
        if (length(c) < 1e-10f) continue;
        for (int k = 0; k < 3; ++k) {
            const V3 q = at(m.normals, m.indices[t + k]);
            if (dot(unit(c), q) < -0.2f && n++ < 3 && getenv("WEAR_SHOW"))
                std::printf("   at %.4f %.4f %.4f face %.2f %.2f %.2f normal %.2f %.2f %.2f, area %g\n", p.x, p.y, p.z, unit(c).x, unit(c).y, unit(c).z, q.x, q.y, q.z, length(c));
        }
    }
    return n;
}

static size_t degenerate(const Mesh& m) { // same limit as MeshEdit::validateFlatMesh
    size_t n = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const V3 p = at(m.positions, m.indices[t]), a = at(m.positions, m.indices[t + 1]) - p, b = at(m.positions, m.indices[t + 2]) - p, c = cross(a, b);
        n += !(double(dot(c, c)) > 1e-12 * double(dot(a, a)) * double(dot(b, b)));
    }
    return n;
}

struct Slot { Look look; int size; std::vector<Layer> layers; };

static std::string read(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

static std::string source(const std::string& root, const std::string& id) {
    for (const auto& e : std::filesystem::recursive_directory_iterator(root))
        if (e.path().filename() == id + ".model") return read(e.path().string());
    return {};
}

static bool model(const std::string& root, const std::string& id, Mesh& mesh, std::vector<Look>& looks) {
    ModelGen::Output o;
    ModelGen::Error e;
    if (!check(ModelGen::build(source(root, id), ModelGen::Quality::Game, o, e), id + " builds: " + e.message)) return false;
    mesh = {o.mesh.positions, o.mesh.normals, o.mesh.uvs, {}, o.mesh.indices};
    for (uint16_t p : o.mesh.parts) mesh.materials.push_back(uint16_t(o.parts[p].material));
    for (const auto& m : o.materials) looks.push_back({m.color, m.roughness, m.metallic, m.glass, ""});
    return true;
}

// Flattened paint, lit by one sun and a sky, seen from above and to the side.
static void draw(const std::string& file, const Mesh& m, std::map<uint16_t, Slot>& slots) {
    constexpr int N = 640;
    const Bounds b = bounds(m);
    const V3 middle = (b.lo + b.hi) * 0.5f, back = unit({0.75f, 0.55f, 1}), right = unit(cross({0, 1, 0}, back)), up = cross(back, right), sun = unit({-0.3f, 0.8f, 0.6f});
    const float zoom = N / (b.diagonal * 0.95f);
    std::vector<float> depth(N * N, -1e9f);
    std::vector<uint8_t> rgb(N * N * 3, 46);
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const uint32_t* v = &m.indices[t];
        float x[3], y[3], z[3];
        for (int k = 0; k < 3; ++k) {
            const V3 p = at(m.positions, v[k]) - middle;
            x[k] = N * 0.5f + dot(p, right) * zoom, y[k] = N * 0.5f - dot(p, up) * zoom, z[k] = dot(p, back);
        }
        const float area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        if (area >= 0) continue;
        const Slot& s = slots[m.materials[v[0]]];
        for (int j = std::max(0, int(std::min({y[0], y[1], y[2]}))); j <= std::min(N - 1, int(std::max({y[0], y[1], y[2]}))); ++j)
            for (int i = std::max(0, int(std::min({x[0], x[1], x[2]}))); i <= std::min(N - 1, int(std::max({x[0], x[1], x[2]}))); ++i) {
                const float px = i + 0.5f, py = j + 0.5f;
                const float a = ((x[1] - px) * (y[2] - py) - (x[2] - px) * (y[1] - py)) / area, c = ((x[2] - px) * (y[0] - py) - (x[0] - px) * (y[2] - py)) / area, d = 1 - a - c;
                if (a < 0 || c < 0 || d < 0) continue;
                const float w = z[0] * a + z[1] * c + z[2] * d;
                if (w <= depth[j * N + i]) continue;
                depth[j * N + i] = w;
                const float u = m.uvs[2 * v[0]] * a + m.uvs[2 * v[1]] * c + m.uvs[2 * v[2]] * d, q = m.uvs[2 * v[0] + 1] * a + m.uvs[2 * v[1] + 1] * c + m.uvs[2 * v[2] + 1] * d;
                const size_t o = size_t(std::clamp(int((1 - q) * s.size), 0, s.size - 1)) * s.size + std::clamp(int(u * s.size), 0, s.size - 1);
                float col[3];
                for (int k = 0; k < 3; ++k) col[k] = std::pow(s.look.color[k], 1 / 2.2f);
                float bump = 0;
                for (const Layer& l : s.layers) {
                    if (!l.pixels[BaseColor].empty())
                        for (int k = 0; k < 3; ++k) col[k] += (l.pixels[BaseColor][o][k] / 255.0f - col[k]) * l.pixels[BaseColor][o][3] / 255.0f;
                    if (!l.pixels[Normal].empty() && l.pixels[Normal][o][3]) bump = (l.pixels[Normal][o][0] - l.pixels[Normal][o][1]) / 255.0f;
                }
                const V3 n = unit(at(m.normals, v[0]) * a + at(m.normals, v[1]) * c + at(m.normals, v[2]) * d);
                const float light = 0.45f + 0.18f * n.y + 0.6f * std::max(0.0f, dot(n, sun)) + bump * 0.5f;
                for (int k = 0; k < 3; ++k) rgb[(j * N + i) * 3 + k] = uint8_t(std::clamp(std::pow(std::pow(col[k], 2.2f) * light, 1 / 2.2f), 0.0f, 1.0f) * 255);
            }
    }
    std::ofstream out(file, std::ios::binary);
    out << "P6 " << N << " " << N << " 255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

static bool age(const std::string& id, Mesh& mesh, const std::vector<Look>& looks, Settings set, std::map<uint16_t, Slot>& slots, bool print, int size = 512) {
    const bool wasClosed = closed(mesh);
    const Mesh before = mesh;
    const size_t triangles = mesh.indices.size() / 3;
    std::vector<std::pair<uint16_t, std::string>> names;
    for (uint16_t i = 0; i < looks.size(); ++i) names.emplace_back(i, set.preset == "auto" ? presetFor(looks[i]) : set.preset);
    std::vector<uint8_t> fresh;
    DamageReport report;
    auto t0 = std::chrono::steady_clock::now();
    damage(mesh, fresh, set, false, names, report);
    const double tDamage = ms(t0);
    for (const std::string& w : report.warnings) std::printf("      %s: %s\n", id.c_str(), w.c_str());
    check(!wasClosed || closed(mesh), id + " stays closed");
    check(degenerate(mesh) == 0, id + " degenerate triangles: " + std::to_string(degenerate(mesh)) + ", before " + std::to_string(degenerate(before)));
    check(fresh.size() == mesh.materials.size(), id + " fresh marks");
    const double v0 = volume(before), v1 = volume(mesh);
    check(v1 > v0 * 0.8 && v1 < v0 * 1.05, id + " volume " + std::to_string(v0) + " -> " + std::to_string(v1));
    // The smooth models have a few such normals of their own.
    check(facingAway(mesh) <= facingAway(before) + mesh.indices.size() / 200, id + " normals against the surface: " + std::to_string(facingAway(mesh)));
    check(mesh.indices.size() / 3 <= std::max<size_t>(triangles + 14000, 40000), id + " triangle budget");
    std::string error;
    t0 = std::chrono::steady_clock::now();
    if (!check(unwrap(mesh, fresh, error), id + " unwrap: " + error)) return false;
    const double tUnwrap = ms(t0);
    check(!wasClosed || closed(mesh), id + " closed after unwrap");
    t0 = std::chrono::steady_clock::now();
    const Painter painter(mesh, fresh, set);
    const double tPrepare = ms(t0);
    std::set<uint16_t> used;
    for (uint32_t i : mesh.indices) used.insert(mesh.materials[i]);
    for (uint16_t m : used) {
        check(uvsUsable(mesh, m), id + " has usable UVs for material " + std::to_string(m));
        slots[m] = {looks[m], size, painter.paint(m, looks[m], size)};
    }
    if (print)
        std::printf("%-14s %6zu -> %6zu triangles, %2d chips %2d dents, damage %4.0f ms, unwrap %5.0f ms, paint %4.0f + %5.0f ms (%zu materials)\n", id.c_str(), triangles,
                    mesh.indices.size() / 3, report.chips, report.dents, tDamage, tUnwrap, tPrepare, ms(t0) - tPrepare, used.size());
    return true;
}

static double cover(const std::vector<Layer>& layers, const std::string& name) {
    for (const Layer& l : layers)
        if (l.name == kLayerPrefix + name) {
            double sum = 0;
            for (const auto& p : l.pixels[BaseColor]) sum += p[3];
            return sum / (255.0 * l.pixels[BaseColor].size());
        }
    return 0;
}

int main(int argc, char** argv) {
    const std::string root = argv[1], sheets = argc > 2 ? argv[2] : "", only = argc > 3 ? argv[3] : ""; // one model, "box" or "seed"
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    if (only.empty() || only == "box") { // A straight edge measures 1, its border fades, and dividing the mesh changes nothing.
        Mesh box;
        std::vector<Look> looks;
        ModelGen::Output o;
        ModelGen::Error e;
        check(ModelGen::build("model b m\na = box 1,1,1\n", ModelGen::Quality::Game, o, e), "box builds: " + e.message + " | " + e.hint);
        box = {o.mesh.positions, o.mesh.normals, o.mesh.uvs, std::vector<uint16_t>(o.mesh.parts.size(), 0), o.mesh.indices};
        const Bounds b = bounds(box);
        const float top = b.hi.y;
        const Painter p(box, {}, {});
        const auto edge = p.probe({0.5f * (b.lo.x + b.hi.x), top, b.hi.z - 1e-5f}, {0, 1, 0}), centre = p.probe({0.5f * (b.lo.x + b.hi.x), top, 0.5f * (b.lo.z + b.hi.z)}, {0, 1, 0});
        const auto corner = p.probe({b.hi.x - 1e-5f, top, b.hi.z - 1e-5f}, {0, 1, 0});
        std::printf("box: edge %.3f corner %.3f centre %.3f open %.3f\n", edge.edge, corner.edge, centre.edge, centre.open);
        check(std::fabs(edge.edge - 1) < 0.02f && corner.edge > 0.98f && centre.edge == 0 && edge.crevice == 0 && centre.open > 0.99f, "box edge measure");
        Mesh fine = box;
        for (int r = 0; r < 3; ++r) { // every triangle into four
            Mesh n = fine;
            n.indices.clear();
            for (size_t t = 0; t < fine.indices.size(); t += 3) {
                uint32_t v[3] = {fine.indices[t], fine.indices[t + 1], fine.indices[t + 2]}, mid[3];
                for (int k = 0; k < 3; ++k) {
                    mid[k] = uint32_t(n.materials.size());
                    const uint32_t a = v[k], c = v[(k + 1) % 3];
                    for (int q = 0; q < 3; ++q) n.positions.push_back((fine.positions[3 * a + q] + fine.positions[3 * c + q]) / 2), n.normals.push_back(fine.normals[3 * a + q]);
                    n.uvs.insert(n.uvs.end(), {0, 0});
                    n.materials.push_back(0);
                }
                n.indices.insert(n.indices.end(), {v[0], mid[0], mid[2], mid[0], v[1], mid[1], mid[2], mid[1], v[2], mid[0], mid[1], mid[2]});
            }
            fine = n;
        }
        const Painter q(fine, {}, {});
        for (float d : {0.0f, 0.004f, 0.009f, 0.015f}) {
            const float a = p.probe({b.lo.x + 0.37f, top, b.hi.z - d - 1e-5f}, {0, 1, 0}).edge, c = q.probe({b.lo.x + 0.37f, top, b.hi.z - d - 1e-5f}, {0, 1, 0}).edge;
            check(std::fabs(a - c) < 0.02f, "border does not depend on the triangles: " + std::to_string(a) + " and " + std::to_string(c));
        }
    }

    if (only.empty() || only == "box") { // Boards with 14 mm grooves wear along the grooves, not all over; the end of the wall as before.
        const auto wall = [](const std::string& grooves) {
            Mesh m;
            ModelGen::Output o;
            ModelGen::Error e;
            check(ModelGen::build("model w m\nwall = box 7.5,2.6,0.15\n" + grooves, ModelGen::Quality::Game, o, e), "wall builds: " + e.message + " | " + e.hint);
            m = {o.mesh.positions, o.mesh.normals, o.mesh.uvs, std::vector<uint16_t>(o.mesh.parts.size(), 0), o.mesh.indices};
            return m;
        };
        const Mesh flat = wall(""), grooved = wall("- box 0.014,5.2,0.03 at=-3.6,0,0.075 line=49,0.15,0,0\n");
        const Painter p(flat, {}, {}), q(grooved, {}, {});
        const Bounds b = bounds(grooved);
        const float mid = 0.5f * (b.lo.y + b.hi.y);
        float worn = 0;
        const int n = 300;
        for (int i = 0; i < n; ++i) worn += q.probe({-0.36f + 0.15f * i / n, mid, b.hi.z}, {0, 0, 1}).edge > 0.25f;
        const float lip = q.probe({-0.0071f, mid, b.hi.z}, {0, 0, 1}).edge, board = q.probe({0.075f, mid, b.hi.z}, {0, 0, 1}).edge;
        std::printf("grooved wall: border %.3f m, worn share %.2f, lip %.2f, middle of a board %.2f\n", q.detail(), worn / n, lip, board);
        check(worn / n < 0.4f && lip > 0.5f && board == 0, "grooves do not wear the whole board");
        for (float d : {0.0f, 0.01f, 0.03f, 0.05f}) {
            const float x = b.hi.x - d - 1e-5f;
            const float a = p.probe({x, mid, b.lo.z}, {0, 0, -1}).edge, c = q.probe({x, mid, b.lo.z}, {0, 0, -1}).edge;
            check(std::fabs(a - c) < 1e-3f, "a plain corner keeps its border: " + std::to_string(a) + " and " + std::to_string(c));
        }
    }

    // Any other library model can be named on the command line.
    std::vector<std::string> ids = {"crate", "barrel", "sword", "bucket", "vase", "chair", "table", "brick_wall", "column", "sofa", "gear", "rock", "street_lamp", "bookshelf", "round_shield", "ladder"};
    if (!only.empty() && only != "box" && only != "seed") ids = {only};
    for (const std::string& id : ids) {
        if (!only.empty() && only != id) continue;
        Mesh clean;
        std::vector<Look> looks;
        if (!model(root, id, clean, looks)) continue;
        for (float amount : {0.55f, 1.0f, 0.25f}) {
            Mesh mesh = clean;
            Settings s;
            s.amount = amount;
            std::map<uint16_t, Slot> slots;
            if (age(id, mesh, looks, s, slots, amount == 0.55f) && !sheets.empty() && amount > 0.3f) draw(sheets + "/" + id + (amount > 0.9f ? "_1" : "_5") + ".ppm", mesh, slots);
        }
    }

    if (only.empty() || only == "seed") { // Same seed, same result; another seed, another one. Every slider only adds.
        Mesh clean;
        std::vector<Look> looks;
        if (model(root, "crate", clean, looks)) {
            const auto run = [&](Settings s) {
                Mesh m = clean;
                std::map<uint16_t, Slot> slots;
                age("crate", m, looks, s, slots, false, 256);
                return std::pair{m, slots.begin()->second.layers};
            };
            Settings s;
            s.preset = "painted_metal";
            const auto a = run(s), b = run(s);
            s.seed = 2;
            const auto c = run(s);
            check(a.first.positions == b.first.positions && a.second.size() == b.second.size() && a.second[0].pixels == b.second[0].pixels, "same seed gives the same result");
            check(a.first.positions != c.first.positions, "another seed gives another result");
            s = {};
            s.preset = "painted_metal", s.separate = true, s.chips = s.dents = 0;
            double last[6]{};
            for (float amount : {0.0f, 0.3f, 0.6f, 1.0f}) {
                s.amount = amount;
                const auto r = run(s);
                if (amount == 0) check(r.first.indices.size() == clean.indices.size(), "nothing happens to the shape at 0");
                int i = 0;
                std::printf("amount %.1f:", amount);
                for (const char* n : {"Edges", "Scratches", "Rust", "Dirt", "Dust", "Stains"}) {
                    const double v = cover(r.second, n);
                    std::printf("  %s %.3f", n, v);
                    check(amount == 0 ? v == 0 : v > last[i], std::string(n) + " grows with amount");
                    last[i++] = v;
                }
                std::printf("\n");
            }
        }
    }
    std::printf(failures ? "%d FAILED\n" : "ALL PASS\n", failures);
    return failures != 0;
}
