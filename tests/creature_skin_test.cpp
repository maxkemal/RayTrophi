// Fauna::Authoring::Kit::creatureSkin / paintSkin. Build with CreatureSkin.cpp only.
// An argument writes the painted deer as raw data for a preview: creature_skin_test out.bin
#include "../RayTrophiStudio/source/src/Fauna/Authoring/CreatureSkin.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>

using namespace Fauna::Authoring;
using namespace Fauna::Authoring::Kit;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cout << "FAIL " << what << "\n";
    }
}

struct Body {
    CreatureSource source;
    std::vector<SkinPart> parts;
    SkinSettings settings;
};

Body deer(float cannon = 0.013f, float legSpread = 0.11f) {
    Body d;
    auto& s = d.source;
    s.materials.push_back({"coat"});
    const auto root = joint(s, "pelvis", -1, {0, 1, -0.4f});
    const auto chest = joint(s, "chest", root, {0, 0, 0.7f});
    const auto neck = joint(s, "neck", chest, {0, 0.1f, 0.15f});
    const auto head = joint(s, "head", neck, {0, 0.4f, 0.25f});
    d.settings.regions = {{"trunk", 0.09f, {0, 1, 0}}};
    d.settings.triangles = {14000, 4500, 1400};
    auto add = [&](Point a, Point b, float ra, float rb, uint16_t j, uint16_t region, float detail = 1) {
        SkinPart p;
        p.a = a; p.b = b; p.radiusA = ra; p.radiusB = rb; p.joint = j; p.region = region;
        p.detail = detail; p.fur = 0.02f;
        d.parts.push_back(p);
        return d.parts.size() - 1;
    };
    d.parts[add({0, 1.0f, -0.45f}, {0, 1.0f, 0}, .19f, .21f, root, 0)].flat = {1, 0, 0};
    d.parts[add({0, 1.0f, 0}, {0, 0.98f, 0.33f}, .21f, .2f, chest, 0)].flat = {1, 0, 0};
    d.parts[0].flatten = d.parts[1].flatten = 0.8f;
    add({0, 1.05f, 0.42f}, {0, 1.42f, 0.66f}, .13f, .075f, neck, 0);
    add({0, 1.5f, 0.72f}, {0, 1.42f, 0.98f}, .075f, .035f, head, 0, 3);
    for (int side = -1; side <= 1; side += 2) {
        for (int hind = 0; hind < 2; ++hind) {
            const auto region = uint16_t(d.settings.regions.size());
            d.settings.regions.push_back({std::string(side < 0 ? "right" : "left") + (hind ? "_hind" : "_front"), 0.07f, {0, 0, 1}});
            const float x = side * legSpread, z = hind ? -0.42f : 0.3f;
            const auto upper = joint(s, d.settings.regions.back().name + ".upper", hind ? root : chest, {x, -0.1f, 0});
            const auto lower = joint(s, d.settings.regions.back().name + ".lower", upper, {0, -0.35f, 0});
            add({x, 0.9f, z}, {x, 0.55f, z + (hind ? -.08f : 0)}, .085f, .035f, upper, region);
            add({x, 0.55f, z + (hind ? -.08f : 0)}, {x, 0.09f, z}, .026f, cannon, lower, region);
            add({x, 0.08f, z}, {x, 0.025f, z + 0.035f}, cannon * 1.3f, .025f, lower, region, 2);
        }
    }
    const auto tail = uint16_t(d.settings.regions.size());
    d.settings.regions.push_back({"tail", 0.03f, {0, 0, -1}});
    add({0, 1.1f, -0.6f}, {0, 0.95f, -0.72f}, .035f, .02f, root, tail);
    for (int side = -1; side <= 1; side += 2) {
        const auto ear = uint16_t(d.settings.regions.size());
        d.settings.regions.push_back({"ear", 0.02f, {0, 0, 1}});
        auto& p = d.parts[add({side * .05f, 1.55f, .69f}, {side * .17f, 1.62f, .66f}, .03f, .022f, head, ear, 2)];
        p.flat = {0, 0, 1};
        p.flatten = 0.35f;
    }
    return d;
}

// Vertices at one place are one point: the texture seam splits them.
bool sound(const Level& level) {
    std::map<std::array<float, 3>, uint32_t> ids;
    std::vector<uint32_t> id;
    for (const auto& v : level.vertices) {
        id.push_back(ids.try_emplace({v.position[0], v.position[1], v.position[2]}, uint32_t(ids.size())).first->second);
    }
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (size_t i = 0; i < level.indices.size(); i += 3) {
        for (int k = 0; k < 3; ++k) {
            const auto a = id[level.indices[i + k]], b = id[level.indices[i + (k + 1) % 3]];
            if (a == b || ++edges[{a, b}] > 1) return false;
        }
    }
    for (const auto& [e, n] : edges) if (!edges.contains({e.second, e.first})) return false;
    return !edges.empty();
}

Point at(const float* p) { return {p[0], p[1], p[2]}; }
} // namespace

int main(int argc, char** argv) {
    Body d = deer();
    std::string error;
    SkinReport report;
    const auto start = std::chrono::steady_clock::now();
    const bool ok = creatureSkin(d.source, d.parts, d.settings, error, &report);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(ok, "deer: " + error);
    if (!ok) return 1;
    std::cout << "deer " << ms << " ms, cell " << report.cell << " m, fine " << report.fineTriangles
              << ", texture edge " << report.uvMetres << " m, handles " << report.handles << "\n";
    check(report.handles == 0, "no handles");
    for (int k = 0; k < 3; ++k) {
        const Level& level = d.source.levels[k];
        const size_t triangles = level.indices.size() / 3;
        check(triangles <= d.settings.triangles[k] && triangles > d.settings.triangles[k] * 0.98, "triangle count " + std::to_string(triangles));
        check(sound(level), "closed level " + std::to_string(k));
        float hoof[4] = {9, 9, 9, 9}, away = 0;
        double worst = 1;
        for (const auto& v : level.vertices) {
            const int leg = (v.position[0] > 0) + 2 * (v.position[2] > 0);
            hoof[leg] = (std::min)(hoof[leg], v.position[1]);
            float sum = 0;
            for (int i = 0; i < 4; ++i) {
                sum += v.weight[i];
                const auto& name = d.source.joints[v.joint[i]].name;
                // Clear of the belly (0.79 m) a leg may only follow its own joints.
                if (v.weight[i] > 0 && v.position[1] < 0.62f) {
                    const std::string own = std::string(v.position[0] < 0 ? "right" : "left") + (v.position[2] > 0 ? "_front" : "_hind");
                    check(name.starts_with(own), "weight leaks to " + name);
                }
            }
            check(std::abs(sum - 1) < 1e-4f, "weight sum");
            check(v.uv[0] >= 0 && v.uv[0] <= 1 && v.uv[1] >= 0 && v.uv[1] <= 1, "uv range");
            check(std::abs(dot(at(v.normal), at(v.normal)) - 1) < 1e-3f, "unit normal");
        }
        for (const float h : hoof) check(std::abs(h) < 0.012f, "hoof height " + std::to_string(h) + " level " + std::to_string(k));
        // Outward winding, volume and texture density.
        double volume = 0;
        std::vector<double> density;
        for (size_t i = 0; i < level.indices.size(); i += 3) {
            const auto &a = level.vertices[level.indices[i]], &b = level.vertices[level.indices[i + 1]], &c = level.vertices[level.indices[i + 2]];
            const Point n = cross(at(b.position) - at(a.position), at(c.position) - at(a.position));
            volume += dot(at(a.position), n) / 6;
            const double uv = std::abs((b.uv[0] - a.uv[0]) * (c.uv[1] - a.uv[1]) - (c.uv[0] - a.uv[0]) * (b.uv[1] - a.uv[1])) * report.uvMetres * report.uvMetres;
            const double area = std::sqrt(dot(n, n));
            if (area > 1e-7) density.push_back(uv / area);
            const Point mean = at(a.normal) + at(b.normal) + at(c.normal);
            if (dot(mean, n) < 0) away += float(area);
            worst = (std::min)(worst, area);
        }
        std::sort(density.begin(), density.end());
        std::cout << "level " << k << ": " << triangles << " tris, " << level.vertices.size() << " verts, volume " << volume
                  << ", uv density p5/p50/p95 " << density[density.size() / 20] << "/" << density[density.size() / 2] << "/"
                  << density[density.size() * 19 / 20] << ", inverted normal area " << away << "\n";
        check(volume > 0.10 && volume < 0.25, "volume");
        check(density[density.size() / 2] > 0.7 && density[density.size() / 2] < 1.4, "uv density");
        check(away < 0.01f, "normals face outward");
    }

    // Two far apart places must not share a texel.
    constexpr int size = 512;
    std::vector<Point> owner(size * size, Point{99, 0, 0});
    size_t painted = 0, clash = 0;
    std::string why;
    check(paintSkin(d.source, 0, size, [&](const SkinSample& s) {
        const bool belly = s.position.y < 0.88f && s.normal.y < 0.1f;
        const float spot = std::sin(s.position.x * 60) * std::sin(s.position.y * 60) * std::sin(s.position.z * 60);
        Paint p{0.50f, 0.30f, 0.15f, 1};
        if (spot > 0.35f && s.position.y > 1) p = {0.9f, 0.8f, 0.65f, 1};
        if (belly || s.position.y < 0.12f) p = {0.2f, 0.14f, 0.1f, 1};
        return p;
    }, why), why);
    const Level& top = d.source.levels[0];
    for (size_t i = 0; i < top.indices.size(); i += 3) {
        float u = 0, v = 0;
        Point p{};
        for (int k = 0; k < 3; ++k) {
            const auto& q = top.vertices[top.indices[i + k]];
            u += q.uv[0] / 3; v += q.uv[1] / 3;
            p = p + at(q.position) * (1.f / 3);
        }
        Point& o = owner[int(v * size) * size + int(u * size)];
        if (o.x != 99) {
            ++painted;
            const bool far = dot(o - p, o - p) > 0.05f * 0.05f;
            clash += far;
            if (far) std::cout << "  " << o.x << "," << o.y << "," << o.z << " and " << p.x << "," << p.y << "," << p.z << "\n";
        }
        o = p;
    }
    std::cout << "shared texels " << painted << ", from distant places " << clash << "\n";
    check(clash * 200 <= painted + 200, "texture overlap");

    Body again = deer();
    check(creatureSkin(again.source, again.parts, again.settings, error), error);
    for (int k = 0; k < 3; ++k) {
        const auto &a = d.source.levels[k], &b = again.source.levels[k];
        check(a.indices == b.indices && a.vertices.size() == b.vertices.size() &&
              !std::memcmp(a.vertices.data(), b.vertices.data(), a.vertices.size() * sizeof(SkinVertex)), "same bytes");
    }

    Body quick = deer();
    quick.settings.draft = true;
    const auto t0 = std::chrono::steady_clock::now();
    check(creatureSkin(quick.source, quick.parts, quick.settings, error, &report) && report.handles == 0, "draft " + error);
    std::cout << "draft " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()
              << " ms, cell " << report.cell << "\n";
    for (const auto& level : quick.source.levels) check(sound(level), "draft closed");
    Body strong = deer(); // a shoulder muscle changes the shape, not the texture chain
    SkinPart shoulder = strong.parts[1];
    shoulder.a = {0.14f, 1.02f, 0.25f};
    shoulder.b = {0.15f, 0.85f, 0.3f};
    shoulder.radiusA = shoulder.radiusB = 0.1f;
    shoulder.muscle = true;
    strong.parts.push_back(shoulder);
    check(creatureSkin(strong.source, strong.parts, strong.settings, error), "muscle " + error);

    auto refused = [&](Body b, const std::string& word) {
        std::string e;
        const bool made = creatureSkin(b.source, b.parts, b.settings, e);
        check(!made && e.find(word) != std::string::npos && b.source.levels[0].vertices.empty(), "refuse " + word + ", got: " + e);
    };
    Body loose = deer();
    for (auto& p : loose.parts) if (loose.settings.regions[p.region].name == "tail") { p.a.z -= 1; p.b.z -= 1; }
    refused(loose, "tail: not attached");
    Body poor = deer();
    poor.settings.triangles[2] = 70;
    refused(poor, "levels[2]");
    Body hair = deer(0.0005f);
    refused(hair, "too thin");
    Body fused = deer(0.013f, 0.02f); // thighs and feet grow together
    SkinReport r;
    std::string fusedError;
    check(!creatureSkin(fused.source, fused.parts, fused.settings, fusedError, &r) || r.handles > 0 ||
          !fusedError.empty(), "touching legs are reported");
    std::cout << "touching legs: handles " << r.handles << " " << fusedError << "\n";

    if (argc > 1) {
        std::ofstream out(argv[1], std::ios::binary);
        const auto put = [&](uint32_t n) { out.write(reinterpret_cast<const char*>(&n), 4); };
        for (const auto& level : d.source.levels) {
            put(uint32_t(level.vertices.size()));
            put(uint32_t(level.indices.size()));
            for (const auto& v : level.vertices) out.write(reinterpret_cast<const char*>(v.position), 32);
            out.write(reinterpret_cast<const char*>(level.indices.data()), level.indices.size() * 4);
        }
        put(size);
        out.write(reinterpret_cast<const char*>(d.source.images[0].rgba.data()), size * size * 4);
    }
    std::cout << (failures ? "FAILED " : "PASS ") << failures << "\n";
    return failures != 0;
}
