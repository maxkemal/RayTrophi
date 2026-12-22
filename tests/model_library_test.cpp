// Builds every library model at every quality, at its defaults and with each parameter near both
// ends of its range. Standalone: scripts\test\build_model_library_test.bat
#include "ModelGen/ModelGen.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <atomic>
#include <cstdarg>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>

using namespace ModelGen;
namespace fs = std::filesystem;

static std::atomic<int> failures{0};
static thread_local std::string report; // one model's lines stay together
static void print(const char* format, ...) {
    char text[600];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    report += text;
}
static void check(bool ok, const std::string& what) {
    if (!ok) print("[FAIL] %s\n", what.c_str());
    failures += !ok;
}

// Every edge is shared by exactly two triangles in opposite directions.
static bool closed(const Mesh& m) {
    std::map<std::array<float, 3>, uint32_t> ids;
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    std::vector<uint32_t> weld(m.positions.size() / 3);
    for (size_t i = 0; i < weld.size(); ++i)
        weld[i] = ids.emplace(std::array<float, 3>{m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]}, uint32_t(ids.size())).first->second;
    for (size_t t = 0; t < m.indices.size(); ++t) {
        const uint32_t a = weld[m.indices[t]], b = weld[m.indices[t % 3 == 2 ? t - 2 : t + 1]];
        if (a == b) return false;
        ++edges[{a, b}];
    }
    for (const auto& e : edges) {
        const auto back = edges.find({e.first.second, e.first.first});
        if (back == edges.end() || back->second != e.second) return false;
    }
    return !m.indices.empty();
}

int main(int argc, char** argv) {
    const fs::path root = argc > 1 ? argv[1] : "RayTrophiStudio/assets/models";
    const std::string sheets = argc > 2 ? argv[2] : "";
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(root))
        if (entry.path().extension() == ".model") files.push_back(entry.path());
    const size_t models = files.size();
    std::atomic<int> builds{0};
    const auto test = [&](const fs::path& path) {
        const std::string id = path.stem().string();
        std::ifstream file(path, std::ios::binary);
        const std::string source{std::istreambuf_iterator<char>(file), {}};
        Header header;
        Error e;
        if (!readHeader(source, header, e)) {
            check(false, id + ": line " + std::to_string(e.line) + " " + e.message + " | " + e.hint);
            return;
        }
        check(header.name == id && !header.title.empty() && !header.about.empty() && !header.parameters.empty(), id + ": header");
        const auto run = [&](const std::string& text, const std::string& what, Quality q, Output& o) {
            ++builds;
            if (!build(text, q, o, e)) return check(false, what + ": line " + std::to_string(e.line) + " " + e.message + " | " + e.hint), false;
            check(closed(o.mesh), what + ": not closed");
            check(o.volume > 0, what + ": no volume");
            check(o.warnings.empty(), what + ": " + (o.warnings.empty() ? "" : o.warnings[0]));
            check(std::fabs(o.min[1]) < 1e-6 * (o.max[1] - o.min[1]) + 1e-9 || id == "elbow", what + ": does not stand on y=0, min " + std::to_string(o.min[1]));
            return true;
        };
        for (const Quality q : {Quality::Mobile, Quality::Game, Quality::Cinematic}) {
            Output o;
            if (!run(source, id + " " + qualityName(q), q, o)) continue;
            if (q == Quality::Mobile) print("%-16s %zu", id.c_str(), o.mesh.indices.size() / 3);
            else print(" / %zu", o.mesh.indices.size() / 3);
            if (q == Quality::Cinematic) print(" triangles, %d holes\n", o.throughHoles);
            if (q == Quality::Game && !sheets.empty()) {
                std::vector<uint8_t> rgb;
                int w = 0, h = 0;
                renderSheet(o, {"iso"}, 256, rgb, w, h, e.message);
                std::ofstream out(sheets + "/" + id + ".ppm", std::ios::binary);
                out << "P6 " << w << " " << h << " 255\n";
                out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
            }
        }
        for (const Parameter& p : header.parameters) {
            // Sizes up to a kilometre are allowed, but only shapes a person would ask for are built:
            // at most 20 times smaller or larger than the default.
            const double base = std::max(std::fabs(p.value), 1e-9);
            for (const double want : {p.value > 0 ? std::max(p.min, base / 20) : p.min, p.value > 0 ? std::min(p.max, base * 20) : std::min(p.max, 0.5)}) {
                std::string text;
                std::vector<std::string> adjusted;
                const std::string what = id + " " + p.name + "=" + std::to_string(want);
                if (!setParameters(source, {{p.name, want}}, true, text, adjusted, e)) {
                    check(false, what + ": " + e.message + " | " + e.hint);
                    continue;
                }
                for (const Quality q : {Quality::Mobile, Quality::Game}) {
                    Output o;
                    run(text, what + " " + qualityName(q), q, o);
                }
            }
        }
        // Several settings changed at once, as a person dragging sliders would leave them.
        std::mt19937 random(7);
        for (int round = 0; round < 12; ++round) {
            std::map<std::string, double> values;
            std::string what = id;
            for (const Parameter& p : header.parameters) {
                const double u = double(random()) / 4294967295.0;
                double v = p.value > 0 ? std::clamp(p.value * std::pow(3.0, 2 * u - 1), p.min, p.max) : p.min + u * (std::min(p.max, p.min + 1) - p.min);
                if (p.whole) v = std::clamp(std::round(v), p.min, p.max);
                values[p.name] = v;
                what += " " + p.name + "=" + std::to_string(v);
            }
            std::string text;
            std::vector<std::string> adjusted;
            if (!setParameters(source, values, true, text, adjusted, e)) {
                check(false, what + ": " + e.message + " | " + e.hint);
                continue;
            }
            Output o;
            run(text, what, Quality::Mobile, o);
        }
    };
    std::atomic<size_t> next{0};
    std::mutex output;
    std::vector<std::thread> workers;
    for (int i = 0; i < 6; ++i)
        workers.emplace_back([&] {
            for (size_t k; (k = next++) < files.size();) {
                test(files[k]);
                const std::lock_guard<std::mutex> lock(output);
                std::fputs(report.c_str(), stdout);
                report.clear();
            }
        });
    for (std::thread& w : workers) w.join();
    check(models >= 86, "library folder");

    // Parameter rules.
    const std::string t = "# title: T\nmodel t mm\nlet d=10  #: Outer | 1..100\nlet w=d*0.2  #: Wall | 0.1..d*0.45\nlet n=4  #: Count | 1..8 int\nbody = cyl d=d id=d-2*w h=n\n";
    std::string out;
    std::vector<std::string> adjusted;
    Error e;
    Header h;
    Output o;
    check(setParameters(t, {{"d", 50}}, false, out, adjusted, e) && readHeader(out, h, e) && std::fabs(h.parameters[1].value - 10) < 1e-9 && adjusted.empty(), "an expression default follows");
    check(setParameters(t, {{"w", 4}}, false, out, adjusted, e) && setParameters(out, {{"d", 5}}, false, out, adjusted, e) && adjusted.size() == 1 && readHeader(out, h, e) && std::fabs(h.parameters[1].value - 2.25) < 1e-9, "an unnamed value follows its range");
    check(!setParameters(t, {{"d", 500}}, false, out, adjusted, e) && e.message.find("range") != std::string::npos, "out of range is refused");
    check(!setParameters(t, {{"n", 2.5}}, false, out, adjusted, e), "whole numbers only");
    check(!setParameters(t, {{"x", 1}}, false, out, adjusted, e) && e.hint == "d, n, w", "unknown parameter lists the known ones");
    check(patch(t, "let d=20\n", out, e) && readHeader(out, h, e) && h.parameters.size() == 3 && h.parameters[0].value == 20 && h.title == "T", "a patch keeps label and range");
    check(patch(t, "let d=200\n", out, e) && !build(out, Quality::Game, o, e) && e.line == 3, "a build checks the range");
    check(renameModel(t, "t_2", out, e) && readHeader(out, h, e) && h.name == "t_2" && h.unit == "mm" && !renameModel(t, "a b", out, e), "rename");
    check(!readHeader("model t mm\nlet a=1 b=2 #: X | 0..1\nb = box 1,1,1\n", h, e) && !readHeader("model t mm\nlet a=1 #: X\nb = box 1,1,1\n", h, e), "malformed parameter lines are refused");
    check(build("model t mm\nb = cyl d=20 h=10 sides=6 id=10\n", Quality::Mobile, o, e) && o.throughHoles == 1 && std::fabs(o.max[2] - 10 * std::cos(3.14159265358979 / 6)) < 1e-6, "hexagon");
    check(build("model t mm\nb = cyl d=20 h=10 sides=6 wall=2\n", Quality::Game, o, e) && closed(o.mesh), "hollow prism");
    check(!build("model t mm\nb = cyl d=20 h=10 sides=2.5\n", Quality::Game, o, e) && !build("model t mm\nb = cyl d=20 h=10 sides=3 id=11\n", Quality::Game, o, e), "bad prisms are refused");

    const std::string copies = "model t m\nb = box 1,1,1 at=0,.5,0 line=4,2,0,0";
    Output still, moved, again;
    check(build(copies + "\n", Quality::Game, still, e) && build(copies + " jitter=.1,5,3\n", Quality::Game, moved, e) && build(copies + " jitter=.1,5,3\n", Quality::Game, again, e) &&
              closed(moved.mesh) && moved.mesh.positions == again.mesh.positions && std::fabs(moved.volume - still.volume) < 1e-6 && moved.max[0] != still.max[0] && std::fabs(moved.max[0] - still.max[0]) < 0.25, "jitter moves copies a little and repeats exactly");
    check(build("model t m\nr = rock 2,1,3 seed=5 flat=.3\n", Quality::Mobile, o, e) && closed(o.mesh) && std::fabs(o.max[0] - 1) < 1e-5 && std::fabs(o.max[1] - 0.5) < 1e-5 && std::fabs(o.max[2] - 1.5) < 1e-5, "a rock fills its box");
    check(!build("model t m\nr = rock 1,1,1 seed=.5\n", Quality::Mobile, o, e) && !build("model t m\nb = box 1,1,1 jitter=-1\n", Quality::Mobile, o, e), "bad rock and jitter values are refused");
    check(build("model t m\nlet a=floor(2.7)+ceil(2.1)\nb = box a,1,1\nmat b glass=.9\n", Quality::Mobile, o, e) && std::fabs(o.max[0] - 2.5) < 1e-6 && std::fabs(o.materials.back().glass - .9f) < 1e-6f, "floor, ceil and glass");

    const auto volume = [&](const char* line, double want, double slack) {
        const std::string text = std::string("model t m\n") + line + "\n";
        const bool good = build(text, Quality::Cinematic, o, e) && closed(o.mesh) && o.warnings.empty() && std::fabs(o.volume - want) <= slack * want;
        check(good, std::string(line) + ": volume " + std::to_string(o.volume) + " " + e.message);
    };
    const double pi = 3.14159265358979;
    volume("b = box 2,2,2\n& cyl d=2 h=4", 2 * pi, 2e-3);
    volume("b = box 2,2,2\n& sphere d=1 at=.5,0,0", pi / 6, 4e-3);
    volume("b = extrude -1,-1 1,-1 1,1 -1,1 depth=3 top=0", 4, 1e-6);
    volume("b = extrude -1,-1 1,-1 1,1 -1,1 depth=3 top=.5", 7, 1e-6);
    volume("b = extrude -1,-1 1,-1 1,1 -1,1 depth=3 twist=90", 12, 2e-2);
    volume("b = helix d=2 h=3 turns=5 t=.2", pi * 0.01 * std::hypot(10 * pi, 3), 1e-2);
    volume("b = hull 0,0,0,.5 0,2,0,.5", pi / 6 + pi / 2, 4e-3);
    volume("b = hull 0,0,0 1,0,0 0,1,0 0,0,1", 1.0 / 6, 1e-6);
    for (const char* bad : {"b = helix d=2 h=1 turns=9 t=.2", "b = hull 0,0,0 1,0,0 0,1,0", "b = extrude 0,0 1,0 0,1 depth=1 top=0,1", "b = box 1,1,1\n& hole d=.2 on=top", "b = box 1,1,1\n& box 1,1,1 at=3,0,0"})
        check(!build(std::string("model t m\n") + bad + "\n", Quality::Mobile, o, e) && !e.message.empty(), std::string("refused: ") + bad);
    check(patch("model t m\nb = box 1,1,1\n& sphere d=1.2\n", "b = box 2,1,1\n", out, e) && out.find("& sphere") != std::string::npos, "a patch keeps & lines");

    std::fputs(report.c_str(), stdout);
    std::printf("\n%zu models, %d builds, %d failed\n", models, builds.load(), failures.load());
    return failures != 0;
}
