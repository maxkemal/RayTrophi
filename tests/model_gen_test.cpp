// Standalone checks for ModelGen. No scene, no GPU.
//   scripts\test\build_model_gen_test.bat          builds build_tools\model_gen_test.exe and runs it
//   model_gen_test.exe file.model [quality] [out.ppm]   compiles one file and prints the report
#include "ModelGen/ModelGen.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

using namespace ModelGen;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}
static bool make(const std::string& text, Output& out, Quality q = Quality::Game) {
    Error e;
    if (build(text, q, out, e)) return true;
    std::printf("  line %d: %s | %s\n", e.line, e.message.c_str(), e.hint.c_str());
    return false;
}
static Error fails(const std::string& text) {
    Output out;
    Error e;
    if (build(text, Quality::Game, out, e)) e = {-1, "built", {}};
    std::printf("  -> line %d: %s | %s\n", e.line, e.message.c_str(), e.hint.c_str());
    return e;
}
static bool near(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fabs(b); }
static bool warns(const Output& o, const char* text) {
    for (const auto& w : o.warnings)
        if (w.find(text) != std::string::npos) return true;
    return false;
}
static void show(const Output& o) {
    std::printf("  %s %gx%gx%g %s tris=%zu verts=%zu volume=%.5g holes=%d", o.name.c_str(), o.max[0] - o.min[0], o.max[1] - o.min[1],
                o.max[2] - o.min[2], o.unit.c_str(), o.mesh.indices.size() / 3, o.mesh.parts.size(), o.volume, o.throughHoles);
    for (const auto& w : o.warnings) std::printf("\n    warning: %s", w.c_str());
    std::printf("\n");
}
// Independent of the compiler's own checks: closed by position, no zero-area triangle, normals agree.
static bool sound(const Output& o) {
    const Mesh& m = o.mesh;
    std::map<std::array<float, 3>, uint32_t> id;
    std::vector<uint32_t> v;
    for (size_t i = 0; i < m.parts.size(); ++i)
        v.push_back(id.emplace(std::array<float, 3>{m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]}, uint32_t(id.size())).first->second);
    std::map<std::pair<uint32_t, uint32_t>, int> edge;
    size_t flat = 0, against = 0;
    double volume = 0;
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        double p[3][3], n[3] = {0, 0, 0};
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = m.indices[t + k];
            ++edge[{v[a], v[m.indices[t + (k + 1) % 3]]}];
            for (int j = 0; j < 3; ++j) p[k][j] = m.positions[3 * a + j], n[j] += m.normals[3 * a + j];
        }
        double u[3], w[3];
        for (int j = 0; j < 3; ++j) u[j] = p[1][j] - p[0][j], w[j] = p[2][j] - p[0][j];
        const double c[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        if (c[0] * c[0] + c[1] * c[1] + c[2] * c[2] <= 0) ++flat;
        if (c[0] * n[0] + c[1] * n[1] + c[2] * n[2] < 0) ++against;
        volume += (p[0][0] * c[0] + p[0][1] * c[1] + p[0][2] * c[2]) / 6;
    }
    size_t open = 0;
    for (const auto& e : edge) {
        const auto back = edge.find({e.first.second, e.first.first});
        if (back == edge.end() || back->second != e.second) ++open;
    }
    const double expect = o.volume * std::pow(o.metresPerUnit, 3);
    const bool ok = !open && !flat && !against && near(volume, expect, 1e-3);
    if (!ok) std::printf("  open edges=%zu flat=%zu reversed normals=%zu volume=%g expected=%g\n", open, flat, against, volume, expect);
    return ok;
}

static const char* kBracket = "model bracket mm\n"
                              "body = extrude 0,0 120,0 120,10 10,10 10,80 0,80 depth=60 round=3 fillet=8\n"
                              "- hole d=12 at=70,5,0 grid=2,2,50,30\n"
                              "- hole d=10 axis=x at=5,55,0 grid=1,2,0,30\n";
static const char* kMotor = "model motor mm\n"
                            "body = cyl d=180 h=240 axis=z round=3\n"
                            "fins = box 4,24,190 on=body.side ring=32\n"
                            "front = cyl d=188 h=14 round=2 on=body.top\n"
                            "- hole d=8 on=top ring=6,75 depth=10\n"
                            "rear = cyl d=188 h=14 round=2 on=body.bottom\n"
                            "shaft = cyl d=25 h=60 bevel=2 on=front.top\n"
                            "feet = box 60,30,60 on=body.side(-90) sink=6 line=2,0,0,120 move=0,0,-60\n"
                            "- hole d=12 on=top\n"
                            "terminal = box 60,40,80 round=5 on=body.side(90) sink=8\n"
                            "mat shaft color=.7,.7,.7 rough=.25 metal=1\n"
                            "mat * color=.1,.25,.4 rough=.5\n";
static const char* kPipe = "model elbow mm\n"
                           "run = pipe 0,0,0 0,120,0 100,120,0 100,120,90 d=40 id=32 bend=45\n"
                           "flange = cyl d=80 h=10 round=1 on=run.start sink=10\n"
                           "- hole d=9 on=top ring=4,30\n"
                           "cut bore = cyl d=32 h=30 at=0,0,0\n";

static int compileFile(int argc, char** argv) {
    std::ifstream in(argv[1], std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    Quality q = Quality::Game;
    if (argc > 2 && !parseQuality(argv[2], q)) return std::printf("quality: mobile, game, cinematic\n"), 2;
    Output o;
    const auto start = std::chrono::steady_clock::now();
    if (!make(text.str(), o, q)) return 1;
    std::printf("%.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    show(o);
    if (!sound(o)) return 1;
    if (argc > 3) {
        std::vector<uint8_t> rgb;
        int w = 0, h = 0;
        std::string error;
        if (!renderSheet(o, {"iso", "back_iso", "front", "top"}, 420, rgb, w, h, error)) return 1;
        std::ofstream f(argv[3], std::ios::binary);
        f << "P6 " << w << " " << h << " 255\n";
        f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1) return compileFile(argc, argv);
    Output o, p;

    check(make("model a mm\nb = box 10,20,30\n", o) && near(o.volume, 6000, 1e-9) && sound(o), "box volume");
    check(o.mesh.indices.size() == 36 && o.mesh.parts.size() == 24, "box is 12 triangles with hard edges");
    check(make("model a mm\nb = cyl d=20 h=50\n", o, Quality::Cinematic) && near(o.volume, 3.14159265 * 100 * 50, 1e-3) && sound(o), "cylinder volume");
    check(make("model a mm\nb = cyl d=20 h=50 d2=10 round=1\n", o) && sound(o), "rounded cone");
    check(make("model a mm\nb = box 40,30,20 round=4\n", o) && near(o.max[0], 20, 1e-6) && sound(o), "rounded box keeps its size");
    check(make("model a mm\nb = box 40,30,20 bevel=4\n", o) && sound(o), "beveled box");
    check(make("model a mm\nb = sphere 5,10,15\nc = capsule d=8 h=60 at=0,0,0\nt = torus d=60 t=8 at=0,20,0\n", o) && sound(o), "sphere, capsule, torus");

    for (const char* open : {"top", "bottom", "both"}) {
        const std::string text = std::string("model a mm\nb = box 60,40,50 round=6 wall=3 open=") + open + "\n";
        check(make(text, o) && sound(o) && o.warnings.empty() && o.throughHoles == (std::strcmp(open, "both") ? 0 : 1), text.c_str() + 11);
        const std::string can = std::string("model a mm\nb = cyl d=60 d2=40 h=50 wall=3 open=") + open + "\n";
        check(make(can, o) && sound(o) && o.warnings.empty() && o.throughHoles == (std::strcmp(open, "both") ? 0 : 1), can.c_str() + 11);
    }
    check(make("model a mm\nb = box 60,40,50 wall=3 open=none\n", o) && warns(o, "sealed"), "sealed cavity is reported");

    check(make(kBracket, o) && sound(o) && o.throughHoles == 6 && o.warnings.empty(), "bracket has six holes");
    show(o);
    check(make(kMotor, o) && sound(o) && o.warnings.empty() && o.throughHoles == 0, "motor is one closed piece; foot holes end at the body");
    show(o);
    check(make(kPipe, o) && sound(o) && o.warnings.empty() && o.throughHoles == 5, "pipe is open at both ends, flange drilled");
    show(o);

    for (const char* axis : {"x", "z"})
        check(make(std::string("model a mm\nb = cyl d=20 h=60 axis=") + axis + "\nc = box 4,10,4 on=b.side(90)\n", o) && near(o.max[1], 20, 2e-2) && near(o.min[1], -10, 1e-3),
              "side(90) is up on a lying cylinder");

    size_t previous = 0;
    for (const Quality q : {Quality::Mobile, Quality::Game, Quality::Cinematic}) {
        const auto start = std::chrono::steady_clock::now();
        const bool ok = make(kMotor, p, q) && sound(p) && p.warnings.empty() && p.mesh.indices.size() > previous;
        std::printf("  %s: %zu tris, %.1f ms\n", qualityName(q), p.mesh.indices.size() / 3,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        previous = p.mesh.indices.size();
        check(ok, "motor quality ladder");
        check(near(p.max[2] - p.min[2], o.name.empty() ? 0 : 240 + 28 + 60, 2e-3), "length is the same at every quality");
    }
    Output again;
    check(make(kMotor, again, Quality::Cinematic) && again.mesh.positions == p.mesh.positions && again.mesh.indices == p.mesh.indices, "same text gives the same mesh");

    // Silent failures the report must name.
    check(make("model a mm\nb = box 10,10,10\nc = box 5,5,5 at=30,0,0\n", o) && warns(o, "separate pieces") && warns(o, "c"), "loose part is named");
    check(make("model a mm\nb = box 10,10,10\nc = box 5,5,5\n", o) && warns(o, "hidden"), "buried part is named");
    check(make("model a mm\nb = box 10,10,10\n- hole d=2 at=50,0,0\n", o) && warns(o, "removes nothing"), "a cut that misses is named");
    check(make("model a mm\nb = box 100,10,100\ns = box 20,2,20 on=b.top line=3,30,0,0 move=-30,0,0 mirror=z\n", o) && sound(o), "line and mirror");
    check(make("model a mm\nb = box 50,10,50\nc = box 10,10,10 on=b.top\nd = box 10,10,10 on=b.front\ne = box 10,10,10 on=b.left\nf = box 10,10,10 on=b.bottom\ng = box 10,10,10 on=b.right\nh = box 10,10,10 on=b.back\n", o) &&
              sound(o) && o.warnings.empty() && near(o.max[0], 35, 1e-3) && near(o.min[0], -35, 1e-3) && near(o.max[1], 15, 1e-3) && near(o.min[1], -15, 1e-3) && near(o.max[2], 35, 1e-3),
          "on= seats a part on all six faces");
    for (const Quality q : {Quality::Mobile, Quality::Game, Quality::Cinematic})
        check(make("model a mm\nb = cyl d=180 h=240 axis=z\nf = box 4,24,190 on=b.side ring=32\nc = cyl d=20 h=30 round=2 on=b.top\n- hole d=5 on=top depth=9\n", o, q) && sound(o) &&
                  near(o.max[0], 114, 1e-6) && near(o.max[1], 114, 1e-6) && near(o.max[2], 150, 1e-6),
              "a seated part stands out by its full height at every quality");
    check(make("model a mm\nb = box 10,10,10\nc = cyl d=8 h=20 axis=x on=b.top\n- hole d=2 at=0,5,0\nd = box 4,4,4 on=c.top\n", o) && sound(o) && o.warnings.empty() && o.throughHoles == 0 && near(o.max[0], 14, 1e-6), "anchors of a seated, turned part");
    check(make("model a mm\nb = cyl d=80 d2=40 h=60\nc = cyl d=10 h=20 on=b.side(45,.5)\n", o) && sound(o) && o.warnings.empty(), "part on a cone");
    check(make("model a mm\nb = box 50,10,50\ncut slot = box 10,4,80 on=b.top\n", o) && near(o.volume, 25000 - 10 * 4 * 50, 1e-6), "cut depth is exact");

    // Errors carry the line and a usable value.
    Error e = fails("model a mm\nb = box 10,20,30 round=9\n");
    check(e.line == 2 && e.hint.find("5") != std::string::npos, "round too large suggests 5");
    e = fails("model a mm\nb = box 10,20,30\nc = cyl d=5 h=5 on=b.topp\n");
    check(e.line == 3 && e.hint.find("b.top") != std::string::npos, "wrong anchor lists the anchors");
    e = fails("model a mm\nb = bax 1,2,3\n");
    check(e.line == 2 && e.hint.find("box") != std::string::npos, "wrong operator lists operators");
    e = fails("model a mm\nb = cyl d=5 height=5\n");
    check(e.line == 2 && e.message.find("height") != std::string::npos, "wrong key is named");
    e = fails("model a mm\np = pipe 0,0,0 0,20,0 20,20,0 d=10 bend=30\n");
    check(e.line == 2 && e.hint.find("bend=") != std::string::npos, "bend that does not fit suggests one");
    e = fails("model a mm\nb = extrude 0,0 10,10 10,0 0,6 depth=5\n");
    check(e.message.find("crosses") != std::string::npos, "crossing outline is refused");
    e = fails("model a mm\nb = box W,1,1\n");
    check(e.message.find("unknown variable") != std::string::npos, "unknown variable");
    for (const char* bad : {"", "model", "x = box 1,1,1", "model a mm\n- hole d=1", "model a mm\nb = box 1,1,1/0", "model a mm\nb = cyl d=1 h=1 ring=1e9",
                            "model a mm\nb = box ((((,1,1", "model a mm\nb = cyl d=1 h=1 on=", "model a mm\nb = extrude 0,0 1,1 2,2 depth=1", "model a mm\nb = box 1,1,1 on=.top"})
        check(fails(bad).line != -1, "malformed text is refused");

    // Tapered pipe, arcs, and at= on drawn shapes.
    check(make("model a mm\np = pipe 0,0,0 0,100,0 d=20 d2=10\n", o, Quality::Cinematic) && sound(o) && near(o.volume, 3.14159265 * 100 / 3 * (100 + 50 + 25), 2e-3) && near(o.max[0], 10, 1e-6), "tapered pipe is a cone frustum");
    check(make("model a mm\np = pipe 0,0,0 60,0,0 60,60,0 d=20 d2=10 id=6 bend=20\n", o) && sound(o) && o.throughHoles == 1, "tapered tube with a bend");
    for (const Quality q : {Quality::Mobile, Quality::Game, Quality::Cinematic}) {
        check(make("model a mm\np = pipe -100,0,0 ~0,0,-100 100,0,0 box=20,70\n", o, q) && sound(o) && near(o.max[1], 35, 1e-6) && near(o.min[2], -110, 5e-3) && near(o.max[0], 110, 5e-3) && std::fabs(o.max[2]) < 1e-6, "arc bar: upright, ends square to the arc");
        check(make("model a mm\np = pipe -100,0,0 ~0,100,0 100,0,0 d=20 id=14\n", o, q) && sound(o) && o.throughHoles == 1, "arc tube is open at both ends");
        check(make("model a mm\nb = extrude 0,0 100,0 100,50 ~50,100 0,50 depth=20\n", o, q) && sound(o) && near(o.max[1], 100, 1e-6) && near(o.volume, 20 * (5000 + 3.14159265 * 1250), 2e-2), "arch: straight sides, round top");
    }
    check(make("model a mm\nb = extrude 0,0 ~50,-50 100,0 ~50,50 depth=10\n", o) && sound(o) && near(o.max[1] - o.min[1], 100, 1e-6), "two arcs make a disc");
    check(make("model a mm\nb = extrude 0,0 100,0 ~50,50 depth=10 round=4\n", o) && sound(o), "arc closes the outline");
    check(make("model a mm\nb = extrude 0,0 0,50 ~50,100 100,50 100,0 depth=20 round=5\n", o) && sound(o) && near(o.min[0], 0, 0) && near(o.max[1], 100, 1e-6), "clockwise arch with rounded feet");
    check(make("model a mm\nb = revolve 0,0 30,0 ~21.2132034,21.2132034 0,30\n", o, Quality::Cinematic) && sound(o) && near(o.volume, 2.0 / 3 * 3.14159265 * 27000, 5e-3), "revolved arc is a dome");
    check(make("model a mm\np = pipe 0,0,0 50,0,0 ~85.3553391,14.6446609,0 100,50,0 100,100,0 d=20\n", o) && sound(o), "straight, arc, straight");
    check(make("model a mm\nb = extrude 100,100 140,100 140,120 100,120 depth=10 at=0,50,0\np = pipe 7,7,7 7,57,7 d=10 at=0,50,0\n", o) && near(o.min[0], -20, 1e-6) && near(o.max[1], 75, 1e-6) && near(o.min[1], 25, 1e-6), "at= centres drawn shapes");
    check(make("model a mm\nb = extrude 0,0 40,0 40,20 0,20 depth=10 move=5,0,0\n", o) && near(o.max[0], 45, 1e-6) && std::fabs(o.min[1]) < 1e-9, "move= shifts from the drawn place");
    check(make("model chair mm\n"
               "let C=225-sqrt(500*500-185*185)\n"
               "seat = box 420,30,400 round=8 at=0,445,0\n"
               "leg = pipe 150,440,140 190,0,175 d=36 d2=22 mirror=xz\n"
               "bar = pipe 176.3636,150,-163.0682 176.3636,150,163.0682 d=14 mirror=x\n"
               "post = pipe 170,450,-180 170,850,-250 d=24 mirror=x\n"
               "rail = pipe -185,820,C ~0,820,-275 185,820,C box=20,70\n"
               "rod = pipe 0,450,-185 0,800,-275 d=12\n"
               "rodb = pipe 50,450,-185 50,800,225-sqrt(500*500-50*50) d=12 mirror=x\n"
               "rodc = pipe 100,450,-185 100,800,225-sqrt(500*500-100*100) d=12 mirror=x\n"
               "mat seat,rail color=.72,.52,.30 rough=.55\n", o) && sound(o) && o.warnings.empty() &&
              near(o.max[0] - o.min[0], 420, 1e-6) && near(o.max[1], 855, 1e-4) && near(o.min[2], -285, 1e-4), "chair without any trigonometry");
    show(o);
    e = fails("model a mm\np = pipe 0,0,0 ~5,0,5 10,0,0 d=20\n");
    check(e.message.find("fold") != std::string::npos, "arc tighter than the bar is refused");
    e = fails("model a mm\np = pipe 0,-50,0 0,0,0 ~50,0,50 100,0,0 d=5\n");
    check(e.message.find("90 degrees") != std::string::npos, "corner at an arc is refused");
    for (const char* bad : {"p = pipe ~0,0,0 1,0,0 d=1", "p = pipe 0,0,0 ~1,0,0 d=1", "p = pipe 0,0,0 ~1,0,0 2,0,0 d=1", "p = pipe 0,0,0 ~1,1,0 ~2,1,0 3,0,0 d=1",
                            "p = pipe 0,0,0 1,0,0 d=1 d2=0", "p = pipe 0,0,0 9,0,0 box=1,1 d2=1", "p = pipe 0,0,0 9,0,0 d=4 d2=2 id=3", "b = extrude ~0,0 1,0 1,1 depth=1",
                            "b = extrude 0,0 ~1,0 2,0 1,5 depth=1", "b = extrude 0,0 ~1,1 ~2,1 3,0 depth=1", "p = pipe 0,0,0 ~5,5,0 0,0,0 d=1"})
        check(fails(std::string("model a mm\n") + bad + "\n").line == 2, bad);

    std::string text;
    check(patch("model a mm\nlet H=10 W=4\nb = box 10,H,10\n- hole d=W on=top\n", "let H=20\n", text, e) && make(text, o) && near(o.max[1] - o.min[1], 20, 1e-6) && o.throughHoles == 1, "patch one variable");
    check(patch(text, "b = box 30,H,30\nc = box 5,5,5 on=b.top\n", text, e) && make(text, o) && near(o.max[0], 15, 1e-6) && o.throughHoles == 0 && o.parts.size() == 2, "patch a part keeps its cuts, adds a part");
    check(patch(text, "del c\n", text, e) && make(text, o) && o.parts.size() == 1 && o.throughHoles == 1, "patch deletes a part");
    check(patch(text, "b = box 30,H,30\n-\n", text, e) && make(text, o) && o.throughHoles == 0, "a lone - clears the cuts");
    check(!patch(text, "del nothing\n", text, e), "deleting an unknown part fails");

    check(help("", text) && help("box", text) && !help("nothing", text), "help");
    help("", text);
    std::printf("  help page: %zu characters\n", text.size());
    const size_t at = text.find("model motor");
    check(make(text.substr(at), o) && sound(o) && o.warnings.empty(), "the example in the help text builds");
    show(o);

    std::printf("\n%d failed\n", failures);
    return failures != 0;
}
