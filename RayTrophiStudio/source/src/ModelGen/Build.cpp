// Program to mesh: placement, patterns, booleans, float-safe output and the report.
#include "ModelGenInternal.h"
#include "MeshEdit/ClosedSurface.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <unordered_map>

namespace ModelGen {
namespace {

constexpr size_t kMaxInstances = 4096;
constexpr size_t kMaxTriangles = 4'000'000;

mat3x4 compose(const mat3x4& a, const mat3x4& b) {
    return mat3x4(a * vec4(b[0], 0.0), a * vec4(b[1], 0.0), a * vec4(b[2], 0.0), a * vec4(b[3], 1.0));
}
mat3x4 shift(vec3 t) { return mat3x4({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, t); }
mat3x4 turnAround(int axis, double degrees) {
    const double c = std::cos(degrees * kPi / 180), s = std::sin(degrees * kPi / 180);
    if (axis == 0) return mat3x4({1, 0, 0}, {0, c, s}, {0, -s, c}, {0, 0, 0});
    if (axis == 1) return mat3x4({c, 0, -s}, {0, 1, 0}, {s, 0, c}, {0, 0, 0});
    return mat3x4({c, s, 0}, {-s, c, 0}, {0, 0, 1}, {0, 0, 0});
}
// Frames are orthonormal, so the inverse is the transpose.
mat3x4 inverse(const Frame& f) {
    return mat3x4({f.x.x, f.y.x, f.z.x}, {f.x.y, f.y.y, f.z.y}, {f.x.z, f.y.z, f.z.z},
                  {-la::dot(f.x, f.origin), -la::dot(f.y, f.origin), -la::dot(f.z, f.origin)});
}

std::string anchorList(const std::string& part, const Shape& shape) {
    std::string out;
    for (const auto& a : shape.anchors) out += (out.empty() ? "" : ", ") + part + "." + a.first;
    if (shape.round) out += ", " + part + ".side(angle,0..1)";
    return out;
}

struct Target {
    Frame frame;
    const Shape* shape = nullptr;
    bool side = false;
    double radius = 0; // of the curved surface under a side anchor
};

// "body.top", "body.side(90,.5)"; in "-" lines also plain "top" for the part being cut.
bool resolve(const Context& ctx, const Statement& s, const std::string& text, const Shape* own, Target& out) {
    const size_t paren = text.find('('), dot = text.substr(0, paren).find('.');
    std::string part = dot == std::string::npos ? std::string() : text.substr(0, dot);
    std::string anchor = text.substr(dot == std::string::npos ? 0 : dot + 1);
    if (own) {
        if (!part.empty() && part != s.name)
            return ctx.fail(s, "a \"-\" line can only refer to its own part, not \"" + part + "\"",
                            "use a separate line: cut name = " + s.op + " ... on=" + text);
        out.shape = own;
        part = s.name;
    } else {
        if (part.empty()) part = std::exchange(anchor, std::string());
        const auto it = ctx.placed.find(part);
        if (it == ctx.placed.end()) {
            std::string known;
            for (const auto& p : ctx.placed) known += (known.empty() ? "" : ", ") + p.first;
            return ctx.fail(s, "no earlier part named \"" + part + "\"", known);
        }
        out.shape = &it->second;
    }
    if (anchor.rfind("side", 0) == 0 && out.shape->round) {
        double angle = 0, height = 0.5;
        if (anchor.size() > 4) {
            if (anchor[4] != '(' || anchor.back() != ')') return ctx.fail(s, "cannot read \"" + text + "\"", part + ".side(90,.5)");
            const auto c = splitTop(anchor.substr(5, anchor.size() - 6));
            if (c.size() > 2 || !ctx.number(s, c[0], "side angle", angle)) return ctx.error.message.empty() ? ctx.fail(s, "side takes angle,height") : false;
            if (c.size() == 2 && !ctx.number(s, c[1], "side height", height)) return false;
        }
        const Shape& r = *out.shape;
        const double radius = r.radiusLow + (r.radiusHigh - r.radiusLow) * height;
        const double y = r.yLow + (r.yHigh - r.yLow) * height;
        const double lean = std::atan2(r.radiusLow - r.radiusHigh, r.yHigh - r.yLow);
        const vec3 radial{std::cos(angle * kPi / 180), 0, std::sin(angle * kPi / 180)};
        Frame f;
        f.y = radial * std::cos(lean) + vec3(0, std::sin(lean), 0);
        f.z = vec3(0, std::cos(lean), 0) - radial * std::sin(lean);
        f.x = la::cross(f.y, f.z);
        f.origin = radial * radius + vec3(0, y, 0);
        out.frame = r.axis.matrix() * f;
        out.side = true;
        out.radius = radius;
        return true;
    }
    const auto it = out.shape->anchors.find(anchor);
    if (it == out.shape->anchors.end())
        return ctx.fail(s, "\"" + part + "\" has no anchor \"" + anchor + "\"", anchorList(part, *out.shape));
    out.frame = it->second;
    return true;
}

bool numbers(const Context& ctx, const Statement& s, const char* key, size_t least, size_t most, std::vector<double>& out) {
    const auto it = s.keys.find(key);
    if (it == s.keys.end()) return true;
    for (const std::string& c : splitTop(it->second)) {
        double v = 0;
        if (!ctx.number(s, c, key, v)) return false;
        out.push_back(v);
    }
    if (out.size() >= least && out.size() <= most) return true;
    return ctx.fail(s, std::string(key) + " takes " + std::to_string(least) + (least == most ? "" : " to " + std::to_string(most)) + " values",
                    "ring=N[,radius[,start angle]]  grid=NX,NZ,DX,DZ  line=N,DX,DY,DZ[,M,DX,DY,DZ]  jitter=distance[,degrees[,seed]]");
}

bool count(const Context& ctx, const Statement& s, const char* key, double v, int& out) {
    if (v < 1 || v > double(kMaxInstances) || v != std::floor(v))
        return ctx.fail(s, std::string(key) + " count must be a whole number from 1 to " + std::to_string(kMaxInstances));
    out = int(v);
    return true;
}

// Every copy of the statement's solid, as transforms from its own frame. `own` is set for "-" lines.
bool place(Context& ctx, const Statement& s, Shape& shape, const Shape* own, bool removes, std::vector<mat3x4>& out) {
    mat3x4 pre = shift({0, 0, 0});
    if (const auto it = s.keys.find("axis"); it != s.keys.end()) {
        // Chosen so that side(90) points up on every lying part.
        if (it->second == "x") pre = mat3x4({0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0});
        else if (it->second == "z") pre = mat3x4({-1, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 0, 0});
        else if (it->second != "y") return ctx.fail(s, "unknown axis \"" + it->second + "\"", "x, y, z");
    }
    if (const auto it = s.keys.find("rot"); it != s.keys.end()) {
        vec3 r;
        if (!ctx.vector(s, it->second, "rot", r)) return false;
        for (int k = 0; k < 3; ++k) pre = compose(turnAround(k, r[k]), pre);
    }
    vec3 move{0, 0, 0};
    double sink = 0;
    bool hasSink = false;
    if (const auto it = s.keys.find("move"); it != s.keys.end() && !ctx.vector(s, it->second, "move", move)) return false;
    if (!ctx.key(s, "sink", sink, hasSink)) return false;

    const auto on = s.keys.find("on"), at = s.keys.find("at");
    if (on != s.keys.end() && at != s.keys.end()) return ctx.fail(s, "give on or at, not both", "on= sets the base on a surface, at= sets the centre");
    if (hasSink && on == s.keys.end()) return ctx.fail(s, "sink needs on");
    Frame pivot, local; // ring pivot; frame that grid, line and move are measured in
    mat3x4 base = compose(shift(move), pre);
    if (on != s.keys.end()) {
        Target t;
        if (!resolve(ctx, s, on->second, own, t)) return false;
        local = t.frame;
        pivot = t.side ? t.shape->axis : t.frame;
        mat3x4 seat = pre;
        if (s.op != "hole") {
            const auto b = shape.solid.Transform(pre).BoundingBox();
            const vec3 c = b.Center(), size = b.Size();
            const double skin = 1e-4 * la::maxelem(size);
            const mat3x4 back = inverse(pre * Frame{}); // the part stays in its own frame, "-" lines refer to it
            if (removes) {
                // The tool goes into the surface. Its flat top is pulled out a little: a face that
                // ends exactly on the surface can leave a skin.
                const double topY = b.max.y, lift = 0.01 * size.y + skin;
                shape.solid = shape.solid.Transform(pre).Warp([topY, lift, skin](vec3& v) { if (v.y > topY - skin * 1e-3) v.y += lift; }).Transform(back).AsOriginal();
                seat = compose(shift({-c.x, -topY, -c.z}), pre);
            } else {
                double inset = skin;
                if (t.side && t.radius > 0) {
                    const double half = std::min(size.x / 2, t.radius), n = ctx.tess.circle(t.radius);
                    inset += t.radius - std::sqrt(t.radius * t.radius - half * half) + t.radius * (1 - std::cos(kPi / n));
                }
                // Only the foot reaches into the surface. Moving the whole part instead would shorten
                // what stands out, by an amount that changes with the quality.
                const double foot = b.min.y;
                shape.solid = shape.solid.Transform(pre).Warp([foot, inset, skin](vec3& v) { if (v.y < foot + skin * 1e-3) v.y -= inset; }).Transform(back).AsOriginal();
                seat = compose(shift({-c.x, -foot, -c.z}), pre);
            }
        }
        base = compose(local.matrix(), compose(shift(move - vec3(0, sink, 0)), seat));
    } else if (at != s.keys.end()) {
        vec3 p;
        if (std::isalpha((unsigned char)at->second[0]) && at->second.find(',') == std::string::npos) {
            Target t;
            if (!resolve(ctx, s, at->second, own, t)) return false;
            p = t.frame.origin;
        } else if (!ctx.vector(s, at->second, "at", p)) {
            return false;
        }
        // Drawn outlines and paths can lie anywhere; at= means their centre too. A hole hangs from its surface.
        const bool drawn = s.op == "extrude" || s.op == "revolve" || s.op == "pipe";
        const vec3 c = drawn ? (pre * shape.anchors.at("center")).origin : vec3(0.0);
        base = compose(shift(p + move - c), pre);
        if (s.keys.count("ring") && splitTop(s.keys.at("ring")).size() > 1) pivot.origin = p;
    }

    out = {base};
    const auto repeat = [&](const std::vector<mat3x4>& steps) {
        std::vector<mat3x4> next;
        if (out.size() * steps.size() > kMaxInstances) return ctx.fail(s, "more than " + std::to_string(kMaxInstances) + " copies");
        for (const mat3x4& step : steps)
            for (const mat3x4& t : out) next.push_back(compose(step, t));
        out = std::move(next);
        return true;
    };
    std::vector<double> ring, grid, line;
    if (!numbers(ctx, s, "ring", 1, 3, ring) || !numbers(ctx, s, "grid", 4, 4, grid) || !numbers(ctx, s, "line", 4, 8, line)) return false;
    if (!ring.empty()) {
        int n = 0;
        if (!count(ctx, s, "ring", ring[0], n)) return false;
        const mat3x4 out0 = shift({ring.size() > 1 ? ring[1] : 0, 0, 0}), back = inverse(pivot);
        std::vector<mat3x4> steps;
        for (int i = 0; i < n; ++i)
            steps.push_back(compose(pivot.matrix(), compose(turnAround(1, (ring.size() > 2 ? ring[2] : 0) + 360.0 * i / n), compose(out0, back))));
        if (!repeat(steps)) return false;
    }
    const auto offset = [&](vec3 d) { return shift(local.x * d.x + local.y * d.y + local.z * d.z); };
    if (!grid.empty()) {
        int nx = 0, nz = 0;
        if (!count(ctx, s, "grid", grid[0], nx) || !count(ctx, s, "grid", grid[1], nz)) return false;
        std::vector<mat3x4> steps;
        for (int i = 0; i < nx && steps.size() <= kMaxInstances; ++i)
            for (int k = 0; k < nz; ++k) steps.push_back(offset({(i - (nx - 1) / 2.0) * grid[2], 0, (k - (nz - 1) / 2.0) * grid[3]}));
        if (!repeat(steps)) return false;
    }
    if (!line.empty()) {
        if (line.size() % 4) return ctx.fail(s, "line takes 4 or 8 values", "line=N,DX,DY,DZ[,M,DX,DY,DZ]");
        for (size_t k = 0; k < line.size(); k += 4) {
            int n = 0;
            if (!count(ctx, s, "line", line[k], n)) return false;
            std::vector<mat3x4> steps;
            for (int i = 0; i < n; ++i) steps.push_back(offset(vec3(line[k + 1], line[k + 2], line[k + 3]) * double(i)));
            if (!repeat(steps)) return false;
        }
    }
    if (const auto it = s.keys.find("mirror"); it != s.keys.end()) {
        for (const char axis : it->second) {
            if (axis < 'x' || axis > 'z') return ctx.fail(s, "mirror takes x, y, z or a combination like xz");
            mat3x4 flip = shift({0, 0, 0});
            flip[axis - 'x'][axis - 'x'] = -1;
            if (!repeat({shift({0, 0, 0}), flip})) return false;
        }
    }
    std::vector<double> jitter;
    if (!numbers(ctx, s, "jitter", 1, 3, jitter)) return false;
    if (!jitter.empty()) {
        const double seed = jitter.size() > 2 ? jitter[2] : 0;
        if (jitter[0] < 0 || seed < 0 || seed > 4e9) return ctx.fail(s, "jitter needs a distance and a seed from 0 up");
        const vec3 centre = shape.solid.BoundingBox().Center();
        uint32_t start = uint32_t(seed) + 2166136261u; // the same bricks on every machine
        for (const char c : s.name) start = (start ^ uint8_t(c)) * 16777619u;
        std::mt19937 random{start};
        const auto next = [&] { return double(random()) / 2147483647.5 - 1; };
        for (mat3x4& t : out) {
            const vec3 c = t * vec4(centre, 1.0);
            mat3x4 turn = shift({0, 0, 0});
            for (int k = 0; k < 3; ++k) turn = compose(turnAround(k, next() * (jitter.size() > 1 ? jitter[1] : 0)), turn);
            const double x = next(), y = next(), z = next();
            t = compose(shift(c + vec3(x, y, z) * jitter[0]), compose(turn, compose(shift(-c), t)));
        }
    }
    return true;
}

bool checkKeys(const Context& ctx, const Statement& s) {
    const auto& ops = operators();
    const auto op = std::find_if(ops.begin(), ops.end(), [&](const OpInfo& o) { return s.op == o.name; });
    if (op == ops.end()) {
        std::string known;
        for (const OpInfo& o : ops) known += (known.empty() ? "" : ", ") + std::string(o.name);
        return ctx.fail(s, "unknown operator \"" + s.op + "\"", known);
    }
    std::string allowed = std::string(op->keys) + "," + kPlacementKeys + (s.cut ? ",from" : "");
    const auto list = splitTop(allowed);
    for (const auto& k : s.keys)
        if (std::find(list.begin(), list.end(), k.first) == list.end())
            return ctx.fail(s, s.op + " has no key \"" + k.first + "\"", std::string(op->usage) + "; placement: " + kPlacementKeys);
    return true;
}

struct Assembly {
    Manifold solid;
    std::map<uint32_t, int> partOf; // Manifold original id to part index
    std::map<int, int> firstCut;    // "cut" part to the first part it touched
    std::vector<Part> parts;
    std::vector<std::string> warnings;
};

// Normals are set while the solid is still a clean primitive and then carried through every
// boolean, so cutting a hole never disturbs the shading next to it.
bool finish(const Context& ctx, const Statement& s, Shape& shape, int part, Assembly& a) {
    double sharp = 50;
    bool present = false;
    if (!ctx.key(s, "sharp", sharp, present)) return false;
    if (!present && s.keys.count("bevel") && ctx.tess.minCircle > 8) sharp = 30;
    // The faces of a prism stay flat however many there are.
    double sides = 0;
    bool faceted = false;
    if (!ctx.key(s, "sides", sides, faceted)) return false;
    if (!present && faceted && sides > 0) sharp = std::min(sharp, 180 / sides);
    if (shape.solid.Status() != Manifold::Error::NoError || shape.solid.IsEmpty() || shape.solid.Volume() <= 0)
        return ctx.fail(s, "these values give no solid", "check sizes and point order");
    shape.solid = shape.solid.CalculateNormals(std::clamp(sharp, 0.0, 180.0)).AsOriginal();
    a.partOf[uint32_t(shape.solid.OriginalID())] = part;
    return true;
}

double diagonal(const Manifold& m) { return m.IsEmpty() ? 0 : la::length(m.BoundingBox().Size()); }

bool overlaps(const Manifold& a, const Manifold& b) { return !a.IsEmpty() && !b.IsEmpty() && a.BoundingBox().DoesOverlap(b.BoundingBox()); }

bool assemble(Context& ctx, Assembly& a) {
    struct Item {
        std::string name;
        int part;
        Manifold solid;
    };
    std::vector<Item> items;
    for (const Statement& s : ctx.program.parts) {
        const int index = int(a.parts.size());
        if (!checkKeys(ctx, s)) return false;
        Shape shape;
        if (s.op == "hole") {
            if (!s.cut) return ctx.fail(s, "a hole is not a part", "- hole d=... on=top   or   cut " + s.name + " = hole d=... on=part.top");
            double reach = 0;
            for (const Item& i : items) reach = std::max(reach, diagonal(i.solid));
            if (!makeHole(ctx, s, 2 * reach, shape)) return false;
        } else if (!makeShape(ctx, s, shape)) {
            return false;
        }
        std::vector<mat3x4> copies;
        if (!place(ctx, s, shape, nullptr, s.cut, copies) || !finish(ctx, s, shape, index, a)) return false;

        for (const Statement& c : s.cuts) {
            if (!checkKeys(ctx, c)) return false;
            Shape tool;
            if (c.keep && c.op == "hole") return ctx.fail(c, "a hole cannot be kept", "- hole d=... on=top");
            if (c.op == "hole" ? !makeHole(ctx, c, 2 * diagonal(shape.solid), tool) : !makeShape(ctx, c, tool)) return false;
            std::vector<mat3x4> toolCopies;
            if (!place(ctx, c, tool, &shape, true, toolCopies) || !finish(ctx, c, tool, index, a)) return false;
            std::vector<Manifold> operands;
            if (!c.keep) operands.push_back(shape.solid);
            for (const mat3x4& t : toolCopies) operands.push_back(tool.solid.Transform(t));
            const double before = shape.solid.Volume();
            if (c.keep) shape.solid ^= Manifold::BatchBoolean(operands, manifold::OpType::Add);
            else shape.solid = Manifold::BatchBoolean(operands, manifold::OpType::Subtract);
            if (shape.solid.IsEmpty()) return ctx.fail(c, "this cut removes the whole part");
            if (before - shape.solid.Volume() <= before * 1e-9)
                a.warnings.push_back("line " + std::to_string(c.line) + ": this cut removes nothing");
        }

        Part part;
        part.name = s.name;
        part.op = s.op;
        part.line = s.line;
        part.cut = s.cut;
        std::vector<Manifold> solids;
        for (const mat3x4& t : copies) solids.push_back(shape.solid.Transform(t));
        const Manifold whole = solids.size() == 1 ? solids[0] : Manifold::BatchBoolean(solids, manifold::OpType::Add);
        const auto box = whole.BoundingBox();
        for (int k = 0; k < 3; ++k) {
            part.min[k] = box.min[k];
            part.max[k] = box.max[k];
        }
        Shape placed;
        for (const auto& f : shape.anchors) placed.anchors[f.first] = copies[0] * f.second;
        placed.round = shape.round;
        placed.radiusLow = shape.radiusLow;
        placed.radiusHigh = shape.radiusHigh;
        placed.yLow = shape.yLow;
        placed.yHigh = shape.yHigh;
        placed.axis = copies[0] * Frame{};
        for (const auto& f : placed.anchors) part.anchors.push_back(f.first);
        if (placed.round) part.anchors.push_back("side(angle,0..1)");
        ctx.placed[s.name] = std::move(placed);
        a.parts.push_back(std::move(part));

        if (!s.cut) {
            items.push_back({s.name, index, whole});
            continue;
        }
        std::vector<std::string> from;
        if (const auto it = s.keys.find("from"); it != s.keys.end()) from = splitTop(it->second);
        for (const std::string& f : from)
            if (std::none_of(items.begin(), items.end(), [&](const Item& i) { return i.name == f; }))
                return ctx.fail(s, "from: no earlier part named \"" + f + "\"");
        double removed = 0;
        for (Item& i : items) {
            if (!from.empty() && std::find(from.begin(), from.end(), i.name) == from.end()) continue;
            if (!overlaps(i.solid, whole)) continue;
            const double before = i.solid.Volume();
            i.solid -= whole;
            const double share = (before - i.solid.Volume()) / std::max(before, 1e-300);
            if (share > 1e-9) a.firstCut.emplace(index, i.part);
            removed += share;
        }
        if (removed <= 1e-9) a.warnings.push_back("line " + std::to_string(s.line) + ": cut \"" + s.name + "\" removes nothing");
    }
    std::vector<Manifold> solids;
    for (Item& i : items)
        if (!i.solid.IsEmpty()) solids.push_back(i.solid);
    if (solids.empty()) return ctx.error = {0, "nothing is left of the model", {}}, false;
    a.solid = solids.size() == 1 ? solids[0] : Manifold::BatchBoolean(solids, manifold::OpType::Add);
    if (a.solid.Status() != Manifold::Error::NoError || a.solid.IsEmpty()) return ctx.error = {0, "the parts could not be joined", {}}, false;
    if (a.solid.NumTri() > kMaxTriangles) return ctx.error = {0, "the model needs more than 4 million triangles", "use a lower quality"}, false;
    return true;
}

// ---- Output -------------------------------------------------------------------------------------

struct Corner {
    uint32_t v = 0;
    vec3 n{0, 0, 0};

    static Corner between(const Corner& a, const Corner& b, double, uint32_t v) {
        const vec3 sum = a.n + b.n;
        return {v, la::length(sum) > 0 ? la::normalize(sum) : a.n};
    }
};
using Surface = MeshEdit::ClosedSurface<Corner>;
using Triangle = Surface::Triangle;
using MeshEdit::Float3;
using MeshEdit::wide;

void describePieces(const Surface& s, Output& out) {
    std::vector<uint32_t> up(s.points.size());
    std::iota(up.begin(), up.end(), 0u);
    const auto find = [&](uint32_t v) {
        while (up[v] != v) v = up[v] = up[up[v]];
        return v;
    };
    for (const Triangle& t : s.tris) {
        up[find(t.c[0].v)] = find(t.c[1].v);
        up[find(t.c[1].v)] = find(t.c[2].v);
    }
    struct Piece {
        double volume = 0;
        size_t tris = 0, points = 0;
        std::set<int> parts;
    };
    std::map<uint32_t, Piece> pieces;
    std::vector<char> used(s.points.size(), 0);
    for (const Triangle& t : s.tris) {
        Piece& p = pieces[find(t.c[0].v)];
        p.volume += la::dot(wide(s.points[t.c[0].v]), s.cross(t)) / 6;
        ++p.tris;
        p.parts.insert(t.part);
        for (const Corner& c : t.c)
            if (!used[c.v]) used[c.v] = 1, ++p.points;
    }
    const Piece* largest = nullptr;
    size_t solids = 0, cavities = 0;
    for (const auto& p : pieces) {
        out.throughHoles += int(1 - (double(p.second.points) - double(p.second.tris) / 2) / 2);
        if (p.second.volume < 0) {
            ++cavities;
            continue;
        }
        ++solids;
        if (!largest || p.second.volume > largest->volume) largest = &p.second;
    }
    if (solids > 1) {
        std::string names;
        std::set<int> loose;
        for (const auto& p : pieces)
            if (p.second.volume > 0 && &p.second != largest) loose.insert(p.second.parts.begin(), p.second.parts.end());
        for (int i : loose) names += (names.empty() ? "" : ", ") + out.parts[i].name;
        out.warnings.push_back(std::to_string(solids) + " separate pieces; not touching the largest: " + names);
    }
    if (cavities) out.warnings.push_back(std::to_string(cavities) + " sealed cavities inside; nobody can see them");
}

bool extract(const Assembly& a, Output& out, Error& error) {
    const double size = diagonal(a.solid);
    const manifold::MeshGL64 g = a.solid.Simplify(size * 1e-6).GetMeshGL64();
    if (g.numProp < 6) return error = {0, "internal: normals were lost", {}}, false;
    std::vector<uint32_t> id(g.NumVert());
    std::iota(id.begin(), id.end(), 0u);
    for (size_t i = 0; i < g.mergeFromVert.size(); ++i) id[g.mergeFromVert[i]] = uint32_t(g.mergeToVert[i]);
    Surface s;
    s.points.resize(id.size());
    for (size_t i = 0; i < id.size(); ++i)
        for (int k = 0; k < 3; ++k) s.points[i][k] = float(g.vertProperties[i * g.numProp + k] * out.metresPerUnit);
    for (size_t r = 0; r < g.runOriginalID.size(); ++r) {
        const auto part = a.partOf.find(g.runOriginalID[r]);
        if (part == a.partOf.end()) return error = {0, "internal: a surface lost its part", {}}, false;
        for (size_t t = g.runIndex[r]; t < g.runIndex[r + 1]; t += 3) {
            Triangle tri;
            tri.part = part->second;
            for (int k = 0; k < 3; ++k) {
                const size_t v = g.triVerts[t + k];
                const double* n = &g.vertProperties[v * g.numProp + 3];
                tri.c[k] = {id[v], vec3(n[0], n[1], n[2])};
            }
            s.tris.push_back(tri);
        }
    }
    if (const size_t left = removeThin(s)) out.warnings.push_back(std::to_string(left) + " very thin triangles remain");
    if (!closed(s)) return error = {0, "internal: the surface is not closed", {}}, false;
    describePieces(s, out);

    struct Key {
        uint32_t v;
        std::array<int16_t, 3> n;
        uint16_t part;
        uint8_t axis;
        bool operator==(const Key&) const = default;
    };
    struct Hash {
        size_t operator()(const Key& k) const {
            uint64_t h = k.v * 0x9E3779B97F4A7C15ull;
            for (uint64_t x : {uint64_t(uint16_t(k.n[0])), uint64_t(uint16_t(k.n[1])), uint64_t(uint16_t(k.n[2])), uint64_t(k.part), uint64_t(k.axis)})
                h = (h ^ x) * 0x100000001B3ull;
            return size_t(h ^ h >> 32);
        }
    };
    std::unordered_map<Key, uint32_t, Hash> seen;
    Mesh& m = out.mesh;
    for (const Triangle& t : s.tris) {
        const vec3 face = s.cross(t);
        const vec3 flat = la::abs(face);
        const uint8_t axis = flat.x >= flat.y && flat.x >= flat.z ? 0 : flat.y >= flat.z ? 1 : 2;
        ++out.parts[t.part].triangles;
        for (const Corner& c : t.c) {
            vec3 n = c.n;
            const double length = la::length(n);
            n = length > 1e-6 ? n / length : la::normalize(face);
            Key key{c.v, {}, uint16_t(t.part), axis};
            for (int k = 0; k < 3; ++k) key.n[k] = int16_t(std::lround(n[k] * 4096));
            const auto [it, fresh] = seen.emplace(key, uint32_t(m.parts.size()));
            m.indices.push_back(it->second);
            if (!fresh) continue;
            const Float3& p = s.points[c.v];
            m.positions.insert(m.positions.end(), p.begin(), p.end());
            m.normals.insert(m.normals.end(), {float(n.x), float(n.y), float(n.z)});
            m.uvs.insert(m.uvs.end(), {axis == 0 ? p[2] : p[0], axis == 1 ? p[2] : p[1]});
            m.parts.push_back(uint16_t(t.part));
        }
    }
    return true;
}

} // namespace

bool parseQuality(const std::string& text, Quality& out) {
    for (const Quality q : {Quality::Mobile, Quality::Game, Quality::Cinematic})
        if (text == qualityName(q)) return out = q, true;
    return false;
}

const char* qualityName(Quality quality) {
    return quality == Quality::Mobile ? "mobile" : quality == Quality::Game ? "game" : "cinematic";
}

bool build(const std::string& source, Quality quality, Output& out, Error& error) {
    out = Output{};
    error = Error{};
    Program program;
    if (!parse(source, program, error)) return false;
    if (program.parts.size() > 0xFFFF) return error = {0, "too many parts", {}}, false;
    out.name = program.name;
    out.unit = program.unit;
    out.metresPerUnit = program.metresPerUnit;
    out.quality = quality;

    // The first pass is coarse and only measures: curve tolerance follows the size of the whole
    // model, so the same text suits a screw and a building.
    double size = 0;
    {
        Context ctx{program, {}, error, {}};
        Assembly rough;
        if (!assemble(ctx, rough)) return false;
        size = diagonal(rough.solid);
    }
    Tessellation tess;
    switch (quality) {
    case Quality::Mobile: tess = {size * 4e-3, 8, 1}; break;
    case Quality::Game: tess = {size * 7e-4, 16, 3}; break;
    case Quality::Cinematic: tess = {size * 5e-5, 64, 8}; break;
    }
    out.tolerance = tess.tolerance;
    Context ctx{program, tess, error, {}};
    Assembly a;
    if (!assemble(ctx, a)) return false;
    out.parts = std::move(a.parts);
    out.warnings = std::move(a.warnings);
    out.volume = a.solid.Volume();
    const auto box = a.solid.BoundingBox();
    for (int k = 0; k < 3; ++k) {
        out.min[k] = box.min[k];
        out.max[k] = box.max[k];
    }

    out.materials.emplace_back();
    for (const MaterialLine& line : program.materials) {
        out.materials.push_back(line.material);
        for (const std::string& name : line.parts) {
            if (name == "*") {
                for (Part& p : out.parts)
                    if (!p.material && !p.cut) p.material = int(out.materials.size()) - 1;
                continue;
            }
            const auto it = std::find_if(out.parts.begin(), out.parts.end(), [&](const Part& p) { return p.name == name; });
            if (it == out.parts.end()) return error = {line.line, "mat: no part named \"" + name + "\"", {}}, false;
            it->material = int(out.materials.size()) - 1;
        }
    }
    // The wall of a hole looks like the part it was cut into unless the text says otherwise.
    for (const auto& cut : a.firstCut)
        if (!out.parts[cut.first].material) out.parts[cut.first].material = out.parts[cut.second].material;
    if (!extract(a, out, error)) return false;
    for (const Part& p : out.parts)
        if (!p.triangles && !p.cut) out.warnings.push_back("part \"" + p.name + "\" is completely hidden inside others");
    return true;
}

bool help(const std::string& topic, std::string& out) {
    out.clear();
    if (topic.empty()) {
        out = "One statement per line, no spaces inside values, # starts a comment. Y is up, angles are degrees.\n"
              "model NAME mm|cm|m          first line\n"
              "let R=20 H=R*2              numbers accept + - * / ( ) sin cos tan sqrt abs floor ceil min max pi\n"
              "let R=20  #: Radius | 5..80 [int]   makes R a setting of the finished model, with a checked range\n"
              "name = op values key=value  adds a part; all parts are joined into one closed solid\n"
              "- op ... on=top             cuts the part above it, in that part's own frame, in every copy\n"
              "& op ... at=x,y,z           keeps only what lies inside this shape, same rules as -\n"
              "cut name = op ... [from=a,b] cuts earlier parts\n"
              "mat a,b|* color=r,g,b rough= metal= glass=   or use=SceneMaterial   (0..1, * is the rest)\n"
              "\nReady-made parts: model.library {search} lists them, model.add {model, set:{d:80}, position} places one.\n"
              "\nCalls: model.build {source, quality: mobile|game|cinematic (game), view: true, dry_run: true}\n"
              "       model.patch {name, lines}  model.inspect {name, part}  model.view {name, views}\n"
              "Exact sizes hold at every quality; quality only sets how finely curves are divided.\n"
              "through_holes counts every loop, also gaps that touching parts close off.\n"
              "\nPlacement keys:\n"
              "on=part.anchor  base on that surface, local y along its normal; its full height stands out, sink=D lowers it\n"
              "at=x,y,z | at=part.anchor  the part's centre goes there, no turning, for outlines and paths too\n"
              "without on/at  shapes are centred on 0,0,0; extrude, revolve and pipe stay at the coordinates you wrote\n"
              "move=x,y,z  shift from wherever that is (with on: x,z along the surface, y out)   axis=x|y|z  rot=x,y,z\n"
              "ring=N[,radius[,start]]  copies around the anchor's normal, around the part itself for side anchors, else around y\n"
              "grid=NX,NZ,DX,DZ  centred   line=N,DX,DY,DZ[,M,DX,DY,DZ]  from the first, the second four repeat the row   mirror=x|y|z  across the model centre\n"
              "jitter=DIST[,DEG[,SEED]]  moves and turns every copy a little, each differently, by at most that much\n"
              "sharp=DEG  edges below this angle shade smooth (50)\n"
              "\nOperators and anchors:\n";
        for (const OpInfo& o : operators())
            out += std::string(o.usage) + "   " + o.summary + (*o.anchors ? std::string(". Anchors: ") + o.anchors : "") + "\n";
        out += "side(0) is right and side(90) front on a standing part; with axis=x or z side(90) is up and side(-90) down.\n"
               "A box on a side anchor: X around, Y outward, Z along the axis.\n"
               "\nExample:\n"
               "model motor mm\n"
               "body = cyl d=180 h=240 axis=z round=3\n"
               "fins = box 4,24,190 on=body.side ring=32\n"
               "front = cyl d=188 h=14 round=2 on=body.top\n"
               "- hole d=8 on=top ring=6,75\n"
               "shaft = cyl d=25 h=60 bevel=2 on=front.top\n"
               "mat shaft color=.7,.7,.7 rough=.25 metal=1\n"
               "mat * color=.1,.25,.4 rough=.5\n";
        return true;
    }
    for (const OpInfo& o : operators()) {
        if (topic != o.name) continue;
        out = std::string(o.usage) + "\n" + o.summary + "\nAnchors: " + (*o.anchors ? o.anchors : "none") + "\nPlacement: " + kPlacementKeys + "\n";
        return true;
    }
    return false;
}

} // namespace ModelGen
