// The operator table and the solids behind it. The table is the single source of the help text.
#include "ModelGenInternal.h"

#include <algorithm>
#include <charconv>
#include <cmath>

namespace ModelGen {

const char* const kPlacementKeys = "on,at,move,rot,axis,sink,ring,grid,line,mirror,jitter,sharp";

const std::vector<OpInfo>& operators() {
    static const std::vector<OpInfo> table = {
        {"box", "box X,Y,Z [round=r | bevel=b] [wall=t open=top|bottom|both|none]", "Block; wall hollows it",
         "round,bevel,wall,open", "top bottom left right front back center"},
        {"cyl", "cyl d=D|r=R h=H [d2=|r2= top] [round=r | bevel=b] [id=inner diameter] [wall=t open=...] [sides=N]",
         "Cylinder or cone along y; id makes a tube; sides makes a prism or pyramid, d across its corners", "d,r,h,d2,r2,round,bevel,id,wall,open,sides",
         "top bottom side(angle,0..1) center"},
        {"sphere", "sphere d=D|r=R | sphere rx,ry,rz", "Ball or ellipsoid", "d,r", "top bottom left right front back center"},
        {"capsule", "capsule d=D h=total height", "Cylinder with ball ends along y", "d,r,h", "top bottom side(angle,0..1) center"},
        {"torus", "torus d=ring diameter t=thickness", "Ring lying flat", "d,t", "top bottom center"},
        {"rock", "rock X,Y,Z [seed=N] [facets=N] [rough=0..1] [flat=0..1]", "Boulder filling that box; seed picks another shape, facets are broken faces, flat cuts the foot level",
         "seed,facets,rough,flat", "top bottom left right front back center"},
        {"extrude", "extrude x,y x,y ~x,y x,y ... depth=D [round=convex r] [fillet=concave r] [top=SX[,SY]] [twist=DEG]",
         "Outline in the xy plane, given depth along z; ~x,y makes an arc through that point, its ends are not rounded; top scales the +z end around 0,0 (0 makes a point), twist turns it", "depth,round,fillet,top,twist", "top bottom left right front back center"},
        {"revolve", "revolve r,y r,y ~r,y ... [round=r] [fillet=r]", "Outline turned around y; r >= 0; ~ as in extrude", "round,fillet",
         "top bottom side(angle,0..1) center"},
        {"pipe", "pipe x,y,z x,y,z ... d=D [d2=at the end] [id=inner diameter] | box=W,H   [bend=radius]",
         "Bar from point to point, no rot needed; d2 tapers it; ~x,y,z makes an arc through that point; H is upright on a level path",
         "d,d2,box,id,bend", "start end center"},
        {"helix", "helix d=coil diameter h=H turns=N t=thickness [d2=coil diameter at the top]", "Round wire winding up around y, for springs and threads; h is the rise between its ends", "d,h,turns,t,d2",
         "top bottom center"},
        {"hull", "hull x,y,z,r x,y,z,r ...", "Tight skin around balls of radius r, 0 for a sharp corner; for grips, cushions and wedges", "", "top bottom left right front back center"},
        {"hole", "hole d=D [depth=] [cbore=D,depth] [csink=D]",
         "Drill, only in \"-\" and \"cut\" lines; goes through when depth is left out", "d,r,depth,cbore,csink", ""},
    };
    return table;
}

std::string format(double value) {
    char buffer[64];
    if (std::fabs(value) < 5e-7) value = 0;
    const auto r = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::general, 5);
    return std::string(buffer, r.ptr);
}

Frame operator*(const mat3x4& m, const Frame& f) {
    const auto dir = [&](vec3 v) { return la::normalize(m * vec4(v, 0.0)); };
    return {dir(f.x), dir(f.y), dir(f.z), m * vec4(f.origin, 1.0)};
}

int Tessellation::circle(double radius) const {
    double n = minCircle;
    if (tolerance > 0 && radius > tolerance) n = std::max(n, std::ceil(kPi / std::acos(1 - tolerance / radius)));
    // Multiples of four keep the extents exact.
    return std::min(1024, (int(n) + 3) / 4 * 4);
}

int Tessellation::corner(double radius, double angle) const {
    double n = std::ceil(minCorner * angle / (kPi / 2) - 1e-6);
    if (tolerance > 0 && radius > tolerance) n = std::max(n, std::ceil(angle / (2 * std::acos(1 - tolerance / radius))));
    return std::clamp(int(n), 1, 256);
}

bool Context::fail(const Statement& s, const std::string& message, const std::string& hint) const {
    error = {s.line, s.name + ": " + message, hint};
    return false;
}

bool Context::number(const Statement& s, const std::string& text, const char* what, double& out) const {
    std::string why;
    return evaluate(text, program.variables, out, why) || fail(s, std::string(what) + ": " + why);
}

bool Context::key(const Statement& s, const char* name, double& out, bool& present) const {
    const auto it = s.keys.find(name);
    present = it != s.keys.end();
    return !present || number(s, it->second, name, out);
}

bool Context::vector(const Statement& s, const std::string& text, const char* what, vec3& out) const {
    const auto c = splitTop(text);
    if (c.size() != 3) return fail(s, std::string(what) + " needs x,y,z, got \"" + text + "\"");
    return number(s, c[0], what, out.x) && number(s, c[1], what, out.y) && number(s, c[2], what, out.z);
}

namespace {

const OpInfo& info(const std::string& op) {
    return *std::find_if(operators().begin(), operators().end(), [&](const OpInfo& o) { return op == o.name; });
}

bool usage(const Context& ctx, const Statement& s, const std::string& message) {
    return ctx.fail(s, message, info(s.op).usage);
}

bool positive(const Context& ctx, const Statement& s, const char* what, double v) {
    return v > 0 || ctx.fail(s, std::string(what) + " must be greater than 0, got " + format(v));
}

// d= or r=
bool radius(const Context& ctx, const Statement& s, const char* diameterKey, const char* radiusKey, double& out,
            bool& present) {
    bool d = false, r = false;
    if (!ctx.key(s, diameterKey, out, d)) return false;
    if (d) out /= 2;
    if (!ctx.key(s, radiusKey, out, r)) return false;
    if (d && r) return usage(ctx, s, std::string("give ") + diameterKey + " or " + radiusKey + ", not both");
    present = d || r;
    return !present || out >= 0 || ctx.fail(s, std::string(radiusKey) + " must not be negative");
}

struct Corner {
    vec2 p;
    double radius = 0;
    bool single = false; // one straight segment: a bevel
    bool arc = false;    // on or at the end of an arc: never rounded
};

// Arc from a through m to b.
struct Arc {
    vec3 center, e1, e2;
    double radius = 0, middle = 0, end = 0; // angles from a

    bool set(vec3 a, vec3 m, vec3 b) {
        const vec3 u = m - a, v = b - a, n = la::cross(u, v);
        const double nn = la::dot(n, n), uu = la::dot(u, u), vv = la::dot(v, v);
        if (!(nn > 1e-12 * uu * vv) || !(la::dot(b - m, b - m) > 0)) return false;
        center = a + (la::cross(n, u) * vv + la::cross(v, n) * uu) / (2 * nn);
        radius = la::length(a - center);
        e1 = (a - center) / radius;
        e2 = la::cross(n / std::sqrt(nn), e1);
        const auto angle = [&](vec3 p) {
            const double t = std::atan2(la::dot(p - center, e2), la::dot(p - center, e1));
            return t < 0 ? t + 2 * kPi : t;
        };
        middle = angle(m);
        end = angle(b);
        return middle < end;
    }
    vec3 point(double t) const { return center + (e1 * std::cos(t) + e2 * std::sin(t)) * radius; }
    vec3 direction(double t) const { return e2 * std::cos(t) - e1 * std::sin(t); }

    // Points strictly between the ends. The given middle point stays a vertex, so a crest is exact.
    std::vector<vec3> between(const Tessellation& tess, vec3 m, double reach) const {
        std::vector<vec3> out;
        const auto half = [&](double from, double to) {
            // The measuring pass has no tolerance yet; too few steps there could make outlines cross.
            const int coarse = tess.tolerance > 0 ? 1 : int(std::ceil((to - from) / (kPi / 32)));
            const int steps = std::max(coarse, tess.corner(radius + reach, to - from));
            for (int k = 1; k < steps; ++k) out.push_back(point(from + (to - from) * k / steps));
        };
        half(0, middle);
        out.push_back(m);
        half(middle, end);
        return out;
    }
};

// "~x,y" marks the middle of an arc between its two neighbours.
bool arcMark(std::string& text) {
    if (text.empty() || text[0] != '~') return false;
    text.erase(0, 1);
    return true;
}

// Replaces corners by arcs. This is where all rounding of solid parts happens: on the outline,
// before there is a surface, which stays exact where rounding edges of a finished mesh does not.
bool roundOutline(const Context& ctx, const Statement& s, const std::vector<Corner>& in, manifold::SimplePolygon& out,
                  const char* what) {
    const size_t n = in.size();
    out.clear();
    std::vector<double> reach(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const vec2 a = in[(i + n - 1) % n].p - in[i].p, b = in[(i + 1) % n].p - in[i].p;
        const double lengthA = la::length(a), lengthB = la::length(b);
        if (lengthA <= 0 || lengthB <= 0) return ctx.fail(s, "the outline repeats a point");
        const double angle = std::acos(std::clamp(la::dot(a, b) / (lengthA * lengthB), -1.0, 1.0)); // interior, < pi
        if (in[i].radius > 0 && kPi - angle > 1e-6) reach[i] = in[i].radius / std::tan(angle / 2);
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n;
        const double edge = la::length(in[j].p - in[i].p), need = reach[i] + reach[j];
        if (need > edge * (1 + 1e-9)) {
            const double r = std::max(in[i].radius, in[j].radius);
            return ctx.fail(s, std::string(what) + "=" + format(r) + " does not fit an edge of length " + format(edge),
                            std::string(what) + " at most " + format(std::floor(r * edge / need * 1000) / 1000));
        }
    }
    const auto push = [&](vec2 p) {
        if (out.empty() || la::length(p - out.back()) > 1e-9) out.push_back(p);
    };
    for (size_t i = 0; i < n; ++i) {
        if (reach[i] <= 0) {
            push(in[i].p);
            continue;
        }
        const vec2 a = la::normalize(in[(i + n - 1) % n].p - in[i].p), b = la::normalize(in[(i + 1) % n].p - in[i].p);
        const vec2 from = in[i].p + a * reach[i], to = in[i].p + b * reach[i];
        const double turn = kPi - std::acos(std::clamp(la::dot(a, b), -1.0, 1.0));
        const vec2 center = in[i].p + la::normalize(a + b) * std::hypot(reach[i], in[i].radius);
        const int steps = in[i].single ? 1 : ctx.tess.corner(in[i].radius, turn);
        const vec2 u = (from - center) / in[i].radius, w = (to - center) / in[i].radius;
        push(from);
        for (int k = 1; k < steps; ++k) {
            const double t = double(k) / steps;
            push(center + (u * std::sin((1 - t) * turn) + w * std::sin(t * turn)) / std::sin(turn) * in[i].radius);
        }
        push(to);
    }
    while (out.size() > 1 && la::length(out.front() - out.back()) <= 1e-9) out.pop_back();
    return true;
}

double area(const std::vector<Corner>& p) {
    double a = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const vec2 u = p[i].p, v = p[(i + 1) % p.size()].p;
        a += u.x * v.y - v.x * u.y;
    }
    return a / 2;
}

bool simpleOutline(const std::vector<Corner>& p) {
    const auto side = [](vec2 a, vec2 b, vec2 c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); };
    const size_t n = p.size();
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 2; j < n; ++j) {
            if (i == 0 && j == n - 1) continue;
            const vec2 a = p[i].p, b = p[(i + 1) % n].p, c = p[j].p, d = p[(j + 1) % n].p;
            if (side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0) return false;
        }
    return true;
}

// Reads the outline, orders it counter-clockwise and gives every corner its radius.
bool readOutline(const Context& ctx, const Statement& s, std::vector<Corner>& out) {
    if (s.args.size() < 3) return usage(ctx, s, "an outline needs at least three points");
    if (s.args.size() > 512) return ctx.fail(s, "an outline takes at most 512 points");
    std::vector<Corner> given;
    for (std::string a : s.args) {
        Corner k;
        k.arc = arcMark(a);
        const auto c = splitTop(a);
        if (c.size() != 2) return usage(ctx, s, "outline points are x,y, got \"" + a + "\"");
        if (!ctx.number(s, c[0], "point", k.p.x) || !ctx.number(s, c[1], "point", k.p.y)) return false;
        given.push_back(k);
    }
    const size_t count = given.size();
    for (size_t i = 0; i < count; ++i) {
        const Corner &before = given[(i + count - 1) % count], &after = given[(i + 1) % count];
        if (!given[i].arc) {
            out.push_back(given[i]);
            out.back().arc = before.arc || after.arc;
            continue;
        }
        if (i == 0 || before.arc || after.arc) return ctx.fail(s, "~ needs a plain point before and after it", "0,0 ~50,20 100,0");
        Arc arc;
        const vec3 m(given[i].p, 0.0);
        if (!arc.set(vec3(before.p, 0.0), m, vec3(after.p, 0.0)))
            return ctx.fail(s, "the three points of the arc at \"" + s.args[i] + "\" lie on one line or repeat", "leave ~ out for a straight edge");
        for (const vec3& q : arc.between(ctx.tess, m, 0)) out.push_back({{q.x, q.y}, 0, false, true});
    }
    const double signedArea = area(out);
    if (std::fabs(signedArea) < 1e-12) return ctx.fail(s, "the outline has no area");
    if (!simpleOutline(out)) return ctx.fail(s, "the outline crosses itself");
    if (signedArea < 0) std::reverse(out.begin(), out.end());
    double convex = 0, concave = 0;
    bool present = false;
    if (!ctx.key(s, "round", convex, present) || !ctx.key(s, "fillet", concave, present)) return false;
    if (convex < 0 || concave < 0) return ctx.fail(s, "round and fillet must not be negative");
    const size_t n = out.size();
    for (size_t i = 0; i < n; ++i) {
        const vec2 a = out[i].p - out[(i + n - 1) % n].p, b = out[(i + 1) % n].p - out[i].p;
        if (!out[i].arc) out[i].radius = a.x * b.y - a.y * b.x > 0 ? convex : concave;
    }
    return true;
}

Manifold turn(const manifold::SimplePolygon& outline, int segments) {
    // Revolve turns around z; the language stands parts on y.
    return Manifold::Revolve({outline}, {segments}).Rotate(-90);
}

// Rounded frustum around y, from y0 to y1.
bool frustum(const Context& ctx, const Statement& s, double r0, double r1, double y0, double y1, double round, bool bevel,
             Manifold& out, int sides = 0) {
    std::vector<Corner> p;
    p.push_back({{0, y0}});
    if (r0 > 0) p.push_back({{r0, y0}, round, bevel});
    if (r1 > 0) p.push_back({{r1, y1}, round, bevel});
    p.push_back({{0, y1}});
    manifold::SimplePolygon outline;
    if (!roundOutline(ctx, s, p, outline, bevel ? "bevel" : "round")) return false;
    out = turn(outline, sides ? sides : ctx.tess.circle(std::max(r0, r1)));
    return true;
}

Manifold blockSolid(const Context& ctx, vec3 size, double round, bool bevel) {
    if (round <= 0) return Manifold::Cube(size, true);
    const vec3 inner = size / 2.0 - vec3(round);
    std::vector<Manifold> corners;
    if (bevel) {
        for (int axis = 0; axis < 3; ++axis) {
            vec3 c = size - vec3(2 * round);
            c[axis] = size[axis];
            corners.push_back(Manifold::Cube(c, true));
        }
    } else {
        const Manifold ball = Manifold::Sphere(round, {4 * ctx.tess.corner(round, kPi / 2)});
        for (int i = 0; i < 8; ++i)
            corners.push_back(ball.Translate({i & 1 ? inner.x : -inner.x, i & 2 ? inner.y : -inner.y, i & 4 ? inner.z : -inner.z}));
    }
    return Manifold::Hull(corners);
}

void boxAnchors(Shape& s) {
    const auto b = s.solid.BoundingBox();
    const vec3 c = b.Center();
    const vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    s.anchors["center"] = {X, Y, Z, c};
    s.anchors["top"] = {X, Y, Z, {c.x, b.max.y, c.z}};
    s.anchors["bottom"] = {X, -Y, -Z, {c.x, b.min.y, c.z}};
    s.anchors["right"] = {Z, X, Y, {b.max.x, c.y, c.z}};
    s.anchors["left"] = {-Z, -X, Y, {b.min.x, c.y, c.z}};
    s.anchors["front"] = {-X, Z, Y, {c.x, c.y, b.max.z}};
    s.anchors["back"] = {X, -Z, Y, {c.x, c.y, b.min.z}};
}

void roundAnchors(Shape& s, double r0, double r1, double y0, double y1) {
    boxAnchors(s);
    for (const char* n : {"left", "right", "front", "back"}) s.anchors.erase(n);
    s.round = true;
    s.radiusLow = r0;
    s.radiusHigh = r1;
    s.yLow = y0;
    s.yHigh = y1;
}

// wall= and open=: which ends the cavity breaks through.
bool readWall(const Context& ctx, const Statement& s, double limit, double& wall, bool& top, bool& bottom) {
    bool present = false;
    if (!ctx.key(s, "wall", wall, present)) return false;
    if (!present) return !s.keys.count("open") || ctx.fail(s, "open needs wall", "wall=2 open=top");
    if (!positive(ctx, s, "wall", wall)) return false;
    if (wall >= limit) return ctx.fail(s, "wall=" + format(wall) + " leaves no room inside", "wall below " + format(limit));
    const auto it = s.keys.find("open");
    const std::string open = it == s.keys.end() ? "top" : it->second;
    top = open == "top" || open == "both";
    bottom = open == "bottom" || open == "both";
    return top || bottom || open == "none" || ctx.fail(s, "unknown open \"" + open + "\"", "top, bottom, both, none");
}

bool edgeKeys(const Context& ctx, const Statement& s, double limit, double& round, bool& bevel) {
    bool r = false, b = false;
    if (!ctx.key(s, "round", round, r) || !ctx.key(s, "bevel", round, b)) return false;
    if (r && b) return usage(ctx, s, "give round or bevel, not both");
    bevel = b;
    if (round < 0) return ctx.fail(s, "round must not be negative");
    if (round > limit * (1 + 1e-7))
        return ctx.fail(s, std::string(b ? "bevel=" : "round=") + format(round) + " is more than half the smallest side",
                        std::string(b ? "bevel" : "round") + " at most " + format(limit));
    if (round > limit * 0.999) round = limit * 0.999; // a fully round end still needs a sliver of flat
    return true;
}

bool makeBox(Context& ctx, const Statement& s, Shape& out) {
    vec3 size;
    if (s.args.size() != 1) return usage(ctx, s, "box needs one size X,Y,Z");
    if (!ctx.vector(s, s.args[0], "size", size)) return false;
    for (int i = 0; i < 3; ++i)
        if (!positive(ctx, s, "size", size[i])) return false;
    const double half = la::minelem(size) / 2;
    double round = 0, wall = 0;
    bool bevel = false, top = false, bottom = false;
    if (!edgeKeys(ctx, s, half, round, bevel) || !readWall(ctx, s, half, wall, top, bottom)) return false;
    out.solid = blockSolid(ctx, size, round, bevel);
    boxAnchors(out);
    if (wall > 0) {
        const double inside = std::max(0.0, round - wall), over = size.y;
        const vec3 cavity = size - vec3(2 * wall);
        Manifold c = blockSolid(ctx, cavity, inside, bevel);
        // The cavity's straight walls continue past an open end, so no skin can be left there.
        const vec3 half2 = cavity / 2.0;
        const auto column = [&](double lo, double hi) {
            manifold::SimplePolygon outline;
            const std::vector<Corner> p = {{{-half2.x, -half2.z}, inside, bevel}, {{half2.x, -half2.z}, inside, bevel},
                                           {{half2.x, half2.z}, inside, bevel}, {{-half2.x, half2.z}, inside, bevel}};
            roundOutline(ctx, s, p, outline, "round");
            return Manifold::Extrude({outline}, hi - lo).Rotate(-90).Translate({0, lo, 0});
        };
        if (top) c += column(0, over);
        if (bottom) c += column(-over, 0);
        out.solid -= c;
    }
    return true;
}

bool makeCylinder(Context& ctx, const Statement& s, Shape& out) {
    if (!s.args.empty()) return usage(ctx, s, "cyl takes key=value only");
    double r0 = 0, r1 = 0, h = 0, id = 0;
    bool hasR = false, hasTop = false, hasH = false, hasId = false;
    if (!radius(ctx, s, "d", "r", r0, hasR) || !radius(ctx, s, "d2", "r2", r1, hasTop) || !ctx.key(s, "h", h, hasH) ||
        !ctx.key(s, "id", id, hasId))
        return false;
    if (!hasR || !hasH) return usage(ctx, s, "cyl needs d (or r) and h");
    if (!hasTop) r1 = r0;
    if (!positive(ctx, s, "h", h) || !positive(ctx, s, "radius", std::max(r0, r1))) return false;
    double round = 0, wall = 0;
    bool bevel = false, top = false, bottom = false;
    const double limit = std::min(h / 2, std::min(r0, r1) > 0 ? std::min(r0, r1) : std::max(r0, r1) / 2);
    if (!edgeKeys(ctx, s, limit, round, bevel) || !readWall(ctx, s, std::min(h / 2, std::min(r0, r1)), wall, top, bottom))
        return false;
    if (hasId && wall > 0) return usage(ctx, s, "give id or wall, not both");
    double sides = 0;
    bool faceted = false;
    if (!ctx.key(s, "sides", sides, faceted)) return false;
    if (faceted && (sides < 3 || sides > 128 || sides != std::floor(sides))) return ctx.fail(s, "sides must be a whole number from 3 to 128");
    // Distance from the axis to a flat side, for a unit radius.
    const double flat = faceted ? std::cos(kPi / sides) : 1.0;
    if (!frustum(ctx, s, r0, r1, -h / 2, h / 2, round, bevel, out.solid, int(sides))) return false;
    roundAnchors(out, r0, r1, -h / 2, h / 2);
    if (hasId) {
        if (!positive(ctx, s, "id", id)) return false;
        if (id / 2 >= std::min(r0, r1) * flat) return ctx.fail(s, "id=" + format(id) + " is not smaller than the outside", "id below " + format(2 * std::min(r0, r1) * flat));
        Manifold bore;
        if (!frustum(ctx, s, id / 2, id / 2, -h, h, 0, false, bore)) return false;
        out.solid -= bore;
    } else if (wall > 0) {
        const double inset = wall / flat;
        if (inset >= std::min(r0, r1)) return ctx.fail(s, "wall=" + format(wall) + " leaves no room inside", "wall below " + format(std::min(r0, r1) * flat));
        const double slope = (r1 - r0) / h, lo = bottom ? -h : -h / 2 + wall, hi = top ? h : h / 2 - wall;
        const auto at = [&](double y) { return r0 + slope * (y + h / 2) - inset; };
        // Past an open end the cavity keeps its rim radius instead of following the slope.
        std::vector<Corner> p = {{{0, lo}}};
        if (bottom) p.push_back({{at(-h / 2), lo}});
        p.push_back({{at(std::max(lo, -h / 2)), std::max(lo, -h / 2)}});
        p.push_back({{at(std::min(hi, h / 2)), std::min(hi, h / 2)}});
        if (top) p.push_back({{at(h / 2), hi}});
        p.push_back({{0, hi}});
        manifold::SimplePolygon outline;
        for (const Corner& c : p) outline.push_back(c.p);
        out.solid -= turn(outline, faceted ? int(sides) : ctx.tess.circle(std::max(r0, r1)));
    }
    return true;
}

bool makeSphere(Context& ctx, const Statement& s, Shape& out) {
    vec3 r{0, 0, 0};
    double single = 0;
    bool present = false;
    if (!radius(ctx, s, "d", "r", single, present)) return false;
    if (s.args.size() == 1 && !present) {
        if (!ctx.vector(s, s.args[0], "radii", r)) return false;
    } else if (s.args.empty() && present) {
        r = vec3(single);
    } else {
        return usage(ctx, s, "sphere needs d, r or three radii");
    }
    if (!positive(ctx, s, "radius", la::minelem(r))) return false;
    out.solid = Manifold::Sphere(1.0, {ctx.tess.circle(la::maxelem(r))}).Scale(r);
    boxAnchors(out);
    return true;
}

bool makeCapsule(Context& ctx, const Statement& s, Shape& out) {
    double r = 0, h = 0;
    bool hasR = false, hasH = false;
    if (!s.args.empty() || !radius(ctx, s, "d", "r", r, hasR) || !ctx.key(s, "h", h, hasH) || !hasR || !hasH)
        return ctx.error.message.empty() ? usage(ctx, s, "capsule needs d (or r) and h") : false;
    if (!positive(ctx, s, "radius", r)) return false;
    if (h <= 2 * r) return ctx.fail(s, "h must be more than the diameter " + format(2 * r), "use sphere for a ball");
    const Manifold ball = Manifold::Sphere(r, {ctx.tess.circle(r)});
    out.solid = Manifold::Hull({ball.Translate({0, h / 2 - r, 0}), ball.Translate({0, r - h / 2, 0})});
    roundAnchors(out, r, r, r - h / 2, h / 2 - r);
    return true;
}

bool makeTorus(Context& ctx, const Statement& s, Shape& out) {
    double d = 0, t = 0;
    bool hasD = false, hasT = false;
    if (!ctx.key(s, "d", d, hasD) || !ctx.key(s, "t", t, hasT)) return false;
    if (!hasD || !hasT || !s.args.empty()) return usage(ctx, s, "torus needs d and t");
    if (!positive(ctx, s, "t", t)) return false;
    if (t >= d) return ctx.fail(s, "t must be smaller than d", "t below " + format(d));
    manifold::SimplePolygon ring;
    const int n = ctx.tess.circle(t / 2);
    for (int i = 0; i < n; ++i) ring.push_back({d / 2 + t / 2 * std::cos(2 * kPi * i / n), t / 2 * std::sin(2 * kPi * i / n)});
    out.solid = turn(ring, ctx.tess.circle((d + t) / 2));
    boxAnchors(out);
    for (const char* n2 : {"left", "right", "front", "back"}) out.anchors.erase(n2);
    return true;
}

double lattice(int x, int y, int z, uint32_t seed) {
    uint32_t h = seed * 0x9E3779B1u ^ uint32_t(x) * 0x85EBCA77u ^ uint32_t(y) * 0xC2B2AE3Du ^ uint32_t(z) * 0x27D4EB2Fu;
    h = (h ^ h >> 15) * 0x2C1B3C6Du;
    h = (h ^ h >> 12) * 0x297A2D39u;
    return double(h ^ h >> 15) / 2147483647.5 - 1;
}

// Smooth value noise, -1..1.
double noise(vec3 p, uint32_t seed) {
    const vec3 f0{std::floor(p.x), std::floor(p.y), std::floor(p.z)}, t = p - f0, w = t * t * (3.0 - 2.0 * t);
    double sum = 0;
    for (int i = 0; i < 8; ++i)
        sum += lattice(int(f0.x) + (i & 1), int(f0.y) + (i >> 1 & 1), int(f0.z) + (i >> 2), seed) *
               (i & 1 ? w.x : 1 - w.x) * (i & 2 ? w.y : 1 - w.y) * (i & 4 ? w.z : 1 - w.z);
    return sum;
}

// Every point only moves along its own ray from the centre, so the surface cannot cross itself.
bool makeRock(Context& ctx, const Statement& s, Shape& out) {
    vec3 size;
    double seed = 1, facets = 14, rough = 0.4, flat = 0;
    bool given = false;
    if (s.args.size() != 1) return usage(ctx, s, "rock needs one size X,Y,Z");
    if (!ctx.vector(s, s.args[0], "size", size) || !positive(ctx, s, "size", la::minelem(size))) return false;
    if (!ctx.key(s, "seed", seed, given) || !ctx.key(s, "facets", facets, given) || !ctx.key(s, "rough", rough, given) || !ctx.key(s, "flat", flat, given)) return false;
    if (seed < 0 || seed > 1e9 || seed != std::floor(seed)) return ctx.fail(s, "seed must be a whole number from 0 up");
    if (facets < 0 || facets > 200 || facets != std::floor(facets)) return ctx.fail(s, "facets must be a whole number from 0 to 200");
    if (rough < 0 || rough > 1 || flat < 0 || flat > 1) return ctx.fail(s, "rough and flat go from 0 to 1");
    const uint32_t id = uint32_t(seed) + 1;
    std::vector<vec4> planes;
    for (int i = 0; i < int(facets); ++i) {
        const double y = lattice(i, 1, 0, id), a = kPi * lattice(i, 2, 0, id), r = std::sqrt(std::max(0.0, 1 - y * y));
        planes.push_back({r * std::cos(a), y, r * std::sin(a), 0.8 + 0.12 * lattice(i, 3, 0, id)});
    }
    const int around = std::min(192, 2 * ctx.tess.circle(la::maxelem(size) / 2));
    out.solid = Manifold::Sphere(1.0, {around}).Warp([&](vec3& v) {
        const vec3 d = la::normalize(v);
        double r = 1;
        for (const vec4& p : planes)
            if (const double c = d.x * p.x + d.y * p.y + d.z * p.z; c > 0.05) r = std::min(r, p.w / c);
        double bumps = 0;
        for (int octave = 0; octave < 4; ++octave) bumps += noise(d * (1.7 * (1 << octave)) + vec3(17.0 * octave), id + octave) / (1 << octave);
        r *= 1 + 0.22 * rough * bumps;
        if (d.y < 0) r = std::min(r, (1 - 0.75 * flat) / std::max(-d.y, 1e-9));
        v = d * r;
    });
    const auto box = out.solid.BoundingBox();
    out.solid = out.solid.Translate(-box.Center()).Scale(size / box.Size());
    boxAnchors(out);
    return true;
}

bool makeExtrude(Context& ctx, const Statement& s, Shape& out) {
    std::vector<Corner> p;
    double depth = 0;
    bool present = false;
    if (!readOutline(ctx, s, p) || !ctx.key(s, "depth", depth, present)) return false;
    if (!present) return usage(ctx, s, "extrude needs depth");
    if (!positive(ctx, s, "depth", depth)) return false;
    manifold::SimplePolygon outline;
    if (!roundOutline(ctx, s, p, outline, s.keys.count("round") ? "round" : "fillet")) return false;
    double twist = 0;
    if (!ctx.key(s, "twist", twist, present)) return false;
    if (std::fabs(twist) > 3600) return ctx.fail(s, "twist takes at most 3600 degrees");
    vec2 top{1, 1};
    if (const auto it = s.keys.find("top"); it != s.keys.end()) {
        const auto c = splitTop(it->second);
        if (c.size() > 2 || !ctx.number(s, c[0], "top", top.x)) return ctx.error.message.empty() ? usage(ctx, s, "top takes one or two scales") : false;
        top.y = top.x;
        if (c.size() == 2 && !ctx.number(s, c[1], "top", top.y)) return false;
        if (top.x < 0 || top.y < 0 || (top.x == 0) != (top.y == 0) || std::max(top.x, top.y) > 1000)
            return ctx.fail(s, "top scales must be above 0, or both 0 for a point");
    }
    double reach = 0;
    for (const vec2& q : outline) reach = std::max(reach, la::length(q) * std::max(1.0, std::max(top.x, top.y)));
    const int steps = twist == 0 ? 0 : std::max(2, int(std::ceil(ctx.tess.circle(reach) * std::fabs(twist) / 360)));
    out.solid = Manifold::Extrude({outline}, depth, steps, twist, top).Translate({0, 0, -depth / 2});
    boxAnchors(out);
    return true;
}

bool makeRevolve(Context& ctx, const Statement& s, Shape& out) {
    std::vector<Corner> p;
    if (!readOutline(ctx, s, p)) return false;
    double r = 0, y0 = p[0].p.y, y1 = y0;
    for (Corner& c : p) {
        if (c.p.x < 0) return ctx.fail(s, "revolve radii must not be negative, got " + format(c.p.x));
        if (c.p.x == 0) c.radius = 0; // the axis is not an edge
        r = std::max(r, c.p.x);
        y0 = std::min(y0, c.p.y);
        y1 = std::max(y1, c.p.y);
    }
    manifold::SimplePolygon outline;
    if (!roundOutline(ctx, s, p, outline, "round")) return false;
    out.solid = turn(outline, ctx.tess.circle(r));
    roundAnchors(out, r, r, y0, y1);
    return true;
}

vec3 anyPerpendicular(vec3 t) {
    const vec3 up = std::fabs(t.y) < 0.99 ? vec3(0, 1, 0) : vec3(0, 0, 1);
    return la::normalize(la::cross(up, t));
}

// Convex section carried along a polyline. Each ring lies in the plane halving its corner, so the
// section keeps its true size on both sides of a bend. The end faces are square to startDir and
// endDir. `taper` is the size at the end relative to the start. `folds` is set when a ring would
// pass the one before it.
Manifold sweep(const std::vector<vec3>& path, const std::vector<vec2>& section, vec3 startDir, vec3 endDir, double taper,
               bool& folds) {
    manifold::MeshGL64 mesh;
    const size_t m = section.size(), n = path.size();
    const vec3 first = la::normalize(path[1] - path[0]);
    const vec3 right = anyPerpendicular(first), up = la::cross(first, right);
    std::vector<vec3> ring(m);
    double size = 0, length = 0, walked = 0, scale = 1;
    for (size_t i = 1; i < n; ++i) length += la::length(path[i] - path[i - 1]);
    for (size_t j = 0; j < m; ++j) {
        const vec3 q = right * section[j].x + up * section[j].y;
        ring[j] = path[0] + q - first * (la::dot(q, startDir) / la::dot(first, startDir));
        size = std::max(size, la::length(q));
    }
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) {
            const vec3 in = la::normalize(path[i] - path[i - 1]);
            const vec3 next = i + 1 < n ? la::normalize(path[i + 1] - path[i]) : endDir;
            const vec3 plane = i + 1 < n ? la::normalize(in + next) : endDir;
            walked += la::length(path[i] - path[i - 1]);
            const double wanted = 1 + (taper - 1) * walked / length;
            for (vec3& q : ring) {
                const double ahead = la::dot(path[i] - q, plane) / la::dot(in, plane);
                if (ahead < -1e-9 * size) folds = true;
                q = path[i] + (q + in * ahead - path[i]) * (wanted / scale);
            }
            scale = wanted;
        }
        for (const vec3& q : ring) mesh.vertProperties.insert(mesh.vertProperties.end(), {q.x, q.y, q.z});
    }
    const auto tri = [&](uint64_t a, uint64_t b, uint64_t c) { mesh.triVerts.insert(mesh.triVerts.end(), {a, b, c}); };
    for (size_t i = 0; i + 1 < n; ++i)
        for (size_t j = 0; j < m; ++j) {
            const size_t a = i * m + j, b = i * m + (j + 1) % m;
            tri(a, b, b + m);
            tri(a, b + m, a + m);
        }
    for (size_t j = 1; j + 1 < m; ++j) {
        tri(0, j + 1, j);
        tri((n - 1) * m, (n - 1) * m + j, (n - 1) * m + j + 1);
    }
    return Manifold(mesh);
}

bool makePipe(Context& ctx, const Statement& s, Shape& out) {
    if (s.args.size() < 2) return usage(ctx, s, "pipe needs at least two points x,y,z");
    if (s.args.size() > 512) return ctx.fail(s, "pipe takes at most 512 points");
    std::vector<vec3> p;
    std::vector<vec3> middle;    // arc point between p[i] and p[i + 1]
    std::vector<char> curved;    // whether there is one
    bool pending = false;
    vec3 via;
    for (std::string a : s.args) {
        const bool mark = arcMark(a);
        vec3 q;
        if (!ctx.vector(s, a, "point", q)) return false;
        if (mark) {
            if (p.empty() || pending) return ctx.fail(s, "~ needs a plain point before and after it", "0,0,0 ~50,0,20 100,0,0");
            via = q;
            pending = true;
            continue;
        }
        if (!p.empty()) {
            middle.push_back(via);
            curved.push_back(pending);
        }
        p.push_back(q);
        pending = false;
    }
    if (pending) return ctx.fail(s, "~ needs a plain point before and after it", "0,0,0 ~50,0,20 100,0,0");
    std::vector<Arc> arcs(curved.size());
    for (size_t i = 0; i < p.size(); ++i) {
        if (i && curved[i - 1]) {
            if (!arcs[i - 1].set(p[i - 1], middle[i - 1], p[i]))
                return ctx.fail(s, "the three points of an arc lie on one line or repeat", "leave ~ out for a straight bar");
        } else if (i && la::length(p[i] - p[i - 1]) <= 0) return ctx.fail(s, "the path repeats a point");
    }
    double d = 0, d2 = 0, id = 0, bend = 0;
    bool hasD = false, hasD2 = false, hasId = false, hasBend = false;
    if (!ctx.key(s, "d", d, hasD) || !ctx.key(s, "d2", d2, hasD2) || !ctx.key(s, "id", id, hasId) || !ctx.key(s, "bend", bend, hasBend)) return false;
    const auto box = s.keys.find("box");
    if (hasD == (box != s.keys.end())) return usage(ctx, s, "pipe needs d or box");
    std::vector<vec2> section, bore;
    if (!hasD2) d2 = d;
    double reach = std::max(d, d2) / 2;
    const auto circle = [&](double r) {
        std::vector<vec2> c;
        const int n = ctx.tess.circle(std::max(d, d2) / 2);
        for (int i = 0; i < n; ++i) c.push_back({r * std::cos(2 * kPi * i / n), r * std::sin(2 * kPi * i / n)});
        return c;
    };
    if (hasD) {
        if (!positive(ctx, s, "d", d) || !positive(ctx, s, "d2", d2)) return false;
        section = circle(d / 2);
        if (hasId) {
            if (!positive(ctx, s, "id", id)) return false;
            if (id >= std::min(d, d2)) return ctx.fail(s, "id must be smaller than d and d2", "id below " + format(std::min(d, d2)));
            bore = circle(id / 2);
        }
    } else {
        if (hasId || hasD2) return usage(ctx, s, "id and d2 need a round pipe");
        const auto c = splitTop(box->second);
        double w = 0, h = 0;
        if (c.size() != 2) return usage(ctx, s, "box needs W,H");
        if (!ctx.number(s, c[0], "box", w) || !ctx.number(s, c[1], "box", h) || !positive(ctx, s, "box", std::min(w, h))) return false;
        section = {{-w / 2, -h / 2}, {w / 2, -h / 2}, {w / 2, h / 2}, {-w / 2, h / 2}};
        reach = std::hypot(w, h) / 2;
    }
    if (!hasBend) bend = reach * 2.5;
    if (hasBend && bend < reach)
        return ctx.fail(s, "bend=" + format(bend) + " is tighter than the bar, which would fold", "bend at least " + format(reach));

    std::vector<vec3> path{p[0]};
    std::vector<double> cutBack(p.size(), 0.0);
    // Direction of travel where segment i starts and where it ends.
    const auto leaves = [&](size_t i) { return curved[i] ? arcs[i].direction(0) : la::normalize(p[i + 1] - p[i]); };
    const auto arrives = [&](size_t i) { return curved[i] ? arcs[i].direction(arcs[i].end) : la::normalize(p[i + 1] - p[i]); };
    for (size_t i = 1; i + 1 < p.size(); ++i) {
        if (curved[i - 1] || curved[i]) {
            const double kink = std::acos(std::clamp(la::dot(arrives(i - 1), leaves(i)), -1.0, 1.0)) * 180 / kPi;
            if (kink > 2)
                return ctx.fail(s, "the path has a corner of " + format(kink) + " degrees where an arc ends",
                                "let the arc run on smoothly, or make two pipes that overlap there");
            continue;
        }
        const vec3 a = la::normalize(p[i - 1] - p[i]), b = la::normalize(p[i + 1] - p[i]);
        const double turnAngle = kPi - std::acos(std::clamp(la::dot(a, b), -1.0, 1.0));
        if (turnAngle < 1e-6) continue;
        if (kPi - turnAngle < 0.05) return ctx.fail(s, "the path turns back on itself at point " + std::to_string(i + 1));
        cutBack[i] = bend * std::tan(turnAngle / 2);
    }
    for (size_t i = 0; i + 1 < p.size(); ++i) {
        if (curved[i]) continue;
        const double edge = la::length(p[i + 1] - p[i]), need = cutBack[i] + cutBack[i + 1];
        if (need > edge * (1 + 1e-9)) {
            const double fit = std::floor(bend * edge / need * 1000) / 1000;
            return ctx.fail(s, "bend=" + format(bend) + " does not fit between points " + std::to_string(i + 1) + " and " + std::to_string(i + 2),
                            fit >= reach ? "bend=" + format(fit) : "move the points apart, or use a thinner bar");
        }
    }
    const auto push = [&](vec3 q) {
        if (la::length(q - path.back()) > 1e-9 * (1 + la::length(q))) path.push_back(q);
    };
    const auto pushArc = [&](size_t i) {
        if (curved[i])
            for (const vec3& q : arcs[i].between(ctx.tess, middle[i], reach)) push(q);
    };
    for (size_t i = 1; i + 1 < p.size(); ++i) {
        pushArc(i - 1);
        if (cutBack[i] <= 0) {
            push(p[i]);
            continue;
        }
        const vec3 a = la::normalize(p[i - 1] - p[i]), b = la::normalize(p[i + 1] - p[i]);
        const double turnAngle = kPi - std::acos(std::clamp(la::dot(a, b), -1.0, 1.0));
        const vec3 from = p[i] + a * cutBack[i], to = p[i] + b * cutBack[i];
        const vec3 center = p[i] + la::normalize(a + b) * std::hypot(cutBack[i], bend);
        const vec3 u = from - center, w = to - center;
        const int steps = std::max(2, ctx.tess.corner(bend + reach, turnAngle));
        push(from);
        for (int k = 1; k < steps; ++k) {
            const double t = double(k) / steps;
            push(center + (u * std::sin((1 - t) * turnAngle) + w * std::sin(t * turnAngle)) / std::sin(turnAngle));
        }
        push(to);
    }
    pushArc(p.size() - 2);
    push(p.back());
    if (path.size() < 2) return ctx.fail(s, "the path has no length");

    const vec3 startDir = -leaves(0), endDir = arrives(p.size() - 2);
    bool folds = false;
    out.solid = sweep(path, section, -startDir, endDir, d > 0 ? d2 / d : 1, folds);
    if (folds) return ctx.fail(s, "the path curves more tightly than the bar is thick, which would fold", "a wider arc or a thinner bar");
    const auto endFrame = [](vec3 origin, vec3 normal) {
        const vec3 x = anyPerpendicular(normal);
        return Frame{x, normal, la::cross(x, normal), origin};
    };
    boxAnchors(out);
    const Frame center = out.anchors["center"];
    out.anchors = {{"center", center}, {"start", endFrame(path[0], startDir)}, {"end", endFrame(path.back(), endDir)}};
    if (!bore.empty()) {
        // The bore starts and ends outside. On an arc that needs an extra straight piece.
        const vec3 before = path.front() + startDir * d, after = path.back() + endDir * d;
        if (curved.front()) path.insert(path.begin(), before);
        else path.front() = before;
        if (curved.back()) path.push_back(after);
        else path.back() = after;
        out.solid -= sweep(path, bore, -startDir, endDir, 1, folds);
    }
    return true;
}

bool makeHelix(Context& ctx, const Statement& s, Shape& out) {
    double d = 0, d2 = 0, h = 0, turns = 0, t = 0;
    bool hasD = false, hasD2 = false, hasH = false, hasTurns = false, hasT = false;
    if (!ctx.key(s, "d", d, hasD) || !ctx.key(s, "d2", d2, hasD2) || !ctx.key(s, "h", h, hasH) || !ctx.key(s, "turns", turns, hasTurns) || !ctx.key(s, "t", t, hasT)) return false;
    if (!hasD || !hasH || !hasTurns || !hasT || !s.args.empty()) return usage(ctx, s, "helix needs d, h, turns and t");
    if (!hasD2) d2 = d;
    if (!positive(ctx, s, "size", std::min({d, d2, h, turns, t}))) return false;
    if (turns > 200) return ctx.fail(s, "helix takes at most 200 turns");
    if (t >= std::min(d, d2) * 0.8) return ctx.fail(s, "the wire is too thick for its coil", "t below " + format(std::min(d, d2) * 0.8));
    // Neighbouring turns must not touch, or the wire would run through itself.
    if (turns > 1 && std::hypot(h, std::fabs(d2 - d) / 2) / turns < t * 1.02)
        return ctx.fail(s, "the turns run into each other", "turns at most " + format(std::floor(h / (t * 1.02) * 100) / 100));
    const int around = ctx.tess.circle(std::max(d, d2) / 2), steps = std::max(3, int(std::ceil(around * turns)));
    if (steps > 60000) return ctx.fail(s, "the helix needs too many steps", "fewer turns");
    std::vector<vec3> path;
    for (int i = 0; i <= steps; ++i) {
        const double u = double(i) / steps, a = 2 * kPi * turns * u, r = (d + (d2 - d) * u) / 2;
        path.push_back({r * std::cos(a), h * (u - 0.5), r * std::sin(a)});
    }
    std::vector<vec2> section;
    const int n = ctx.tess.circle(t / 2);
    for (int i = 0; i < n; ++i) section.push_back({t / 2 * std::cos(2 * kPi * i / n), t / 2 * std::sin(2 * kPi * i / n)});
    bool folds = false;
    out.solid = sweep(path, section, la::normalize(path[1] - path[0]), la::normalize(path[steps] - path[steps - 1]), 1, folds);
    if (folds) return ctx.fail(s, "the wire is too thick for its coil");
    boxAnchors(out);
    for (const char* side : {"left", "right", "front", "back"}) out.anchors.erase(side);
    return true;
}

bool makeHull(Context& ctx, const Statement& s, Shape& out) {
    std::vector<vec3> points;
    if (s.args.size() < 2 || s.args.size() > 256) return usage(ctx, s, "hull needs 2 to 256 balls x,y,z,r");
    for (const std::string& a : s.args) {
        const auto c = splitTop(a);
        double v[4] = {0, 0, 0, 0};
        if (c.size() != 3 && c.size() != 4) return usage(ctx, s, "a ball is x,y,z,r, got \"" + a + "\"");
        for (size_t k = 0; k < c.size(); ++k)
            if (!ctx.number(s, c[k], "ball", v[k])) return false;
        if (v[3] < 0) return ctx.fail(s, "a radius must not be negative");
        if (v[3] == 0) {
            points.push_back({v[0], v[1], v[2]});
            continue;
        }
        const Manifold ball = Manifold::Sphere(v[3], {ctx.tess.circle(v[3])}).Translate({v[0], v[1], v[2]});
        const auto mesh = ball.GetMeshGL64();
        for (size_t i = 0; i < mesh.NumVert(); ++i) points.push_back({mesh.vertProperties[i * mesh.numProp], mesh.vertProperties[i * mesh.numProp + 1], mesh.vertProperties[i * mesh.numProp + 2]});
    }
    out.solid = Manifold::Hull(points);
    if (out.solid.IsEmpty()) return ctx.fail(s, "these balls enclose no volume", "at least four points that are not on one plane, or a radius");
    boxAnchors(out);
    return true;
}

} // namespace

bool makeHole(Context& ctx, const Statement& s, double through, Shape& out) {
    double r = 0, depth = 0, sink = 0;
    bool hasR = false, hasDepth = false, hasSink = false;
    if (!s.args.empty()) return usage(ctx, s, "hole takes key=value only");
    if (!radius(ctx, s, "d", "r", r, hasR) || !ctx.key(s, "depth", depth, hasDepth) || !ctx.key(s, "csink", sink, hasSink)) return false;
    if (!hasR) return usage(ctx, s, "hole needs d");
    if (!positive(ctx, s, "radius", r)) return false;
    if (hasDepth && !positive(ctx, s, "depth", depth)) return false;
    const auto cbore = s.keys.find("cbore");
    if (hasSink && cbore != s.keys.end()) return usage(ctx, s, "give cbore or csink, not both");
    // Every drill starts above the surface; ending exactly on it would leave a skin.
    const double above = std::max(through, 1e-3) * 0.02 + r * 0.05, below = hasDepth ? depth : through;
    std::vector<Corner> p = {{{0, -below}}, {{r, -below}}};
    if (hasSink) {
        sink /= 2;
        if (sink <= r) return ctx.fail(s, "csink must be wider than the hole", "csink above " + format(2 * r));
        p.push_back({{r, r - sink}});
        p.push_back({{sink + above, above}});
    } else if (cbore != s.keys.end()) {
        const auto c = splitTop(cbore->second);
        double cd = 0, ch = 0;
        if (c.size() != 2) return usage(ctx, s, "cbore needs D,depth");
        if (!ctx.number(s, c[0], "cbore", cd) || !ctx.number(s, c[1], "cbore", ch)) return false;
        if (cd / 2 <= r || ch <= 0) return ctx.fail(s, "cbore must be wider than the hole and have a depth");
        p.push_back({{r, -ch}});
        p.push_back({{cd / 2, -ch}});
        p.push_back({{cd / 2, above}});
    } else {
        p.push_back({{r, above}});
    }
    p.push_back({{0, above}});
    manifold::SimplePolygon outline;
    for (const Corner& c : p) outline.push_back(c.p);
    out.solid = turn(outline, ctx.tess.circle(r));
    return true;
}

bool makeShape(Context& ctx, const Statement& s, Shape& out) {
    if (s.op == "box") return makeBox(ctx, s, out);
    if (s.op == "cyl") return makeCylinder(ctx, s, out);
    if (s.op == "sphere") return makeSphere(ctx, s, out);
    if (s.op == "rock") return makeRock(ctx, s, out);
    if (s.op == "capsule") return makeCapsule(ctx, s, out);
    if (s.op == "torus") return makeTorus(ctx, s, out);
    if (s.op == "extrude") return makeExtrude(ctx, s, out);
    if (s.op == "revolve") return makeRevolve(ctx, s, out);
    if (s.op == "pipe") return makePipe(ctx, s, out);
    if (s.op == "helix") return makeHelix(ctx, s, out);
    if (s.op == "hull") return makeHull(ctx, s, out);
    return ctx.fail(s, "\"" + s.op + "\" builds no solid");
}

} // namespace ModelGen
