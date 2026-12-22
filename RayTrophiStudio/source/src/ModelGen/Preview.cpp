// Contact sheet for a reader that only needs the shape: flat part colours, a fixed light, dark
// lines where parts or directions change.
#include "ModelGenInternal.h"

#include <algorithm>
#include <cmath>

namespace ModelGen {
namespace {

struct Named {
    const char* name;
    double r, g, b;
};
constexpr Named kColors[] = {{"gray", .72, .73, .75}, {"orange", .95, .55, .2}, {"blue", .3, .55, .9}, {"green", .35, .7, .4},
                             {"red", .85, .3, .3},    {"purple", .62, .45, .8}, {"yellow", .92, .82, .3}, {"teal", .25, .7, .7}};

struct View {
    const char* name;
    double yaw, pitch;
};
constexpr View kViews[] = {{"iso", 35, 25}, {"back_iso", 215, 25}, {"below", 35, -35}, {"front", 0, 0},
                           {"back", 180, 0}, {"right", 90, 0},     {"left", -90, 0},   {"top", 0, 90}, {"bottom", 0, -90}};

} // namespace

const char* partColorName(size_t part) { return kColors[part % std::size(kColors)].name; }

bool renderSheet(const Output& model, const std::vector<std::string>& views, int cell, std::vector<uint8_t>& rgb, int& width,
                 int& height, std::string& error) {
    std::vector<View> list;
    for (const std::string& v : views) {
        const auto it = std::find_if(std::begin(kViews), std::end(kViews), [&](const View& k) { return v == k.name; });
        if (it == std::end(kViews)) {
            error = "unknown view \"" + v + "\"; use";
            for (const View& k : kViews) error += std::string(" ") + k.name;
            return false;
        }
        list.push_back(*it);
    }
    if (list.empty() || list.size() > 9) return error = "give 1 to 9 views", false;
    if (cell < 64 || cell > 1024) return error = "size must be from 64 to 1024", false;

    const int columns = list.size() == 1 ? 1 : list.size() <= 4 ? 2 : 3, rows = int((list.size() + columns - 1) / columns);
    width = columns * cell;
    height = rows * cell;
    rgb.assign(size_t(width) * height * 3, 236);
    const int n = cell * 2; // two by two samples per pixel
    const Mesh& m = model.mesh;
    vec3 lo(model.min[0], model.min[1], model.min[2]), hi(model.max[0], model.max[1], model.max[2]);
    lo *= model.metresPerUnit;
    hi *= model.metresPerUnit;
    const vec3 center = (lo + hi) / 2.0;
    std::vector<double> depth;
    std::vector<int> part;
    std::vector<vec3> normal;
    for (size_t v = 0; v < list.size(); ++v) {
        const double yaw = list[v].yaw * kPi / 180, pitch = list[v].pitch * kPi / 180;
        const vec3 toEye{std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
        const vec3 right{std::cos(yaw), 0, -std::sin(yaw)}, up = la::cross(toEye, right);
        double reachX = 0, reachY = 0;
        for (int i = 0; i < 8; ++i) {
            const vec3 c = vec3(i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z) - center;
            reachX = std::max(reachX, std::fabs(la::dot(c, right)));
            reachY = std::max(reachY, std::fabs(la::dot(c, up)));
        }
        const double scale = n * 0.46 / std::max({reachX, reachY, 1e-12});
        depth.assign(size_t(n) * n, -1e300);
        part.assign(size_t(n) * n, -1);
        normal.assign(size_t(n) * n, vec3(0, 0, 0));
        for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
            vec3 q[3], nn[3];
            for (int k = 0; k < 3; ++k) {
                const size_t i = size_t(m.indices[t + k]) * 3;
                const vec3 p = vec3(m.positions[i], m.positions[i + 1], m.positions[i + 2]) - center;
                q[k] = {n / 2.0 + la::dot(p, right) * scale, n / 2.0 - la::dot(p, up) * scale, la::dot(p, toEye)};
                nn[k] = {m.normals[i], m.normals[i + 1], m.normals[i + 2]};
            }
            const double area = (q[1].x - q[0].x) * (q[2].y - q[0].y) - (q[2].x - q[0].x) * (q[1].y - q[0].y);
            if (area >= -1e-12) continue; // faces away
            const int x0 = std::max(0, int(std::min({q[0].x, q[1].x, q[2].x}))), x1 = std::min(n - 1, int(std::max({q[0].x, q[1].x, q[2].x})) + 1);
            const int y0 = std::max(0, int(std::min({q[0].y, q[1].y, q[2].y}))), y1 = std::min(n - 1, int(std::max({q[0].y, q[1].y, q[2].y})) + 1);
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const double px = x + .5, py = y + .5;
                    const double b = ((px - q[0].x) * (q[2].y - q[0].y) - (q[2].x - q[0].x) * (py - q[0].y)) / area;
                    const double c = ((q[1].x - q[0].x) * (py - q[0].y) - (px - q[0].x) * (q[1].y - q[0].y)) / area;
                    if (b < 0 || c < 0 || b + c > 1) continue;
                    const double d = q[0].z * (1 - b - c) + q[1].z * b + q[2].z * c;
                    const size_t o = size_t(y) * n + x;
                    if (d <= depth[o]) continue;
                    depth[o] = d;
                    part[o] = m.parts[m.indices[t]];
                    normal[o] = nn[0] * (1 - b - c) + nn[1] * b + nn[2] * c;
                }
        }
        const vec3 light = la::normalize(toEye * 0.6 + up * 0.7 - right * 0.4);
        const double step = 6.0 / scale; // a depth jump of this size is an edge
        const int ox = int(v % columns) * cell, oy = int(v / columns) * cell;
        for (int y = 0; y < cell; ++y)
            for (int x = 0; x < cell; ++x) {
                vec3 sum(0, 0, 0);
                for (int k = 0; k < 4; ++k) {
                    const int sx = x * 2 + (k & 1), sy = y * 2 + (k >> 1);
                    const size_t o = size_t(sy) * n + sx;
                    vec3 c(.925, .93, .94);
                    if (part[o] >= 0) {
                        const Named& p = kColors[size_t(part[o]) % std::size(kColors)];
                        c = vec3(p.r, p.g, p.b) * (0.35 + 0.7 * std::max(0.0, la::dot(la::normalize(normal[o]), light)));
                    }
                    bool line = false;
                    for (const size_t other : {sx + 1 < n ? o + 1 : o, sy + 1 < n ? o + n : o}) {
                        if (other == o) continue;
                        if (part[other] != part[o]) line = true;
                        else if (part[o] >= 0)
                            line |= la::dot(la::normalize(normal[o]), la::normalize(normal[other])) < 0.8 || std::fabs(depth[o] - depth[other]) > step;
                    }
                    sum += line ? c * 0.35 : c;
                }
                uint8_t* out = &rgb[(size_t(oy + y) * width + ox + x) * 3];
                for (int k = 0; k < 3; ++k) out[k] = uint8_t(std::clamp(sum[k] / 4 * 255, 0.0, 255.0));
                if ((x == 0 && ox) || (y == 0 && oy)) out[0] = out[1] = out[2] = 150;
            }
    }
    return true;
}

} // namespace ModelGen
