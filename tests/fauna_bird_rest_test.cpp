// Offline X6 gate. Redirect stdout to an ignored temporary SVG, inspect, then remove it.
#include "../RayTrophiStudio/source/src/Fauna/Authoring/BirdRest.h"
#include "../RayTrophiStudio/source/src/Fauna/Authoring/AuthoringKit.h"
#include <iostream>

namespace {
using namespace Fauna::Authoring;
using namespace Fauna::Authoring::Kit;

struct Face {
    Point a, b, c;
    float depth;
    int shade;
};

void view(const CreatureSource &s, int angle, int row) {
    auto project = [angle](Point p) {
        if (angle == 0) {
            return Point{p.z, p.y, -p.x};
        }
        if (angle == 1) {
            return Point{p.z, -p.x, p.y};
        }
        return Point{p.x, p.y, p.z};
    };
    const auto &level = s.levels[0];
    std::vector<Point> points;
    Point low{}, high{};
    for (const auto &vertex : level.vertices) {
        auto p = project({vertex.position[0], vertex.position[1], vertex.position[2]});
        low.x = (std::min)(low.x, p.x);
        low.y = (std::min)(low.y, p.y);
        high.x = (std::max)(high.x, p.x);
        high.y = (std::max)(high.y, p.y);
        points.push_back(p);
    }
    std::vector<Face> faces;
    for (const auto &part : level.slices) {
        for (unsigned i = part.first; i < part.first + part.count; i += 3) {
            auto a = points.at(level.indices[i]), b = points.at(level.indices[i + 1]);
            auto c = points.at(level.indices[i + 2]);
            const auto n = unit(cross(b - a, c - a));
            const float value = part.material == 1   ? 12.f
                                : part.material == 3 ? 88.f
                                : part.material == 4 ? 132.f
                                                     : 190.f;
            const float light = .52f + .48f * std::abs(dot(n, {-.3f, .75f, .55f}));
            faces.push_back({a, b, c, a.z + b.z + c.z, int(value * light)});
        }
    }
    std::stable_sort(faces.begin(), faces.end(),
                     [](const Face &a, const Face &b) { return a.depth < b.depth; });
    float scale = (std::min)(370.f / (high.x - low.x), 265.f / (high.y - low.y));
    for (const auto &f : faces) {
        std::cout << "<polygon points='";
        for (auto p : {f.a, f.b, f.c}) {
            std::cout << 200 + angle * 400 + (p.x - (low.x + high.x) * .5f) * scale << ","
                      << 168 + row * 310 - (p.y - (low.y + high.y) * .5f) * scale << " ";
        }
        std::cout << "' fill='rgb(" << f.shade << "," << f.shade << "," << f.shade << ")'/>\n";
    }
}
} // namespace

int main() {
    std::cout << "<svg xmlns='http://www.w3.org/2000/svg' width='1200' height='1860'>"
                 "<rect width='100%' height='100%' fill='white'/>";
    int row = 0;
    for (const char *preset : {"sparrow", "crow", "hawk", "owl", "duck", "gull"}) {
        CreatureSource source;
        std::string error;
        if (!birdRest(preset, 1, source, error) || !source.clips.empty() ||
            source.levels[0].indices.size() > 45000) {
            std::cerr << preset << ": " << error << " (rest geometry or budget)";
            return 1;
        }
        std::cout << "<text x='12' y='" << row * 310 + 18 << "'>" << preset
                  << " / side - top - front</text>";
        for (int angle = 0; angle < 3; ++angle) {
            view(source, angle, row);
        }
        ++row;
    }
    std::cout << "</svg>";
}
