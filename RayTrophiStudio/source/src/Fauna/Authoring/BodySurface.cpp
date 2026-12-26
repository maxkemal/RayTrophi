#include "AuthoringKit.h"

#include <map>
#include <numeric>

namespace Fauna::Authoring::Kit {
namespace {
Point divide(Point p, Point scale) {
    return {p.x / scale.x, p.y / scale.y, p.z / scale.z};
}

float distance(Point p, const Volume &volume) {
    const auto axis = divide(volume.b - volume.a, volume.radii);
    const auto relative = divide(p - volume.a, volume.radii);
    const float length2 = dot(axis, axis);
    const float t = length2 > 0 ? std::clamp(dot(relative, axis) / length2, 0.f, 1.f) : 0;
    const auto d = relative - axis * t;
    return (std::sqrt(dot(d, d)) - 1) *
           (std::min)({volume.radii.x, volume.radii.y, volume.radii.z});
}

struct Field {
    std::span<const Volume> volumes;
    float blend;

    float operator()(Point p) const {
        float value = distance(p, volumes.front());
        for (const auto &v : volumes.subspan(1)) {
            const float d = distance(p, v);
            const float overlap = (std::max)(0.f, blend - std::abs(value - d));
            value = (std::min)(value, d) - overlap * overlap / (4 * blend);
        }
        return value;
    }

    Point normal(Point p, float h) const {
        auto diff = [&](Point offset) { return (*this)(p + offset) - (*this)(p - offset); };
        return unit({diff({h, 0, 0}), diff({0, h, 0}), diff({0, 0, h})});
    }

    void skin(Point p, SkinVertex &vertex) const {
        std::map<uint16_t, float> scores;
        float nearest = distance(p, volumes.front());
        for (const auto &v : volumes) {
            nearest = (std::min)(nearest, distance(p, v));
        }
        for (const auto &v : volumes) {
            float w = (std::max)(0.f, 1 - (distance(p, v) - nearest) / (2 * blend));
            scores[v.joint] += w * w;
        }
        std::fill_n(vertex.weight, 4, 0.f);
        for (const auto &item : scores) {
            uint16_t bone = item.first;
            float score = item.second;
            for (int i = 0; i < 4; ++i) {
                if (score > vertex.weight[i]) {
                    std::swap(score, vertex.weight[i]);
                    std::swap(bone, vertex.joint[i]);
                }
            }
        }
        float sum = std::accumulate(vertex.weight, vertex.weight + 4, 0.f);
        for (float &weight : vertex.weight) {
            weight /= sum;
        }
    }
};

// Each edge must have exactly two opposite uses, and all faces share one component.
bool closed(const Level &mesh) {
    if (mesh.indices.empty()) {
        return false;
    }
    std::vector<uint32_t> parent(mesh.vertices.size());
    std::iota(parent.begin(), parent.end(), 0u);
    auto root = [&](uint32_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::map<std::pair<uint32_t, uint32_t>, unsigned> edges;
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        for (size_t j = 0; j < 3; ++j) {
            const auto a = mesh.indices[i + j];
            const auto b = mesh.indices[i + (j + 1) % 3];
            if (a == b || ++edges[{a, b}] != 1) {
                return false;
            }
            parent[root(a)] = root(b);
        }
    }
    for (const auto &[edge, count] : edges) {
        if (!edges.contains({edge.second, edge.first}) || root(edge.first) != root(0)) {
            return false;
        }
    }
    return true;
}

// Surface nets. One vertex per straddling cell, one quad around each sign-changing edge.
// Vertices stay inside their own cells. Reject ambiguous non-manifold grids and resample.
bool extract(const Field &field, Point low, Point high, int n, unsigned budget, uint32_t material,
             Level &mesh) {
    const auto span = high - low;
    const Point delta = span * (1.f / n);
    const int side = n + 1;
    const int stride[] = {1, side, side * side};
    const int count = side * side * side;
    std::vector<float> samples(count);
    std::vector<uint32_t> cells(count, UINT32_MAX);
    auto position = [&](int i) {
        return low + Point{delta.x * (i % side), delta.y * ((i / side) % side),
                           delta.z * (i / stride[2])};
    };
    for (int i = 0; i < count; ++i) {
        samples[i] = field(position(i));
    }
    const float h = (std::min)({delta.x, delta.y, delta.z}) * 0.05f;
    for (int z = 0; z < n; ++z) {
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                const int base = x + y * side + z * stride[2];
                Point sum{};
                unsigned hits = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    const int u = stride[(axis + 1) % 3], v = stride[(axis + 2) % 3];
                    for (int offset : {0, u, v, u + v}) {
                        const int a = base + offset, b = a + stride[axis];
                        if ((samples[a] < 0) == (samples[b] < 0)) {
                            continue;
                        }
                        const float t = samples[a] / (samples[a] - samples[b]);
                        sum = sum + position(a) + (position(b) - position(a)) * t;
                        ++hits;
                    }
                }
                if (!hits) {
                    continue;
                }
                const auto p = sum * (1.f / hits);
                const auto normal = field.normal(p, h);
                if (!(dot(normal, normal) > 0.9f)) {
                    return false;
                }
                const auto uv = divide(p - low, span);
                cells[base] = vertex(mesh, p, normal, uv.z, uv.y, 0);
                field.skin(p, mesh.vertices.back());
                for (int axis = 0; axis < 3; ++axis) {
                    if ((samples[base] < 0) == (samples[base + stride[axis]] < 0)) {
                        continue;
                    }
                    int u = stride[(axis + 1) % 3], v = stride[(axis + 2) % 3];
                    if (samples[base] >= 0) {
                        std::swap(u, v);
                    }
                    if (base < u + v || cells[base - u] == UINT32_MAX ||
                        cells[base - v] == UINT32_MAX || cells[base - u - v] == UINT32_MAX) {
                        return false;
                    }
                    triangle(mesh, material, cells[base], cells[base - u], cells[base - u - v]);
                    triangle(mesh, material, cells[base], cells[base - u - v], cells[base - v]);
                    if (mesh.indices.size() / 3 > budget) {
                        return false;
                    }
                }
            }
        }
    }
    return closed(mesh);
}
} // namespace

bool bodySurface(CreatureSource &dst, std::span<const Volume> volumes, const BodySettings &settings,
                 std::string &error) {
    auto fail = [&](const std::string &message) {
        error = "bodySurface." + message;
        return false;
    };
    if (volumes.empty() || !(settings.blend > 0 && std::isfinite(settings.blend)) ||
        settings.material >= dst.materials.size()) {
        return fail("settings");
    }
    Point low = volumes.front().a, high = low;
    for (const auto &v : volumes) {
        if (v.joint >= dst.joints.size() || !(v.radii.x > 0 && v.radii.y > 0 && v.radii.z > 0)) {
            return fail("volume");
        }
        for (const auto p : {v.a, v.b}) {
            if (!std::isfinite(dot(p, p)) || !std::isfinite(dot(v.radii, v.radii))) {
                return fail("finite");
            }
            const auto a = p - v.radii, b = p + v.radii;
            low = {(std::min)(low.x, a.x), (std::min)(low.y, a.y), (std::min)(low.z, a.z)};
            high = {(std::max)(high.x, b.x), (std::max)(high.y, b.y), (std::max)(high.z, b.z)};
        }
    }
    const auto margin =
        (high - low) * 0.08f + Point{settings.blend, settings.blend, settings.blend};
    const Field field{volumes, settings.blend};
    std::array<Level, 3> levels;
    for (size_t i = 0; i < levels.size(); ++i) {
        const auto budget = settings.budgets[i];
        if (budget < 12 || budget > 16000) {
            return fail("budget");
        }
        int n = int(std::sqrt(float(budget) / 3)) + 2;
        for (; n >= 2; --n) {
            Level candidate;
            if (extract(field, low - margin, high + margin, n, budget, settings.material,
                        candidate)) {
                levels[i] = std::move(candidate);
                break;
            }
        }
        if (n < 2) {
            return fail("levels[" + std::to_string(i) + "]: no closed connected surface");
        }
    }
    for (size_t i = 0; i < levels.size(); ++i) {
        auto &target = dst.levels[i];
        const auto offset = static_cast<uint32_t>(target.vertices.size());
        const auto &mesh = levels[i];
        target.vertices.insert(target.vertices.end(), mesh.vertices.begin(), mesh.vertices.end());
        for (size_t k = 0; k < mesh.indices.size(); k += 3) {
            triangle(target, settings.material, offset + mesh.indices[k],
                     offset + mesh.indices[k + 1], offset + mesh.indices[k + 2]);
        }
    }
    error.clear();
    return true;
}
} // namespace Fauna::Authoring::Kit
