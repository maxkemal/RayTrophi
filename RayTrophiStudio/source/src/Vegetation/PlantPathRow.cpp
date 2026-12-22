#include "PlantPath.h"
#include "PlantCatalog.h"
#include "Vec3.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace Vegetation {
namespace {
using Row = PathParams::Row;
constexpr unsigned tile = 64;
constexpr unsigned pad = 4;
constexpr unsigned stride = tile + 2 * pad;
constexpr unsigned side = stride * 2;

Vec3 at(const PathParams& p, size_t i) {
    const auto& v = p.path[i];
    return Vec3(v[0], v[1], v[2]);
}

// Scene and card renderers use a single material for each slot. Keep each
// generator's own palette in a padded quadrant, including flower hue bands.
void pack(Image& atlas, const Image& source, unsigned index) {
    const unsigned x0 = index % 2 * stride;
    const unsigned y0 = index / 2 * stride;
    for (unsigned y = 0; y < stride; ++y) {
        for (unsigned x = 0; x < stride; ++x) {
            unsigned sx = std::clamp(x, pad, pad + tile - 1) - pad;
            unsigned sy = std::clamp(y, pad, pad + tile - 1) - pad;
            const auto start = source.rgba.begin() + 4 * (sy * tile + sx);
            std::copy_n(start, 4, atlas.rgba.begin() + 4 * ((y0 + y) * side + x0 + x));
        }
    }
}

struct Model {
    BuildResult mesh;
    float radius = .01f;
    float height = .01f;
};

void append(Part& dst, const Part& src, unsigned index, Vec3 root, float angle,
            float horizontal, float vertical) {
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const auto base = uint32_t(dst.position.size() / 3);
    const auto& pos = src.position;
    const auto& n = src.normal;
    for (size_t i = 0; i < pos.size(); i += 3) {
        dst.position.insert(dst.position.end(), {
            root.x + horizontal * (c * pos[i] - s * pos[i + 2]),
            root.y + vertical * pos[i + 1],
            root.z + horizontal * (s * pos[i] + c * pos[i + 2])});
        const auto normal = Vec3((c * n[i] - s * n[i + 2]) / horizontal,
                                 n[i + 1] / vertical,
                                 (s * n[i] + c * n[i + 2]) / horizontal).normalize();
        dst.normal.insert(dst.normal.end(), {normal.x, normal.y, normal.z});
    }
    dst.color.insert(dst.color.end(), src.color.begin(), src.color.end());
    for (size_t i = 0; i < src.uv.size(); i += 2) {
        dst.uv.push_back((index % 2 * stride + pad + src.uv[i] * tile) / side);
        dst.uv.push_back((index / 2 * stride + pad + src.uv[i + 1] * tile) / side);
    }
    for (auto id : src.indices) {
        dst.indices.push_back(base + id);
    }
}
} // namespace

PathParams rowPreset(Row row) {
    auto p = pathPreset(false);
    p.row = row;
    p.spacing = row == Row::Mixed ? .48f : .72f;
    p.width = row == Row::Rose ? 1.4f : 1.18f;
    p.height = row == Row::Rose ? 1.15f : 1.65f;
    if (row != Row::Mixed) {
        p.sources.fill(row == Row::Rose ? "Wild Rose" : "Tall Privet");
    }
    return p;
}

BuildResult buildPlantRow(const PathParams& p) {
    BuildResult result;
    result.generatorVersion = p.row == Row::Mixed ? kBorderVersion :
                              p.row == Row::Rose ? kRoseVersion : kPrivetVersion;
    result.error = validatePath(p);
    if (!result.ok()) {
        return result;
    }
    std::vector<float> distances{0};
    for (size_t i = 1; i < p.path.size(); ++i) {
        distances.push_back(distances.back() + (at(p, i) - at(p, i - 1)).length());
    }
    const bool closed = (at(p, 0) - at(p, p.path.size() - 1)).length() < .001f;
    const int intervals = std::max(closed ? 3 : 1, int(std::round(distances.back() / p.spacing)));
    const int count = intervals + (closed ? 0 : 1);
    std::array<Model, 3> models;
    result.parts.resize(2);
    result.materials.resize(2);
    for (int k = 0; k < 2; ++k) {
        auto& m = result.materials[k];
        result.parts[k].slot = m.slot = k ? Slot::Leaf : Slot::Bark;
        m.albedo.size = side;
        m.albedo.rgba.resize(side * side * 4, 255);
        m.normal = {1, {128, 128, 255, 255}};
        m.orm = {1, {255, 205, 0, 255}};
    }
    size_t triangles = 0;
    std::array<float, 3> gain{};
    for (size_t i = 0; i < gain.size(); ++i) {
        gain[i] = std::pow(p.tint[i], 1.f / 2.2f);
    }
    for (int i = 0; i < std::min(count, 3); ++i) {
        auto& model = models[i];
        Recipe recipe;
        std::string field;
        const auto& name = p.sources[i];
        const char* form = nativeForm(name);
        if (!form || std::string_view(form) == "landscape") {
            result.error = "Invalid nested plant";
            return result;
        }
        result.error = resolveNative(name, {
            {"seed", (p.seed + i * 1879u) % 1000000u},
            {"meshQuality", p.detail == PathParams::Detail::Low ? "scatter" : "reference"}
        }, recipe, field);
        if (!result.ok()) {
            return result;
        }
        model.mesh = build(recipe);
        if (!model.mesh.ok()) {
            result.error = model.mesh.error;
            return result;
        }
        for (size_t j = 0; j < model.mesh.parts.size(); ++j) {
            auto& part = model.mesh.parts[j];
            triangles += part.indices.size() / 3 * ((count + 2 - i) / 3);
            if (triangles > 450000) {
                result.error = "spacing: increase spacing or split the row (450k triangle limit)";
                return result;
            }
            for (size_t k = 0; k < part.position.size(); k += 3) {
                model.radius = std::max(model.radius,
                    std::hypot(part.position[k], part.position[k + 2]));
                model.height = std::max(model.height, part.position[k + 1]);
            }
            auto& source = model.mesh.materials[j].albedo;
            if (source.size != tile || source.rgba.size() != tile * tile * 4) {
                result.error = "Unexpected plant palette dimensions";
                return result;
            }
            for (size_t k = 0; k < source.rgba.size(); k += 4) {
                for (int channel = 0; channel < 3; ++channel) {
                    const float value = source.rgba[k + channel] * gain[channel];
                    source.rgba[k + channel] = uint8_t(value + .5f);
                }
            }
            pack(result.materials[part.slot == Slot::Bark ? 0 : 1].albedo, source, i);
        }
    }
    std::mt19937 rng(p.seed);
    auto sample = [&]() { return float(rng() >> 8) / 8388608.f - 1.f; };
    size_t segment = 1;
    for (int i = 0; i < count; ++i) {
        const float distance = distances.back() * (float(i) / intervals);
        while (segment + 1 < distances.size() && distances[segment] < distance) {
            ++segment;
        }
        Vec3 a = at(p, segment - 1);
        Vec3 tangent = (at(p, segment) - a).normalize();
        Vec3 lateral = tangent.cross(Vec3(0, 1, 0)).normalize();
        Vec3 root = a + tangent * (distance - distances[segment - 1]);
        root = root + lateral * (sample() * p.scatterWidth);
        const auto& model = models[i % 3];
        const float scale = 1 + sample() * p.variation;
        const float angle = sample() * 3.14159265f;
        const float sx = p.row == Row::Mixed ? p.scale : p.width / (2 * model.radius);
        const float sy = p.row == Row::Mixed ? p.scale : p.height / model.height;
        for (const auto& part : model.mesh.parts) {
            auto& dst = result.parts[part.slot == Slot::Bark ? 0 : 1];
            append(dst, part, i % 3, root, angle, sx * scale, sy * scale);
        }
        result.leaves += model.mesh.leaves;
    }
    if (result.parts[0].indices.empty()) {
        result.parts.erase(result.parts.begin());
        result.materials.erase(result.materials.begin());
    }
    return result;
}
} // namespace Vegetation
