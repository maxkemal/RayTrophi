#include "CreatureEditLayer.h"

#include <map>
#include <set>
#include <tuple>

namespace Fauna::Authoring {
using namespace Kit;
using Json = nlohmann::json;
namespace {
Point position(const SkinVertex& v) {
    return {v.position[0], v.position[1], v.position[2]};
}

Point normal(const SkinVertex& v) {
    return {v.normal[0], v.normal[1], v.normal[2]};
}

uint8_t colourByte(float linear) {
    const float encoded = linear < .0031308f ? 12.92f * linear :
        1.055f * std::pow(linear, 1.f / 2.4f) - .055f;
    return uint8_t(std::clamp(std::lround(encoded * 255), 0L, 255L));
}

// One glTF primitive maps to one flat scene mesh. Keep the material slots stable even
// when a particular recipe emits no triangles for a slot (for example, no horns).
void fillTile(Image& atlas, const CreatureSource& src, unsigned slot, unsigned side) {
    const auto& material = src.materials[slot];
    const auto* image = material.image < 0 ? nullptr : &src.images.at(material.image);
    const unsigned width = atlas.width / side;
    const unsigned left = slot % side * width;
    const unsigned top = slot / side * width;
    std::array<std::array<uint8_t, 256>, 3> lut{};
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 256; ++i) {
            const float x = i / 255.f;
            const float linear = x < .04045f ? x / 12.92f :
                std::pow((x + .055f) / 1.055f, 2.4f);
            lut[k][i] = colourByte(material.colour[k] * linear);
        }
    }
    auto texel = [width](unsigned i, unsigned size) {
        return unsigned(std::clamp((int(i) - 2) / float(width - 5), 0.f, 1.f) *
                        (size - 1) + .5f);
    };
    for (unsigned y = 0; y < width; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            const auto* pixel = image ? &image->rgba[4 * (texel(y, image->height) *
                image->width + texel(x, image->width))] : nullptr;
            auto* dst = &atlas.rgba[4 * ((top + y) * atlas.width + left + x)];
            for (int k = 0; k < 3; ++k) {
                dst[k] = lut[k][pixel ? pixel[k] : 255];
            }
            dst[3] = uint8_t(std::lround(material.colour[3] * (pixel ? pixel[3] : 255)));
        }
    }
}

std::string regionOf(const CreatureSource& src, unsigned slot, const SkinVertex& v) {
    const auto bone = v.joint[std::max_element(v.weight, v.weight + 4) - v.weight];
    const auto& joint = src.joints.at(bone);
    const auto& name = src.materials[slot].name;
    std::string region = name + "/" + (joint.role.empty() ? joint.name : joint.role);
    if (name == "eye" || name == "horn") {
        region += v.position[0] < 0 ? "/right" : "/left";
    }
    return region;
}
} // namespace

bool makeEditSurface(const CreatureSource& generated, const std::string& plan,
                     EditSurface& out, std::string& error) {
    if (generated.materials.empty() || generated.materials.size() > 64) {
        error = "editable: expected 1..64 material slots";
        return false;
    }
    EditSurface next;
    auto& source = next.source;
    source.joints = generated.joints;
    source.clips = generated.clips;
    const unsigned side = unsigned(std::ceil(std::sqrt(double(generated.materials.size()))));
    unsigned size = 512;
    for (const auto& image : generated.images) {
        while (size < 2048 && size / side < std::max(image.width, image.height)) {
            size *= 2;
        }
    }
    Image atlas{size, size, std::vector<uint8_t>(size * size * 4)};
    SkinMaterial combined{"Editable", 0};
    combined.roughness = generated.materials.front().roughness;
    Json slots = Json::array();
    for (unsigned i = 0; i < generated.materials.size(); ++i) {
        const auto& material = generated.materials[i];
        slots.push_back(material.name);
        combined.clear |= material.clear;
        if (material.name == "mane_cards") {
            combined.name = "EditableCards";
        }
        fillTile(atlas, generated, i, side);
    }
    source.images.push_back(std::move(atlas));
    source.materials.push_back(combined);
    next.layout = {{"plan", plan}, {"tiles", slots}, {"size", size}, {"version", 1}};
    const unsigned width = size / side;
    for (size_t lod = 0; lod < source.levels.size(); ++lod) {
        const auto& input = generated.levels[lod];
        auto& mesh = source.levels[lod];
        std::map<std::pair<unsigned, unsigned>, uint32_t> remap;
        for (const auto& slice : input.slices) {
            const unsigned slot = slice.material;
            for (unsigned i = 0; i < slice.count; ++i) {
                const auto index = input.indices.at(slice.first + i);
                const auto [it, fresh] = remap.emplace(std::make_pair(slot, index),
                                                      uint32_t(mesh.vertices.size()));
                if (fresh) {
                    auto v = input.vertices.at(index);
                    next.regions[lod].push_back(regionOf(generated, slot, v));
                    for (unsigned k = 0; k < 2; ++k) {
                        const auto tile = k ? slot / side : slot % side;
                        v.uv[k] = (float(tile * width) + 2.5f +
                            std::clamp(v.uv[k], 0.f, 1.f) * (width - 5)) / size;
                    }
                    mesh.vertices.push_back(v);
                }
                mesh.indices.push_back(it->second);
            }
        }
        if (mesh.indices.empty()) {
            error = "editable: missing level " + std::to_string(lod);
            return false;
        }
        mesh.slices.push_back({0, uint32_t(mesh.indices.size()), 0});
    }
    out = std::move(next);
    return true;
}


namespace {
struct Frame {
    Point t, b, n;
};

std::vector<Frame> frames(const Level& level) {
    std::vector<Point> tangents(level.vertices.size()), bitangents(level.vertices.size());
    for (size_t i = 0; i < level.indices.size(); i += 3) {
        const auto* face = &level.indices[i];
        const auto& a = level.vertices[face[0]];
        const auto& b = level.vertices[face[1]];
        const auto& c = level.vertices[face[2]];
        const Point ab = position(b) - position(a);
        const Point ac = position(c) - position(a);
        const float u = b.uv[0] - a.uv[0], v = b.uv[1] - a.uv[1];
        const float s = c.uv[0] - a.uv[0], t = c.uv[1] - a.uv[1];
        const float det = u * t - v * s;
        if (std::abs(det) < 1e-14f) {
            continue;
        }
        const Point tangent = (ab * t - ac * v) * (1.f / det);
        const Point bitangent = (ac * u - ab * s) * (1.f / det);
        for (unsigned k = 0; k < 3; ++k) {
            tangents[face[k]] = tangents[face[k]] + tangent;
            bitangents[face[k]] = bitangents[face[k]] + bitangent;
        }
    }
    std::vector<Frame> result;
    for (size_t i = 0; i < level.vertices.size(); ++i) {
        const Point n = unit(normal(level.vertices[i]));
        Point t = unit(tangents[i] - n * dot(n, tangents[i]));
        if (dot(t, t) < .5f) {
            t = unit(cross(std::abs(n.y) < .9f ? Point{0, 1, 0} : Point{1, 0, 0}, n));
        }
        Point b = unit(cross(n, t));
        if (dot(b, bitangents[i]) < 0) {
            b = b * -1.f;
        }
        result.push_back({t, b, n});
    }
    return result;
}

void refreshNormals(Level& level) {
    std::vector<Point> sums(level.vertices.size());
    for (size_t i = 0; i < level.indices.size(); i += 3) {
        const auto* face = &level.indices[i];
        const auto a = position(level.vertices[face[0]]);
        const auto n = cross(position(level.vertices[face[1]]) - a,
                             position(level.vertices[face[2]]) - a);
        for (unsigned k = 0; k < 3; ++k) {
            sums[face[k]] = sums[face[k]] + n;
        }
    }
    for (size_t i = 0; i < sums.size(); ++i) {
        auto& v = level.vertices[i];
        if (dot(sums[i], sums[i]) > 1e-22f) {
            const auto n = unit(sums[i]);
            (n * (dot(n, normal(v)) < 0 ? -1.f : 1.f)).store(v.normal);
        }
    }
}

struct Sample {
    float u, v;
    Point direction, delta;
};

using Cell = std::pair<int, int>;
using Grid = std::map<Cell, std::vector<Sample>>;
constexpr int cells = 64;

const Sample* closest(const Grid& grid, const SkinVertex& v) {
    const float u = v.uv[0], w = v.uv[1];
    const Sample* best = nullptr;
    float score = 1.f / (cells * cells);
    for (int x = int(u * cells) - 1; x <= int(u * cells) + 1; ++x) {
        for (int y = int(w * cells) - 1; y <= int(w * cells) + 1; ++y) {
            const auto it = grid.find({x, y});
            if (it == grid.end()) {
                continue;
            }
            for (const auto& s : it->second) {
                const float du = s.u - u, dv = s.v - w;
                const float d = du * du + dv * dv;
                const float alignment = dot(s.direction, normal(v));
                if (d == 0 && alignment > .99999f) {
                    return &s;
                }
                const float cost = d + (1.f - alignment) * 1e-6f;
                if (alignment > 0 && cost < score) {
                    best = &s;
                    score = cost;
                }
            }
        }
    }
    return best;
}
} // namespace

bool captureSculpt(const EditSurface& base, std::span<const Point> positions,
                   Json& edits, std::string& error) {
    const auto& level = base.source.levels[0];
    if (positions.size() != level.vertices.size() || base.regions[0].size() != positions.size()) {
        error = "sculpt: topology changed, capture before remeshing";
        return false;
    }
    const auto basis = frames(level);
    std::map<std::string, std::vector<size_t>> groups;
    for (size_t i = 0; i < positions.size(); ++i) {
        groups[base.regions[0][i]].push_back(i);
    }
    Json regions = Json::object();
    for (const auto& [name, indices] : groups) {
        float maximum = 0;
        for (size_t i : indices) {
            const Point delta = positions[i] - position(level.vertices[i]);
            const float distance = std::sqrt(dot(delta, delta));
            if (!std::isfinite(distance) || distance > 16.f) {
                error = "sculpt: invalid or excessive displacement in " + name;
                return false;
            }
            maximum = std::max(maximum, distance);
        }
        const float scale = std::max(1e-10f, maximum / 32767.f);
        Json rows = Json::array();
        if (maximum > 0) {
            // Store zero neighbours too, so an isolated mark does not flood a coarser mesh.
            for (size_t i : indices) {
                const auto& vertex = level.vertices[i];
                const auto delta = positions[i] - position(vertex);
                const auto& f = basis[i];
                auto pack = [&](Point axis) {
                    return int16_t(std::clamp(std::lround(dot(axis, delta) / scale),
                                              -32767L, 32767L));
                };
                rows.push_back({vertex.uv[0], vertex.uv[1], f.n.x, f.n.y, f.n.z,
                                pack(f.t), pack(f.b), pack(f.n)});
            }
        }
        regions[name] = {{"scale", scale}, {"samples", std::move(rows)}};
    }
    edits = {{"version", 1}, {"layout", base.layout}, {"regions", std::move(regions)}};
    return true;
}

bool compatibleAtlas(const Json& stored, const Json& generated) {
    if (stored == generated) {
        return true;
    }
    // In v1 the fourth quadrant was unused. The first three UV transforms are identical.
    if (!stored.contains("tiles") || stored.at("tiles") != Json::array({"coat", "eye", "horn"})) {
        return false;
    }
    auto upgraded = stored;
    upgraded["tiles"].push_back("mane_cards");
    return upgraded == generated;
}

const Json* activeEdits(const Json& document, const Json& layout, std::string& error) {
    auto validRecord = [](const Json& record) {
        return record.is_object() && record.contains("version") && record.at("version") == 1 &&
               record.contains("layout") && record.at("layout").is_object() &&
               record.contains("regions") && record.at("regions").is_object();
    };
    if (!validRecord(document)) {
        error = "edits: expected version 1, layout and regions";
        return nullptr;
    }
    const Json* active = &document;
    if (document.contains("retained")) {
        if (!document.at("retained").is_array()) {
            error = "edits: expected retained array";
            return nullptr;
        }
        for (const auto& old : document.at("retained")) {
            if (!validRecord(old) || old.contains("retained")) {
                error = "edits: invalid retained document";
                return nullptr;
            }
            if (old.at("layout") == layout && document.at("layout") != layout) {
                active = &old;
            }
        }
    }
    return active;
}

bool applySculpt(EditSurface& surface, const Json& edits, std::vector<std::string>& warnings,
                 std::string& error) {
    auto fail = [&]() {
        error = "edits: invalid region or signed 16-bit displacement map";
        return false;
    };
    if (!edits.is_object() || !edits.contains("version") || edits.at("version") != 1 ||
        !edits.contains("layout") || !edits.at("layout").is_object() ||
        !edits.contains("regions") || !edits.at("regions").is_object()) {
        return fail();
    }
    const bool compatible = compatibleAtlas(edits.at("layout"), surface.layout);
    const std::set<std::string> names(surface.regions[0].begin(), surface.regions[0].end());
    std::map<std::string, Grid> maps;
    size_t count = 0;
    for (const auto& [name, region] : edits.at("regions").items()) {
        if (!region.is_object() || !region.contains("scale") || !region.at("scale").is_number() ||
            !region.contains("samples") || !region.at("samples").is_array()) {
            return fail();
        }
        const float scale = region.at("scale").get<float>();
        const auto& samples = region.at("samples");
        count += samples.size();
        if (!(scale > 0 && scale <= .0005f) || count > 100000) {
            return fail();
        }
        if (!compatible || !names.contains(name)) {
            warnings.push_back(name + ": retained, region or UV layout unavailable");
            continue;
        }
        if (samples.empty()) {
            continue;
        }
        auto& grid = maps[name];
        for (const auto& row : samples) {
            if (!row.is_array() || row.size() != 8) {
                return fail();
            }
            float a[8];
            for (unsigned j = 0; j < 8; ++j) {
                if (!row[j].is_number() || (j >= 5 && !row[j].is_number_integer())) {
                    return fail();
                }
                a[j] = row[j].get<float>();
                if (!(std::abs(a[j]) <= (j < 5 ? 1.001f : 32767.f))) {
                    return fail();
                }
            }
            auto& bin = grid[{int(a[0] * cells), int(a[1] * cells)}];
            bin.push_back({a[0], a[1], {a[2], a[3], a[4]},
                           {a[5] * scale, a[6] * scale, a[7] * scale}});
        }
    }
    for (const auto& name : names) {
        if (!edits.at("regions").contains(name)) {
            warnings.push_back(name + ": new region, no previous correction");
        }
    }
    if (maps.empty()) {
        return true;
    }
    std::set<std::string> matched;
    for (size_t lod = 0; lod < 3; ++lod) {
        auto& level = surface.source.levels[lod];
        const auto basis = frames(level);
        bool changed = false;
        for (size_t i = 0; i < level.vertices.size(); ++i) {
            const auto& name = surface.regions[lod][i];
            const auto it = maps.find(name);
            if (it == maps.end()) {
                continue;
            }
            auto& v = level.vertices[i];
            const auto* sample = closest(it->second, v);
            if (!sample) {
                continue;
            }
            matched.insert(name);
            const auto& f = basis[i];
            const auto d = sample->delta;
            (position(v) + f.t * d.x + f.b * d.y + f.n * d.z).store(v.position);
            changed |= dot(d, d) > 0;
        }
        if (changed) {
            refreshNormals(level);
        }
    }
    for (const auto& [name, grid] : maps) {
        if (!matched.contains(name)) {
            warnings.push_back(name + ": retained, no compatible UV samples");
        }
    }
    return true;
}

} // namespace Fauna::Authoring
