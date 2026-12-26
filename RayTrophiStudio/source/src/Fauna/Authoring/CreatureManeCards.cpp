#include "CreatureManeCards.h"
#include "Hair/HairCards.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace Fauna::Authoring {
namespace {
using Json = nlohmann::json;

struct Guides {
    std::vector<Hair::CardStrand> strands;
    std::vector<SkinVertex> roots;
};

bool accepts(const std::string& role, bool tail) {
    return tail ? role.starts_with("tail.") : role == "neck";
}

// Sample the actual coat, not an axis-aligned approximation of the skeleton.
// Keep the same guide set for every LOD. The card builder selects representative roots.
Guides collect(const CreatureSource& source, bool tail, float length, uint32_t seed) {
    Guides guides;
    const auto& mesh = source.levels[0];
    const auto& coat = mesh.slices.front();
    std::vector<bool> used(mesh.vertices.size());
    for (uint32_t i = coat.first; i < coat.first + coat.count; ++i) {
        const auto index = mesh.indices[i];
        if (used[index]) {
            continue;
        }
        used[index] = true;
        auto v = mesh.vertices[index];
        float weight = 0;
        for (int j = 0; j < 4; ++j) {
            if (!accepts(source.joints[v.joint[j]].role, tail)) {
                v.weight[j] = 0;
            }
            weight += v.weight[j];
        }
        if (weight < .35f || (!tail && v.normal[1] < -.35f)) {
            continue;
        }
        for (auto& w : v.weight) {
            w /= weight;
        }
        const Vec3 root(v.position[0], v.position[1], v.position[2]);
        const Vec3 normal(v.normal[0], v.normal[1], v.normal[2]);
        seed = seed * 1664525u + 1013904223u;
        const float reach = length * (.72f + .18f * float(seed >> 8) / 16777216.f);
        Vec3 flow(0.f, -.55f, -.70f);
        if (tail) {
            // Follow the animated tail's rest direction, including curled tails.
            Vec3 tangent(0.f, 0.f, 0.f);
            for (int j = 0; j < 4; ++j) {
                const auto* d = source.joints[v.joint[j]].position;
                tangent = tangent + Vec3(d[0], d[1], d[2]) * v.weight[j];
            }
            if (tangent.length() > 1e-6f) {
                flow = tangent / tangent.length();
            }
        }
        Hair::CardStrand strand;
        strand.points = {root - normal * (.04f * reach),
                         root + (normal * .30f + flow * .39f) * reach,
                         root + (normal * .32f + flow * .86f) * reach};
        strand.normal = normal;
        strand.rootRadius = .018f * reach;
        strand.tipRadius = .004f * reach;
        strand.owner = uint32_t(guides.roots.size());
        guides.strands.push_back(std::move(strand));
        guides.roots.push_back(v);
    }
    if (guides.strands.empty()) {
        // A short tail or neck may be completely enclosed by the trunk. Seed the
        // exposed coat nearest its joint so a valid preset still has a usable groom.
        std::vector<Vec3> positions;
        for (const auto& bone : source.joints) {
            Vec3 p(bone.position[0], bone.position[1], bone.position[2]);
            positions.push_back(bone.parent < 0 ? p : positions.at(bone.parent) + p);
            if (!accepts(bone.role, tail)) {
                continue;
            }
            const auto joint = uint16_t(positions.size() - 1);
            const auto target = positions.back();
            const SkinVertex* best = nullptr;
            float closest = 1e30f;
            for (uint32_t i = coat.first; i < coat.first + coat.count; ++i) {
                const auto& v = mesh.vertices[mesh.indices[i]];
                const Vec3 q(v.position[0], v.position[1], v.position[2]);
                const float distance = (q - target).length();
                if (distance < closest) {
                    best = &v;
                    closest = distance;
                }
            }
            if (best) {
                const auto* p = best->position;
                const auto* n = best->normal;
                const Vec3 root(p[0], p[1], p[2]), normal(n[0], n[1], n[2]);
                Hair::CardStrand strand;
                strand.normal = normal;
                strand.points = {root, root + (normal + Vec3(0, -.3f, -.5f)) * length};
                strand.owner = uint32_t(guides.roots.size());
                SkinVertex weight{};
                weight.joint[0] = joint;
                weight.weight[0] = 1;
                guides.strands.push_back(std::move(strand));
                guides.roots.push_back(weight);
            }
        }
    }
    return guides;
}

bool append(Level& level, const Guides& guides, const Hair::CardMesh& cards) {
    const auto base = uint32_t(level.vertices.size());
    const auto first = level.indices.size();
    for (size_t i = 0; i < cards.positions.size(); ++i) {
        const auto& p = cards.positions[i];
        const auto& n = cards.normals[i];
        const auto& uv = cards.uvs[i];
        SkinVertex v{{p.x, p.y, p.z}, {n.x, n.y, n.z}, {uv.x, uv.y}};
        const auto& root = guides.roots.at(cards.owners[i]);
        std::copy_n(root.joint, 4, v.joint);
        std::copy_n(root.weight, 4, v.weight);
        level.vertices.push_back(v);
    }
    for (size_t i = 0; i < cards.indices.size(); i += 3) {
        const auto* f = cards.indices.data() + i;
        const auto& a = cards.positions[f[0]];
        const auto area = Vec3::cross(cards.positions[f[1]] - a, cards.positions[f[2]] - a);
        if (Vec3::dot(area, area) > 1e-20f) {
            level.indices.insert(level.indices.end(), {base + f[0], base + f[1], base + f[2]});
        }
    }
    return level.indices.size() > first;
}
} // namespace

void tintManeCards(CreatureSource& source, const Json& params) {
    if (!source.materials.empty() && source.materials.back().name == "mane_cards") {
        auto& material = source.materials.back();
        for (size_t i = 0; i < 3; ++i) {
            // paintSkin stores the preset directly in sRGB bytes. glTF modulates
            // the neutral strand texture with a linear baseColorFactor.
            const float c = std::clamp(params.at("colour").at(i).get<float>() * 1.08f,
                                       0.f, 1.f);
            material.colour[i] = c <= .04045f ? c / 12.92f
                                               : std::pow((c + .055f) / 1.055f, 2.4f);
        }
    }
}

bool appendManeCards(CreatureSource& source, const Json& params, uint32_t seed,
                     std::string& error) {
    const float height = params.at("height").get<float>();
    const float mane = params.at("mane").get<float>();
    const float plume = params.at("plume").get<float>();
    std::vector<Guides> groups;
    if (mane > 0) {
        groups.push_back(collect(source, false, height * mane, seed));
    }
    if (plume > 0) {
        groups.push_back(collect(source, true, height * plume, seed ^ 0x391bu));
    }
    if (groups.empty()) {
        return true;
    }
    constexpr unsigned limits[] = {16000, 5000, 1500};
    constexpr unsigned targets[] = {128, 52, 16};
    constexpr unsigned segments[] = {4, 3, 2};
    const auto material = uint32_t(source.materials.size());
    source.materials.push_back({"mane_cards", int32_t(source.images.size()),
                                {1, 1, 1, 1}, .75f, true});
    tintManeCards(source, params);
    for (unsigned lod = 0; lod < 3; ++lod) {
        auto& level = source.levels[lod];
        const auto first = uint32_t(level.indices.size());
        const unsigned used = first / 3;
        const unsigned cost = 2 * segments[lod] * unsigned(groups.size());
        if (used + cost > limits[lod]) {
            error = "mane_cards: no triangle budget";
            return false;
        }
        Hair::CardSettings settings;
        settings.segments = segments[lod];
        settings.cards = std::min(targets[lod], (limits[lod] - used) / cost);
        settings.widthScale = 1.38f;
        settings.variation = .09f;
        settings.rootColour = Vec3(.76f, .76f, .76f);
        settings.tipColour = Vec3(1.f, 1.f, 1.f);
        settings.tiles = 4;
        for (const auto& guides : groups) {
            Hair::CardMesh cards;
            if (!Hair::buildHairCards(guides.strands, settings, cards, error)) {
                error = "mane_cards: " + error;
                return false;
            }
            if (!append(level, guides, cards)) {
                error = "mane_cards: degenerate guides";
                return false;
            }
            // Share one neutral strand atlas so tint changes never rebuild the guides.
            if (lod == 0 && &guides == &groups.front()) {
                for (size_t i = 3; i < cards.rgba.size(); i += 4) {
                    cards.rgba[i] = cards.rgba[i] >= 108 ? 255 : 0;
                }
                source.images.push_back({cards.imageWidth, cards.imageHeight, std::move(cards.rgba)});
            }
        }
        level.slices.push_back({first, uint32_t(level.indices.size()) - first, material});
    }
    return true;
}
} // namespace Fauna::Authoring
