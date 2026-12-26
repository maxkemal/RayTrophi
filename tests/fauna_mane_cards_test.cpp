// Standalone authoring contract for the mane and tail card bridge.
#include "../RayTrophiStudio/source/include/Fauna/CreatureRecipe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

using namespace Fauna::Authoring;

namespace {
uint64_t hashSource(const CreatureSource& source) {
    uint64_t hash = 1469598103934665603ull;
    const auto add = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ull;
        }
    };
    for (const auto& level : source.levels) {
        add(level.vertices.data(), level.vertices.size() * sizeof(SkinVertex));
        add(level.indices.data(), level.indices.size() * sizeof(uint32_t));
        add(level.slices.data(), level.slices.size() * sizeof(Fauna::Slice));
    }
    for (const auto& image : source.images) {
        add(image.rgba.data(), image.rgba.size());
    }
    return hash;
}

bool checkCards(const CreatureSource& source, size_t lod, std::string& error) {
    static constexpr size_t budgets[] = {16000, 5000, 1500};
    const auto& level = source.levels[lod];
    if (level.indices.size() / 3 > budgets[lod]) {
        error = "mane cards exceed LOD triangle budget";
        return false;
    }
    for (size_t i = 0; i < level.indices.size(); i += 3) {
        const auto& a = level.vertices[level.indices[i + 0]];
        const auto& b = level.vertices[level.indices[i + 1]];
        const auto& c = level.vertices[level.indices[i + 2]];
        const float ab[] = {b.position[0] - a.position[0], b.position[1] - a.position[1],
                            b.position[2] - a.position[2]};
        const float ac[] = {c.position[0] - a.position[0], c.position[1] - a.position[1],
                            c.position[2] - a.position[2]};
        const float cross[] = {ab[1] * ac[2] - ab[2] * ac[1],
                               ab[2] * ac[0] - ab[0] * ac[2],
                               ab[0] * ac[1] - ab[1] * ac[0]};
        if (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2] <= 1e-20f) {
            error = "mane cards contain a degenerate triangle";
            return false;
        }
    }
    for (const auto& vertex : level.vertices) {
        float total = 0;
        for (float weight : vertex.weight) {
            if (weight < 0 || !std::isfinite(weight)) {
                error = "mane card has invalid bone weight";
                return false;
            }
            total += weight;
        }
        if (std::abs(total - 1.f) > 1e-4f) {
            error = "mane card bone weights do not sum to one";
            return false;
        }
    }
    return true;
}

bool checkFaceMaterials(const CreatureSource& source, std::string& error) {
    for (const auto& level : source.levels) {
        bool eye = false;
        bool nose = false;
        for (const auto& slice : level.slices) {
            const auto& material = source.materials.at(slice.material);
            if (material.name != "eye") {
                continue;
            }
            if (!(material.roughness >= 0 && material.roughness <= .12f)) {
                error = "wet surface roughness";
                return false;
            }
            for (uint32_t at = slice.first; at < slice.first + slice.count; ++at) {
                const auto& v = level.vertices.at(level.indices.at(at));
                if (v.furMetres != 0.f) {
                    error = "wet surface has fur";
                    return false;
                }
                const auto& role = source.joints.at(v.joint[0]).role;
                eye |= role == "head";
                nose |= role == "head.tip";
            }
        }
        if (!eye || !nose) {
            error = "missing eye or nose geometry";
            return false;
        }
    }
    // Compare only coat vertices. Bare eyes or cards must not satisfy this check.
    float back = 0, lowerLeg = 0, tail = 0;
    const auto& level = source.levels[0];
    const auto& coat = level.slices.front();
    for (uint32_t at = coat.first; at < coat.first + coat.count; ++at) {
        const auto& v = level.vertices[level.indices[at]];
        const auto& role = source.joints.at(v.joint[0]).role;
        if (role.starts_with("spine.") && v.normal[1] > .7f) {
            back = std::max(back, v.furMetres);
        } else if (role.ends_with("_leg.lower")) {
            lowerLeg = std::max(lowerLeg, v.furMetres);
        } else if (role.starts_with("tail.")) {
            tail = std::max(tail, v.furMetres);
        }
    }
    if (!(lowerLeg > 0 && back > lowerLeg && tail > lowerLeg)) {
        error = "regional coat profile";
        return false;
    }
    return true;
}
} // namespace

int main() {
    std::string error;
    Recipe recipe;
    if (!parseRecipe({{"id", "animal.wolf"}, {"plan", "quadruped"}, {"preset", "wolf"},
                      {"seed", 17}, {"params", {{"mane", .25}, {"plume", .16}}}},
                     recipe, error)) {
        std::cerr << "recipe: " << error << '\n';
        return 1;
    }
    CreatureSource first, second;
    const auto& family = quadrupedFamily();
    if (!family.build(recipe, first, error) || !family.build(recipe, second, error)) {
        std::cerr << "build: " << error << '\n';
        return 2;
    }
    if (!checkFaceMaterials(first, error)) {
        std::cerr << error << '\n';
        return 11;
    }
    size_t maneMaterial = first.materials.size();
    for (size_t i = 0; i < first.materials.size(); ++i) {
        if (first.materials[i].name == "mane_cards") {
            maneMaterial = i;
            break;
        }
    }
    if (maneMaterial == first.materials.size()) {
        std::cerr << "missing mane_cards material\n";
        return 3;
    }
    const auto& material = first.materials[maneMaterial];
    const auto& texture = first.images.at(material.image);
    const auto& atlas = texture.rgba;
    const auto lastRow = size_t(texture.height - 1) * texture.width * 4;
    const auto colour = family.presetParams("wolf").at("colour");
    for (size_t c = 0; c < 3; ++c) {
        const float linear = material.colour[c];
        const float tint = 1.055f * std::pow(linear, 1.f / 2.4f) - .055f;
        const float coat = colour.at(c).get<float>();
        const float root = tint * atlas[c] / 255.f;
        const float tip = tint * atlas[lastRow + c] / 255.f;
        if (!(root < coat && tip > root && tip <= coat * 1.1f)) {
            std::cerr << "card gradient or colour space";
            return 15;
        }
    }
    bool transparent = false, opaque = false;
    for (size_t i = 3; i < atlas.size(); i += 4) {
        transparent |= atlas[i] == 0;
        opaque |= atlas[i] == 255;
    }
    if (!material.clear || !transparent || !opaque) {
        return 8;
    }
    if (hashSource(first) != hashSource(second)) {
        std::cerr << "mane card output is not deterministic\n";
        return 4;
    }
    for (size_t lod = 0; lod < first.levels.size(); ++lod) {
        if (!checkCards(first, lod, error)) {
            std::cerr << "LOD" << lod << ": " << error << '\n';
            return 5;
        }
        bool hasCards = false;
        for (const auto& slice : first.levels[lod].slices) {
            if (slice.material == maneMaterial && slice.count) {
                hasCards = true;
                for (size_t i = slice.first; i < slice.first + slice.count; ++i) {
                    const auto& level = first.levels[lod];
                    const auto& v = level.vertices[level.indices[i]];
                    for (unsigned k = 0; k < 4; ++k) {
                        const auto& role = first.joints.at(v.joint[k]).role;
                        if (v.weight[k] && role != "neck" && !role.starts_with("tail.")) {
                            return 7;
                        }
                    }
                }
            }
        }
        if (!hasCards) {
            std::cerr << "LOD" << lod << ": no mane card slice\n";
            return 6;
        }
    }
    recipe.params = {{"mane", 0}, {"plume", 0}};
    if (!family.build(recipe, second, error)) {
        std::cerr << error;
        return 9;
    }
    for (const auto& slot : second.materials) {
        if (slot.name == "mane_cards") {
            return 10;
        }
    }
    constexpr const char* presets[] = {
        "ungulate", "wolf", "cat", "bear", "boar", "hare", "goat", "squirrel"};
    for (const auto* preset : presets) {
        Recipe variant;
        if (!parseRecipe({{"id", std::string("animal.") + preset}, {"plan", "quadruped"},
                          {"preset", preset}, {"seed", 17}},
                         variant, error)) {
            std::cerr << "preset parse: " << error << '\n';
            return 12;
        }
        CreatureSource source;
        if (!family.build(variant, source, error) || !checkFaceMaterials(source, error)) {
            std::cerr << preset << ": " << error << '\n';
            return 13;
        }
        for (size_t lod = 0; lod < source.levels.size(); ++lod) {
            if (!checkCards(source, lod, error)) {
                std::cerr << preset << " LOD" << lod << ": " << error << '\n';
                return 14;
            }
        }
    }
    std::cout << "PASS deterministic mane cards, hash=" << hashSource(first) << '\n';
    return 0;
}
