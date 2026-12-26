// Standalone C++20 test. Link with CreatureEditLayer.cpp, no renderer or GPU required.
#include "../RayTrophiStudio/source/src/Fauna/Authoring/CreatureEditLayer.h"
#include <iostream>

using namespace Fauna::Authoring;

int main() {
    nlohmann::json legacy = {{"tiles", {"coat", "eye", "horn"}}, {"size", 2048}};
    auto current = legacy;
    current["tiles"].push_back("mane_cards");
    if (!compatibleAtlas(legacy, current) || compatibleAtlas(current, legacy)) {
        return 8;
    }
    current["size"] = 1024;
    if (compatibleAtlas(legacy, current)) {
        return 9;
    }
    CreatureSource source;
    source.joints.push_back({"root"});
    source.materials.push_back({"body"});
    source.materials.push_back({"horn"});
    for (auto& level : source.levels) {
        level.vertices = {
            {{0, 0, 0}, {0, 0, 1}, {0, 0}},
            {{1, 0, 0}, {0, 0, 1}, {1, 0}},
            {{0, 1, 0}, {0, 0, 1}, {0, 1}}
        };
        for (auto& vertex : level.vertices) {
            vertex.weight[0] = 1;
        }
        level.indices = {0, 1, 2, 0, 1, 2};
        level.slices = {{0, 3, 0}, {3, 3, 1}};
    }
    EditSurface base, regenerated;
    std::string error;
    if (!makeEditSurface(source, "test", base, error) ||
        base.source.levels[0].slices.size() != 1 ||
        base.source.levels[0].vertices.size() != 6) {
        return 1;
    }
    std::vector<Kit::Point> targets;
    for (const auto& v : base.source.levels[0].vertices) {
        targets.push_back({v.position[0], v.position[1], v.position[2]});
    }
    targets[0] = {.0111f, -.0202f, .0313f};
    targets[4].z = -.025f;
    nlohmann::json edits;
    std::vector<std::string> warnings;
    if (!captureSculpt(base, targets, edits, error) ||
        !makeEditSurface(source, "test", regenerated, error) ||
        !applySculpt(regenerated, nlohmann::json::parse(edits.dump()), warnings, error) ||
        !warnings.empty()) {
        std::cerr << error;
        return 2;
    }
    float worst = 0;
    for (const auto& level : regenerated.source.levels) {
        if (level.vertices[0].normal[0] == 0) {
            return 3;
        }
        for (size_t i = 0; i < targets.size(); ++i) {
            const auto& v = level.vertices[i];
            const auto* p = v.position;
            const auto d = targets[i] - Kit::Point{p[0], p[1], p[2]};
            worst = std::max(worst, 1000.f * std::sqrt(Kit::dot(d, d)));
            if (worst > .5f || v.weight[0] != 1) {
                return 4;
            }
        }
    }
    auto invalid = edits;
    invalid["regions"]["body/root"]["samples"][0][5] = 32768;
    if (applySculpt(base, invalid, warnings, error)) {
        return 5;
    }
    const auto original = edits;
    for (auto& level : source.levels) {
        level.slices.resize(1);
    }
    warnings.clear();
    if (!makeEditSurface(source, "test", regenerated, error) ||
        !applySculpt(regenerated, edits, warnings, error) || edits != original ||
        warnings.empty() || warnings.front().find("horn/") == std::string::npos) {
        return 6;
    }
    regenerated.layout["version"] = 2;
    warnings.clear();
    if (!applySculpt(regenerated, edits, warnings, error) || warnings.size() != 2) {
        return 7;
    }
    std::cout << "PASS, worst deviation in mm = " << worst << '\n';
}
