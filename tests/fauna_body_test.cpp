#include "../RayTrophiStudio/source/src/Fauna/Authoring/AuthoringKit.h"

#include <iostream>
#include <map>

using namespace Fauna::Authoring;
using namespace Fauna::Authoring::Kit;

template<size_t N>
constexpr bool plantedFeet() {
    std::array<LegCycle, N> legs{};
    std::array<Step, N> feet{};
    for (size_t j = 0; j < N; ++j) {
        legs[j].phase = float(j) / N;
        legs[j].stance = 0.625f;
    }
    constexpr float stride = 1.4f;
    for (int frame = 0; frame < 32; ++frame) {
        const float phase = frame / 32.f;
        if (!gait(legs, phase, stride, feet)) {
            return false;
        }
        for (size_t j = 0; j < N; ++j) {
            float t = phase + legs[j].phase;
            if (t >= 1) {
                t -= 1;
            }
            if (feet[j].planted != (t < legs[j].stance)) {
                return false;
            }
            if (feet[j].planted) {
                const float slip = feet[j].foot.z + stride * t - stride * 0.3125f;
                if (slip < -0.005f || slip > 0.005f || feet[j].foot.y != 0) {
                    return false;
                }
            } else if (t > legs[j].stance && feet[j].foot.y <= 0) {
                return false;
            }
        }
    }
    return true;
}

static_assert(plantedFeet<2>());
static_assert(plantedFeet<4>());
static_assert(plantedFeet<6>());
static_assert(plantedFeet<8>());

int main() {
    CreatureSource source;
    joint(source, "root", -1, {}, "pelvis");
    joint(source, "chest", 0, {0, 0, 0.3f}, "chest");
    source.materials.emplace_back();
    const Volume volumes[] = {
        {{0, 0.5f, -0.3f}, {0, 0.5f, 0.2f}, {0.24f, 0.27f, 0.3f}, 0},
        {{0, 0.5f, 0.2f}, {0, 0.8f, 0.5f}, {0.16f, 0.2f, 0.2f}, 1}
    };
    std::string error;
    BodySettings settings;
    settings.budgets = {2400, 600, 60};
    if (!bodySurface(source, volumes, settings, error)) {
        std::cerr << error;
        return 1;
    }
    for (size_t i = 0; i < 3; ++i) {
        const auto& mesh = source.levels[i];
        if (mesh.indices.empty() || mesh.indices.size() > 3 * settings.budgets[i]) {
            return 2;
        }
        std::map<std::pair<uint32_t, uint32_t>, int> edges;
        std::vector<std::vector<uint32_t>> links(mesh.vertices.size());
        for (size_t k = 0; k < mesh.indices.size(); ++k) {
            auto a = mesh.indices[k], b = mesh.indices[k % 3 == 2 ? k - 2 : k + 1];
            links.at(a).push_back(b);
            ++edges[std::minmax(a, b)];
        }
        for (const auto& edge : edges) {
            if (edge.second != 2) {
                return 3;
            }
        }
        std::vector<bool> seen(links.size());
        std::vector<uint32_t> todo{0};
        while (!todo.empty()) {
            auto j = todo.back();
            todo.pop_back();
            if (!seen.at(j)) {
                seen[j] = true;
                todo.insert(todo.end(), links[j].begin(), links[j].end());
            }
        }
        if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
            return 4;
        }
        for (const auto& v : mesh.vertices) {
            float total = 0;
            for (float w : v.weight) {
                total += w;
            }
            if (std::abs(total - 1) > 0.0001f) {
                return 5;
            }
        }
    }
    std::cout << "PASS body surface and planted feet";
}
