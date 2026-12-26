#include "Backend/TerrainMapRelease.h"
#include <array>

struct Layer {
    int macro_color_tex, semantic_map_tex, splat_map_tex;
};

constexpr bool tenEvaluations() {
    constexpr uint64_t tag = 1ull << 63;
    std::array<bool, 24> resident{};
    resident[1] = true; // material
    resident[2] = true; // shared macro map
    for (int step = 0; step < 10; ++step) {
        const int id = 3 + step * 2;
        resident[id] = resident[id + 1] = true;
        const Layer layers[] = {{id, id + 1, 1}, {2, id + 1, 1}};
        int count = 0;
        for (int i = 1; i <= id + 1; ++i) {
            const auto key = i == 1 ? 4ull : tag | i;
            if (TerrainMapRelease::obsolete(key, i, layers)) {
                resident[i] = false;
            }
            count += resident[i];
        }
        if (count != 4 || !resident[1] || !resident[2] || !resident[id] || !resident[id + 1]) {
            return false;
        }
    }
    constexpr std::array<Layer, 0> empty{};
    return TerrainMapRelease::obsolete(tag | 2, 2, empty) &&
           !TerrainMapRelease::obsolete(4, 1, empty);
}
static_assert(tenEvaluations());
