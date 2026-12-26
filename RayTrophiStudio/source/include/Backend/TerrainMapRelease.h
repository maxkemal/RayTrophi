#pragma once
#include <cstdint>

namespace TerrainMapRelease {
template<class Layers>
constexpr bool obsolete(uint64_t key, int64_t id, const Layers& layers) {
    if (!(key & (uint64_t{1} << 63)) || id <= 0) {
        return false;
    }
    for (const auto& layer : layers) {
        if (layer.macro_color_tex == id || layer.semantic_map_tex == id ||
            layer.splat_map_tex == id) {
            return false;
        }
    }
    return true;
}
} // namespace TerrainMapRelease
