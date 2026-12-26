#pragma once
#include "TerrainRasterLod.h"
#include <mutex>

namespace TerrainRaster {
struct Settings {
    bool enabled = true;
    float pixels = 0.75f;
    uint64_t revision = 1;
};
struct State {
    Settings settings;
    std::array<Counts, 3> passes{};
};
inline std::mutex guard;
inline State state;

inline Settings settings() {
    std::lock_guard lock(guard);
    return state.settings;
}

template<class Mesh, class Instances>
bool active(const Mesh& mesh, const Instances& instances, const Settings& options) {
    return options.enabled && mesh.terrainGrid && !mesh.shadowGeometryRevision &&
           mesh.instanceCount == 1 && mesh.instanceIndices.size() == 1 &&
           mesh.instanceIndices.front() < instances.size() &&
           instances[mesh.instanceIndices.front()].mask && mesh.indexBuffer.buffer;
}

template<class Mesh, class Instances, class Matrix, class Draw>
Counts submit(const Mesh& mesh, const Instances& instances, const Matrix& vp,
              unsigned width, unsigned height, int pass, Settings options, Draw draw) {
    const auto model = vp * instances[mesh.instanceIndices.front()].transform;
    Counts result = select(*mesh.terrainGrid, model.m, width, height, options.pixels, draw);
    std::lock_guard lock(guard);
    if (state.settings.revision == options.revision) {
        auto& total = state.passes[pass];
        total.draws += result.draws;
        total.triangles += result.triangles;
        total.culled += result.culled;
        for (int i = 0; i < 4; ++i) {
            total.levels[i] += result.levels[i];
        }
    }
    return result;
}
} // namespace TerrainRaster
