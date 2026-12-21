#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace TerrainPlayback {

// A preview PNG or an initialized flat field is not the evaluated Float32 map.
struct SavedOutput {
    bool height = false;
    bool splat = false;
    bool semantic = true;
    bool hardness = true;
    bool flow = true;

    constexpr bool usable(bool needsSplat, bool sceneOutputs) const {
        return height && (!needsSplat || splat) && semantic && hardness && flow && !sceneOutputs;
    }

    template<class Map>
    void loadedHeight(const Map& map, int width, int rows) {
#ifdef RT_PLAYER
        height = width >= 2 && rows >= 2 && map.width == width && map.height == rows &&
                 map.data.size() == size_t(width) * size_t(rows) &&
                 std::all_of(map.data.begin(), map.data.end(),
                             [](float v) { return std::isfinite(v); });
#endif
    }
};

#ifdef RT_PLAYER
// Only the project-open evaluation runs with these overrides.
struct RestoreFlags {
    std::vector<bool*> enabled;
    void disable(bool& flag) {
        if (flag) {
            enabled.push_back(&flag);
            flag = false;
        }
    }
    ~RestoreFlags() {
        for (bool* flag : enabled) {
            *flag = true;
        }
    }
};
#endif

template<class Terrain, class Scene>
void restore(Terrain* terrain, Scene& scene, const SavedOutput& saved) {
#ifdef RT_PLAYER
    using namespace TerrainNodesV2;
    bool hydraulic = false;
    bool sceneOutputs = false;
    bool needsSplat = false;
    RestoreFlags flags;
    for (const auto& node : terrain->nodeGraph->nodes) {
        if (auto* erosion = dynamic_cast<HydraulicErosionNode*>(node.get())) {
            hydraulic = true;
            flags.disable(erosion->useGPU);
        }
        sceneOutputs |= dynamic_cast<RiverSplineOutputNode*>(node.get()) != nullptr ||
                        dynamic_cast<LakeSurfaceOutputNode*>(node.get()) != nullptr;
        needsSplat |= dynamic_cast<SplatOutputNode*>(node.get()) != nullptr;
    }
    if (hydraulic && saved.usable(needsSplat, sceneOutputs)) {
        SCENE_LOG_INFO("[TerrainPlayback] Using saved terrain without erosion: " + terrain->name);
        return;
    }
    if (hydraulic) {
        for (const auto& node : terrain->nodeGraph->nodes) {
            if (auto* snow = dynamic_cast<SnowClimateNode*>(node.get())) {
                flags.disable(snow->useGPU);
            }
        }
        SCENE_LOG_INFO("[TerrainPlayback] Rebuilding with CPU hydraulic erosion: " + terrain->name);
    }
#endif
    terrain->nodeGraph->evaluateTerrain(terrain, scene);
}
} // namespace TerrainPlayback
