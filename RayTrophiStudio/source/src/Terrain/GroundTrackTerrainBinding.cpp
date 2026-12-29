#include "Terrain/GroundTrackService.h"
#include "TerrainManager.h"
#include "Material.h"

#include <algorithm>
#include <array>
#include <string>

namespace Terrain {
namespace {

struct SlotCandidate {
    int slot = -1;
    float weight = 0.0f;
    std::string layerName;
    std::string source = "unknown";
    SoilParams soil;
    bool resolved = false;
};

SlotCandidate resolveSlot(const TerrainObject& t, int ch, float weight) {
    SlotCandidate c;
    c.slot = ch;
    c.weight = weight;

    if (static_cast<size_t>(ch) < t.layers.size() && t.layers[ch]) {
        c.layerName = t.layers[ch]->materialName;
    }

    // 1. Explicit per-layer soil field takes priority over name heuristics.
    if (static_cast<size_t>(ch) < t.layer_soil.size()) {
        const std::string& explicitSoil = t.layer_soil[ch];
        if (!explicitSoil.empty() && explicitSoil != "auto") {
            SoilParams s;
            if (soilFromName(explicitSoil.c_str(), s)) {
                c.soil = s;
                c.source = "explicit";
                c.resolved = true;
                return c;
            }
        }
    }

    // 2. Fallback to material name heuristic.
    if (!c.layerName.empty()) {
        SoilParams s;
        if (soilFromLayerName(c.layerName.c_str(), s)) {
            c.soil = s;
            c.source = "name";
            c.resolved = true;
            return c;
        }
    }

    return c;
}

} // namespace

void installTerrainTrackLayerSampler() {
    // Dynamic lookup on TerrainManager singleton: never stores a TerrainObject*
    // so deleting a terrain or loading a new project can never leave a dangling pointer.
    GroundTrackService::instance().setLayerSampler(
        [](float worldX, float worldZ, LayerSampleResult& outSample) -> bool {
            outSample = LayerSampleResult{};
            auto& tm = TerrainManager::getInstance();
            const auto& terrains = tm.getTerrains();
            if (terrains.empty()) {
                return false;
            }

            std::array<float, TerrainObject::kSplatLayerSlots> weights{};
            int top0 = -1;
            int top1 = -1;
            for (int ch = 0; ch < TerrainObject::kSplatLayerSlots; ++ch) {
                const float w = std::max(0.0f, tm.sampleSplatChannel(worldX, worldZ, ch));
                weights[ch] = w;
                if (top0 < 0 || w > weights[top0]) {
                    top1 = top0;
                    top0 = ch;
                } else if (top1 < 0 || w > weights[top1]) {
                    top1 = ch;
                }
            }
            if (top0 < 0 || weights[top0] <= 0.0f) {
                return false;
            }

            const TerrainObject& t = terrains.front();
            const SlotCandidate c0 = resolveSlot(t, top0, weights[top0]);
            const bool hasSecond = (top1 >= 0 && weights[top1] > 1e-4f);
            const SlotCandidate c1 = hasSecond ? resolveSlot(t, top1, weights[top1]) : SlotCandidate{};

            outSample.dominantLayer = c0.layerName.empty() ? "unknown" : c0.layerName;

            if (c0.resolved && c1.resolved) {
                const float denom = std::max(1e-5f, c0.weight + c1.weight);
                const float weightB = c1.weight / denom;
                outSample.soil = blendSoil(c0.soil, c1.soil, weightB);
                outSample.source = c0.source;
                outSample.valid = true;
                return true;
            }
            if (c0.resolved) {
                outSample.soil = c0.soil;
                outSample.source = c0.source;
                outSample.valid = true;
                return true;
            }
            if (c1.resolved) {
                outSample.soil = c1.soil;
                outSample.source = c1.source;
                outSample.valid = true;
                return true;
            }
            return false;
        });
}

} // namespace Terrain
