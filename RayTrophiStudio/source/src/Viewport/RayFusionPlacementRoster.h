#pragma once

#include "Backend/VulkanBackend.h"
#include "PerfProfile.h"
#include <string>
#include <utility>
#include <vector>

namespace Backend {
// Keep one alternate dense ordering for recurrent birth/death of pool rows.
// Only metadata is cached. All live dynamic transforms are read again, and a
// changed primitive count still goes through a real Vulkan BUILD.
struct RayFusionPlacementRoster {
    std::vector<VulkanRT::TLASInstance> inputs;
    std::vector<std::string> meshes, names;
    std::vector<Matrix4x4> transforms;
    std::vector<bool> pool;
    std::vector<uint8_t> stationary, sameMesh;
    std::vector<uint32_t> slots, reverse;
    std::vector<std::vector<uint32_t>> skin;

    template<class State, class Rows>
    bool rotate(State& state, const Rows& rows, bool simple) {
        auto& delta = state.delta;
        if (!simple || !state.ready || delta.rosterChanged() || state.instancesSkipped ||
            state.meshesSkipped || state.tlasCount != state.instanceCount ||
            state.placementInputs.instances.size() != state.instanceCount ||
            state.instanceCount > 65536 || delta.scatter.runs.empty()) {
            *this = {};
            return false;
        }
        // On a miss, the normal writer overwrites the incoming arrays and
        // the outgoing (known good) layout remains available for next time.
        inputs.swap(state.placementInputs.instances);
        meshes.swap(state.hitMeshKeys);
        names.swap(state.acousticNodeNames);
        transforms.swap(state.hitTransforms);
        pool.swap(state.acousticSimulationVisuals);
        stationary.swap(delta.staticSlots);
        sameMesh.swap(delta.sameMesh);
        slots.swap(state.shadow.rasterSlots);
        reverse.swap(state.shadow.byRasterSlot);
        skin.swap(state.skinnedSlotInstances);
        state.skinnedSlotInstances.resize(state.skinnedBlasIndices.size());

        auto& active = state.placementInputs.instances;
        if (active.empty() || state.shadow.byRasterSlot.size() != rows.size()) {
            return false;
        }
        auto bounds = delta.fixed;
        size_t next = 0;
        uint32_t cursor = 0;
        uint32_t hiddenNow = 0;
        for (size_t slot = 0; slot < rows.size(); ++slot) {
            if (next < delta.scatter.runs.size() && delta.scatter.runs[next].first == slot) {
                const auto& run = delta.scatter.runs[next++];
                cursor += run.visible;
                slot = run.end - 1;
                continue;
            }
            const auto& ri = rows[slot];
            const auto index = state.shadow.byRasterSlot[slot];
            if (ri.rayFusionExcluded || !ri.mask) {
                if (index != UINT32_MAX) {
                    return false;
                }
                if (!ri.rayFusionExcluded && !ri.simPoolSlot && state.meshToBlas.count(ri.meshKey)) {
                    ++hiddenNow;
                }
                continue;
            }
            if (cursor >= active.size() || index != cursor ||
                state.shadow.rasterSlots[cursor] != slot ||
                state.hitMeshKeys[cursor] != ri.meshKey ||
                state.acousticNodeNames[cursor] != ri.nodeName ||
                state.acousticSimulationVisuals[cursor] != ri.simPoolSlot ||
                delta.staticSlots[cursor] || active[cursor].mask != ri.mask) {
                return false;
            }
            state.hitTransforms[cursor] = ri.transform;
            active[cursor++].transform = ri.transform;
            bounds.include(ri.worldBBox);
        }
        if (cursor != active.size()) {
            return false;
        }
        RTPERF_FRAME_SCOPE("rayfusion.tlas.roster_hit");
        state.instanceCount = cursor;
        state.instancesHidden = hiddenNow;
        for (const auto& run : delta.scatter.runs) {
            state.instancesHidden += run.hidden;
        }
        state.worldBoundsValid = bounds.valid;
        for (int k = 0; k < 3; ++k) {
            state.worldMin[k] = bounds.lo[k];
            state.worldMax[k] = bounds.hi[k];
        }
        delta.refits = 0;
        return true;
    }
};
} // namespace Backend
