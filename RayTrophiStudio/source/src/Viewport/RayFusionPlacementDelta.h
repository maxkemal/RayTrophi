#pragma once

#include "RayFusionShadowBuild.h"
#include "RayFusionScatterRuns.h"
#include "RayFusionUpload.h"
#include "PerfProfile.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

namespace Backend {
// Static scatter owns its original TLAS slots. Validate while checking
// the mesh set, then patch only moving rows of the CPU-built TLAS.
// A changed scatter transform, address space or visibility needs the full path.
struct RayFusionPlacementDelta {
    struct Bounds {
        float lo[3]{}, hi[3]{};
        bool valid = false;

        void include(const AABB& box) {
            const float a[] = {box.min.x, box.min.y, box.min.z};
            const float b[] = {box.max.x, box.max.y, box.max.z};
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(a[k]) || !std::isfinite(b[k]) || b[k] < a[k]) {
                    return;
                }
            }
            for (int k = 0; k < 3; ++k) {
                lo[k] = valid ? (std::min)(lo[k], a[k]) : a[k];
                hi[k] = valid ? (std::max)(hi[k], b[k]) : b[k];
            }
            valid = true;
        }
    };

    Bounds fixed, current;
    RayFusionScatterRuns scatter;
    uint64_t builtRevision = 0;
    size_t builtSize = 0;

    bool rosterChanged() const {
        return builtRevision != scatter.revision || builtSize != scatter.size;
    }

    void acceptRoster() {
        builtRevision = scatter.revision;
        builtSize = scatter.size;
    }
    std::vector<uint8_t> staticSlots;
    std::vector<uint8_t> sameMesh;
    uint64_t environmentSignature = 0;
    std::array<uint32_t, 256> dirty{};
    uint32_t changed = 0;
    uint32_t cursor = 0;
    uint32_t refits = 0;
    bool eligible = false;

    template<class State>
    void begin(const State& state, bool simple) {
        changed = cursor = 0;
        current = fixed;
        eligible = simple && sameMesh.size() == state.tlasCount &&
                   staticSlots.size() == state.tlasCount &&
                   state.hitTransforms.size() == state.tlasCount &&
                   state.acousticSimulationVisuals.size() == state.tlasCount &&
                   state.hitMeshKeys.size() == state.tlasCount &&
                   state.acousticNodeNames.size() == state.tlasCount &&
                   state.ready && !state.instancesSkipped && !state.meshesSkipped &&
                   state.instanceCount == state.tlasCount && state.tlasCount > 0 &&
                   state.shadow.rasterSlots.size() == state.tlasCount &&
                   state.placementInputs.instances.size() == state.tlasCount;
    }

    template<class State, class Placement>
    void inspect(const State& state, const Placement& ri, size_t slot, bool continues) {
        if (!eligible || ri.rayFusionExcluded || !ri.mask) {
            return;
        }
        if (cursor >= state.tlasCount || state.shadow.rasterSlots[cursor] != slot ||
            (!(continues && sameMesh[cursor]) && state.hitMeshKeys[cursor] != ri.meshKey) ||
            state.acousticSimulationVisuals[cursor] != ri.simPoolSlot) {
            eligible = false;
            return;
        }
        const auto i = cursor++;
        const auto& input = state.placementInputs.instances[i];
        const bool stationary = ri.scatterGroupId >= 0 && !ri.simPoolSlot;
        if (staticSlots[i] != static_cast<uint8_t>(stationary)) {
            eligible = false;
            return;
        }
        if (!stationary) {
            current.include(ri.worldBBox);
        }
        if (input.mask != ri.mask || state.acousticNodeNames[i] != ri.nodeName) {
            eligible = false;
        } else if (std::memcmp(&input.transform, &ri.transform, sizeof(Matrix4x4))) {
            if (stationary || changed == dirty.size()) {
                eligible = false;
            } else {
                dirty[changed++] = i;
            }
        }
    }

    // Compute the original ordered signatures and collect mesh keys together.
    // Until the first pool slot both signatures have exactly the same prefix.
    template<class State, class Placements, class Keys, class Mix>
    void scan(State& state, const Placements& placements, Keys& keys, Mix mix) {
        RTPERF_FRAME_SCOPE("rayfusion.tlas.placement_scan");
        scatter.refresh(placements, mix);
        if (rosterChanged()) {
            eligible = false;
        }
        keys.insert(scatter.meshKeys.begin(), scatter.meshKeys.end());
        size_t next = 0;
        uint64_t all = RayFusionScatterRuns::seed;
        const std::string* previousKey = nullptr;
        bool previousVisible = false;
        state.hasSimulationPool = false;
        for (size_t slot = 0; slot < placements.size(); ++slot) {
            if (next < scatter.runs.size() && scatter.runs[next].first == slot) {
                const auto& run = scatter.runs[next++];
                all = RayFusionScatterRuns::append(all, run);
                if (state.hasSimulationPool) {
                    environmentSignature = RayFusionScatterRuns::append(environmentSignature, run);
                }
                cursor += run.visible;
                slot = run.end - 1;
                previousKey = nullptr;
                previousVisible = false;
                continue;
            }
            const auto& ri = placements[slot];
            if (ri.rayFusionExcluded) {
                continue;
            }
            const bool continues = previousKey && *previousKey == ri.meshKey;
            if (!continues) {
                keys.insert(ri.meshKey);
                previousKey = &ri.meshKey;
            }
            if (ri.simPoolSlot && !state.hasSimulationPool) {
                environmentSignature = all;
                state.hasSimulationPool = true;
            }
            all = mix(all, ri);
            if (state.hasSimulationPool && !ri.simPoolSlot) {
                environmentSignature = mix(environmentSignature, ri);
            }
            if (eligible) {
                inspect(state, ri, slot, previousVisible && continues);
            }
            previousVisible = ri.mask != 0;
        }
        state.basePlacement = all;
        if (!state.hasSimulationPool) {
            environmentSignature = all;
        }
    }

    static bool usable(const Matrix4x4& matrix) {
        const auto& m = matrix.m;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                if (!std::isfinite(m[r][c])) {
                    return false;
                }
            }
        }
        const float det =
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
            m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
            m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        return std::isfinite(det) && std::abs(det) > 1.e-20f;
    }

    template<class State, class Placements>
    bool submit(VulkanRT::VulkanDevice& d, State& state, const Placements& placements) {
        auto& mirror = d.m_motionLastCpuInstances;
        const auto count = state.tlasCount;
        if (!eligible || !changed || cursor != count || mirror.size() != count ||
            !d.canUpdateTLAS(count) || d.motionInstanceSerial() != state.tlasSerial ||
            d.m_motionLastSource != 0 || !d.m_tlasInstanceBuffer.buffer ||
            d.m_tlasInstanceBuffer.size < uint64_t(count) * sizeof(mirror[0]) ||
            !d.m_tlasScratchBuffer.deviceAddress || !d.m_tlasInstanceBuffer.deviceAddress) {
            return false;
        }
        return patch(d, state, placements);
    }

    template<class State, class Placements>
    bool patch(VulkanRT::VulkanDevice& d, State& state, const Placements& placements) {
        RTPERF_FRAME_SCOPE("rayfusion.tlas.dynamic_patch");
        auto& mirror = d.m_motionLastCpuInstances;
        const auto count = state.tlasCount;
        const auto& slots = state.shadow.rasterSlots;
        for (uint32_t n = 0; n < changed; ++n) {
            const auto i = dirty[n];
            const auto& ri = placements[slots[i]];
            if (mirror[i].instanceCustomIndex != i || mirror[i].mask != ri.mask ||
                !usable(ri.transform)) {
                return false;
            }
        }
        const VkDeviceSize bytes = mirror.size() * sizeof(mirror[0]);
        if (d.m_motionPrevInstances.buffer && d.m_motionPrevInstances.size < bytes) {
            return false;
        }
        const bool history = d.ensureMotionPrevInstances(bytes);
        auto cmd = d.beginSingleTimeCommands();
        if (!cmd) {
            return false;
        }
        ShadowBuild::barrier(cmd, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        if (history) {
            RayFusionUpload::previous(cmd, d.m_tlasInstanceBuffer.buffer,
                                      d.m_motionPrevInstances.buffer, bytes);
        }
        for (uint32_t n = 0; n < changed; ++n) {
            const auto i = dirty[n];
            const auto& transform = placements[slots[i]].transform;
            vkCmdUpdateBuffer(cmd, d.m_tlasInstanceBuffer.buffer, i * sizeof(mirror[0]),
                              sizeof(VkTransformMatrixKHR), transform.m);
        }
        // Stable active instances, flags and count permit UPDATE. Periodically
        // rebuild to avoid accumulating a poor hierarchy after long motion.
        const bool refit = refits < 60;
        if (!ShadowBuild::refreshBounds(d, cmd, count, state.tlasSerial, refit)) {
            d.endSingleTimeCommandsAsync(cmd);
            state.recordedCapacity = 0;
            return false;
        }
        if (!d.endSingleTimeCommandsAsync(cmd)) {
            state.recordedCapacity = 0;
            return false;
        }
        refits = refit ? refits + 1 : 0;
        d.m_motionPrevValid = history;
        for (uint32_t n = 0; n < changed; ++n) {
            const auto i = dirty[n];
            const auto& transform = placements[slots[i]].transform;
            std::memcpy(&mirror[i].transform, transform.m, sizeof(VkTransformMatrixKHR));
            state.placementInputs.instances[i].transform = transform;
            state.hitTransforms[i] = transform;
        }
        state.worldBoundsValid = current.valid;
        for (int k = 0; k < 3; ++k) {
            state.worldMin[k] = current.lo[k];
            state.worldMax[k] = current.hi[k];
        }
        state.tlasSerial = ++d.m_motionInstanceSerial;
        state.shadow.patched += changed;
        state.shadow.reused += count - changed;
        ++state.tlasRecordedRefreshes;
        return true;
    }
};
}
