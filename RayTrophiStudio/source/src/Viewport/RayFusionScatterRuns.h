#pragma once

#include "RayFusionScatterRevision.h"
#include "PerfProfile.h"
#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

namespace Backend {
// A run contains only stationary scatter. Hidden rows contribute to the
// signature but not the TLAS cursor. Excluded rows contribute to neither.
struct RayFusionScatterRuns {
    static constexpr uint64_t seed = 1469598103934665603ull;
    struct Run {
        size_t first, end;
        uint64_t hash = seed;
        uint32_t visible = 0;
        uint32_t hidden = 0;
        bool included = false;
    };
    std::vector<Run> runs;
    std::unordered_set<std::string> meshKeys;
    uint64_t revision = 0;
    size_t size = 0;

    template<class Placements, class Mix>
    bool refresh(const Placements& rows, Mix mix) {
        const auto now = RayFusionScatter::placements.load(std::memory_order_relaxed);
        if (revision == now && size == rows.size()) {
            return false;
        }
        RTPERF_FRAME_SCOPE("rayfusion.tlas.scatter_refresh");
        runs.clear();
        meshKeys.clear();
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& ri = rows[i];
            if (ri.scatterGroupId < 0 || ri.simPoolSlot) {
                continue;
            }
            if (runs.empty() || runs.back().end != i) {
                runs.push_back({i, i});
            }
            auto& run = runs.back();
            ++run.end;
            if (!ri.rayFusionExcluded) {
                run.included = true;
                run.hash = mix(run.hash, ri);
                run.visible += ri.mask != 0;
                run.hidden += ri.mask == 0;
                meshKeys.insert(ri.meshKey);
            }
        }
        revision = now;
        size = rows.size();
        return true;
    }

    static uint64_t append(uint64_t value, const Run& run) {
        if (!run.included) {
            return value;
        }
        value = (value ^ run.hash) * 1099511628211ull;
        return value ^ (value >> 29);
    }

    template<class Rows>
    void collectEnvironmentKeys(const Rows& rows, std::unordered_set<std::string>& keys) const {
        keys.insert(meshKeys.begin(), meshKeys.end());
        size_t next = 0;
        for (size_t slot = 0; slot < rows.size(); ++slot) {
            if (next < runs.size() && runs[next].first == slot) {
                slot = runs[next++].end - 1;
                continue;
            }
            const auto& ri = rows[slot];
            if (!ri.rayFusionExcluded && !ri.simPoolSlot) {
                keys.insert(ri.meshKey);
            }
        }
    }

    // Audio independently reconstructs from live placements. Never trust the
    // render cache to prove that the listener is querying an up-to-date scene.
    template<class Placements, class Mix>
    static uint64_t environment(const Placements& rows, Mix mix) {
        uint64_t value = seed;
        Run pending{0, 0};
        for (const auto& ri : rows) {
            if (ri.scatterGroupId >= 0 && !ri.simPoolSlot) {
                if (!ri.rayFusionExcluded) {
                    pending.included = true;
                    pending.hash = mix(pending.hash, ri);
                }
                continue;
            }
            if (pending.included) {
                value = append(value, pending);
                pending = {0, 0};
            }
            if (!ri.rayFusionExcluded && !ri.simPoolSlot) {
                value = mix(value, ri);
            }
        }
        return append(value, pending);
    }
};
} // namespace Backend
