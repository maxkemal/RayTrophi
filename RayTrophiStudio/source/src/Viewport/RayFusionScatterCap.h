#pragma once
// RayFusion-only scatter TLAS cap helper (P38).
// Keeps total traced instances <= kRayFusionMaxASInstances by excluding whole
// scatter groups from the shortest world height upward when in auto mode.
// Never touches InstanceGroup::rendered_rt_excluded, so Rendered RT is unchanged.

#include "InstanceGroup.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace Backend {

constexpr uint32_t kRayFusionMaxASInstances = 65536u;

struct RayFusionScatterCapResult {
    std::unordered_set<int> excludedGroupIds;
    uint32_t droppedInstances = 0;
    std::vector<std::string> droppedGroupNames;
};

namespace detail {
inline std::mutex& rayFusionCapMutex() {
    static std::mutex m;
    return m;
}
inline RayFusionScatterCapResult& rayFusionCapState() {
    static RayFusionScatterCapResult s;
    return s;
}
} // namespace detail

inline void setLastRayFusionScatterCap(const RayFusionScatterCapResult& r) {
    std::lock_guard<std::mutex> lock(detail::rayFusionCapMutex());
    detail::rayFusionCapState() = r;
}

inline RayFusionScatterCapResult getLastRayFusionScatterCap() {
    std::lock_guard<std::mutex> lock(detail::rayFusionCapMutex());
    return detail::rayFusionCapState();
}

inline float estimateGroupWorldHeight(const InstanceGroup& group) {
    if (group.instances.empty() || group.sources.empty()) {
        return 0.0f;
    }
    double heightSum = 0.0;
    size_t heightCount = 0;
    const size_t step = (std::max)(size_t(1), group.instances.size() / 64u);
    for (size_t i = 0; i < group.instances.size(); i += step) {
        const auto& inst = group.instances[i];
        int srcIdx = inst.source_index;
        if (srcIdx < 0 || srcIdx >= static_cast<int>(group.sources.size())) {
            srcIdx = 0;
        }
        const auto& src = group.sources[static_cast<size_t>(srcIdx)];
        float localH = 0.0f;
        if (src.has_local_bbox) {
            localH = (std::max)(0.0f, src.local_bbox.max.y - src.local_bbox.min.y);
        }
        heightSum += static_cast<double>(localH * std::abs(inst.scale.y));
        ++heightCount;
    }
    return heightCount > 0 ? static_cast<float>(heightSum / static_cast<double>(heightCount)) : 0.0f;
}

inline RayFusionScatterCapResult computeRayFusionExcludedScatterGroups(
    const std::vector<InstanceGroup>& groups,
    size_t baseInstanceCount,
    uint32_t maxInstances = kRayFusionMaxASInstances) {
    RayFusionScatterCapResult out;
    struct Candidate {
        int id = -1;
        std::string name;
        float height = 0.0f;
        size_t rows = 0;
    };
    std::vector<Candidate> autos;
    size_t used = baseInstanceCount;

    for (const auto& group : groups) {
        if (group.transient || group.rendered_rt_excluded || group.instances.empty() ||
            group.sources.empty()) {
            continue;
        }
        const size_t visualChildren = group.point_sphere_mode
            ? (std::max)(size_t(1), static_cast<size_t>(group.point_sphere_visual_children))
            : size_t(1);
        const size_t rows = group.instances.size() * visualChildren;
        if (group.rayfusion_as_mode == 2u) {
            // Forced exclude from RayFusion AS (Rendered RT unaffected).
            out.excludedGroupIds.insert(group.id);
            out.droppedInstances += static_cast<uint32_t>(rows);
            out.droppedGroupNames.push_back(group.name);
            continue;
        }
        if (group.rayfusion_as_mode == 1u) {
            // Forced include in RayFusion AS.
            used += rows;
            continue;
        }
        autos.push_back({group.id, group.name, estimateGroupWorldHeight(group), rows});
    }

    // Tallest groups stay first; ties broken by group id for deterministic, flicker-free selection.
    std::sort(autos.begin(), autos.end(), [](const Candidate& a, const Candidate& b) {
        if (a.height != b.height) {
            return a.height > b.height;
        }
        return a.id < b.id;
    });

    for (const auto& c : autos) {
        if (used + c.rows <= static_cast<size_t>(maxInstances)) {
            used += c.rows;
        } else {
            out.excludedGroupIds.insert(c.id);
            out.droppedInstances += static_cast<uint32_t>(c.rows);
            out.droppedGroupNames.push_back(c.name);
        }
    }
    return out;
}

} // namespace Backend
