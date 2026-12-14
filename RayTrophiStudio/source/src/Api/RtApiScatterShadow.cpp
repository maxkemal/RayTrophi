// Scatter per-group shadow policy (ScatterShadowPolicy.h).
// UI, IPC, and Python all call these canonical operations.

#include "RtApiInternal.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "InstanceGroup.h"
#include "InstanceManager.h"
#include "ProjectManager.h"
#include "Viewport/ScatterShadowPolicy.h"
#include "Api/RtApiScatter.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiNodes.h"

extern bool g_viewport_raster_rebuild_pending;

namespace rtapi {

namespace {

bool isFoliage(const InstanceGroup& g) {
    return !g.transient && g.wind_settings.enabled;
}

float groupMaxSourceRadius(const InstanceGroup& g) {
    float maxRadius = 0.0f;
    for (const auto& src : g.sources) {
        if (src.has_local_bbox && src.local_bbox.is_valid()) {
            const Vec3 ext = src.local_bbox.max - src.local_bbox.min;
            const float r = 0.5f * std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
            maxRadius = (std::max)(maxRadius, r);
        }
    }
    return maxRadius;
}

} // namespace

Result getScatterShadow(const std::string& group_id_or_name, ScatterShadowInfo& out) {
    if (!g_ctx) return notBound();
    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    const ScatterShadowPolicy::Settings& s = group->shadow;
    const bool foliage = isFoliage(*group);
    const float maxRadius = groupMaxSourceRadius(*group);
    const ScatterShadowPolicy::Resolved r = ScatterShadowPolicy::resolve(s, foliage, maxRadius);

    out = ScatterShadowInfo{};
    out.mode = ScatterShadowPolicy::modeName(ScatterShadowPolicy::modeOf(s));
    out.foliage = foliage;
    out.distance_m = s.distance_m;
    out.lod_bias = static_cast<int>(s.lod_bias);
    out.effective_mode = ScatterShadowPolicy::modeName(r.effective_mode);
    out.effective_distance_m = r.distance_m;
    out.effective_lod_bias = r.lod_bias;
    return Result::success();
}

Result setScatterShadow(const std::string& group_id_or_name,
                        const ScatterShadowPatch& patch,
                        int& changed) {
    changed = 0;
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    ScatterShadowPolicy::Mode mode = ScatterShadowPolicy::Mode::Auto;
    if (patch.mode && !ScatterShadowPolicy::parseMode(*patch.mode, mode)) {
        return Result::fail("mode must be \"auto\", \"none\", \"near\" or \"all\"");
    }
    if (patch.distance_m && (!std::isfinite(*patch.distance_m) ||
                             *patch.distance_m < 0.0f ||
                             *patch.distance_m > ScatterShadowPolicy::kMaxDistanceM)) {
        return Result::fail("distance_m must be in [0, 10000] (0 = unlimited/auto)");
    }
    if (patch.lod_bias && (*patch.lod_bias < 0 ||
                           *patch.lod_bias > ScatterShadowPolicy::kMaxLodBias)) {
        return Result::fail("lod_bias must be in [0, 2]");
    }

    std::vector<InstanceGroup*> targets;
    if (group_id_or_name == "*") {
        for (auto& g : InstanceManager::getInstance().getGroups()) {
            if (!g.transient) targets.push_back(&g);
        }
    } else {
        InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
        if (!group) return Result::fail("scatter group not found: " + group_id_or_name);
        targets.push_back(group);
    }

    bool maskChanged = false;
    for (InstanceGroup* group : targets) {
        const bool foliage = isFoliage(*group);
        const float maxRadius = groupMaxSourceRadius(*group);
        const auto before = ScatterShadowPolicy::resolve(group->shadow, foliage, maxRadius);

        ScatterShadowPolicy::Settings& s = group->shadow;
        if (patch.mode) s.mode = static_cast<std::uint8_t>(mode);
        if (patch.distance_m) s.distance_m = *patch.distance_m;
        if (patch.lod_bias) s.lod_bias = static_cast<std::int8_t>(*patch.lod_bias);

        const auto after = ScatterShadowPolicy::resolve(s, foliage, maxRadius);
        const bool beforeNone = before.effective_mode == ScatterShadowPolicy::Mode::None;
        const bool afterNone = after.effective_mode == ScatterShadowPolicy::Mode::None;
        if (beforeNone != afterNone) {
            maskChanged = true;
        }
        ++changed;
    }

    if (maskChanged) {
        g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
        g_viewport_raster_rebuild_pending = true;
    }
    if (changed > 0) ProjectManager::getInstance().markModified();
    resetAccumulation();
    return Result::success();
}

} // namespace rtapi
