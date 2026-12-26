// Scatter LOD chain settings (ScatterLod.h). The backend picks threshold
// edits up by itself (cull-binding signature); keep-fraction edits change the
// LOD meshes and request a raster geometry rebuild here.

#include "RtApiInternal.h"

#include <cmath>
#include <string>

#include "InstanceGroup.h"
#include "InstanceManager.h"
#include "ProjectManager.h"
#include "Viewport/ScatterLod.h"
#include "Viewport/ScatterLodReport.h"
#include "Viewport/ScatterLodSource.h"
#include "Api/RtApiScatter.h"
#include "Api/RtApiRender.h"

extern bool g_viewport_raster_rebuild_pending;

namespace rtapi {

namespace {

bool isFoliage(const InstanceGroup& g) {
    return ScatterLod::foliageSource(g);
}

} // namespace

Result getScatterLod(const std::string& group_id_or_name, ScatterLodInfo& out) {
    if (!g_ctx) return notBound();
    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);
    const ScatterLod::Settings& s = group->lod;
    std::uint32_t maxSourceTris = 0;
    float maxSourceRadius = 0.0f;
    for (const auto& src : group->sources) {
        const auto tris = static_cast<std::uint32_t>(src.sourceTriangleCount());
        if (tris > maxSourceTris) maxSourceTris = tris;
        if (src.has_local_bbox && src.local_bbox.is_valid()) {
            const Vec3 ext = src.local_bbox.max - src.local_bbox.min;
            const float rad = 0.5f * std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
            if (rad > maxSourceRadius) maxSourceRadius = rad;
        }
    }
    const ScatterLod::Resolved r =
        ScatterLod::resolve(s, isFoliage(*group), maxSourceTris, maxSourceRadius);
    out = ScatterLodInfo{};
    out.built_meshes_json = ScatterLodReport::read(group->id).dump();
    out.mode = ScatterLod::modeName(ScatterLod::modeOf(s));
    out.foliage = isFoliage(*group);
    out.lod1_px = s.lod1_px;
    out.lod2_px = s.lod2_px;
    out.proxy_px = s.proxy_px;
    out.cull_px = s.cull_px;
    out.lod1_keep = s.lod1_keep;
    out.lod2_keep = s.lod2_keep;
    out.effective_enabled = r.enabled;
    out.effective_lod1_px = r.lod1_px;
    out.effective_lod2_px = r.lod2_px;
    out.effective_proxy_px = r.proxy_px;
    out.effective_cull_px = r.cull_px;
    out.effective_lod1_keep = r.lod1_keep;
    out.effective_lod2_keep = r.lod2_keep;
    return Result::success();
}

Result setScatterLod(const std::string& group_id_or_name, const ScatterLodPatch& patch,
                     int& changed) {
    changed = 0;
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    // Validate everything first: a rejected call leaves every group untouched.
    ScatterLod::Mode mode = ScatterLod::Mode::Auto;
    if (patch.mode && !ScatterLod::parseMode(*patch.mode, mode))
        return Result::fail("mode must be \"auto\", \"custom\" or \"off\"");
    const auto px = [](const std::optional<float>& v) {
        return !v || (std::isfinite(*v) && *v >= 0.0f && *v <= 4096.0f);
    };
    const auto keep = [](const std::optional<float>& v) {
        return !v || (std::isfinite(*v) && *v > 0.0f && *v < 1.0f);
    };
    if (!px(patch.lod1_px) || !px(patch.lod2_px) || !px(patch.proxy_px) || !px(patch.cull_px))
        return Result::fail("lod1_px / lod2_px / proxy_px / cull_px must be in [0, 4096] (0 = level off)");
    if (!keep(patch.lod1_keep) || !keep(patch.lod2_keep))
        return Result::fail("lod1_keep / lod2_keep must be in (0, 1)");

    std::vector<InstanceGroup*> targets;
    if (group_id_or_name == "*") {
        for (auto& g : InstanceManager::getInstance().getGroups())
            if (!g.transient) targets.push_back(&g);
    } else {
        InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
        if (!group) return Result::fail("scatter group not found: " + group_id_or_name);
        targets.push_back(group);
    }

    bool meshesChanged = false;
    for (InstanceGroup* group : targets) {
        const ScatterLod::Resolved before = ScatterLod::resolve(group->lod, isFoliage(*group));
        ScatterLod::Settings& s = group->lod;
        if (patch.mode) s.mode = static_cast<std::uint8_t>(mode);
        if (patch.lod1_px) s.lod1_px = *patch.lod1_px;
        if (patch.lod2_px) s.lod2_px = *patch.lod2_px;
        if (patch.proxy_px) s.proxy_px = *patch.proxy_px;
        if (patch.cull_px) s.cull_px = *patch.cull_px;
        if (patch.lod1_keep) s.lod1_keep = *patch.lod1_keep;
        if (patch.lod2_keep) s.lod2_keep = *patch.lod2_keep;
        const ScatterLod::Resolved after = ScatterLod::resolve(s, isFoliage(*group));
        if (!ScatterLod::sameMeshes(before, after)) meshesChanged = true;
        ++changed;
    }

    if (meshesChanged) {
        // The keep fractions live in the LOD meshes: rebuild the raster
        // geometry. Threshold-only edits need nothing here -- the backend
        // compares its cull-binding signature every frame.
        g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
        g_viewport_raster_rebuild_pending = true;
    }
    if (changed > 0) ProjectManager::getInstance().markModified();
    resetAccumulation();
    return Result::success();
}

} // namespace rtapi
