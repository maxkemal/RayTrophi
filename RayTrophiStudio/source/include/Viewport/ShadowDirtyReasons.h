#pragma once

// Why raster shadow atlas tiles were redrawn (MaterialPreviewShadow.cpp).
//
// A tile is redrawn when its signature changes. The signature is one hash of
// several inputs, so "dirty every frame" alone does not say which input moves.
// Each tile also keeps the inputs as separate partial hashes; when the tile is
// redrawn, every partial that differs from the tile's previous draw counts as a
// reason (one redraw can have several). Counters are cumulative since start:
// read twice and subtract. Exposed through IPC viewport.frame_timings
// (shadow_dirty_reasons).

#include <array>
#include <type_traits>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace RayFusion {

struct ShadowDirtyReasonCounts {
    std::uint64_t dirtyViews = 0;     // redrawn tiles
    std::uint64_t fresh = 0;          // tile had nothing / atlas reset
    std::uint64_t viewMatrix = 0;     // light view-projection changed
    std::uint64_t base = 0;           // materials / descriptor set / geometry generation / tile layout
    std::uint64_t casterSet = 0;      // a different set of casters passed the culls
    std::uint64_t casterContent = 0;  // a caster's content hash changed (transform, pose, buffers)
    std::uint64_t cameraDependent = 0; // camera frustum revision / camera position (camera-culled casters)
    std::uint64_t scatterCull = 0;    // camera-culled scatter slots / triangle target
    std::uint64_t spheres = 0;        // RayFusion sphere version / count
    std::uint64_t none = 0;           // no partial changed (hash collision or cache disabled)
};

// Indexed by the physical near/middle/far profile, even in a reduced atlas.
struct ShadowCascadeCounts {
    std::uint64_t views = 0;
    std::uint64_t cached = 0;
    std::uint64_t deferred = 0;
    std::uint64_t full = 0;
    std::uint64_t stores = 0;
    std::uint64_t restores = 0;
    std::uint64_t static_draws = 0;
    std::uint64_t dynamic_draws = 0;
    std::uint64_t changed_skin = 0;
    std::uint64_t changed_scatter = 0;
    std::uint64_t changed_other = 0;
    std::uint64_t copy_bytes = 0;
    // Triangles submitted into this cascade's tile (camera-culled indirect
    // draws count one instance each: the GPU-side count is not read back).
    std::uint64_t triangles = 0;
    // Casters left out of a drawn tile because even their largest instance
    // covers fewer than ShadowCascadeTuning::small_caster_texels texels.
    std::uint64_t skipped_small_casters = 0;
    std::uint64_t skipped_small_instances = 0;
    // Frames whose light-space center moved (a stable cascade keeps its
    // center while the camera stays within recenter_fraction of it).
    std::uint64_t recentered = 0;
};

// Sun cascade cost knobs (viewport.shadow_cascades / set_shadow_cascades,
// panel Viewport > Quality, RTP keys shadow_cascade_*). Engine-wide; not part
// of the quality presets.
struct ShadowCascadeTuning {
    // A caster whose largest instance diagonal is below this many texels of a
    // cascade is not drawn into it. The nearest drawn cascade is exempt.
    // 0 disables.
    float small_caster_texels = 2.0f;
    // Cascades after the nearest one may keep a tile whose view matrix,
    // material base and caster set are unchanged for up to N frames (middle
    // N, far 2N) although caster content (wind sway, moving objects) changed.
    // 1 = every cascade redraws on every content change.
    int far_update_interval = 2;
    // Middle/far cascades keep their light-space center while the desired
    // center stays within this fraction of the cascade radius (and the camera
    // stays inside the tile), so walking or turning does not change the view
    // matrix every frame. 0 = re-center (texel-snapped) every frame.
    float recenter_fraction = 0.1f;
    // How far ahead of a perspective camera the sun cascades reach (m). The
    // cascades used to be sized from the orbit distance (camera to look-at),
    // which is ~1 m for a first-person camera: the far cascade ended ~30 m
    // ahead and half of it lay behind the player. Larger = farther shadows,
    // coarser middle/far texels and more casters per far tile.
    float sun_shadow_distance_m = 80.0f;
};
ShadowCascadeTuning shadowCascadeTuning();
// Clamps: small_caster_texels 0..64, far_update_interval 1..8,
// recenter_fraction 0..0.25, sun_shadow_distance_m 20..500. Returns the
// stored (clamped) value.
ShadowCascadeTuning setShadowCascadeTuning(const ShadowCascadeTuning& tuning);

struct ShadowDirtyReasonStats {
    std::array<ShadowCascadeCounts, 3> cascades{};
    std::uint64_t frames = 0;
    ShadowDirtyReasonCounts all;
    ShadowDirtyReasonCounts directional;
    // Base partial split, counted per frame in which it changed.
    std::uint64_t materialsHashChanges = 0;
    std::uint64_t geometryGenerationChanges = 0;
    std::uint64_t descSetChanges = 0;
    // Casters whose content hash changed between two frames while they were in
    // a redrawn view, by raster mesh key (top entries, cumulative).
    std::vector<std::pair<std::string, std::uint64_t>> changedCasters;
    // Per local light (GPU light index = shadow_lights[].light_index): the
    // casters whose policy-aware content changed in a view of that light that
    // was redrawn (top entries, cumulative). Read twice and subtract.
    struct LightInvalidation {
        std::uint32_t lightIndex = 0;
        std::vector<std::pair<std::string, std::uint64_t>> casters;
    };
    std::vector<LightInvalidation> invalidatedBy;
    // Per local light (GPU light index): scatter instances in its faces'
    // per-instance subsets, as of the last frame they were evaluated (not
    // cumulative). Lights absent here draw no per-instance scatter.
    std::vector<std::pair<std::uint32_t, std::uint64_t>> scatterInstancesByLight;
};

inline std::uint64_t shadowLightScatterInstances(const ShadowDirtyReasonStats& stats,
                                                 std::uint32_t lightIndex) {
    for (const auto& [index, count] : stats.scatterInstancesByLight)
        if (index == lightIndex) return count;
    return 0;
}

ShadowDirtyReasonStats shadowDirtyReasons();

// One wire format for the IPC and Python frame_timings dictionaries.
template<class List, class Dict>
List shadowCascadeRows(const ShadowDirtyReasonStats& stats) {
    List rows;
    for (const auto& c : stats.cascades) {
        Dict row;
        row["views"] = c.views;
        row["cached"] = c.cached;
        row["deferred"] = c.deferred;
        row["full"] = c.full;
        row["stores"] = c.stores;
        row["restores"] = c.restores;
        row["static_draws"] = c.static_draws;
        row["dynamic_draws"] = c.dynamic_draws;
        row["changed_skin"] = c.changed_skin;
        row["changed_scatter"] = c.changed_scatter;
        row["changed_other"] = c.changed_other;
        row["copy_bytes"] = c.copy_bytes;
        row["triangles"] = c.triangles;
        row["skipped_small_casters"] = c.skipped_small_casters;
        row["skipped_small_instances"] = c.skipped_small_instances;
        row["recentered"] = c.recentered;
        if constexpr (std::is_same_v<List, Dict>) {
            rows.push_back(row);
        } else {
            rows.append(row);
        }
    }
    return rows;
}

} // namespace RayFusion
