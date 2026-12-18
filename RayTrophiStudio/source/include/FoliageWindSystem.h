#pragma once

#include "Vec3.h"
#include "InstanceGroup.h"

namespace Backend {
class IBackend;
}

struct SceneData;

struct FoliageWindUpdateStats {
    bool any_cpu_update = false;
    bool gpu_deform_applied = false;
    bool used_cpu_fallback = false;
    int enabled_group_count = 0;
    // Wind LOD accounting for this tick (CPU path), in plants.
    int plants_animated = 0;  // wind evaluated (full or fading)
    int plants_skipped = 0;   // beyond the LOD gate and already at rest: no work
    int plants_written = 0;   // transform actually changed (shadow/BLAS-visible)
};

class FoliageWindSystem {
public:
    static FoliageWindUpdateStats update(SceneData& scene, float time, Backend::IBackend* backend);
    // The settings the animation actually runs with: authored values, or --
    // with inherit_atmosphere -- the climate's wind applied to them (see
    // InstanceGroup::WindSettings). The panel and scatter.get_wind report
    // this, never the raw fields, when a group inherits.
    static InstanceGroup::WindSettings effectiveSettings(const InstanceGroup::WindSettings& authored);

    // GPU compute wind (Faz 2C): applies sway shear inside raster_cull.comp so
    // CPU per-instance matrix rewrites and PCIe uploads drop to zero.
    static void setRasterGpuWindEnabled(bool enabled);
    static bool isRasterGpuWindEnabled();
    static void setHierarchicalWindMinHeight(float minHeightMeters);
    static float hierarchicalWindMinHeight();
    static float currentWindTime();
};
