/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          Api/RtApiAtmosphere.cpp
* License:       MIT
* =========================================================================
*
* Atmosphere -> simulation coupling surface (docs/dev/ATMOSPHERE_SYSTEM.md
* Faz 2). Each consumer keeps its own value plus an `inherit_atmosphere`
* gate; what these functions report is always the EFFECTIVE value and where
* it came from ("atmosphere" | "local"), because a surface that only echoed
* the authored field would be blind to exactly the divergence the gate
* creates (CLAUDE.md: the panel-lies class).
*/

#include "RtApiInternal.h"
#include "Renderer.h"

#include <cmath>
#include <string>

#include "Atmosphere/AtmosphereClimate.h"
#include "FoliageWindSystem.h"
#include "Vegetation/PlantWind.h"
#include "Vegetation/VegetationScene.h"
#include "TriangleMesh.h"
#include "InstanceGroup.h"
#include "InstanceManager.h"
#include "ProjectManager.h"
#include "WaterSystem.h"
#include "Api/RtApiScatter.h"
#include "Backend/IBackend.h"
#include "Api/RtApiRender.h"
#include "globals.h"

namespace rtapi {

namespace {
struct WindTarget {
    PlantWind::Mesh mesh;
    PlantWind::Profile profile;
    InstanceGroup* scatter = nullptr;

    explicit WindTarget(const std::string& key) {
        if (key.starts_with("plant:")) {
#ifdef RT_PLAYER
            // The Player loads baked profiles without the Studio recipe editor.
            for (const auto& object : g_ctx->scene.world.objects) {
                auto plant = std::dynamic_pointer_cast<TriangleMesh>(object);
                const auto saved = plant ? PlantWind::lookup(plant) : nullptr;
                if (saved && saved->name == key) {
                    mesh = plant;
                    break;
                }
            }
#else
            mesh = Vegetation::windTarget(*g_ctx, key);
#endif
        }
        if (mesh) {
            profile = PlantWind::lookup(mesh);
            if (!profile) {
                static const auto initial = [] {
                    auto group = std::make_shared<InstanceGroup>();
                    group->wind_settings = PlantWind::defaults();
                    return group;
                }();
                profile = initial;
            }
        } else {
            scatter = findScatterGroupHelper(key);
        }
    }

    const InstanceGroup* get() const {
        return profile ? profile.get() : scatter;
    }
};

class ChangePlantWind final : public SceneCommand {
    PlantWind::Mesh mesh;
    std::string key;
    PlantWind::Settings alternate;

public:
    ChangePlantWind(PlantWind::Mesh target, std::string id, PlantWind::Settings next)
        : mesh(std::move(target)), key(std::move(id)), alternate(next) {}

    void execute(UIContext& ctx) override {
        const auto prior = PlantWind::lookup(mesh);
        const auto before = prior ? prior->wind_settings : PlantWind::defaults();
        PlantWind::publish(mesh, key, alternate);
        if (before.enabled != alternate.enabled) {
            g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
            g_viewport_raster_rebuild_pending = true;
        }
        alternate = before;
        ProjectManager::getInstance().markModified();
        ctx.start_render = true;
        resetAccumulation();
    }

    void undo(UIContext& ctx) override { execute(ctx); }
    Type getType() const override { return Type::Generic; }
    bool handlesUiCacheSync() const override { return true; }
    std::string getDescription() const override { return "Edit plant wind"; }
};
} // namespace

Result getScatterWind(const std::string& group_id_or_name, ScatterWindInfo& out) {
    if (!g_ctx) return notBound();
    const WindTarget target(group_id_or_name);
    const auto* group = target.get();
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    const auto& w = group->wind_settings;
    out = ScatterWindInfo{};
    out.enabled = w.enabled;
    out.inherit_atmosphere = w.inherit_atmosphere;
    out.wind_source = w.inherit_atmosphere ? "atmosphere" : "local";
    out.speed = w.speed;
    out.strength = w.strength;
    out.turbulence = w.turbulence;
    out.wave_size = w.wave_size;
    out.direction = w.direction;
    out.reference_wind_mps = InstanceGroup::kFoliageReferenceWindMps;

    const InstanceGroup::WindSettings eff = FoliageWindSystem::effectiveSettings(w);
    out.effective_speed = eff.speed;
    out.effective_strength = eff.strength;
    out.effective_direction = eff.direction;
    out.lod_distance = w.lod_distance;
    out.lod_fade = w.lod_fade;
    out.lod_min_screen_size = w.lod_min_screen_size;
    out.trunk_bend = w.trunk_bend;
    out.branch_bend = w.branch_bend;
    out.leaf_flutter = w.leaf_flutter;
    out.sway_frequency = w.sway_frequency;
    out.local_shadow_invalidation = LocalShadowInvalidation::name(group->localShadowInvalidation());
    out.local_shadow_invalidation_source =
        w.local_shadow_invalidation != 0 ? "authored" : "default";
    return Result::success();
}

Result getScatterWindHierarchy(Backend::FoliageWindStats& out) {
    if (!g_ctx) return notBound();
    out = g_ctx->backend_ptr ? g_ctx->backend_ptr->foliageWindStats() : Backend::FoliageWindStats{};
    return Result::success();
}

Result probeScatterWind(const std::string& group_id_or_name, int instance, int plant_first,
                        int count, ScatterWindProbeResult& out) {
    if (!g_ctx) return notBound();
    out = ScatterWindProbeResult{};
    if (!g_ctx->backend_ptr) return Result::fail("no render backend");
    if (count < 0 || count > 64) return Result::fail("count must be in [0, 64]");
    if (count > 0) {
        uint32_t first = 0;
        if (!group_id_or_name.empty()) {
            const WindTarget target(group_id_or_name);
            const auto* group = target.get();
            if (!group) return Result::fail("scatter group not found: " + group_id_or_name);
            if (instance < 0) return Result::fail("instance must be >= 0");
            if (!g_ctx->backend_ptr->foliageWindPlant(group->id, static_cast<uint32_t>(instance), first))
                return Result::fail("instance " + std::to_string(instance) +
                                    " is not a hierarchical wind plant (grass-height, culled from the "
                                    "tables, wind off, or not the Vulkan raster viewport)");
        } else {
            if (plant_first < 0) return Result::fail("give group+instance or plant_first");
            first = static_cast<uint32_t>(plant_first);
        }
        g_ctx->backend_ptr->setFoliageWindProbe(first, static_cast<uint32_t>(count));
        out.armed = true;
        out.armed_first = first;
        out.armed_count = static_cast<uint32_t>(count);
    }
    g_ctx->backend_ptr->readFoliageWindProbe(out.samples);
    return Result::success();
}

Result setScatterWind(const std::string& group_id_or_name, const ScatterWindPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    const WindTarget target(group_id_or_name);
    auto* group = target.scatter;
    if (!target.get()) {
        return Result::fail("Plant or scatter group not found: " + group_id_or_name);
    }
    if (target.mesh && (!g_history || patch.local_shadow_invalidation || patch.lod_distance ||
                        patch.lod_fade || patch.lod_min_screen_size)) {
        return Result::fail("Direct wind requires scene history and excludes scatter LOD and shadow overrides.");
    }

    // Validate everything first: a rejected call leaves the group untouched.
    const auto nonNegative = [](const std::optional<float>& v) {
        return !v || (std::isfinite(*v) && *v >= 0.0f);
    };
    if (!nonNegative(patch.speed)) return Result::fail("speed must be finite and >= 0");
    if (!nonNegative(patch.strength)) return Result::fail("strength must be finite and >= 0");
    if (!nonNegative(patch.turbulence)) return Result::fail("turbulence must be finite and >= 0");
    if (patch.wave_size && !(std::isfinite(*patch.wave_size) && *patch.wave_size >= 0.1f))
        return Result::fail("wave_size must be >= 0.1");
    if (!nonNegative(patch.lod_distance)) return Result::fail("lod_distance must be finite and >= 0 (0 = off)");
    if (!nonNegative(patch.lod_fade)) return Result::fail("lod_fade must be finite and >= 0");
    if (patch.lod_min_screen_size &&
        !(std::isfinite(*patch.lod_min_screen_size) && *patch.lod_min_screen_size >= 0.0f &&
          *patch.lod_min_screen_size <= 1.0f))
        return Result::fail("lod_min_screen_size must be in [0, 1] (0 = off)");
    const auto inRange = [](const std::optional<float>& v, float lo, float hi) {
        return !v || (std::isfinite(*v) && *v >= lo && *v <= hi);
    };
    if (!inRange(patch.trunk_bend, 0.0f, 5.0f)) return Result::fail("trunk_bend must be in [0, 5]");
    if (!inRange(patch.branch_bend, 0.0f, 5.0f)) return Result::fail("branch_bend must be in [0, 5]");
    if (!inRange(patch.leaf_flutter, 0.0f, 5.0f)) return Result::fail("leaf_flutter must be in [0, 5]");
    if (!inRange(patch.sway_frequency, 0.1f, 5.0f)) return Result::fail("sway_frequency must be in [0.1, 5]");
    LocalShadowInvalidation::Mode shadowInvalidation = LocalShadowInvalidation::Mode::Unset;
    if (patch.local_shadow_invalidation &&
        !LocalShadowInvalidation::parse(*patch.local_shadow_invalidation, shadowInvalidation))
        return Result::fail("local_shadow_invalidation must be \"auto\", \"rigid\" or \"static\"");
    Vec3 direction;
    if (patch.direction) {
        const Vec3 d = *patch.direction;
        const float h = std::sqrt(d.x * d.x + d.z * d.z);
        if (!std::isfinite(h) || !(h > 1e-6f)) {
            return Result::fail("direction needs a finite horizontal (x/z) component");
        }
        direction = Vec3(d.x / h, 0.0f, d.z / h);
    }

    if (target.mesh && (!inRange(patch.speed, 0, 5) || !inRange(patch.strength, 0, 1) ||
                        !inRange(patch.turbulence, 0, 5) || !inRange(patch.wave_size, 0.1f, 10000))) {
        return Result::fail("Plant speed/turbulence 0–5, strength 0–1, wave size 0.1–10000.");
    }
    auto w = target.get()->wind_settings;
    const bool was_enabled = w.enabled;
    if (patch.enabled) w.enabled = *patch.enabled;
    if (patch.inherit_atmosphere) w.inherit_atmosphere = *patch.inherit_atmosphere;
    if (patch.speed) w.speed = *patch.speed;
    if (patch.strength) w.strength = *patch.strength;
    if (patch.turbulence) w.turbulence = *patch.turbulence;
    if (patch.wave_size) w.wave_size = *patch.wave_size;
    if (patch.direction) w.direction = direction;
    if (patch.lod_distance) w.lod_distance = *patch.lod_distance;
    if (patch.lod_fade) w.lod_fade = *patch.lod_fade;
    if (patch.lod_min_screen_size) w.lod_min_screen_size = *patch.lod_min_screen_size;
    if (patch.trunk_bend) w.trunk_bend = *patch.trunk_bend;
    if (patch.branch_bend) w.branch_bend = *patch.branch_bend;
    if (patch.leaf_flutter) w.leaf_flutter = *patch.leaf_flutter;
    if (patch.sway_frequency) w.sway_frequency = *patch.sway_frequency;
    if (patch.local_shadow_invalidation)
        w.local_shadow_invalidation = static_cast<std::uint8_t>(shadowInvalidation);

    if (target.mesh) {
        g_history->executeAndRecord(*g_ctx, std::make_unique<ChangePlantWind>(
            target.mesh, group_id_or_name, w));
        return Result::success();
    }
    group->wind_settings = w;

    // Wind skeletons are baked with raster geometry. A linked plant remains
    // foliage even with wind off, so the LOD signature alone cannot detect
    // the transition. Continuous strength/direction edits only update uniforms.
    if (was_enabled != w.enabled) {
        if (!w.enabled && !group->initial_instances.empty() &&
            group->initial_instances.size() == group->instances.size()) {
            group->instances = group->initial_instances;
        }
        group->gpu_dirty = true;
        g_optix_rebuild_pending = true;
        if (!group->transient && !group->instances.empty()) {
            g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
            g_viewport_raster_rebuild_pending = true;
        }
    }
    ProjectManager::getInstance().markModified();
    resetAccumulation();
    return Result::success();
}

namespace {

constexpr float kPi = 3.14159265358979f;

WaterSurface* findWaterSurface(const std::string& key) {
    auto& wm = WaterManager::getInstance();
    if (key.empty()) return nullptr;
    try {
        size_t idx = 0;
        const int id = std::stoi(key, &idx);
        if (idx == key.size()) {
            if (WaterSurface* s = wm.getWaterSurface(id)) return s;
        }
    } catch (...) {}
    for (auto& s : wm.getWaterSurfaces()) {
        if (s.name == key) return &s;
    }
    return wm.getWaterSurfaceByNodeName(key);
}

const char* waterTypeName(WaterSurface::Type t) {
    switch (t) {
        case WaterSurface::Type::Plane:  return "plane";
        case WaterSurface::Type::River:  return "river";
        case WaterSurface::Type::Custom: return "custom";
        case WaterSurface::Type::Lake:   return "lake";
    }
    return "plane";
}

} // namespace

Result getWaterWind(const std::string& surface, WaterWindInfo& out) {
    if (!g_ctx) return notBound();
    WaterSurface* s = findWaterSurface(surface);
    if (!s) return Result::fail("water surface not found: " + surface);
    const auto& p = s->params;
    out = WaterWindInfo{};
    out.surface = s->name;
    out.type = waterTypeName(s->type);
    out.inherit_atmosphere = p.inherit_atmosphere;
    out.wind_source = p.inherit_atmosphere ? "atmosphere" : "local";
    out.speed_mps = p.fft_wind_speed;
    out.direction_degrees = p.fft_wind_direction * 180.0f / kPi;
    out.effective_speed_mps = p.effectiveWindSpeed();
    out.effective_direction_degrees = p.effectiveWindDirection() * 180.0f / kPi;
    return Result::success();
}

Result setWaterWind(const std::string& surface, const WaterWindPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    WaterSurface* s = findWaterSurface(surface);
    if (!s) return Result::fail("water surface not found: " + surface);
    if (patch.speed_mps && !(std::isfinite(*patch.speed_mps) && *patch.speed_mps >= 0.0f))
        return Result::fail("speed_mps must be finite and >= 0");
    if (patch.direction_degrees && !std::isfinite(*patch.direction_degrees))
        return Result::fail("direction_degrees must be finite");
    if (patch.inherit_atmosphere && *patch.inherit_atmosphere &&
        s->type == WaterSurface::Type::River)
        return Result::fail("a river has no wind: its flow is authored, not inherited");

    auto& p = s->params;
    if (patch.inherit_atmosphere) p.inherit_atmosphere = *patch.inherit_atmosphere;
    if (patch.speed_mps) p.fft_wind_speed = *patch.speed_mps;
    if (patch.direction_degrees) p.fft_wind_direction = *patch.direction_degrees * kPi / 180.0f;
    // Same resync the water panel does after an edit: the wind lives in the GPU
    // material, and nothing else would push it.
    WaterManager::getInstance().syncSurfaceMaterial(s);
    g_materials_dirty = true;
    g_ctx->renderer.updateBackendMaterial(g_ctx->scene, s->material_id);
    ProjectManager::getInstance().markModified();
    resetAccumulation();
    return Result::success();
}

} // namespace rtapi
