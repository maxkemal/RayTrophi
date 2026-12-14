#include "Core/SkinnedImpactPoint.h"
#include "Core/ContactPoseScope.h"
#include "Paint/SurfaceImpactPaint.h"
#include "Paint/ImpactPaintPool.h"
#include "WetImpactUv.h"

#include "Core/RuntimePerfToggles.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "HittableInstance.h"
#include "InstanceManager.h"
#include "MaterialManager.h"
#include "Paint/WetPaintGpu.h"
#include "PerfProfile.h"
#include "PrincipledBSDF.h"
#include "RigidBodySystem.h"
#include "Transform.h"
#include "Texture.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"
#ifndef RT_PLAYER
#include "Core/StudioPlayPaint.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace Paint {
namespace {

using json = nlohmann::json;
constexpr const char* kModule = "surface_paint";
constexpr std::size_t kBaseSurfaces = 24;
constexpr std::size_t kMaxSurfaces = 40;
constexpr std::array<const char*, 6> kProfileNames{
    "legacy", "painted_steel", "rubber", "concrete", "wood", "scorched_steel"
};

struct Target {
    std::string object;
    int material_id;
    int resolution;
    ImpactPaintProfile profile = ImpactPaintProfile::Legacy;
    bool wet = false;
    uint32_t material_flags = 0;
};

std::vector<Target>& targets() {
    static std::vector<Target> authored;
    return authored;
}

bool usesSlot(const TriangleMesh& mesh, int slot) {
    if (!mesh.geometry) {
        return false;
    }
    const auto& geometry = *mesh.geometry;
    const auto* material = geometry.get_attribute_data<uint16_t>("materialID");
    if (!material) {
        return slot == 0;
    }
    for (std::size_t i = 0; i < geometry.indices.size(); i += 3) {
        auto vertex = geometry.indices[i];
        if (vertex < geometry.get_vertex_count() && material[vertex] == slot) {
            return true;
        }
    }
    return false;
}

TriangleMesh* resolveSurface(const SceneData& scene, const Target& target,
                             std::string& error) {
    TriangleMesh* result = nullptr;
    for (const auto& item : scene.world.objects) {
        if (const auto* instance = dynamic_cast<const HittableInstance*>(item.get())) {
            const auto* prototype = dynamic_cast<const TriangleMesh*>(instance->mesh.get());
            if (instance->node_name == target.object || (prototype && usesSlot(*prototype, target.material_id))) {
                error = "impact_paint_requires_private_flat_mesh";
                return nullptr;
            }
        }
        auto* mesh = dynamic_cast<TriangleMesh*>(item.get());
        if (!mesh || !usesSlot(*mesh, target.material_id)) {
            continue;
        }
        if (mesh->nodeName != target.object) {
            error = "impact_paint_requires_private_material: " + mesh->nodeName;
            return nullptr;
        }
        if (!mesh->transform || result) {
            error = "impact_paint_requires_one_private_mesh";
            return nullptr;
        }
        result = mesh;
    }
    if (!result) {
        error = "impact_paint_surface_missing: " + target.object;
        return nullptr;
    }
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.source_node_name == target.object) {
            error = "impact_paint_requires_private_flat_mesh";
            return nullptr;
        }
        for (const auto& source : group.sources) {
            if (source.name == target.object ||
                std::any_of(source.flat_meshes.begin(), source.flat_meshes.end(),
                            [&](const auto& mesh) {
                                return mesh && usesSlot(*mesh, target.material_id);
                            })) {
                error = "impact_paint_requires_private_flat_mesh";
                return nullptr;
            }
        }
    }
    return result;
}

float uvCross(const Vec2& a, const Vec2& b) {
    return a.u * b.v - a.v * b.u;
}

bool validateUv(const TriangleMesh& mesh, int material_id, int resolution,
                bool sharedCharts, std::string& error) {
    const auto* material = dynamic_cast<const PrincipledBSDF*>(
        MaterialManager::getInstance().getMaterial(static_cast<uint16_t>(material_id)));
    const auto& geometry = *mesh.geometry;
    const auto* uv = geometry.get_uvs();
    const auto* slots = geometry.get_attribute_data<uint16_t>("materialID");
    const auto count = geometry.get_positions_orig_count();
    if (!material || material->selected_uv_set != 0 || !uv || !geometry.get_positions_orig() ||
        geometry.get_core_attribute_count(DNA::Attr::UV) != count) {
        error = "impact_paint_requires_smart_uv0";
        return false;
    }
    std::vector<uint8_t> occupied(static_cast<std::size_t>(resolution) * resolution, 0);
    const float pixels = static_cast<float>(resolution - 1);
    for (std::size_t i = 0; i + 2 < geometry.indices.size(); i += 3) {
        const auto* indices = &geometry.indices[i];
        if (indices[0] >= count || indices[1] >= count || indices[2] >= count) {
            error = "impact_paint_invalid_geometry";
            return false;
        }
        if ((slots ? slots[indices[0]] : 0) != material_id) {
            continue;
        }
        std::array<Vec2, 3> chart{uv[indices[0]], uv[indices[1]], uv[indices[2]]};
        if (sharedCharts) {
            WetImpactUv::moveToPage(chart);
        }
        for (const auto& p : chart) {
            if (!std::isfinite(p.u) || !std::isfinite(p.v) ||
                p.u < -1.e-5f || p.u > 1.f + 1.e-5f || p.v < -1.e-5f || p.v > 1.f + 1.e-5f) {
                error = "impact_paint_uv_outside_atlas: use Smart UV";
                return false;
            }
        }
        if (sharedCharts) {
            // The atlas bake skips collapsed faces and rejects an empty page.
            continue;
        }
        const Vec2 origin = uv[indices[0]];
        const Vec2 end_a = uv[indices[1]];
        const Vec2 end_b = uv[indices[2]];
        const Vec2 a = end_a - origin;
        const Vec2 b = end_b - origin;
        const float area = uvCross(a, b);
        if (std::abs(area) < 1.e-10f) {
            error = "impact_paint_degenerate_uv: use Smart UV";
            return false;
        }
        const auto pixel = [&](float coordinate) {
            return std::clamp(static_cast<int>(coordinate * pixels), 0, resolution - 1);
        };
        const int x0 = pixel(std::min({origin.u, end_a.u, end_b.u}));
        const int x1 = pixel(std::max({origin.u, end_a.u, end_b.u}));
        const int y0 = pixel(std::min({origin.v, end_a.v, end_b.v}));
        const int y1 = pixel(std::max({origin.v, end_a.v, end_b.v}));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const Vec2 delta = Vec2(x / pixels, y / pixels) - origin;
                const float u = uvCross(delta, b) / area;
                const float v = uvCross(a, delta) / area;
                constexpr float edge = 1.e-4f;
                if (u <= edge || v <= edge || u + v >= 1.f - edge) {
                    continue;
                }
                auto& cell = occupied[static_cast<std::size_t>(y) * resolution + x];
                if (cell) {
                    error = "impact_paint_overlapping_uv: use Smart UV";
                    return false;
                }
                cell = 1;
            }
        }
    }
    return true;
}

bool insertTarget(SceneData& scene, const json& config, std::string& error) {
    if (!Game::jsonOnlyKeys(config, {"object", "material_id", "resolution", "profile"}, error)) {
        return false;
    }
    if (!config.contains("object") || !config["object"].is_string() ||
        config["object"].get_ref<const std::string&>().empty() ||
        !config.contains("material_id") || !config["material_id"].is_number_integer() ||
        !Game::jsonScalar(config["material_id"], 0, 65535) ||
        (config.contains("resolution") && (!config["resolution"].is_number_integer() ||
         !Game::jsonScalar(config["resolution"], 32, 1024)))) {
        error = "impact_paint_invalid_surface";
        return false;
    }
    if (config.contains("profile") && !config["profile"].is_string()) {
        error = "impact_paint_invalid_profile";
        return false;
    }
    const std::string profile = config.value("profile", std::string("legacy"));
    const bool wet = profile == "wet";
    const auto profile_name = std::find(kProfileNames.begin(), kProfileNames.end(),
                                        wet ? std::string("legacy") : profile);
    if (profile_name == kProfileNames.end()) {
        error = "impact_paint_invalid_profile";
        return false;
    }
    Target target{config["object"], config["material_id"], config.value("resolution", 256),
                        static_cast<ImpactPaintProfile>(profile_name - kProfileNames.begin()), wet};
    const TriangleMesh* mesh = resolveSurface(scene, target, error);
    if (!mesh || !validateUv(*mesh, target.material_id, target.resolution,
                             target.wet && mesh->hasSkinWeights(), error)) {
        return false;
    }
    const auto found = std::find_if(targets().begin(), targets().end(), [&](const auto& row) {
        return row.object == target.object && row.material_id == target.material_id;
    });
    auto& paint = wetPaintGpu();
    if (found != targets().end()) {
        if (found->resolution != target.resolution || found->profile != target.profile ||
            found->wet != target.wet) {
            error = "impact_paint_surface_already_prepared";
            return false;
        }
        if (paint.hasImpactSurface(target.object, target.material_id)) {
            return true;
        }
    }
    const std::size_t poolCap = (std::max)(
        kMaxSurfaces, static_cast<std::size_t>(Paint::ImpactPaintPool::instance().capacity()));
    // Eviction invalidates the old end iterator. Existing rows never evict.
    const bool inserting = found == targets().end();
    if (inserting && targets().size() >= poolCap) {
        std::string victimObj;
        int victimMat = 0;
        if (!Paint::ImpactPaintPool::instance().pickEvictionVictim(victimObj, victimMat)) {
            error = "impact_paint_surface_limit";
            return false;
        }
        paint.removeSurface(victimObj, victimMat, &scene);
        targets().erase(
            std::remove_if(targets().begin(), targets().end(), [&](const Target& row) {
                return row.object == victimObj && row.material_id == victimMat;
            }),
            targets().end());
        Paint::ImpactPaintPool::instance().removeSlot(victimObj, victimMat);
        Paint::ImpactPaintPool::instance().noteRecycled();
    }
#ifndef RT_PLAYER
    AppRuntime::bindStudioGamePaintDevice(scene);
#endif
    if (!paint.addSurface(scene, target.object, target.material_id, target.resolution, error, true)) {
        return false;
    }
    WetPaintSurfaceSettings settings;
    settings.wetness = settings.runoff = settings.diffusion = settings.absorption = 0.f;
    settings.lifetime_seconds = 0.05f;
    settings.impact_profile = target.profile;
    if (target.wet) {
        settings.wetness = 0.96f;
        settings.runoff = 0.82f;
        settings.diffusion = 0.045f;
        settings.absorption = 0.08f;
        settings.drip_head = 1.15f;
        settings.lifetime_seconds = 4.5f;
        settings.paint_load = 1.f;
        settings.roughness_channel = true;
        settings.dry_roughness = 0.68f;
    } else if (target.profile != ImpactPaintProfile::Legacy) {
        constexpr std::array<float, 6> roughness{0.3f, 0.44f, 0.84f, 0.92f, 0.72f, 0.88f};
        settings.dry_roughness = roughness[static_cast<std::size_t>(target.profile)];
        const auto* material = dynamic_cast<const PrincipledBSDF*>(
            MaterialManager::getInstance().getMaterial(static_cast<uint16_t>(target.material_id)));
        const auto authored = [](const auto& texture) {
            return texture && texture->is_loaded() && texture->name.rfind("generated/", 0) != 0;
        };
        // A transparent impact page owns only pigment and coverage. The renderer
        // samples the original PBR maps at the base UV, including identity atlases.
        if (material && material->paintBaseTexture &&
            (authored(material->normalProperty.texture) ||
             authored(material->roughnessProperty.texture))) {
            target.material_flags = static_cast<uint32_t>(target.profile) << 27;
        } else {
            settings.roughness_channel = true;
            settings.height_normal_channel = true;
            settings.normal_strength = 0.85f;
        }
    }
    paint.setSurfaceSettings(target.object, target.material_id, settings);
    if (inserting) {
        targets().push_back(target);
    } else {
        *found = target;
    }
    Paint::ImpactPaintPool::instance().registerSlot(
        target.object, target.material_id, target.resolution,
        settings.roughness_channel || settings.height_normal_channel, false);
    // An impact mark lives in a GPU atlas. Keep the Vulkan simulation context
    // resident even between transient particle bursts that would retire it.
    scene.keep_surface_paint_compute = true;
    g_materials_dirty = true;
    return true;
}

bool validStamp(const json& config, bool rule, std::string& error) {
    if (!Game::jsonOnlyKeys(config, rule
            ? std::initializer_list<std::string_view>{"type", "object", "material_id",
                                                     "radius", "amount", "color", "projection_depth"}
            : std::initializer_list<std::string_view>{"object", "material_id", "position",
                                                     "normal", "radius", "amount", "color",
                                                     "projection_depth"}, error)) {
        return false;
    }
    if (!config.contains("object") || !config["object"].is_string() ||
        config["object"].get_ref<const std::string&>().empty() ||
        (config.contains("material_id") && (!config["material_id"].is_number_integer() ||
         !Game::jsonScalar(config["material_id"], 0, 65535))) ||
        (config.contains("radius") && !Game::jsonScalar(config["radius"], 0.001, 1.0)) ||
        (config.contains("projection_depth") &&
         !Game::jsonScalar(config["projection_depth"], 0.0, 2.0)) ||
        (config.contains("amount") && !Game::jsonScalar(config["amount"], 0.0, 1.0)) ||
        (config.contains("color") && !Game::jsonVector(config["color"], 3, 0.0, 1.0)) ||
        (!rule && (!config.contains("position") || !config.contains("normal") ||
         !Game::jsonVector(config["position"], 3, -1.e6, 1.e6) ||
         !Game::jsonVector(config["normal"], 3, -1.0, 1.0)))) {
        error = "impact_paint_invalid_stamp";
        return false;
    }
    return true;
}

Vec3 vec(const json& value) {
    return Vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
}

using SkinnedImpact::impactFrame;
using SkinnedImpact::ImpactProjection;
using SkinnedImpact::projectSkin;

// Mirrored garments reuse texels. Match the first triangle chosen by the
// geometry bake so a contact on either copy can seed the same wet canvas.
void mapWetContact(ImpactProjection& hit) {
    const auto& geometry = *hit.mesh->geometry;
    const auto* uv = geometry.get_uvs();
    const auto* bind = geometry.get_positions_orig();
    const auto* normals = geometry.get_normals_orig();
    const auto* slots = geometry.get_attribute_data<uint16_t>("materialID");
    if (!uv || !bind || geometry.get_core_attribute_count(DNA::Attr::UV) !=
                            geometry.get_positions_orig_count()) {
        return;
    }
    const auto chart = [&](uint32_t a, uint32_t b, uint32_t c) {
        std::array<Vec2, 3> page{uv[a], uv[b], uv[c]};
        WetImpactUv::moveToPage(page);
        return page;
    };
    const auto& ids = hit.vertices;
    const auto src = chart(ids[0], ids[1], ids[2]);
    const Vec2 point = src[0] + (src[1] - src[0]) * hit.weights.u +
                       (src[2] - src[0]) * hit.weights.v;
    for (size_t i = 0; i + 2 < geometry.indices.size(); i += 3) {
        const auto a = geometry.indices[i];
        const auto b = geometry.indices[i + 1];
        const auto c = geometry.indices[i + 2];
        if (a == ids[0] && b == ids[1] && c == ids[2]) {
            return;
        }
        if ((slots ? slots[a] : 0) != hit.slot) {
            continue;
        }
        const auto dst = chart(a, b, c);
        const Vec2 x = dst[1] - dst[0];
        const Vec2 y = dst[2] - dst[0];
        const float area = uvCross(x, y);
        if (std::abs(area) < 1.e-10f) {
            continue;
        }
        const float u = uvCross(point - dst[0], y) / area;
        const float v = uvCross(x, point - dst[0]) / area;
        if (u < -1.e-4f || v < -1.e-4f || u + v > 1.0001f) {
            continue;
        }
        hit.point = bind[a] + (bind[b] - bind[a]) * u + (bind[c] - bind[a]) * v;
        Vec3 normal = (bind[b] - bind[a]).cross(bind[c] - bind[a]);
        if (normals && geometry.get_core_attribute_count(DNA::Attr::N_orig) ==
                           geometry.get_positions_orig_count()) {
            normal = normals[a] + (normals[b] - normals[a]) * u + (normals[c] - normals[a]) * v;
        }
        if (normal.length_squared() > 1.e-16f) {
            hit.normal = normal * (1.f / std::sqrt(normal.length_squared()));
        }
        return;
    }
}

} // namespace

uint32_t impactMaterialFlags(int material_id) {
    for (const auto& target : targets()) {
        if (target.material_id == material_id) {
            return target.material_flags;
        }
    }
    return 0;
}

bool prepareImpactPaint(SceneData& scene, const json& config, std::string& error) {
    return insertTarget(scene, config, error);
}

bool stampImpactPaint(SceneData& scene, const json& config, std::string& error) {
    if (!validStamp(config, false, error)) {
        return false;
    }
    const auto& object = config["object"].get_ref<const std::string&>();
    const int slot = config.value("material_id", -1);
    ImpactProjection hit;
    const float radius = config.value("radius", 0.06f);
    const float depth = config.value("projection_depth", 0.f);
    const Target* target = nullptr;
    const float reach = (std::max)(radius, depth);
    hit.distance2 = reach * reach;
    bool matched = false;
    bool rigid = false;
    for (const auto& row : targets()) {
        if (row.object == object && (slot < 0 || slot == row.material_id)) {
            auto* mesh = resolveSurface(scene, row, error);
            Matrix4x4 world;
            float scale = 1.f;
            if (!mesh || !impactFrame(scene, *mesh, world, scale, error)) {
                return false;
            }
            const bool skinned = mesh->hasSkinWeights();
            if (matched && (rigid || !skinned)) {
                error = "impact_paint_requires_material_id";
                return false;
            }
            matched = true;
            const Vec3 point = world.inverse().transform_point(vec(config["position"]));
            const Vec3 normal = world.transpose().transform_vector(vec(config["normal"]));
            if (!std::isfinite(point.length_squared()) || !std::isfinite(normal.length_squared()) ||
                normal.length_squared() < 1.e-10f) {
                error = "impact_paint_invalid_hit_pose";
                return false;
            }
            if (skinned) {
                AppRuntime::ContactPoseScope::sync(*mesh);
                const Vec3 direction = normal * (1.f / std::sqrt(normal.length_squared()));
                if (!projectSkin(*mesh, row.material_id, point, direction, scale, depth,
                                 world, hit)) {
                    error = "impact_paint_invalid_geometry";
                    return false;
                }
                if (hit.mesh == mesh && hit.slot == row.material_id) {
                    target = &row;
                }
            } else {
                rigid = true;
                target = &row;
                hit.point = point;
                hit.normal = normal.normalize();
                hit.scale = scale;
            }
        }
    }
    if (!target) {
        error = matched ? "impact_paint_pose_miss" : "impact_paint_surface_not_prepared: " + object;
        return false;
    }
    auto& paint = wetPaintGpu();
    if (!paint.hasImpactSurface(object, target->material_id)) {
        error = "impact_paint_surface_not_live: " + object;
        return false;
    }
    if (!AppRuntime::PerfToggles::surfacePaintCompute()) {
        error = "impact_paint_gpu_disabled";
        return false;
    }
    const Vec3 color = config.contains("color") ? vec(config["color"]) : Vec3(0.13f, 0.11f, 0.10f);
    if (target->wet && hit.mesh) {
        mapWetContact(hit);
    }
    WetPaintDab dab;
    for (int axis = 0; axis < 3; ++axis) {
        dab.position[axis] = hit.point[axis];
        dab.normal[axis] = hit.normal[axis];
        dab.color[axis] = color[axis];
    }
    dab.radius = radius / hit.scale;
    dab.amount = config.value("amount", 0.85f);
    dab.facing = true;
    dab.impact_object = object;
    dab.impact_material_id = target->material_id;
    Paint::ImpactPaintPool::instance().touchSlot(object, target->material_id);
    paint.queueDab(dab);
    return true;
}

void registerSurfaceImpactPaint(Game::ModuleRegistry& registry) {
    std::string error;
    if (!registry.registerAction({
        "paint.impact", kModule,
        [](json& action, std::string& error) { return validStamp(action, true, error); },
        [](Game::ActionContext& context, std::string& error) {
            json data = context.command.action;
            data.erase("type");
            const auto& event = context.command.event;
            if (data["object"] == "$target") {
                data["object"] = event.target;
            }
            data["position"] = {event.position[0], event.position[1], event.position[2]};
            data["normal"] = {event.normal[0], event.normal[1], event.normal[2]};
            return stampImpactPaint(context.scene, data, error);
        }}, error)) {
        SCENE_LOG_ERROR("[SurfacePaint] " + error);
    }
    Game::ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Surface impact paint";
    hooks.description = "Mesh-local GPU paint marks on independently authored material slots";
    hooks.optional = false;
    hooks.design_save = [](const std::string&, const std::string&) -> json {
        if (targets().empty()) {
            return nullptr;
        }
        json rows = json::array();
        for (const auto& row : targets()) {
            json serialized{{"object", row.object}, {"material_id", row.material_id},
                            {"resolution", row.resolution}};
            if (row.wet) {
                serialized["profile"] = "wet";
            } else if (row.profile != ImpactPaintProfile::Legacy) {
                serialized["profile"] = kProfileNames[static_cast<std::size_t>(row.profile)];
            }
            rows.push_back(std::move(serialized));
        }
        // Older Players reject the entire list above 24. Preserve the original
        // surfaces there and keep extra canvases in an optional extension.
        json section;
        if (rows.size() > kBaseSurfaces) {
            auto firstExtra = rows.begin() + kBaseSurfaces;
            section["additional_surfaces"] = json(firstExtra, rows.end());
            rows.erase(firstExtra, rows.end());
        }
        section["surfaces"] = std::move(rows);
        return {{"impact_paint", std::move(section)}};
    };
    hooks.design_reset = [](bool project_replaced) {
        if (project_replaced) {
            targets().clear();
            Paint::ImpactPaintPool::instance().clear();
        }
    };
    hooks.before_project_open = [] {
        wetPaintGpu().clear();
        Paint::ImpactPaintPool::instance().clear();
    };
    hooks.design_apply = [](SceneData& scene, const json& design, const auto& note) {
        if (!design.contains("impact_paint")) {
            return;
        }
        const auto& section = design["impact_paint"];
        if (!section.is_object() || !section.contains("surfaces") ||
            !section["surfaces"].is_array() || section["surfaces"].size() > kMaxSurfaces) {
            note("impact_paint: invalid surfaces");
            return;
        }
        if (section.contains("additional_surfaces")) {
            const auto& extra = section["additional_surfaces"];
            if (!extra.is_array() || extra.size() + section["surfaces"].size() > kMaxSurfaces) {
                note("impact_paint: invalid additional_surfaces");
                return;
            }
        }
        for (const char* key : {"surfaces", "additional_surfaces"}) {
            if (!section.contains(key)) {
                continue;
            }
            for (const auto& row : section[key]) {
                std::string issue;
                if (!insertTarget(scene, row, issue)) {
                    note("impact_paint: " + issue);
                }
            }
        }
    };
    hooks.surface_tick = [](SceneData& scene, float dt) {
        auto& paint = wetPaintGpu();
        if (paint.empty()) {
            return false;
        }
        RTPERF_FRAME_SCOPE("simulation.wet_paint");
        if (!paint.tick(scene, dt)) {
            return false;
        }
        const auto& stats = paint.stats();
        return stats.stamped_texels > 0 || stats.ticked_tiles > 0;
    };
#ifndef RT_PLAYER
    hooks.playtest_can_start = [](std::string& error) {
        void* device = wetPaintGpu().publicationDevice();
        if (device && g_viewport_backend &&
            !AppRuntime::usesPaintDevice(g_viewport_backend.get(), device)) {
            error = "Surface paint is on a different Vulkan device. Reopen the scene before Play.";
            return false;
        }
        return true;
    };
#endif
    hooks.publish = [](Backend::IBackend* backend, std::vector<uint16_t>& materials) {
        auto& paint = wetPaintGpu();
        const int published = paint.publish(nullptr, backend);
        if (published & kWetPaintPublishedHost) {
            const auto& changed = paint.hostPublishedMaterials();
            materials.insert(materials.end(), changed.begin(), changed.end());
        }
        return published != 0;
    };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR("[SurfacePaint] " + error);
    }
}

} // namespace Paint
