#pragma once
#include "Backend/SceneTextureManager.h"
#include "InstanceManager.h"
#include "Prefab/LinkedPrefab.h"
#include "TerrainManager.h"
#include "WaterSystem.h"
#include "RiverSpline.h"
#include "Vegetation/PlantCard.h"
#include "globals.h"
#include "MaterialImageIdentity.h"
#include <bitset>
#include <set>
#include <map>

#if defined(_WIN32)
std::string buildSceneTextureKey(const Texture*, TextureType, bool, bool);
#endif

namespace MaterialAudit {
using Json = nlohmann::json;

struct Roots {
    std::bitset<65536> live;
    std::unordered_set<const TriangleMesh*> visited;
    bool complete = true;

    void keep(int id) {
        if (id >= 0 && id < 65535) {
            live.set(id);
        }
    }

    void named(const std::string& name) {
        if (!name.empty()) {
            keep(MaterialManager::getInstance().getMaterialID(name));
        }
    }

    void prefab(const Json& j) {
        if (j.is_string()) {
            named(j.get_ref<const std::string&>());
        } else if (j.is_structured()) {
            for (const auto& value : j) {
                prefab(value);
            }
        }
    }

    void mesh(const std::shared_ptr<TriangleMesh>& m) {
        if (!m || !visited.insert(m.get()).second) {
            return;
        }
        named(PlantCard::lookup(m));
        if (m->geometry) {
            const auto& g = *m->geometry;
            if (const auto* ids = g.get_material_ids()) {
                for (size_t i = 0; i < g.get_vertex_count(); ++i) {
                    keep(ids[i]);
                }
            }
        }
    }

    explicit Roots(UIContext& context) {
        keep(0);
        auto& scene = context.scene;
        for (const auto& object : scene.world.objects) {
            mesh(std::dynamic_pointer_cast<TriangleMesh>(object));
        }
        for (const auto& group : InstanceManager::getInstance().getGroups()) {
            if (group.sources.empty() && !group.source_triangles.empty()) {
                complete = false;
            }
            for (const auto& source : group.sources) {
                if (source.flat_meshes.empty() && !source.triangles.empty()) {
                    complete = false;
                }
                for (const auto& item : source.flat_meshes) {
                    mesh(item);
                }
            }
        }
        for (const auto& terrain : TerrainManager::getInstance().getTerrains()) {
            keep(terrain.material_id);
            for (const auto& layer : terrain.layers) {
                if (layer) {
                    named(layer->materialName);
                }
            }
        }
        for (const auto& surface : WaterManager::getInstance().getWaterSurfaces()) {
            keep(surface.material_id);
        }
        for (const auto& river : RiverManager::getInstance().getRivers()) {
            keep(river.material_id);
        }
        for (const auto& system : scene.particle_systems) {
            if (!system.runtime) {
                continue;
            }
            for (const auto& domain : system.runtime->gridDomains()) {
                keep(domain.fluid_surface_material_id);
                keep(domain.fluid_particle_material_id);
                keep(domain.fluid_foam_params.foam_material_id);
                keep(domain.fluid_foam_params.spray_material_id);
                keep(domain.fluid_foam_params.bubble_material_id);
                for (const auto& binding : domain.fluid_substance_materials) {
                    keep(binding.material_id);
                }
            }
        }
        auto& hair = context.renderer.getHairSystem();
        for (const auto& name : hair.getGroomNames()) {
            if (const auto* groom = hair.getGroom(name)) {
                named(groom->materialName);
                keep(groom->params.defaultMaterialID);
                for (const auto* strands : {&groom->guides, &groom->interpolated}) {
                    for (const auto& strand : *strands) {
                        keep(strand.materialID);
                        keep(strand.meshMaterialID);
                    }
                }
            }
        }
        keep(context.renderer.world.getClouds().shelter_material_id);
        for (const auto& item : scene.material_node_graphs) {
            named(item.first);
        }
        prefab(Prefab::saveLinkedSources());
        for (const auto& card : PlantCard::liveNames()) {
            named(card);
        }
        const auto& table = MaterialManager::getInstance().getAllMaterials();
        for (size_t i = 0; i < table.size(); ++i) {
            // Includes owners outside the scene such as terrain layers and undo records.
            if (table[i].use_count() > 1) {
                keep(int(i));
            }
        }
    }
};

inline bool isLive(UIContext& context, uint16_t id) {
    const Roots roots(context);
    return !roots.complete || roots.live.test(id);
}

struct Image {
    const Texture* representative = nullptr;
    std::set<std::string> names;
    std::set<uint16_t> users;
    size_t bindings = 0;
    uint64_t bytes = 0;
    std::set<std::pair<std::string, int64_t>> seen;
};

using Images = std::map<std::pair<bool, uint64_t>, Image>;

inline Images inventory() {
    Images images;
    const auto pool = getSharedSceneTextureManager();
    const auto& table = MaterialManager::getInstance().getAllMaterials();
    for (size_t id = 0; id < table.size(); ++id) {
        const auto* m = dynamic_cast<const PrincipledBSDF*>(table[id].get());
        if (!m) {
            continue;
        }
        auto add = [&](const std::shared_ptr<Texture>& t, TextureType type,
                       bool linear, bool single = false) {
            if (!t) {
                return;
            }
            const auto digest = t->source_content_id;
            auto& record = images[{digest != 0, digest ? digest : t->m_uid}];
            record.representative = t.get();
            record.names.insert(t->name);
            record.users.insert(uint16_t(id));
            ++record.bindings;
#if defined(_WIN32)
            Backend::TextureRecord found;
            if (pool && pool->tryGetTexture(buildSceneTextureKey(t.get(), type, linear, single),
                                             found)) {
                for (const auto& [owner, backing] : found.vulkanBackingsByOwner) {
                    if (backing.isValid() && record.seen.emplace(owner, backing.textureId).second) {
                        record.bytes += backing.allocatedBytes;
                    }
                }
            }
#endif
        };
        add(m->albedoProperty.texture, TextureType::Albedo, false);
        add(m->paintBaseTexture, TextureType::Albedo, false);
        add(m->normalProperty.texture, TextureType::Normal, true);
        add(m->roughnessProperty.texture, m->roughness_tex_channel ? TextureType::Unknown : TextureType::Roughness, true);
        add(m->metallicProperty.texture, m->metallic_tex_channel ? TextureType::Unknown : TextureType::Metallic, true);
        add(m->emissionProperty.texture, TextureType::Emission, false);
        add(m->specularProperty.texture, TextureType::Specular, true, true);
        add(m->transmissionProperty.texture, TextureType::Transmission, true, true);
        if (MaterialImageIdentity::sharedAlpha(m->albedoProperty.texture.get(),
                                                m->opacityProperty.texture.get())) {
            add(m->albedoProperty.texture, TextureType::Albedo, false);
        } else {
            add(m->opacityProperty.texture, TextureType::Opacity, true, true);
        }
        add(m->heightProperty.texture, TextureType::Unknown, true);
    }
    return images;
}
} // namespace MaterialAudit

namespace rtapi {
Result materialMemory(nlohmann::json& out) {
    if (!g_ctx) {
        return notBound();
    }
    out = {{"textures", nlohmann::json::array()}, {"scope", "registered_vulkan_backings"}};
    for (const auto& [tex, image] : MaterialAudit::inventory()) {
        out["textures"].push_back({
            {"names", image.names}, {"name", image.representative->name},
            {"uid", image.representative->m_uid}, {"gpu_bytes", image.bytes},
            {"shares", image.users.size()}, {"bindings", image.bindings},
            {"material_ids", image.users}
        });
    }
    return Result::success();
}

Result purgeUnusedMaterials(bool dryRun, nlohmann::json& out, const nlohmann::json* expected) {
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive() || g_scene_loading_in_progress.load()) {
        return Result::fail("Wait for the render or scene load to finish.");
    }
    auto& manager = MaterialManager::getInstance();
    const auto generation = manager.generation();
    const auto& table = manager.getAllMaterials();
    const MaterialAudit::Roots roots(*g_ctx);
    if (!roots.complete) {
        return Result::fail("Legacy scatter geometry has no flat mesh. Convert before cleanup.");
    }
    std::vector<uint16_t> ids;
    std::vector<uint64_t> bytes(table.size());
    for (const auto& [tex, image] : MaterialAudit::inventory()) {
        for (auto id : image.users) {
            bytes[id] += image.bytes;
        }
    }
    out = {{"dry_run", dryRun}, {"materials", nlohmann::json::array()},
           {"generation", generation}};
    for (size_t id = 1; id < table.size(); ++id) {
        if (roots.live.test(id) || !dynamic_cast<PrincipledBSDF*>(table[id].get())) {
            continue;
        }
        const auto name = manager.getMaterialName(uint16_t(id));
        if (name.empty() || name.starts_with("__unused_plant_")) {
            continue;
        }
        ids.push_back(uint16_t(id));
        out["materials"].push_back({{"id", id}, {"name", name}, {"gpu_bytes", bytes[id]}});
    }
    out["count"] = ids.size();
    if (expected && (expected->at("generation") != generation ||
                     expected->at("materials") != out["materials"])) {
        return Result::fail("Materials changed. Review the list again.");
    }
    if (!dryRun && !ids.empty()) {
        if (!manager.retireUnused(ids, generation)) {
            return Result::fail("Material ownership changed. Review the list again.");
        }
        // Main consumes this once on both backends. Vulkan waits for in-flight
        // work and unbinds descriptors before freeing pooled images.
        g_texture_pool_dirty = true;
        g_materials_dirty = true;
        g_ctx->start_render = true;
        ProjectManager::getInstance().markModified();
    }
    return Result::success();
}
} // namespace rtapi
