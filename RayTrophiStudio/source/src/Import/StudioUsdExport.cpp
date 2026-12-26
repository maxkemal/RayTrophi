#include "Import/StudioUsdExport.h"
#include "OpenUsdWriter.h"
#include "Camera.h"
#include "PointLight.h"
#include "DirectionalLight.h"
#include "SpotLight.h"
#include "AreaLight.h"
#include "Hair/HairSystem.h"
#include "Renderer.h"
#include "Atmosphere/AtmosphereClouds.h"
#include "VDBVolume.h"
#include "VolumeShader.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>
#include <mutex>
#include <utility>
#include <filesystem>
#include <fstream>
#include <random>
#include "Import/UsdPythonYield.h"
#include "scene_ui.h"
#include "globals.h"
#include "scene_data.h"
#include "InstanceManager.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "Texture.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include "Animation/RigBindMath.h"
#include <set>
#include "json.hpp"
#include "imgui.h"
#include <SDL.h>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "Backend/IViewportBackend.h"
#include "Backend/VulkanBackend.h"

extern std::unique_ptr<Backend::IBackend> g_backend;
extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;

namespace rtgltf {
bool encodeSceneTexturePng(const Texture&, bool, std::vector<uint8_t>&);
}

namespace StudioUsd {
namespace {
Mat rowMajor(const Matrix4x4& m) {
    Mat result;
    for (int i = 0; i < 16; ++i) {
        result[i] = m.m[i/4][i%4];
    }
    return result;
}

Triple xyz(const Vec3& p) {
    return {p.x, p.y, p.z};
}

#include "StudioUsdMotion.inl"

#include "StudioUsdHairOut.inl"
#include "StudioUsdCameraLightsOut.inl"
#include "StudioUsdCloudOut.inl"

struct Collector {
    ExportScene scene;
    std::map<std::pair<const Texture*, bool>, int> textures;
    std::unordered_map<const TriangleMesh*, size_t> prototypes;

    int texture(const std::shared_ptr<Texture>& t, bool color) {
        if (!t) {
            return -1;
        }
        auto key = std::make_pair(t.get(), color && !t->is_srgb);
        if (auto it = textures.find(key); it != textures.end()) {
            return it->second;
        }
        const size_t count = size_t(t->width)*t->height;
        if ((!t->pixels.empty() && t->pixels.size() < count) ||
            (t->pixels.empty() && t->float_pixels.size() < count)) {
            throw std::runtime_error("Missing texture pixels: " + t->name);
        }
        const auto id = static_cast<int>(scene.png.size());
        if (!rtgltf::encodeSceneTexturePng(*t, color, scene.png.emplace_back())) {
            throw std::runtime_error("Cannot encode texture: " + t->name);
        }
        textures.emplace(key, id);
        return id;
    }

    void material(uint16_t id) {
        if (scene.surfaces.count(id)) {
            return;
        }
        auto& dst = scene.surfaces[id];
        auto& manager = MaterialManager::getInstance();
        if (id == MaterialManager::INVALID_MATERIAL_ID) {
            dst.name = "Default";
            return;
        }
        dst.name = manager.getMaterialName(id);
        auto mat = std::dynamic_pointer_cast<PrincipledBSDF>(manager.getMaterialShared(id));
        if (!mat) {
            return;
        }
        dst.color = xyz(mat->albedoProperty.color * mat->albedoProperty.intensity);
        dst.base = texture(mat->albedoProperty.texture, true);
        dst.alpha = texture(mat->opacityProperty.texture, false);
        dst.alphaFromRed = dst.alpha >= 0 && !mat->opacityProperty.texture->has_alpha;
        dst.opacity = mat->opacityProperty.alpha;
        dst.cutoff = mat->coverage.alphaCutout ? .5f : 0.f;
        dst.rough = texture(mat->roughnessProperty.texture, false);
        dst.metal = texture(mat->metallicProperty.texture, false);
        dst.roughness = dst.rough < 0 ? mat->getScalarRoughness() : mat->roughnessProperty.intensity;
        dst.metallic = mat->getScalarMetallic();
        dst.normal = texture(mat->normalProperty.texture, false);
    }

    ExportMesh& collect(const TriangleMesh& mesh, bool instanced) {
        if (instanced) {
            auto [it, fresh] = prototypes.emplace(&mesh, scene.meshes.size());
            if (!fresh) {
                return scene.meshes[it->second];
            }
        }
        auto& dst = scene.meshes.emplace_back();
        dst.name = mesh.nodeName;
        dst.instanced = instanced;
        const auto& geo = *mesh.geometry;
        auto count = geo.get_vertex_count();
        const auto* pos = geo.get_positions_orig();
        const auto* normal = geo.get_normals_orig();
        if (!pos) {
            pos = geo.get_positions();
        }
        if (!normal) {
            normal = geo.get_normals();
        }
        const auto* uv = geo.get_uvs();
        const auto* ids = geo.get_material_ids();
        if (!pos || count > INT_MAX || geo.indices.size()%3 != 0) {
            throw std::runtime_error("Invalid flat geometry: " + dst.name);
        }
        dst.points.reserve(count);
        dst.normals.reserve(normal ? count : 0);
        dst.uv.reserve(uv ? count : 0);
        for (size_t i = 0; i < count; ++i) {
            dst.points.push_back(xyz(pos[i]));
            if (normal) {
                dst.normals.push_back(xyz(normal[i]));
            }
            if (uv) {
                dst.uv.push_back({uv[i].u, uv[i].v});
            }
        }
        dst.indices.reserve(geo.indices.size());
        dst.materials.reserve(geo.indices.size()/3);
        for (auto index : geo.indices) {
            if (index >= count) {
                throw std::runtime_error("Invalid index: " + dst.name);
            }
            if (dst.indices.size()%3 == 0) {
                auto id = ids ? ids[index] : MaterialManager::INVALID_MATERIAL_ID;
                material(id);
                dst.materials.push_back(id);
            }
            dst.indices.push_back(static_cast<int>(index));
        }
        return dst;
    }

    void gather(SceneData& data) {
        scene.fps = std::max(1, render_settings.animation_fps);
        MotionCollector motion{data, scene};
        auto usable = [&](const std::shared_ptr<TriangleMesh>& mesh) {
            return mesh && !mesh->transient && mesh->geometry && !mesh->geometry->indices.empty()
                && !data.isEditorPendingDeleteObjectName(mesh->nodeName);
        };
        auto world = [](const TriangleMesh& mesh) {
            return mesh.transform ? mesh.transform->getFinal() : Matrix4x4::identity();
        };
        for (const auto& object : data.world.objects) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
            if (usable(mesh) && mesh->visible) {
                auto& item = collect(*mesh, false);
                item.placements.push_back(rowMajor(world(*mesh)));
                motion.attach(*mesh, item);
            }
        }
        motion.standalone();
        const auto& manager = InstanceManager::getInstance();
        for (const auto& group : manager.getGroups()) {
            if (group.transient || group.instances.empty()) {
                continue;
            }
            std::vector<std::vector<size_t>> active(group.sources.size());
            for (size_t i = 0; i < group.instances.size(); ++i) {
                if (manager.isScatterVisible(group, i)) {
                    active.at(group.instances[i].source_index).push_back(i);
                }
            }
            for (size_t k = 0; k < group.sources.size(); ++k) {
                if (active[k].empty()) {
                    continue;
                }
                const auto& source = group.sources[k];
                if (source.flat_meshes.empty()) {
                    throw std::runtime_error("Missing flat scatter source: " + source.name);
                }
                for (const auto& mesh : source.flat_meshes) {
                    if (!usable(mesh)) {
                        continue;
                    }
                    auto& dst = collect(*mesh, true);
                    auto local = Matrix4x4::translation(-source.mesh_center) * world(*mesh);
                    dst.placements.reserve(dst.placements.size() + active[k].size());
                    for (size_t i : active[k]) {
                        dst.placements.push_back(rowMajor(group.instances[i].toMatrix() * local));
                    }
                }
            }
        }
    }
};
} // namespace

rtapi::Result exportScene(UIContext& ctx, const std::string& path, bool overwrite,
                          std::string& result) {
    try {
        const auto start = std::chrono::steady_clock::now();
        Collector collector;
        collector.gather(ctx.scene);
        exportViews(ctx.scene, collector.scene);
        exportHair(ctx, collector.scene);
        auto clouds = exportClouds(ctx, collector.scene);
        const auto& assets = collector.scene;
        const auto stats = [&] {
            PythonYield yield;
            return writeStage(path, collector.scene, overwrite);
        }();
        auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start);
        result = nlohmann::json{
            {"path", path}, {"meshes", stats.meshes}, {"triangles", stats.triangles},
            {"instances", stats.instances}, {"instancers", stats.instancers},
            {"materials", stats.materials}, {"textures", stats.textures},
            {"skeletons", stats.skeletons}, {"clips", stats.clips},
            {"skinned_meshes", stats.skinnedMeshes}, {"animated_objects", stats.animatedObjects},
            {"hair_groups", assets.hair.size()}, {"hair_strands", assets.strands},
            {"hair_points", assets.hairPoints}, {"volumes", assets.volumes.size()},
            {"clouds", clouds}, {"cameras", assets.cameras.size()},
            {"lights", assets.lights.size()}, {"camera_light_samples", assets.viewSamples},
            {"file_bytes", stats.bytes}, {"seconds_total", elapsed.count()}
        }.dump();
        return rtapi::Result::success();
    } catch (const std::exception& e) {
        return rtapi::Result::fail(e.what());
    }
}

void exportMenu(UIContext& ctx) {
#ifdef _WIN32
    if (!ImGui::MenuItem("Export Scene (USD / USDZ)...")) {
        return;
    }
    const auto path = SceneUI::saveFileDialogW(
        L"Universal Scene Description\0*.usd;*.usda;*.usdc;*.usdz\0", L"usdz");
    if (path.empty()) {
        return;
    }
    std::string result;
    auto status = exportScene(ctx, path, true, result);
    if (!status.ok) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "USD export", status.error.c_str(), nullptr);
    } else {
        SCENE_LOG_INFO("USD export " + result);
    }
#endif
}
} // namespace StudioUsd
