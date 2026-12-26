#include "Import/StudioUsd.h"
#include "OpenUsdReader.h"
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
#include "scene_data.h"
#include "globals.h"
#include "ProjectManager.h"
#include "InstanceManager.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include "Animation/SkinWeightContract.h"
#include "Texture.h"
#include <tuple>
#include <memory>
#include "json.hpp"
#include <chrono>
#include <future>
#include <stdexcept>

#include <SDL.h>
extern void markWorldDirty();

bool Hair::HairSystem::appendGroom(Hair::HairGroom&& groom) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (groom.name.empty() || groom.guides.empty()) {
        return false;
    }
    const auto name = groom.name;
    if (!m_grooms.try_emplace(name, std::move(groom)).second) {
        return false;
    }
    m_statsDirty = true;
    m_cpuBvhDirty = true;
    m_bvhDirty = true;
    return true;
}

namespace StudioUsd {
namespace {
using Json = nlohmann::json;
// Only the future's value crosses threads. Scene mutation and material registration
// happen in the loader finalization pass on the main thread.
std::future<Model> pending;
std::string current;
ImportOptions currentOptions;
std::string lastEffectiveMode = "scatter";
std::string lastModeFallback;
std::vector<std::string> lastObjects;
Json state = {{"state", "idle"}};
std::mutex stateMutex; // status() also runs on the IPC thread

void setState(Json next) {
    std::lock_guard<std::mutex> lock(stateMutex);
    state = std::move(next);
}

Model* committing = nullptr;

Vec3 vec(const std::array<float, 3>& a) {
    return Vec3(a[0], a[1], a[2]);
}

std::shared_ptr<TriangleMesh> makeMesh(const Prototype& src, const std::string& name) {
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();
    mesh->visible = false;
    auto& geo = *mesh->geometry;
    geo.resize_vertices(src.positions.size());
    for (auto key : {"P", "P_orig", "N", "N_orig", "Cd"}) {
        geo.add_attribute<Vec3>(key);
    }
    geo.add_attribute<Vec2>("uv");
    geo.add_attribute<uint16_t>("materialID");
    auto p = geo.get_attribute_data_mut<Vec3>("P");
    auto po = geo.get_attribute_data_mut<Vec3>("P_orig");
    auto n = geo.get_attribute_data_mut<Vec3>("N");
    auto no = geo.get_attribute_data_mut<Vec3>("N_orig");
    auto uv = geo.get_attribute_data_mut<Vec2>("uv");
    auto colors = geo.get_attribute_data_mut<Vec3>("Cd");
    geo.indices.reserve(src.positions.size());
    for (size_t i = 0; i < src.positions.size(); ++i) {
        p[i] = po[i] = vec(src.positions[i]);
        n[i] = no[i] = vec(src.normals[i]);
        uv[i] = Vec2(src.st[i][0], src.st[i][1]);
        colors[i] = Vec3(1.f);
        geo.indices.push_back(static_cast<uint32_t>(i));
    }
    return mesh;
}

#include "StudioUsdTextures.inl"
#include "StudioUsdReadMotion.inl"
#include "StudioUsdHairIn.inl"
#include "StudioUsdCameraLightsIn.inl"
#include "StudioUsdCloudIn.inl"

void bindMaterials(TriangleMesh& mesh, const Prototype& src, TextureCache& cache) {
    auto& manager = MaterialManager::getInstance();
    std::vector<uint16_t> ids;
    for (const auto& s : src.materials) {
        auto mat = std::make_shared<PrincipledBSDF>();
        mat->albedoProperty.color = vec(s.color);
        mat->roughnessProperty.color = Vec3(1.f);
        mat->roughnessProperty.intensity = s.roughness;
        mat->metallicProperty.intensity = s.metallic;
        mat->opacityProperty.alpha = s.opacity;
        applyTextures(*mat, s, *committing, cache);
        const auto id = manager.addUniqueMaterial(mesh.nodeName + "_" + s.name, mat);
        if (id == MaterialManager::INVALID_MATERIAL_ID) {
            throw std::runtime_error("USD material capacity exhausted");
        }
        ids.push_back(id);
    }
    auto dst = mesh.geometry->get_attribute_data_mut<uint16_t>("materialID");
    for (size_t i = 0; i < src.faces.size(); ++i) {
        std::fill_n(dst + 3*i, 3, ids.at(src.faces[i]));
    }
}

InstanceTransform placement(const std::array<float, 16>& values, const Vec3& pivot) {
    Matrix4x4 matrix;
    for (int i = 0; i < 16; ++i) {
        matrix.m[i/4][i%4] = values[i];
    }
    // Scatter subtracts the local bottom centre before applying each placement.
    matrix = matrix * Matrix4x4::translation(pivot);
    auto result = InstanceTransform::fromMatrix(matrix);
    const auto roundTrip = result.toMatrix();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (std::abs(roundTrip.m[i][j] - matrix.m[i][j]) > 0.000001f) {
                // USD can carry shear, reflections or local scale before rotation.
                // Keep the exact linear map, without baking it into shared vertices.
                result.rotation = Vec3(0.f);
                result.scale = Vec3(1.f);
                matrix.m[0][3] = matrix.m[1][3] = matrix.m[2][3] = 0.f;
                result.local_correction = std::make_shared<Matrix4x4>(matrix);
                return result;
            }
        }
    }
    return result;
}
} // namespace

bool accepts(const std::string& file) {
    auto suffix = std::filesystem::path(file).extension().string();
    for (char& c : suffix) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return suffix == ".usd" || suffix == ".usdc" || suffix == ".usda" || suffix == ".usdz";
}

std::string status() {
    std::lock_guard<std::mutex> lock(stateMutex);
    return state.dump();
}

bool begin(SceneUI& ui, const std::string& file, std::string& error) {
    return begin(ui, file, ImportOptions{}, error);
}

bool begin(SceneUI& ui, const std::string& file, const ImportOptions& options, std::string& error) {
    if (pending.valid() || ui.scene_loading || ui.scene_loading_done) {
        error = "Wait for the current import to finish.";
        return false;
    }
    try {
        if (!accepts(file) || !std::filesystem::is_regular_file(file)) {
            throw std::runtime_error("Select an existing USD file");
        }
        current = file;
        currentOptions = options;
        lastEffectiveMode = (options.mode == ImportMode::Object) ? "object" : "scatter";
        lastModeFallback.clear();
        lastObjects.clear();
        const uint64_t limit = options.maxTriangles;
        pending = std::async(std::launch::async, [file, limit] { return read(file, limit); });
        setState({{"state", "reading"}, {"path", file}, {"mode", lastEffectiveMode}});
        rendering_stopped_cpu = true;
        rendering_stopped_gpu = true;
        ui.scene_loading_progress = 10;
        ui.setSceneLoadingStage("Reading USD prototypes...");
        ui.scene_loading = true;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        setState({{"state", "error"}, {"error", error}});
        return false;
    }
}

namespace {
Matrix4x4 matrixFromArray(const std::array<float, 16>& values) {
    Matrix4x4 matrix;
    for (int i = 0; i < 16; ++i) {
        matrix.m[i / 4][i % 4] = values[i];
    }
    return matrix;
}

float det3x3(const Matrix4x4& m) {
    return m.m[0][0] * (m.m[1][1] * m.m[2][2] - m.m[1][2] * m.m[2][1]) -
           m.m[0][1] * (m.m[1][0] * m.m[2][2] - m.m[1][2] * m.m[2][0]) +
           m.m[0][2] * (m.m[1][0] * m.m[2][1] - m.m[1][1] * m.m[2][0]);
}

bool invertTranspose3x3(const Matrix4x4& m, float out[3][3]) {
    const float det = det3x3(m);
    if (std::abs(det) < 1e-12f) {
        return false;
    }
    const float invDet = 1.0f / det;
    // Cofactor matrix divided by det is the inverse-transpose of the upper-left 3x3.
    out[0][0] = (m.m[1][1] * m.m[2][2] - m.m[1][2] * m.m[2][1]) * invDet;
    out[0][1] = (m.m[1][2] * m.m[2][0] - m.m[1][0] * m.m[2][2]) * invDet;
    out[0][2] = (m.m[1][0] * m.m[2][1] - m.m[1][1] * m.m[2][0]) * invDet;
    out[1][0] = (m.m[0][2] * m.m[2][1] - m.m[0][1] * m.m[2][2]) * invDet;
    out[1][1] = (m.m[0][0] * m.m[2][2] - m.m[0][2] * m.m[2][0]) * invDet;
    out[1][2] = (m.m[0][1] * m.m[2][0] - m.m[0][0] * m.m[2][1]) * invDet;
    out[2][0] = (m.m[0][1] * m.m[1][2] - m.m[0][2] * m.m[1][1]) * invDet;
    out[2][1] = (m.m[0][2] * m.m[1][0] - m.m[0][0] * m.m[1][2]) * invDet;
    out[2][2] = (m.m[0][0] * m.m[1][1] - m.m[0][1] * m.m[1][0]) * invDet;
    return true;
}

std::vector<uint16_t> registerPrototypeMaterials(const Prototype& src, const std::string& label,
                                                 TextureCache& cache) {
    auto& manager = MaterialManager::getInstance();
    std::vector<uint16_t> ids;
    ids.reserve(src.materials.size());
    for (const auto& s : src.materials) {
        auto mat = std::make_shared<PrincipledBSDF>();
        mat->albedoProperty.color = vec(s.color);
        mat->roughnessProperty.color = Vec3(1.f);
        mat->roughnessProperty.intensity = s.roughness;
        mat->metallicProperty.intensity = s.metallic;
        mat->opacityProperty.alpha = s.opacity;
        applyTextures(*mat, s, *committing, cache);
        const auto id = manager.addUniqueMaterial(label + "_" + s.name, mat);
        if (id == MaterialManager::INVALID_MATERIAL_ID) {
            throw std::runtime_error("USD material capacity exhausted");
        }
        ids.push_back(id);
    }
    return ids;
}

std::shared_ptr<TriangleMesh> buildMergedObject(const Model& model, const std::string& objectName,
                                                  const std::array<float, 3>& worldPos,
                                                  TextureCache& cache) {
    size_t totalVerts = 0;
    for (const auto& src : model.meshes) {
        totalVerts += src.positions.size() * src.placements.size();
    }
    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = objectName;
    mesh->transform = std::make_shared<Transform>(
        Matrix4x4::translation(Vec3(worldPos[0], worldPos[1], worldPos[2])));
    mesh->visible = true;

    auto& geo = *mesh->geometry;
    geo.resize_vertices(totalVerts);
    for (auto key : {"P", "P_orig", "N", "N_orig", "Cd"}) {
        geo.add_attribute<Vec3>(key);
    }
    geo.add_attribute<Vec2>("uv");
    geo.add_attribute<uint16_t>("materialID");
    auto* p = geo.get_attribute_data_mut<Vec3>("P");
    auto* po = geo.get_attribute_data_mut<Vec3>("P_orig");
    auto* n = geo.get_attribute_data_mut<Vec3>("N");
    auto* no = geo.get_attribute_data_mut<Vec3>("N_orig");
    auto* uv = geo.get_attribute_data_mut<Vec2>("uv");
    auto* colors = geo.get_attribute_data_mut<Vec3>("Cd");
    auto* matIds = geo.get_attribute_data_mut<uint16_t>("materialID");
    geo.indices.reserve(totalVerts);

    Vec3 minP(1e30f, 1e30f, 1e30f);
    Vec3 maxP(-1e30f, -1e30f, -1e30f);
    size_t cursor = 0;

    for (size_t protoIdx = 0; protoIdx < model.meshes.size(); ++protoIdx) {
        const auto& src = model.meshes[protoIdx];
        const std::string matLabel = objectName + "_p" + std::to_string(protoIdx);
        const auto ids = registerPrototypeMaterials(src, matLabel, cache);
        const size_t faceCount = src.faces.size();

        for (const auto& rawMat : src.placements) {
            const Matrix4x4 m = matrixFromArray(rawMat);
            const bool flipWinding = det3x3(m) < 0.0f;
            float invT[3][3]{};
            const bool hasInvT = invertTranspose3x3(m, invT);

            for (size_t f = 0; f < faceCount; ++f) {
                const uint16_t matId = ids.at(src.faces[f]);
                constexpr size_t orderNormal[3]{0, 1, 2};
                constexpr size_t orderFlipped[3]{0, 2, 1};
                const size_t* order = flipWinding ? orderFlipped : orderNormal;

                for (size_t k = 0; k < 3; ++k) {
                    const size_t vi = f * 3 + order[k];
                    const Vec3 localPos = vec(src.positions[vi]);
                    const Vec3 wp(
                        m.m[0][0] * localPos.x + m.m[0][1] * localPos.y + m.m[0][2] * localPos.z + m.m[0][3],
                        m.m[1][0] * localPos.x + m.m[1][1] * localPos.y + m.m[1][2] * localPos.z + m.m[1][3],
                        m.m[2][0] * localPos.x + m.m[2][1] * localPos.y + m.m[2][2] * localPos.z + m.m[2][3]);

                    const Vec3 localN = vec(src.normals[vi]);
                    Vec3 wn = localN;
                    if (hasInvT) {
                        wn = Vec3(
                            invT[0][0] * localN.x + invT[0][1] * localN.y + invT[0][2] * localN.z,
                            invT[1][0] * localN.x + invT[1][1] * localN.y + invT[1][2] * localN.z,
                            invT[2][0] * localN.x + invT[2][1] * localN.y + invT[2][2] * localN.z);
                        const float lenSq = wn.x * wn.x + wn.y * wn.y + wn.z * wn.z;
                        if (lenSq > 1e-12f) {
                            const float invLen = 1.0f / std::sqrt(lenSq);
                            wn = Vec3(wn.x * invLen, wn.y * invLen, wn.z * invLen);
                        }
                    }

                    minP.x = (std::min)(minP.x, wp.x);
                    minP.y = (std::min)(minP.y, wp.y);
                    minP.z = (std::min)(minP.z, wp.z);
                    maxP.x = (std::max)(maxP.x, wp.x);
                    maxP.y = (std::max)(maxP.y, wp.y);
                    maxP.z = (std::max)(maxP.z, wp.z);

                    p[cursor] = po[cursor] = wp;
                    n[cursor] = no[cursor] = wn;
                    uv[cursor] = Vec2(src.st[vi][0], src.st[vi][1]);
                    colors[cursor] = Vec3(1.f);
                    matIds[cursor] = matId;
                    geo.indices.push_back(static_cast<uint32_t>(cursor));
                    ++cursor;
                }
            }
        }
    }

    if (totalVerts > 0) {
        // Place pivot at the bottom-center of the merged bounding box.
        const Vec3 pivot(0.5f * (minP.x + maxP.x), minP.y, 0.5f * (minP.z + maxP.z));
        for (size_t i = 0; i < totalVerts; ++i) {
            p[i] = po[i] = Vec3(p[i].x - pivot.x, p[i].y - pivot.y, p[i].z - pivot.z);
        }
    }
    return mesh;
}
} // namespace

void append(SceneData& scene, const std::string& file, const std::string& prefix) {
    if (!committing || !importingClouds || current != file) {
        throw std::runtime_error("Use the asynchronous USD import entry point");
    }
    size_t materialCount = MaterialManager::getInstance().getMaterialCount();
    for (const auto& part : committing->meshes) {
        materialCount += part.materials.size();
        if (materialCount > MaterialManager::MAX_MATERIALS) {
            throw std::runtime_error("Insufficient material slots for USD import");
        }
    }

    const bool hasComplexAssets =
        !committing->skeletons.empty() || committing->movingMeshes > 0 ||
        !committing->hair.empty() || !importingClouds->staged.empty() ||
        (importingClouds->status != "none" && !importingClouds->status.empty());
    const bool useObjectMode =
        currentOptions.mode == ImportMode::Object && !hasComplexAssets && !committing->meshes.empty();
    if (currentOptions.mode == ImportMode::Object && !useObjectMode) {
        lastEffectiveMode = "scatter";
        lastModeFallback = hasComplexAssets ? "animated_or_natural_assets" : "empty_meshes";
    } else {
        lastEffectiveMode = useObjectMode ? "object" : "scatter";
        lastModeFallback.clear();
    }
    lastObjects.clear();

    if (useObjectMode) {
        TextureCache cache;
        cache.prepare(*committing);
        const std::string stem = std::filesystem::path(file).stem().string();
        const std::string desiredName =
            currentOptions.objectName.empty() ? (prefix + "_USD_" + stem) : currentOptions.objectName;
        auto nameExists = [&](const std::string& candidate) {
            for (const auto& existingObj : scene.world.objects) {
                if (const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(existingObj)) {
                    if (mesh->nodeName == candidate) {
                        return true;
                    }
                }
            }
            return false;
        };
        std::string objectName = desiredName;
        if (nameExists(objectName)) {
            for (size_t suffix = 2; suffix < 100000; ++suffix) {
                const std::string candidate = desiredName + "_" + std::to_string(suffix);
                if (!nameExists(candidate)) {
                    objectName = candidate;
                    break;
                }
            }
        }
        auto merged = buildMergedObject(*committing, objectName, currentOptions.position, cache);
        scene.world.objects.push_back(merged);
        lastObjects.push_back(objectName);
        importingClouds->committed = true;
        return;
    }

    ImportedViews views;
    views.prepare(scene, *committing, prefix);
    TextureCache cache;
    cache.prepare(*committing);
    MotionImport motion{*committing, prefix};
    motion.prepare(scene);
    std::vector<InstanceGroup> groups;
    std::vector<std::shared_ptr<TriangleMesh>> meshes;
    for (const auto& src : committing->meshes) {
        const auto name = prefix + "_USD_" + std::to_string(meshes.size()) + "_" +
                          src.path.substr(src.path.find_last_of('/') + 1);
        auto mesh = makeMesh(src, name);
        auto& group = groups.emplace_back();
        if (src.skeleton >= 0 || !src.takes.empty()) {
            motion.attach(src, mesh, meshes.size());
            meshes.push_back(mesh);
            continue;
        }
        group.name = name + "_instances";
        group.source_node_name = name;
        auto& source = group.sources.emplace_back(
            name, std::vector<std::shared_ptr<TriangleMesh>>{mesh});
        source.asset_id = "usd:" + name;
        std::vector<InstanceTransform> instances;
        instances.reserve(src.placements.size());
        for (const auto& m : src.placements) {
            instances.push_back(placement(m, source.mesh_center));
        }
        group.addInstances(instances);
        meshes.push_back(mesh);
    }
    auto& objects = scene.world.objects;
    const size_t checkpoint = objects.size();
    const auto volumeCount = scene.vdb_volumes.size();
    objects.reserve(checkpoint + meshes.size() + importingClouds->staged.size());
    auto& manager = InstanceManager::getInstance();
    std::vector<int> added;
    added.reserve(groups.size());
    std::vector<std::string> addedHair;
    try {
        for (size_t i = 0; i < groups.size(); ++i) {
            bindMaterials(*meshes[i], committing->meshes[i], cache);
            objects.push_back(meshes[i]);
            if (meshes[i]->visible) {
                continue;
            }
            auto& group = groups[i];
            const int id = manager.createGroup(group.name, group.source_node_name, {});
            added.push_back(id);
            group.id = id;
            *manager.getGroup(id) = std::move(group);
        }
        importingClouds->publish(prefix);
        addedHair = importHair(importingClouds->ctx, *committing, prefix);
        views.publish(scene);
        motion.publish(scene);
        importingClouds->committed = true;
    } catch (...) {
        views.rollback(scene);
        objects.resize(checkpoint);
        scene.vdb_volumes.resize(volumeCount);
        for (const auto& name : addedHair) {
            importingClouds->ctx.renderer.getHairSystem().removeGroom(name);
        }
        importingClouds->rollback();
        for (int id : added) {
            manager.deleteGroup(id);
        }
        throw;
    }
}

void poll(SceneUI& ui, UIContext& ctx) {
    if (!pending.valid()) return;
    {
        PythonYield yield;
        if (pending.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready) return;
    }
    if (rendering_in_progress) return;
    try {
        auto model = pending.get();
        const size_t before = ctx.scene.importedModelContexts.size();
        const auto oldCameras = ctx.scene.cameras.size();
        const auto oldActive = ctx.scene.active_camera_index;
        CloudImport clouds{ctx};
        clouds.prepare(model);
        if (clouds.status == "existing_sky_kept") {
            SCENE_LOG_WARN("USD cloud settings skipped because this scene already has clouds");
        }
        importingClouds = &clouds;
        committing = &model;
        if (!ProjectManager::getInstance().importModel(current, ctx.scene, ctx.renderer,
                                                       ctx.backend_ptr, nullptr, false)) {
            throw std::runtime_error("USD scene import failed. See the import log.");
        }
        syncViews(ctx, model, oldCameras, oldActive);
        if (ctx.scene.importedModelContexts.size() > before) {
            ctx.renderer.initializeAnimationSystem(ctx.scene);
            for (size_t i = before; i < ctx.scene.importedModelContexts.size(); ++i) {
                auto& actor = ctx.scene.importedModelContexts[i];
                actor.animGraphFollowTimeline = actor.hasAnimation;
            }
        }
        Json statusPayload = {
            {"state", "done"}, {"path", current}, {"mode", lastEffectiveMode},
            {"objects", lastObjects},
            {"prototypes", model.meshes.size()},
            {"triangles", model.triangles}, {"instances", model.instances},
            {"textures", model.images.size()}, {"texture_warnings", model.textureWarnings},
            {"skeletons", model.skeletons.size()}, {"skinned_meshes", model.skinnedMeshes},
            {"instanced_skins_static", model.instancedSkins},
            {"clips", model.clips}, {"animated_objects", model.movingMeshes},
            {"hair_groups", model.hair.size()}, {"hair_strands", model.strands},
            {"hair_points", model.hairPoints}, {"volumes", clouds.staged.size()},
            {"volume_cpu_only", clouds.cpuOnly}, {"clouds", clouds.status},
            {"cameras", model.cameras.size()}, {"lights", model.lights.size()},
            {"camera_light_samples", model.viewSamples},
            {"unsupported_lights", model.unsupportedLights},
            {"expanded", model.expanded}
        };
        if (!lastModeFallback.empty()) {
            statusPayload["mode_fallback"] = lastModeFallback;
        }
        setState(std::move(statusPayload));
        g_needs_geometry_rebuild = true;
        g_needs_optix_sync = ctx.backend_ptr != nullptr;
        g_geometry_dirty = true;
        g_materials_dirty = true;
        g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
    } catch (const std::exception& e) {
        setState({{"state", "error"}, {"path", current}, {"error", e.what()}});
        SCENE_LOG_ERROR(std::string("USD import: ") + e.what());
    }
    importingClouds = nullptr;
    committing = nullptr;
    ui.scene_loading = false;
    ui.scene_loading_done = true;
}
} // namespace StudioUsd
