// SPDX-License-Identifier: MIT
#include "UV/UvService.h"
#include "UV/UvGeometryTransaction.h"
#include "UV/UvAttributeUpdate.h"
#include "DNA/GeometryRemap.h"

#include "Api/RtApiInternal.h"
#include "ProjectManager.h"
#include "SceneHistory.h"
#include "TriangleMesh.h"
#include "MaterialManager.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace UV {
namespace {

using nlohmann::json;
std::atomic<uint64_t> attribute_revision{0};

std::vector<std::shared_ptr<TriangleMesh>> meshes(const std::string& object) {
    std::vector<std::shared_ptr<TriangleMesh>> result;
    std::unordered_set<TriangleMesh*> seen;
    if (!rtapi::g_ctx) {
        return result;
    }
    if (rtapi::g_ctx->scene.isEditorPendingDeleteObjectName(object)) {
        return result;
    }
    for (const auto& entry : rtapi::g_ctx->scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(entry);
        if (mesh && mesh->geometry && mesh->nodeName == object &&
            seen.insert(mesh.get()).second) {
            result.push_back(std::move(mesh));
        }
    }
    return result;
}

std::shared_ptr<TriangleMesh> resolve(const std::string& object, int index) {
    auto targets = meshes(object);
    if (index < 0 || static_cast<size_t>(index) >= targets.size()) {
        return {};
    }
    return targets[static_cast<size_t>(index)];
}

bool capture(const std::shared_ptr<TriangleMesh>& mesh, Layout& layout, std::string& error) {
    if (!mesh || !mesh->geometry) {
        error = "uv_target_not_found: choose a direct flat TriangleMesh";
        return false;
    }
    const auto& geometry = *mesh->geometry;
    const size_t count = geometry.get_vertex_count();
    if (count > (std::numeric_limits<uint32_t>::max)() ||
        geometry.indices.size() > (std::numeric_limits<uint32_t>::max)()) {
        error = "uv_mesh_too_large";
        return false;
    }
    if (geometry.get_core_attribute_count(DNA::Attr::UV) != count ||
        geometry.get_positions_orig_count() != count) {
        error = "uv_missing_buffers: a full uv and P_orig channel is required";
        return false;
    }
    const Vec2* uv = geometry.get_uvs();
    const Vec3* positions = geometry.get_positions_orig();
    if (!uv || !positions || count == 0) {
        error = "uv_missing_buffers";
        return false;
    }
    layout = {};
    layout.coordinates.assign(uv, uv + count);
    layout.positions.assign(positions, positions + count);
    layout.indices.assign(geometry.indices.begin(), geometry.indices.end());
    if (!validate(layout, error)) {
        return false;
    }
    buildIslands(layout);
    // Prevent a target ordinal from silently resolving to another mesh/geometry.
    layout.revision = std::to_string(reinterpret_cast<uintptr_t>(mesh.get())) + ":" +
        std::to_string(reinterpret_cast<uintptr_t>(mesh->geometry.get())) + ":" +
        fingerprint(layout);
    return true;
}

class EditCommand final : public SceneCommand {
public:
    EditCommand(std::shared_ptr<TriangleMesh> mesh, std::vector<Vec2> before,
                std::vector<Vec2> after, std::string label)
        : mesh_(std::move(mesh)), geometry_(mesh_->geometry),
          before_(std::move(before)), after_(std::move(after)), label_(std::move(label)) {}

    void execute(UIContext& ctx) override {
        apply(ctx, after_);
    }
    void undo(UIContext& ctx) override {
        apply(ctx, before_);
    }
    Type getType() const override {
        return Type::Generic;
    }
    std::string getDescription() const override {
        return "UV " + label_;
    }

private:
    std::shared_ptr<TriangleMesh> mesh_;
    std::shared_ptr<DNA::GeometryDetail> geometry_;
    std::vector<Vec2> before_, after_;
    std::string label_;

    void apply(UIContext& ctx, const std::vector<Vec2>& values) {
        if (mesh_->geometry != geometry_ ||
            geometry_->get_core_attribute_count(DNA::Attr::UV) != values.size()) {
            return;
        }
        Vec2* destination = geometry_->get_uvs_mut();
        if (!destination) {
            return;
        }
        std::copy(values.begin(), values.end(), destination);
        ctx.scene.invalidateSurfaceMeshCache(mesh_->nodeName);
        ctx.scene.requestUiMeshCacheRebuild();
        publishAttributeUpdate(ctx, mesh_.get());
        attribute_revision.fetch_add(1, std::memory_order_release);
        ProjectManager::getInstance().markModified();
    }
};

json failure(const std::string& error) {
    return json{{"__error", error}};
}

Vec2 pair(const json& params, const char* key, Vec2 fallback) {
    if (!params.contains(key)) {
        return fallback;
    }
    const auto& value = params.at(key);
    if (!value.is_array() || value.size() != 2 ||
        !value[0].is_number() || !value[1].is_number()) {
        throw std::invalid_argument(std::string("uv_invalid_vec2: ") + key);
    }
    return Vec2(value[0].get<float>(), value[1].get<float>());
}

} // namespace

uint64_t sceneRevision() {
    return g_scene_geometry_generation.load(std::memory_order_acquire) +
        attribute_revision.load(std::memory_order_acquire);
}

std::vector<PreviewTexture> previewTextures(const std::string& object, int mesh_index) {
    std::vector<PreviewTexture> result;
    const auto mesh = resolve(object, mesh_index);
    if (!mesh || !mesh->geometry) {
        return result;
    }
    const auto& geometry = *mesh->geometry;
    const auto* ids = geometry.get_material_ids();
    if (!ids || geometry.get_core_attribute_count(DNA::Attr::MaterialID) !=
                    geometry.get_vertex_count()) {
        return result;
    }
    std::set<uint16_t> materials;
    for (uint32_t vertex : geometry.indices) {
        if (vertex < geometry.get_vertex_count()) {
            materials.insert(ids[vertex]);
        }
    }
    for (uint16_t id : materials) {
        const auto* material = MaterialManager::getInstance().getMaterial(id);
        if (!material) {
            continue;
        }
        const std::pair<const char*, const MaterialProperty*> channels[] = {
            {"Albedo", &material->albedoProperty},
            {"Roughness", &material->roughnessProperty},
            {"Metallic", &material->metallicProperty},
            {"Specular", &material->specularProperty},
            {"Normal", &material->normalProperty},
            {"Opacity", &material->opacityProperty},
            {"Transmission", &material->transmissionProperty},
            {"Emission", &material->emissionProperty},
            {"Height", &material->heightProperty}
        };
        for (const auto& channel : channels) {
            if (channel.second->texture) {
                result.push_back({std::to_string(id) + " / " + material->materialName +
                    " / " + channel.first, id, channel.second->texture});
            }
        }
    }
    return result;
}

bool inspect(const std::string& object, int mesh, Layout& layout, std::string& error) {
    if (!rtapi::g_ctx) {
        error = "uv_not_bound";
        return false;
    }
    return capture(resolve(object, mesh), layout, error);
}

nlohmann::json request(const std::string& operation, const nlohmann::json& params) {
    try {
        if (!params.is_object()) {
            return failure("uv_invalid_params: expected object");
        }
        if (operation == "capabilities") {
            return json{{"xatlas", xatlasAvailable()}, {"uv_set", 0},
                {"island_selection", true}, {"vertex_selection", true},
                {"edge_endpoint_transform", true}, {"corner_remap", true}, {"set_corners", true},
                {"attribute_updates", true},
                {"seam_authoring", false}, {"texture_preservation", false},
                {"async_atlas", false}, {"atlas_triangle_limit", kSynchronousAtlasTriangleLimit}};
        }
        if (!rtapi::g_ctx) {
            return failure("uv_not_bound");
        }
        if (operation == "targets") {
            json targets = json::array();
            std::unordered_set<std::string> names;
            for (const auto& entry : rtapi::g_ctx->scene.world.objects) {
                auto mesh = std::dynamic_pointer_cast<TriangleMesh>(entry);
                if (!mesh || !mesh->geometry ||
                    rtapi::g_ctx->scene.isEditorPendingDeleteObjectName(mesh->nodeName) ||
                    !names.insert(mesh->nodeName).second) {
                    continue;
                }
                const auto siblings = meshes(mesh->nodeName);
                for (size_t i = 0; i < siblings.size(); ++i) {
                    targets.push_back({{"object", mesh->nodeName}, {"mesh", i},
                        {"triangles", siblings[i]->geometry->indices.size() / 3}});
                }
            }
            return targets;
        }
        const std::string object = params.at("object").get<std::string>();
        const int mesh_index = params.value("mesh", 0);
        Layout layout;
        std::string error;
        auto mesh = resolve(object, mesh_index);
        if (!capture(mesh, layout, error)) {
            return failure(error);
        }
        json summary{{"object", object}, {"mesh", mesh_index},
            {"revision", layout.revision}, {"vertices", layout.coordinates.size()},
            {"triangles", layout.indices.size() / 3}, {"islands", layout.island_count}};
        if (operation == "info") {
            summary["textures"] = json::array();
            for (const auto& item : previewTextures(object, mesh_index)) {
                summary["textures"].push_back({{"label", item.label},
                    {"material", item.material}, {"width", item.texture->width},
                    {"height", item.texture->height}, {"name", item.texture->name}});
            }
            return summary;
        }
        if (operation == "layout") {
            const int first = params.value("first_face", 0);
            const int limit = params.value("limit", 1000);
            if (first < 0 || limit < 1 || limit > 10000 ||
                static_cast<size_t>(first) > layout.islands.size()) {
                return failure("uv_invalid_page: first_face >= 0, limit 1..10000");
            }
            json faces = json::array();
            const size_t end = (std::min)(layout.islands.size(), size_t(first) + limit);
            for (size_t face = size_t(first); face < end; ++face) {
                json corners = json::array();
                json vertices = json::array();
                for (size_t k = 0; k < 3; ++k) {
                    const uint32_t vertex = layout.indices[face * 3 + k];
                    const Vec2& uv = layout.coordinates[vertex];
                    corners.push_back({uv.u, uv.v});
                    vertices.push_back(vertex);
                }
                faces.push_back({{"face", face}, {"island", layout.islands[face]},
                                  {"uv", std::move(corners)},
                                  {"vertex_indices", std::move(vertices)}});
            }
            summary["faces"] = std::move(faces);
            summary["next_face"] = end < layout.islands.size() ? json(end) : json(nullptr);
            return summary;
        }
        const bool repair = operation == "flip_u" || operation == "flip_v" || operation == "swap_uv";
        if (operation != "transform" && operation != "normalize" && !repair &&
            operation != "unwrap" && operation != "pack" && operation != "project_view" &&
            operation != "set_corners") {
            return failure("uv_unknown_operation");
        }
        if (rtapi::renderJobActive()) {
            return failure("uv_render_locked");
        }
        if (!rtapi::g_history) {
            return failure("uv_history_unavailable");
        }
        if (mesh->transient) {
            return failure("uv_generated_geometry: edit its authoring source instead");
        }
        for (const auto& entry : rtapi::g_ctx->scene.world.objects) {
            const auto other = std::dynamic_pointer_cast<TriangleMesh>(entry);
            if (other && other.get() != mesh.get() && other->geometry == mesh->geometry &&
                !rtapi::g_ctx->scene.isEditorPendingDeleteObjectName(other->nodeName)) {
                return failure("uv_shared_geometry: make the target geometry unique before editing");
            }
        }
        if (params.value("revision", std::string()) != layout.revision) {
            return failure("uv_stale_revision: refresh layout before editing");
        }
        // No silent texture preservation promise. This is mandatory even via IPC.
        if (!params.value("allow_texture_change", false)) {
            return failure("uv_texture_change_ack_required: texture rebake is not available yet");
        }
        std::vector<Vec2> before = layout.coordinates;
        const auto before_indices = layout.indices;
        if (operation == "set_corners") {
            const auto& values = params.at("corners");
            if (!values.is_array() || values.size() != layout.indices.size()) {
                return failure("uv_corner_count_mismatch");
            }
            if (values.size() > 60000) {
                return failure("uv_async_required: corner edits limited to 60000 corners");
            }
            std::vector<Vec2> corners;
            corners.reserve(values.size());
            for (const auto& uv : values) {
                if (!uv.is_array() || uv.size() != 2 ||
                    !uv[0].is_number() || !uv[1].is_number()) {
                    return failure("uv_invalid_corner: expected a numeric [u,v] pair");
                }
                corners.emplace_back(uv[0].get<float>(), uv[1].get<float>());
            }
            if (!applyCornerCoordinates(layout, corners, error)) {
                return failure(error);
            }
        } else if (operation == "transform" || operation == "normalize" || repair) {
            const auto selected = params.value("islands", std::vector<uint32_t>{});
            std::vector<uint32_t> vertices;
            if (params.contains("vertices")) {
                const auto& values = params.at("vertices");
                if (!values.is_array() || values.empty() ||
                    values.size() > layout.coordinates.size()) {
                    return failure("uv_invalid_selection: vertices must be a nonempty bounded array");
                }
                for (const auto& value : values) {
                    if (!value.is_number_integer() || value.get<int64_t>() < 0 ||
                        value.get<uint64_t>() >= layout.coordinates.size()) {
                        return failure("uv_invalid_vertex");
                    }
                    vertices.push_back(value.get<uint32_t>());
                }
            }
            const Vec2 scale = repair ? Vec2(operation == "flip_u" ? -1.0f : 1.0f,
                                             operation == "flip_v" ? -1.0f : 1.0f)
                                      : pair(params, "scale", Vec2(1, 1));
            const Vec2 pivot = operation == "swap_uv" ? Vec2() :
                (repair ? Vec2(0.5f, 0.5f) : pair(params, "pivot", Vec2(0.5f, 0.5f)));
            if (!transform(layout, selected, repair ? Vec2() : pair(params, "offset", Vec2()),
                    scale, pivot, repair ? 0.0f : params.value("degrees", 0.0f),
                    operation == "normalize", error, operation == "swap_uv",
                    params.contains("vertices") ? &vertices : nullptr)) {
                return failure(error);
            }
        } else if (operation == "project_view") {
            const auto camera = rtapi::g_ctx->scene.getActiveCamera();
            const auto& geometry = *mesh->geometry;
            if (!camera) {
                return failure("uv_projection_no_camera");
            }
            if (geometry.get_core_attribute_count(DNA::Attr::P) != layout.positions.size()) {
                return failure("uv_projection_missing_positions");
            }
            const Vec3* positions = geometry.get_positions();
            if (!positions) {
                return failure("uv_projection_missing_positions");
            }
            const std::vector<Vec3> world(positions, positions + layout.positions.size());
            if (!projectFromView(layout, world, camera->lookfrom,
                    camera->lookat - camera->lookfrom, camera->vup, error, camera->orthographic)) {
                return failure(error);
            }
        } else {
            if (layout.indices.size() / 3 > kSynchronousAtlasTriangleLimit) {
                return failure("uv_async_required: synchronous atlas limited to " +
                    std::to_string(kSynchronousAtlasTriangleLimit) + " triangles");
            }
            const int resolution = params.value("resolution", 2048);
            const int padding = params.value("padding", 8);
            if (resolution < 64 || resolution > 8192 || padding < 0 || padding > resolution / 8) {
                return failure("uv_invalid_atlas_options");
            }
            uint32_t preserved_faces = 0;
            // ★★★ Chart in WORLD units. P_orig is the unscaled mesh; a cube
            //   stretched to an 8 x 0.07 x 8 m floor slab got six equal charts
            //   (measured 2026-11-17: every face 0.106 of UV space, so the 64 m2
            //   top face had the same texels as a 0.5 m2 edge). xatlas sizes
            //   charts by the positions it is given, so give it the transformed
            //   ones -- the same source project_view already uses.
            std::vector<Vec3> local_positions;
            const auto& atlas_geometry = *mesh->geometry;
            const Vec3* world_positions = atlas_geometry.get_positions();
            const bool use_world = world_positions &&
                atlas_geometry.get_core_attribute_count(DNA::Attr::P) == layout.positions.size();
            if (use_world) {
                local_positions.swap(layout.positions);
                layout.positions.assign(world_positions, world_positions + local_positions.size());
            }
            const bool atlas_ok = atlas(layout, operation == "unwrap", uint32_t(resolution),
                                        uint32_t(padding), error, &preserved_faces);
            if (use_world) {
                // Restore the local snapshot (revision fingerprint), following any
                // seam splits the atlas introduced.
                std::vector<Vec3> restored;
                if (layout.source_vertices.size() == layout.positions.size()) {
                    restored.reserve(layout.positions.size());
                    for (uint32_t source : layout.source_vertices) {
                        restored.push_back(source < local_positions.size()
                                               ? local_positions[source] : Vec3());
                    }
                } else {
                    restored = local_positions;
                }
                layout.positions.swap(restored);
            }
            if (!atlas_ok) {
                return failure(error);
            }
            summary["atlas_world_scale"] = use_world;
            summary["atlas_preserved_faces"] = preserved_faces;
        }
        const bool topology_changed = before_indices != layout.indices;
        const bool changed = topology_changed || before != layout.coordinates;
        summary["topology_changed"] = topology_changed;
        summary["vertex_splits"] = layout.coordinates.size() - before.size();
        if (topology_changed) {
            auto candidate = DNA::remapGeometry(*mesh->geometry,
                layout.source_vertices, layout.indices, error);
            if (!candidate) {
                return failure(error);
            }
            Vec2* uv = candidate->get_uvs_mut();
            if (!uv) {
                return failure("uv_remap_missing_uv_buffer");
            }
            std::copy(layout.coordinates.begin(), layout.coordinates.end(), uv);
            commitGeometry(*rtapi::g_ctx, *rtapi::g_history, mesh, std::move(candidate), operation);
        } else if (changed) {
            auto command = std::make_unique<EditCommand>(mesh, std::move(before),
                std::move(layout.coordinates), operation);
            command->execute(*rtapi::g_ctx);
            rtapi::g_history->record(std::move(command));
        }
        summary["changed"] = changed;
        if (!capture(mesh, layout, error)) {
            return failure(error);
        }
        summary["revision"] = layout.revision;
        summary["vertices"] = layout.coordinates.size();
        summary["islands"] = layout.island_count;
        return summary;
    } catch (const std::exception& exception) {
        return failure(std::string("uv_invalid_request: ") + exception.what());
    }
}

} // namespace UV
