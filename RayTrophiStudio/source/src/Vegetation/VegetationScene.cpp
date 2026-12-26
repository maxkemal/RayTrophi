#include "Vegetation/VegetationScene.h"
#include "Vegetation/VegetationScatter.h"
#include "Vegetation/VegetationAsset.h"
#include "Vegetation/PlantCard.h"
#include "Vegetation/PlantWind.h"
#include "globals.h"
#include "Vegetation/VegetationVariants.h"
#include "Api/RtApiVegetation.h"
#include "../Api/RtApiInternal.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "Texture.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_ui.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <mutex>
#include <random>

namespace {
using json = nlohmann::json;
using PlantMesh = std::shared_ptr<TriangleMesh>;
using WeakMesh = std::weak_ptr<TriangleMesh>;

// PlantMesh ownership survives rename and history operations. Never retain a closed project.
std::mutex bindingsMutex;
std::map<WeakMesh, json, std::owner_less<WeakMesh>> bindings;

json binding(const PlantMesh& mesh) {
    std::lock_guard lock(bindingsMutex);
    auto it = bindings.find(mesh);
    return it == bindings.end() ? json() : it->second;
}

void attach(const PlantMesh& mesh, const json& value) {
    PlantCard::restore(mesh, value);
    std::lock_guard lock(bindingsMutex);
    if (bindings.size() % 64 == 0) {
        std::erase_if(bindings, [](const auto& pair) { return pair.first.expired(); });
    }
    bindings[mesh] = value;
}

std::string newId() {
    std::random_device random;
    std::string id = "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx";
    for (char& c : id) {
        if (c == 'x' || c == 'y') {
            unsigned digit = random() & 15u;
            if (c == 'y') {
                digit = 8u | (digit & 3u);
            }
            c = "0123456789abcdef"[digit];
        }
    }
    return id;
}

PlantMesh findMesh(UIContext& ctx, const std::string& name) {
    if (name.rfind("plant:", 0) == 0) {
        return Vegetation::resolveSource(ctx, name);
    }
    if (ctx.scene.isEditorPendingDeleteObjectName(name)) {
        return {};
    }
    for (const auto& object : ctx.scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (mesh && mesh->nodeName == name && !mesh->transient) {
            return mesh;
        }
    }
    return {};
}

std::shared_ptr<Texture> texture(const Vegetation::Image& image, TextureType type,
                                 const std::string& key, float cutoff = 0.0f) {
    auto pixels = image.rgba;
    for (size_t i = 3; i < pixels.size(); i += 4) {
        pixels[i] = cutoff > 0.0f
            ? static_cast<uint8_t>(std::min(255.0f, pixels[i] * (0.5f / cutoff) + 0.5f))
            : 255;
    }
    return std::make_shared<Texture>(image.size, image.size, 4, pixels, type,
                                     "generated_tex_" + key + ".png");
}

// A user material may already own the requested name. Reuse only our generated
// albedo, and let addUniqueMaterial allocate a distinct name on collision.
uint16_t generatedId(const std::string& key) {
    auto& manager = MaterialManager::getInstance();
    const auto id = manager.getMaterialID(key);
    if (id != MaterialManager::INVALID_MATERIAL_ID) {
        const auto mat = std::dynamic_pointer_cast<PrincipledBSDF>(manager.getMaterialShared(id));
        if (mat && mat->albedoProperty.texture && mat->albedoProperty.texture->is_loaded() &&
            mat->albedoProperty.texture->name.ends_with("generated_tex_" + key + "_base.png")) {
            return id;
        }
    }
    return MaterialManager::INVALID_MATERIAL_ID;
}

// Tree recipes store a 0..3 back-light gain. Split the diffuse energy
// between the two sides without turning a leaf into refractive glass.
// A unit gain sends 25% through, and the maximum retains half on the front.
float leafShare(const Vegetation::Material& source) {
    if (source.slot != Vegetation::Slot::Leaf) {
        return 0.0f;
    }
    const float gain = std::clamp(source.translucent, 0.0f, 3.0f);
    return gain / (3.0f + gain);
}

uint16_t materialId(const Vegetation::Material& source, const std::string& key) {
    auto& manager = MaterialManager::getInstance();
    const auto existing = generatedId(key);
    if (existing != MaterialManager::INVALID_MATERIAL_ID) {
        return existing;
    }
    auto mat = std::make_shared<PrincipledBSDF>();
    mat->albedoProperty.color = Vec3(1.0f);
    mat->translucent = leafShare(source);
    mat->albedoProperty.texture = texture(source.albedo, TextureType::Albedo,
                                          key + "_base", source.alphaCutoff);
    if (source.alphaCutoff > 0.0f) {
        mat->coverage.alphaCutout = true;
        mat->opacityProperty.texture = mat->albedoProperty.texture;
    }
    mat->roughnessProperty.intensity = 1.0f;
    mat->roughnessProperty.texture = texture(source.orm, TextureType::Roughness, key + "_orm");
    mat->metallicProperty.texture = mat->roughnessProperty.texture;
    mat->metallicProperty.intensity = 0.0f;
    mat->normalProperty.intensity = 1.0f;
    mat->normalProperty.texture = texture(source.normal, TextureType::Normal, key + "_normal");
    const auto id = manager.addUniqueMaterial(key, mat);
    if (id != MaterialManager::INVALID_MATERIAL_ID) {
        g_materials_dirty = true;
    }
    return id;
}

void attachCard(const Vegetation::PreviewCache& cache, json& data) {
    using Cache = Vegetation::PreviewCache;
    constexpr int width = Cache::cardPitch * Cache::atlasColumns;
    constexpr int height = Cache::cardPitch * Cache::atlasRows;
    if (cache.runtimeAtlas.size() != width * height * 4) {
        return;
    }
    uint64_t hash = 14695981039346656037ull;
    for (auto byte : cache.runtimeAtlas) {
        hash = (hash ^ byte) * 1099511628211ull;
    }
    const std::string key = "Plant_Card1_" + std::to_string(hash);
    auto& manager = MaterialManager::getInstance();
    auto id = generatedId(key);
    if (id == MaterialManager::INVALID_MATERIAL_ID) {
        auto mat = std::make_shared<PrincipledBSDF>();
        mat->albedoProperty.color = Vec3(1.0f);
        mat->albedoProperty.texture = std::make_shared<Texture>(
            width, height, 4, cache.runtimeAtlas, TextureType::Albedo,
            "generated_tex_" + key + "_base.png");
        mat->coverage.alphaCutout = true;
        mat->opacityProperty.texture = mat->albedoProperty.texture;
        mat->roughnessProperty.intensity = 1.0f;
        mat->metallicProperty.intensity = 0.0f;
        id = manager.addUniqueMaterial(key, mat);
        if (id == MaterialManager::INVALID_MATERIAL_ID) {
            return; // Keep the profile proxy if the shared table is full.
        }
        g_materials_dirty = true;
    }
    data["card_material"] = manager.getMaterialName(id);
}

PlantMesh makeMesh(const Vegetation::PreviewCache& cache, json& keys) {
    auto mesh = std::make_shared<TriangleMesh>();
    auto& geo = *mesh->geometry;
    geo.resize_vertices(cache.vertices);
    for (const char* attr : {"P", "P_orig", "N", "N_orig", "Cd"}) {
        geo.add_attribute<Vec3>(attr);
    }
    geo.add_attribute<Vec2>("uv");
    geo.add_attribute<uint16_t>("materialID");
    auto p = geo.get_attribute_data_mut<Vec3>("P");
    auto n = geo.get_attribute_data_mut<Vec3>("N");
    auto origP = geo.get_attribute_data_mut<Vec3>("P_orig");
    auto origN = geo.get_attribute_data_mut<Vec3>("N_orig");
    auto cd = geo.get_attribute_data_mut<Vec3>("Cd");
    auto uv = geo.get_attribute_data_mut<Vec2>("uv");
    auto ids = geo.get_attribute_data_mut<uint16_t>("materialID");
    geo.indices.reserve(cache.triangles * 3);
    uint32_t offset = 0;
    for (const auto& part : cache.plant.parts) {
        const auto& materials = cache.plant.materials;
        auto it = std::find_if(materials.begin(), materials.end(), [&](const auto& m) {
            return m.slot == part.slot;
        });
        if (it == materials.end()) {
            return {};
        }
        const auto id = materialId(*it, keys.at(it - materials.begin()).get<std::string>());
        if (id == MaterialManager::INVALID_MATERIAL_ID) {
            return {};
        }
        keys.at(it - materials.begin()) = MaterialManager::getInstance().getMaterialName(id);
        for (auto index : part.indices) {
            geo.indices.push_back(offset + index);
        }
        for (size_t i = 0; i < part.position.size() / 3; ++i, ++offset) {
            auto xyz = [i](const std::vector<float>& data) {
                return Vec3(data[3 * i], data[3 * i + 1], data[3 * i + 2]);
            };
            origP[offset] = p[offset] = xyz(part.position);
            origN[offset] = n[offset] = xyz(part.normal);
            cd[offset] = part.color.empty() ? Vec3(1.0f) : xyz(part.color);
            uv[offset] = Vec2(part.uv[2 * i], 1.0f - part.uv[2 * i + 1]);
            ids[offset] = id;
        }
    }
    return mesh;
}

// Match the static RTP mesh path. Original arrays are always object-local.
void updateWorld(const PlantMesh& mesh) {
    if (!mesh->transform) {
        return;
    }
    auto& geo = *mesh->geometry;
    const auto world = mesh->transform->getFinal();
    const auto normal = mesh->transform->getNormalTransform();
    auto p = geo.get_positions_mut();
    auto n = geo.get_normals_mut();
    const auto localP = geo.get_positions_orig();
    const auto localN = geo.get_normals_orig();
    for (size_t i = 0; i < geo.get_vertex_count(); ++i) {
        p[i] = world.transform_point(localP[i]);
        n[i] = normal.transform_vector(localN[i]).normalize();
    }
}

class EditPlant final : public SceneCommand {
    PlantMesh mesh;
    std::shared_ptr<DNA::GeometryDetail> alternate;
    json recipe;

public:
    EditPlant(PlantMesh target, const PlantMesh& next, json value)
        : mesh(target), alternate(next->geometry), recipe(std::move(value)) {}

    void execute(UIContext& ctx) override {
        auto prior = binding(mesh);
        {
            // Keep vertex counts, offsets and backing arrays consistent for the
            // entire async build, including rapid undo/redo of different seeds.
            std::lock_guard topologyLock(Vegetation::topologyMutex());
            mesh->geometry.swap(alternate);
            updateWorld(mesh);
            mesh->local_bvh.reset();
            mesh->build_local_bvh();
        }
        attach(mesh, recipe);
        recipe.swap(prior);
        Vegetation::refreshLinked(ctx, mesh);
        ctx.scene.requestUiMeshCacheRebuild();
        scheduleSceneMutationRebuilds(ctx, true);
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    void undo(UIContext& ctx) override { execute(ctx); }
    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return "Edit plant " + mesh->nodeName; }
    bool isHeavyGeometry() const override { return true; }
    size_t getTriangleCount() const override {
        return (alternate->indices.size() + mesh->geometry->indices.size()) / 3;
    }
};
} // namespace

namespace Vegetation {
PlantMesh windTarget(UIContext& ctx, const std::string& key) {
    if (!key.starts_with("plant:") || key.size() == 6) {
        return {};
    }
    const auto id = key.substr(6);
    // Linked snapshots share the recipe UUID. Only a live world object can
    // receive a direct edit, even when a detached source still exists.
    const auto& objects = ctx.scene.world.objects;
    std::lock_guard lock(bindingsMutex);
    for (const auto& [owner, data] : bindings) {
        if (!data.contains("source_id") || data.at("source_id") != id) {
            continue;
        }
        auto mesh = owner.lock();
        if (mesh && !mesh->transient && !ctx.scene.isEditorPendingDeleteObjectName(mesh->nodeName) &&
            std::find(objects.begin(), objects.end(), mesh) != objects.end()) {
            return mesh;
        }
    }
    return {};
}

std::mutex& topologyMutex() {
    static std::mutex mutex;
    return mutex;
}

json readBinding(const MeshHandle& mesh) {
    return binding(mesh);
}

void copyBinding(const MeshHandle& source, const MeshHandle& target) {
    auto value = binding(source);
    if (value.is_object()) {
        attach(target, value);
    }
}

PlantMesh makeVariantMesh(const PreviewCache& cache, const json& prepared,
                          const std::string& name) {
    auto keys = prepared.at("materials");
    auto mesh = makeMesh(cache, keys);
    if (!mesh) {
        return {};
    }
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();
    auto parameters = prepared.at("recipe");
    parameters.erase("species");
    json data = {{"schema", 1}, {"source_id", newId()}, {"revision", 1},
                 {"generator", cache.plant.generatorVersion}, {"species", prepared.at("species")},
                 {"parameters", std::move(parameters)}, {"materials", std::move(keys)}};
    if (!cache.plant.treeLod.empty()) {
        data["tree_lod"] = cache.plant.treeLod;
    }
    attachCard(cache, data);
    attach(mesh, data);
    return mesh;
}

void saveSceneMesh(json& records, size_t ordinal, const PlantMesh& mesh) {
    auto value = binding(mesh);
    if (value.is_object()) {
        PlantWind::save(mesh, value);
        records[std::to_string(ordinal)]["vegetation"] = std::move(value);
    }
}

void loadSceneMesh(const json& records, size_t ordinal, const PlantMesh& mesh) {
    auto row = records.find(std::to_string(ordinal));
    if (row == records.end() || !row->contains("vegetation")) {
        return;
    }
    const auto& value = row->at("vegetation");
    if (value.is_object()) {
        attach(mesh, value); // Preserve unknown versions even when editing is unavailable.
    }
}

void duplicateSceneMesh(const PlantMesh& source, const PlantMesh& copy) {
    auto value = binding(source);
    if (value.is_object()) {
        value["source_id"] = newId();
        value["revision"] = 1;
        PlantWind::save(source, value);
        PlantWind::restore(copy, value);
        attach(copy, value);
    }
}
} // namespace Vegetation

namespace rtapi {
Result vegetationSceneGet(const std::string& object, json& out) {
    if (!g_ctx) {
        return notBound();
    }
    auto name = object;
    if (name.empty()) {
        for (const auto& item : listSelection()) {
            if (item.primary && item.type == "object") {
                name = item.name;
                break;
            }
        }
    }
    auto mesh = findMesh(*g_ctx, name);
    auto value = binding(mesh);
    if (mesh && value.is_object()) {
        PlantWind::save(mesh, value);
    }
    if (!mesh || !value.is_object()) {
        return Result::fail("Select a plant created with Add to scene.");
    }
    if (value["schema"] != 1 || !value["source_id"].is_string() || value["source_id"] == "" ||
        !value["revision"].is_number_integer() || !value["parameters"].is_object() ||
        !value["species"].is_string() || !value["generator"].is_string()) {
        return Result::fail("Unsupported plant recipe. The baked mesh is still available.");
    }
    value["object"] = name;
    value["links"] = Vegetation::linkedGroups(value.at("source_id").get<std::string>());
    value["display_name"] = mesh->nodeName;
    out = std::move(value);
    return Result::success();
}

Result vegetationPrepareScene(const json& request, Vegetation::PreviewCache& cache,
                              json& out, const std::atomic<bool>* cancel) {
    auto invalid = [&](const std::string& field, const char* reason) {
        out = {{"field", field}};
        return Result::fail(field + ": " + reason);
    };
    if (!request.is_object()) {
        return invalid("request", "expected an object");
    }
    const bool edit = request.contains("object") || request.contains("source_id") ||
                      request.contains("revision");
    for (auto it = request.begin(); it != request.end(); ++it) {
        const auto& k = it.key();
        if (k == "species" || k == "parameters" ||
            (edit && (k == "object" || k == "source_id" || k == "revision")) ||
            (!edit && (k == "name" || k == "position"))) {
            continue;
        }
        return invalid(k, "unexpected field for this scene operation");
    }
    if (edit) {
        for (auto key : {"object", "source_id"}) {
            if (!request.contains(key) || !request[key].is_string() || request[key] == "") {
                return invalid(key, "required for editing");
            }
        }
        if (!request.contains("revision") || !request["revision"].is_number_integer() ||
            request["revision"] < 1 || request["revision"] >= INT_MAX) {
            return invalid("revision", "expected a positive revision from scene_get");
        }
        if (!request.contains("parameters")) {
            return invalid("parameters", "supply the complete set of overrides");
        }
    }
    if (request.contains("position")) {
        const auto& pos = request["position"];
        if (!pos.is_array() || pos.size() != 3) {
            return invalid("position", "expected [x, y, z]");
        }
        for (auto& v : pos) {
            if (!v.is_number() || !std::isfinite(v.get<float>())) {
                return invalid("position", "expected finite coordinates");
            }
        }
    }
    if (request.contains("name") && request["name"].is_string()) {
        const auto& name = request["name"].get_ref<const std::string&>();
        if (name.rfind("plant:", 0) == 0) {
            return invalid("name", "The plant: prefix is reserved for source references.");
        }
        if (name.size() > 160 || std::any_of(name.begin(), name.end(),
                [](unsigned char c) { return c < 32; })) {
            return invalid("name", "use up to 160 bytes without control characters");
        }
    }
    json build = request;
    build["save"] = false;
    auto result = vegetationBuild(build, out, cancel, &cache);
    if (!result.ok) {
        return result;
    }
    if (!cache.bakeRuntimeAtlas(cancel)) {
        return Result::fail("Plant atlas preparation cancelled.");
    }
    // Geometry-only changes reuse the same maps, including during undo and redo.
    for (const auto& mat : cache.plant.materials) {
        uint64_t hash = 14695981039346656037ull;
        for (auto image : {&mat.albedo, &mat.normal, &mat.orm}) {
            for (auto byte : image->rgba) {
                hash = (hash ^ byte) * 1099511628211ull;
            }
        }
        // Keep legacy opaque keys, but never reuse a leaf with different optics.
        const float share = leafShare(mat);
        if (share > 0.0f) {
            hash = (hash ^ 0x514C4601u) * 1099511628211ull;
            hash = (hash ^ std::bit_cast<uint32_t>(share)) * 1099511628211ull;
        }
        std::string slot = mat.slot == Vegetation::Slot::Bark ? "Bark_" : "Leaf_";
        out["materials"].push_back("Plant_" + slot + std::to_string(hash));
    }
    out["request"] = request;
    return Result::success();
}

Result vegetationCommitScene(const Vegetation::PreviewCache& cache, json& out) {
    if (!g_ctx || !g_history) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("Scene locked during final render.");
    }
    const auto& request = out.at("request");
    const bool edit = request.contains("object");
    PlantMesh target;
    std::string name;
    if (edit) {
        name = request.at("object").get<std::string>();
        json current;
        auto status = vegetationSceneGet(name, current);
        if (!status.ok) {
            return status;
        }
        if (current["source_id"] != request.at("source_id") ||
            current["revision"] != request.at("revision")) {
            return Result::fail("The plant changed. Reopen it with Edit selected.");
        }
        if (current["generator"] != cache.plant.generatorVersion) {
            return Result::fail("Generator version changed. Create a separate plant to upgrade.");
        }
        target = findMesh(*g_ctx, name);
    } else {
        auto base = request.value("name", "");
        if (base.empty()) {
            base = out.at("species").get<std::string>();
        }
        name = base;
        for (int i = 1; objectExists(name) || g_ctx->scene.isEditorPendingDeleteObjectName(name); ++i) {
            name = base + "." + std::to_string(i);
        }
    }
    auto mesh = makeMesh(cache, out.at("materials"));
    if (!mesh) {
        return Result::fail("Missing plant material.");
    }
    json data = {{"schema", 1}, {"source_id", edit ? request.at("source_id").get<std::string>() : newId()},
                 {"revision", edit ? request.at("revision").get<int>() + 1 : 1},
                 {"generator", cache.plant.generatorVersion}, {"species", out["species"]},
                 {"parameters", out["recipe"]}, {"materials", out["materials"]}};
    data["parameters"].erase("species");
    if (!cache.plant.treeLod.empty()) {
        data["tree_lod"] = cache.plant.treeLod;
    }
    attachCard(cache, data);
    if (edit) {
        g_history->executeAndRecord(*g_ctx, std::make_unique<EditPlant>(target, mesh, data));
    } else {
        mesh->nodeName = name;
        mesh->transform = std::make_shared<Transform>();
        if (request.contains("position")) {
            auto& p = request.at("position");
            mesh->transform->position = Vec3(p[0].get<float>(), p[1].get<float>(), p[2].get<float>());
        }
        mesh->transform->updateMatrix();
        updateWorld(mesh);
        mesh->build_local_bvh();
        attach(mesh, data);
        g_history->executeAndRecord(*g_ctx, std::make_unique<AddObjectCommand>(mesh));
    }
    data["object"] = name;
    data["links"] = Vegetation::linkedGroups(data.at("source_id").get<std::string>());
    data["display_name"] = target ? target->nodeName : mesh->nodeName;
    data["stats"] = std::move(out["stats"]);
    data["adjusted"] = std::move(out["adjusted"]);
    out = std::move(data);
    return Result::success();
}
} // namespace rtapi
