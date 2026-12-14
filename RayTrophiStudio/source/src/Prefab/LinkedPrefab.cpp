#include "Prefab/LinkedPrefab.h"

#include "../Api/RtApiInternal.h"
#include "Api/RtApiLinkedPrefab.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "GeometryNodesV2.h"
#include "MaterialManager.h"
#include "Prefab/PrefabSource.h"
#include "ProjectManager.h"
#include "SceneCommand.h"
#include "Transform.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include "Api/RtApiMaterial.h"
#include "Api/RtApiCore.h"

namespace {

using json = nlohmann::json;
using Mesh = std::shared_ptr<TriangleMesh>;

constexpr std::size_t kMaxSources = 64;
constexpr std::size_t kMaxMembers = 64;
constexpr std::size_t kMaxSourceBytes = 16u * 1024u * 1024u;

struct Link {
    std::string instance;
    std::string member;
    Vec3 offset;
    bool pinned = false;
    std::set<std::size_t> material_pins;
};

struct MeshLink {
    std::weak_ptr<TriangleMesh> mesh;
    Link link;
};

std::mutex registry_mutex;
json sources = json::object();
std::unordered_map<const TriangleMesh *, MeshLink> links;

std::optional<Link> meshLink(const TriangleMesh &mesh) {
    const std::lock_guard lock(registry_mutex);
    const auto found = links.find(&mesh);
    if (found == links.end() || found->second.mesh.expired()) {
        return std::nullopt;
    }
    return found->second.link;
}

void setMeshLink(const Mesh &mesh, const std::optional<Link> &link) {
    const std::lock_guard lock(registry_mutex);
    if (link) {
        links.insert_or_assign(mesh.get(), MeshLink{mesh, *link});
    } else {
        links.erase(mesh.get());
    }
}

json definition(const std::string &id) {
    const std::lock_guard lock(registry_mutex);
    return sources.value(id, json());
}

void putSource(const std::string &id, const json &source) {
    const std::lock_guard lock(registry_mutex);
    if (source.is_null()) {
        sources.erase(id);
    } else {
        sources[id] = source;
    }
}

void putDefaults(const std::string &id, const json &poses, const json &materials) {
    const std::lock_guard lock(registry_mutex);
    if (auto source = sources.find(id); source != sources.end()) {
        (*source)["poses"] = poses;
        if (materials.empty()) {
            source->erase("materials");
        } else {
            (*source)["materials"] = materials;
        }
    }
}

json allPoses() {
    const std::lock_guard lock(registry_mutex);
    json result = json::object();
    for (const auto &[id, source] : sources.items()) {
        result[id] = source["poses"];
    }
    return result;
}

bool readOffset(const json &value, Vec3 &offset) {
    if (!value.is_array() || value.size() != 3) {
        return false;
    }
    for (const auto &item : value) {
        if (!item.is_number() || !std::isfinite(item.get<double>()) ||
            std::abs(item.get<double>()) > 1000000.0) {
            return false;
        }
    }
    offset = Vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    return true;
}

json encodePose(const Matrix4x4 &matrix) {
    json result = json::array();
    for (const auto &row : matrix.m) {
        for (const float value : row) {
            result.push_back(value);
        }
    }
    return result;
}

bool readPose(const json &value, Matrix4x4 &matrix) {
    if (!value.is_array() || value.size() != 16) {
        return false;
    }
    for (std::size_t index = 0; index < 16; ++index) {
        if (!value[index].is_number()) {
            return false;
        }
        const auto number = value[index].get<float>();
        if (!std::isfinite(number)) {
            return false;
        }
        matrix.m[index / 4][index % 4] = number;
    }
    return matrix.m[3][0] == 0.f && matrix.m[3][1] == 0.f &&
           matrix.m[3][2] == 0.f && matrix.m[3][3] == 1.f;
}

Matrix4x4 pose(const json &value) {
    Matrix4x4 matrix;
    if (!readPose(value, matrix)) {
        throw std::invalid_argument("invalid linked prefab transform");
    }
    return matrix;
}

Matrix4x4 offsetPose(Matrix4x4 matrix, const Vec3 &offset) {
    matrix.m[0][3] += offset.x;
    matrix.m[1][3] += offset.y;
    matrix.m[2][3] += offset.z;
    return matrix;
}

bool samePose(const Matrix4x4 &a, const Matrix4x4 &b) {
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            if (std::abs(a.m[r][c] - b.m[r][c]) > 0.0001f) {
                return false;
            }
        }
    }
    return true;
}

bool validMaterials(const json &layout, std::size_t vertex_count) {
    if (!layout.is_object() || !layout.contains("names") || !layout["names"].is_array()) {
        return false;
    }
    const auto &names = layout["names"];
    if (names.empty() || names.size() >= MaterialManager::INVALID_MATERIAL_ID) {
        return false;
    }
    for (const auto &name : names) {
        if (!name.is_string() || name.get_ref<const std::string &>().empty()) {
            return false;
        }
    }
    const auto vertices = layout.find("vertex_slots");
    if (names.size() == 1) {
        return vertices == layout.end();
    }
    if (vertices == layout.end() || !vertices->is_array() || vertices->size() != vertex_count) {
        return false;
    }
    std::vector<bool> used(names.size(), false);
    for (const auto &vertex : *vertices) {
        if (!vertex.is_number_unsigned() || vertex.get<std::size_t>() >= names.size()) {
            return false;
        }
        used[vertex.get<std::size_t>()] = true;
    }
    return std::all_of(used.begin(), used.end(), [](bool slot_used) { return slot_used; });
}

bool validSource(const json &value) {
    if (!value.is_object() || !value.contains("blueprint") || !value.contains("poses") ||
        !value["blueprint"].is_object() || !value["poses"].is_object()) {
        return false;
    }
    const auto meshes = value["blueprint"].find("meshes");
    const auto &poses = value["poses"];
    const auto materials = value.find("materials");
    if (materials != value.end() && !materials->is_object()) {
        return false;
    }
    if (meshes == value["blueprint"].end() || !meshes->is_array() ||
        meshes->empty() || meshes->size() > kMaxMembers || meshes->size() != poses.size()) {
        return false;
    }
    std::set<std::string> names;
    for (const auto &mesh : *meshes) {
        if (!mesh.is_object() || !mesh.contains("name") || !mesh["name"].is_string()) {
            return false;
        }
        const auto name = mesh["name"].get<std::string>();
        Matrix4x4 matrix;
        if (!Blueprint::validMeshName(name) || !names.insert(name).second ||
            !poses.contains(name) || !readPose(poses[name], matrix)) {
            return false;
        }
        if (materials != value.end() && materials->contains(name) &&
            (!mesh.contains("positions") || !mesh["positions"].is_array() ||
             !validMaterials(materials->at(name), mesh["positions"].size()))) {
            return false;
        }
    }
    if (materials != value.end()) {
        for (const auto &[name, layout] : materials->items()) {
            if (!names.contains(name)) {
                return false;
            }
        }
    }
    return true;
}

struct Member {
    Mesh mesh;
    Link link;
};

const json *findMaterialLayout(const json &source, const std::string &member) {
    const auto materials = source.find("materials");
    if (materials == source.end()) {
        return nullptr;
    }
    const auto layout = materials->find(member);
    return layout != materials->end() ? &*layout : nullptr;
}

json legacyMaterialLayout() {
    return {{"names", json::array({MaterialManager::getInstance().getMaterialName(0)})}};
}

std::size_t vertexSlot(const json *vertices, std::size_t vertex) {
    return vertices ? (*vertices)[vertex].get<std::size_t>() : 0;
}

const json *vertexSlots(const json &layout) {
    const auto vertices = layout.find("vertex_slots");
    return vertices == layout.end() ? nullptr : &*vertices;
}

const uint16_t *materialData(const Mesh &mesh, const json &layout) {
    if (!mesh->geometry) {
        return nullptr;
    }
    const auto count = mesh->geometry->get_vertex_count();
    const auto *vertices = vertexSlots(layout);
    if (count == 0 || (vertices && vertices->size() != count)) {
        return nullptr;
    }
    return mesh->geometry->get_material_ids();
}

std::vector<std::string> currentMaterials(const Mesh &mesh, const json &layout) {
    const auto *ids = materialData(mesh, layout);
    if (!ids) {
        return {};
    }
    const auto *vertices = vertexSlots(layout);
    struct SlotMaterial {
        uint16_t id = MaterialManager::INVALID_MATERIAL_ID;
        bool found = false;
        bool mixed = false;
    };
    std::vector<SlotMaterial> slots(layout.at("names").size());
    for (std::size_t v = 0; v < mesh->geometry->get_vertex_count(); ++v) {
        auto &slot = slots[vertexSlot(vertices, v)];
        if (!slot.found) {
            slot.id = ids[v];
            slot.found = true;
        }
        slot.mixed |= slot.id != ids[v];
    }
    std::vector<std::string> names;
    auto &manager = MaterialManager::getInstance();
    for (const auto &slot : slots) {
        names.push_back(slot.mixed ? std::string() : manager.getMaterialName(slot.id));
    }
    return names;
}

json materialStatus(const Member &member, const json &layout) {
    const auto current = currentMaterials(member.mesh, layout);
    json slots = json::array();
    for (std::size_t slot = 0; slot < current.size(); ++slot) {
        const auto &base = layout.at("names")[slot].get_ref<const std::string &>();
        slots.push_back({{"slot", slot}, {"material", current[slot]}, {"source_material", base},
            {"overridden", member.link.material_pins.contains(slot) || base != current[slot]}});
    }
    return slots;
}

using Instances = std::map<std::string, std::vector<Member>>;

Instances sceneInstances(const SceneData &scene) {
    Instances result;
    for (const auto &object : scene.world.objects) {
        if (!object || !object->isTriangleMesh()) {
            continue;
        }
        auto mesh = std::static_pointer_cast<TriangleMesh>(object);
        if (mesh->transient || !mesh->transform ||
            scene.isEditorPendingDeleteObjectName(mesh->nodeName)) {
            continue;
        }
        if (auto link = meshLink(*mesh)) {
            result[link->instance].push_back({std::move(mesh), std::move(*link)});
        }
    }
    return result;
}

json status(const SceneData &scene) {
    const auto instances = sceneInstances(scene);
    const auto legacy = legacyMaterialLayout();
    const std::lock_guard lock(registry_mutex);
    json result{{"sources", json::array()}, {"instances", json::array()}};
    for (const auto &[id, value] : sources.items()) {
        json members = json::array();
        for (const auto &[member, matrix] : value.at("poses").items()) {
            members.push_back(member);
        }
        result["sources"].push_back({{"id", id}, {"members", std::move(members)}});
    }
    const json no_poses = json::object();
    for (const auto &[id, members] : instances) {
        const auto &source = members.front().mesh->prefabSourceId;
        const auto definition = sources.find(source);
        const auto &defaults = definition == sources.end() ? no_poses : definition->at("poses");
        json records = json::array();
        for (const auto &member : members) {
            const auto base = defaults.find(member.link.member);
            const bool overridden = base != defaults.end() && (member.link.pinned ||
                !samePose(member.mesh->transform->base, offsetPose(pose(*base), member.link.offset)));
            json material_slots = json::array();
            if (base != defaults.end()) {
                const auto *layout = findMaterialLayout(*definition, member.link.member);
                material_slots = materialStatus(member, layout ? *layout : legacy);
            }
            records.push_back({{"member", member.link.member}, {"object", member.mesh->nodeName},
                               {"overridden", overridden},
                               {"material_slots", std::move(material_slots)}});
        }
        result["instances"].push_back({{"id", id}, {"source", source},
            {"source_missing", defaults.empty()}, {"members", std::move(records)}});
    }
    return result;
}

#ifndef RT_PLAYER
struct PoseEdit {
    Mesh mesh;
    TransformState before;
    TransformState after;
};

struct MaterialEdit {
    Mesh mesh;
    std::vector<uint16_t> before;
    std::vector<uint16_t> after;
};

uint16_t requireMaterial(const std::string &name) {
    auto &manager = MaterialManager::getInstance();
    const auto id = manager.getMaterialID(name);
    if (name.empty() || !manager.getMaterial(id)) {
        throw std::invalid_argument("unknown project material: " + name);
    }
    return id;
}

json captureMaterials(const Mesh &mesh) {
    if (!mesh->geometry) {
        throw std::invalid_argument("flat geometry unavailable for " + mesh->nodeName);
    }
    auto &manager = MaterialManager::getInstance();
    const auto *ids = mesh->geometry->get_material_ids();
    if (!ids) {
        throw std::invalid_argument("material IDs unavailable for " + mesh->nodeName);
    }
    json names = json::array();
    std::unordered_map<uint16_t, std::size_t> slots;
    const auto count = mesh->geometry->get_vertex_count();
    for (std::size_t v = 0; v < count; ++v) {
        if (slots.emplace(ids[v], slots.size()).second) {
            const auto name = manager.getMaterialName(ids[v]);
            if (name.empty()) {
                if (ids[v] == 0 && std::all_of(ids, ids + count,
                                               [](uint16_t id) { return id == 0; })) {
                    return nullptr;
                }
                throw std::invalid_argument("unregistered material on " + mesh->nodeName);
            }
            names.push_back(name);
        }
    }
    json layout{{"names", std::move(names)}};
    if (slots.size() > 1) {
        auto &vertices = layout["vertex_slots"] = json::array();
        vertices.get_ref<json::array_t &>().reserve(count);
        for (std::size_t v = 0; v < count; ++v) {
            vertices.push_back(slots.at(ids[v]));
        }
    }
    return layout;
}

void planMaterialEdit(const Member &member, const json &layout,
                      const std::map<std::size_t, uint16_t> &replacements,
                      std::vector<MaterialEdit> &edits) {
    if (replacements.empty()) {
        return;
    }
    const auto *ids = materialData(member.mesh, layout);
    if (!ids) {
        throw std::invalid_argument("prefab material slots unavailable on " + member.mesh->nodeName);
    }
    const auto count = member.mesh->geometry->get_vertex_count();
    const auto *vertices = vertexSlots(layout);
    std::vector<uint16_t> before(ids, ids + count);
    auto after = before;
    for (std::size_t v = 0; v < count; ++v) {
        const auto replacement = replacements.find(vertexSlot(vertices, v));
        if (replacement != replacements.end()) {
            after[v] = replacement->second;
        }
    }
    if (before != after) {
        edits.push_back({member.mesh, std::move(before), std::move(after)});
    }
}

class LinkedEdit final : public SceneCommand {
public:
    LinkedEdit(std::string label, std::function<void(bool)> edit, std::vector<PoseEdit> poses,
               std::vector<MaterialEdit> materials)
        : label_(std::move(label)), edit_(std::move(edit)), poses_(std::move(poses)),
          materials_(std::move(materials)) {}

    void execute(UIContext &context) override { apply(context, true); }
    void undo(UIContext &context) override { apply(context, false); }
    Type getType() const override { return Type::Generic; }
    std::string getDescription() const override { return label_; }

private:
    void apply(UIContext &context, bool forward) {
        edit_(forward);
        for (const auto &change : poses_) {
            TransformCommand transform(change.mesh->nodeName, change.before, change.after);
            if (forward) {
                transform.execute(context);
            } else {
                transform.undo(context);
            }
        }
        for (const auto &change : materials_) {
            const auto &ids = forward ? change.after : change.before;
            const auto &geometry = change.mesh->geometry;
            if (geometry && geometry->get_vertex_count() == ids.size()) {
                auto *target = geometry->get_attribute_data_mut<uint16_t>("materialID");
                if (target) {
                    std::copy(ids.begin(), ids.end(), target);
                }
            }
        }
        if (!materials_.empty()) {
            scheduleSceneMutationRebuilds(context, true);
        }
        ProjectManager::getInstance().markModified();
    }

    std::string label_;
    std::function<void(bool)> edit_;
    std::vector<PoseEdit> poses_;
    std::vector<MaterialEdit> materials_;
};

void record(std::string label, std::function<void(bool)> edit, std::vector<PoseEdit> poses = {},
            std::vector<MaterialEdit> materials = {}) {
    rtapi::g_history->executeAndRecord(*rtapi::g_ctx,
        std::make_unique<LinkedEdit>(std::move(label), std::move(edit), std::move(poses),
                                     std::move(materials)));
}

std::string requireId(const json &config, const char *key) {
    if (!config.contains(key) || !config[key].is_string() ||
        !PrefabSource::validId(config[key].get_ref<const std::string &>())) {
        throw std::invalid_argument(std::string(key) + " must match [a-z][a-z0-9_]{0,63}");
    }
    return config[key].get<std::string>();
}

void createSource(const json &config, const SceneData &scene) {
    const auto id = requireId(config, "id");
    const auto current = allPoses();
    if (current.contains(id) || current.size() >= kMaxSources) {
        throw std::invalid_argument("source already exists or source limit reached");
    }
    const auto names = config.find("names");
    if (config.size() != 2 || names == config.end() || !names->is_array() ||
        names->empty() || names->size() > kMaxMembers) {
        throw std::invalid_argument("source_create requires 1–64 flat mesh names");
    }
    std::map<std::string, Mesh> selected;
    for (const auto &name : *names) {
        if (!name.is_string() || !Blueprint::validMeshName(name.get_ref<const std::string &>()) ||
            !selected.emplace(name.get<std::string>(), nullptr).second) {
            throw std::invalid_argument("expected unique flat mesh names");
        }
    }
    for (const auto &object : scene.world.objects) {
        if (!object || !object->isTriangleMesh()) {
            continue;
        }
        auto mesh = std::static_pointer_cast<TriangleMesh>(object);
        auto found = selected.find(mesh->nodeName);
        if (found == selected.end() || scene.isEditorPendingDeleteObjectName(mesh->nodeName)) {
            continue;
        }
        if (found->second || mesh->transient || mesh->terrain_id >= 0 ||
            !mesh->transform || mesh->hasSkinWeights()) {
            throw std::invalid_argument("source requires an unambiguous static mesh: " +
                                        mesh->nodeName);
        }
        found->second = std::move(mesh);
    }
    Blueprint::MeshList meshes;
    json poses = json::object();
    for (const auto &name : *names) {
        const auto &mesh = selected.at(name.get_ref<const std::string &>());
        if (!mesh) {
            throw std::invalid_argument("flat mesh not found: " + name.get<std::string>());
        }
        poses[mesh->nodeName] = encodePose(mesh->transform->base);
        meshes.push_back(mesh);
    }
    auto blueprint = Blueprint::exportRestMeshes(meshes);
    json materials = json::object();
    for (const auto &mesh : meshes) {
        if (auto layout = captureMaterials(mesh); !layout.is_null()) {
            materials[mesh->nodeName] = std::move(layout);
        }
    }
    json source{{"blueprint", std::move(blueprint)}, {"poses", std::move(poses)},
                {"materials", std::move(materials)}};
    if (!validSource(source) || source.dump().size() > kMaxSourceBytes) {
        throw std::invalid_argument("source has an invalid transform or exceeds 16 MiB");
    }
    record("Create linked prefab source", [id, source = std::move(source)](bool forward) {
        putSource(id, forward ? source : json());
    });
}

rtapi::Result instantiate(const json &config, const Instances &instances) {
    const auto source_id = requireId(config, "source");
    const auto instance_id = requireId(config, "instance");
    Vec3 offset(0.f, 0.f, 0.f);
    if (config.size() != 2 + config.contains("offset") ||
        (config.contains("offset") && !readOffset(config["offset"], offset))) {
        return rtapi::Result::fail("offset must be three finite distances within ±1000000");
    }
    if (instances.contains(instance_id)) {
        return rtapi::Result::fail("instance already exists: " + instance_id);
    }
    auto source = definition(source_id);
    if (source.is_null()) {
        return rtapi::Result::fail("unknown linked prefab source: " + source_id);
    }
    auto document = std::move(source["blueprint"]);
    const auto poses = std::move(source["poses"]);
    std::vector<std::string> slots;
    for (auto &member : document["meshes"]) {
        slots.push_back(member["name"].get<std::string>());
        member["name"] = instance_id + "/" + slots.back();
    }
    {
        const std::lock_guard lock(registry_mutex);
        std::erase_if(links, [](const auto &entry) { return entry.second.mesh.expired(); });
    }
    json applied;
    return rtapi::applyLinkedBlueprint(document, source_id,
        [&](const Blueprint::MeshList &meshes) {
            for (std::size_t index = 0; index < meshes.size(); ++index) {
                const auto &mesh = meshes[index];
                const auto &slot = slots[index];
                mesh->transform->setBase(offsetPose(pose(poses.at(slot)), offset));
                GeometryNodesV2::rebakeFromOrig(*mesh);
                if (const auto *layout = findMaterialLayout(source, slot)) {
                    std::vector<uint16_t> defaults;
                    for (const auto &name : layout->at("names")) {
                        defaults.push_back(requireMaterial(name.get_ref<const std::string &>()));
                    }
                    const auto *vertices = vertexSlots(*layout);
                    auto *ids = mesh->geometry->get_attribute_data_mut<uint16_t>("materialID");
                    for (std::size_t v = 0; v < mesh->geometry->get_vertex_count(); ++v) {
                        ids[v] = defaults[vertexSlot(vertices, v)];
                    }
                }
            }
            for (std::size_t index = 0; index < meshes.size(); ++index) {
                setMeshLink(meshes[index], Link{instance_id, slots[index], offset});
            }
        }, applied);
}

using LinkEdits = std::map<Mesh, std::pair<Link, Link>>;

Link &editedLink(LinkEdits &links_to_edit, const Member &member) {
    return links_to_edit.try_emplace(member.mesh, member.link, member.link).first->second.second;
}

void setMaterialOverride(const json &config, const Instances &instances) {
    const auto id = requireId(config, "instance");
    const auto found = instances.find(id);
    if (config.size() != 4 || found == instances.end() || !config.contains("member") ||
        !config["member"].is_string() || !config.contains("slot") ||
        !config["slot"].is_number_integer() || !config.contains("material") ||
        !config["material"].is_string()) {
        throw std::invalid_argument("set_material requires {instance, member, slot, material}");
    }
    const auto &members = found->second;
    const auto member = std::find_if(members.begin(), members.end(), [&](const Member &entry) {
        return config["member"].get_ref<const std::string &>() == entry.link.member;
    });
    if (member == members.end()) {
        throw std::invalid_argument("unknown linked prefab member");
    }
    const auto source = definition(member->mesh->prefabSourceId);
    if (source.is_null() || !source.at("poses").contains(member->link.member)) {
        throw std::invalid_argument("linked prefab source member unavailable");
    }
    const auto *stored = findMaterialLayout(source, member->link.member);
    const auto legacy = legacyMaterialLayout();
    const auto &layout = stored ? *stored : legacy;
    const auto slot = config["slot"].get<uint64_t>();
    if (slot >= layout.at("names").size()) {
        throw std::invalid_argument("material slot is out of range");
    }
    const auto index = static_cast<std::size_t>(slot);
    const auto material = requireMaterial(config["material"].get_ref<const std::string &>());
    std::vector<MaterialEdit> edits;
    planMaterialEdit(*member, layout, {{index, material}}, edits);
    auto updated = member->link;
    const bool added = updated.material_pins.insert(index).second;
    if (added || !edits.empty()) {
        record("Set prefab material override", [before = *member, updated](bool forward) {
            setMeshLink(before.mesh, forward ? updated : before.link);
        }, {}, std::move(edits));
    }
}

void planInstanceMaterials(bool promote, const std::string &id, const Instances &instances,
                           const json &source, json &updated, LinkEdits &links_to_edit,
                           std::vector<MaterialEdit> &edits) {
    const auto &members = instances.at(id);
    const auto legacy = legacyMaterialLayout();
    for (const auto &member : members) {
        const auto &name = member.link.member;
        if (!source.at("poses").contains(name)) {
            continue;
        }
        const auto *stored = findMaterialLayout(source, name);
        const auto &layout = stored ? *stored : legacy;
        const auto &defaults = layout.at("names");
        const auto current = currentMaterials(member.mesh, layout);
        if (current.size() != defaults.size()) {
            throw std::invalid_argument("prefab material slots unavailable on " +
                                        member.mesh->nodeName);
        }

        std::map<std::size_t, uint16_t> replacements;
        for (std::size_t slot = 0; slot < current.size(); ++slot) {
            const auto &default_name = defaults[slot].get_ref<const std::string &>();
            if (member.link.material_pins.contains(slot)) {
                editedLink(links_to_edit, member).material_pins.erase(slot);
            }
            if (current[slot] == default_name) {
                continue;
            }
            if (promote) {
                if (current[slot].empty()) {
                    throw std::invalid_argument("assign one project material to slot " +
                        std::to_string(slot) + " on " + member.mesh->nodeName + " before Apply");
                }
                auto &changed = updated[name];
                if (changed.is_null()) {
                    changed = layout;
                }
                changed["names"][slot] = current[slot];
                replacements.emplace(slot, requireMaterial(current[slot]));
            } else {
                replacements.emplace(slot, requireMaterial(default_name));
            }
        }
        if (!promote) {
            planMaterialEdit(member, layout, replacements, edits);
            continue;
        }
        if (replacements.empty()) {
            continue;
        }
        for (const auto &[other_id, other_members] : instances) {
            if (other_id == id || other_members.front().mesh->prefabSourceId !=
                                  member.mesh->prefabSourceId) {
                continue;
            }
            for (const auto &peer : other_members) {
                if (peer.link.member != name) {
                    continue;
                }
                const auto values = currentMaterials(peer.mesh, layout);
                if (values.empty()) {
                    throw std::invalid_argument("prefab material slots unavailable on " +
                                                peer.mesh->nodeName);
                }
                std::map<std::size_t, uint16_t> inherited;
                for (const auto &[slot, material] : replacements) {
                    if (peer.link.material_pins.contains(slot)) {
                        continue;
                    }
                    const auto &default_name = defaults[slot].get_ref<const std::string &>();
                    const auto &new_name = updated.at(name).at("names")[slot]
                        .get_ref<const std::string &>();
                    if (values[slot] == default_name) {
                        inherited.emplace(slot, material);
                    } else if (values[slot] == new_name) {
                        editedLink(links_to_edit, peer).material_pins.insert(slot);
                    }
                }
                planMaterialEdit(peer, layout, inherited, edits);
            }
        }
    }
}

void editInstance(const std::string &operation, const json &config, const Instances &instances) {
    const auto id = requireId(config, "instance");
    const auto found = instances.find(id);
    if (found == instances.end()) {
        throw std::invalid_argument("unknown linked prefab instance: " + id);
    }
    const auto &members = found->second;
    if (operation == "unlink") {
        if (config.size() != 1) {
            throw std::invalid_argument("unlink requires {instance}");
        }
        record("Unlink prefab instance", [members](bool forward) {
            for (const auto &member : members) {
                setMeshLink(member.mesh, forward ? std::nullopt : std::optional(member.link));
            }
        });
        return;
    }

    if (config.contains("kind") && !config["kind"].is_string()) {
        throw std::invalid_argument("kind must be all, transform or material");
    }
    const auto kind = config.value("kind", std::string("all"));
    if (config.size() != 1 + config.contains("kind") ||
        (kind != "all" && kind != "transform" && kind != "material")) {
        throw std::invalid_argument("kind must be all, transform or material");
    }
    const auto source_id = members.front().mesh->prefabSourceId;
    const auto source = definition(source_id);
    if (source.is_null()) {
        throw std::invalid_argument("linked prefab source unavailable: " + source_id);
    }
    const auto &defaults = source.at("poses");
    auto updated = defaults;
    const bool promote = operation == "apply";
    std::vector<PoseEdit> edits;
    LinkEdits link_edits;
    for (const auto &member : members) {
        if (kind == "material") {
            break;
        }
        const auto &slot = member.link.member;
        const auto base = defaults.find(slot);
        if (base == defaults.end()) {
            continue;
        }
        const auto expected = offsetPose(pose(*base), member.link.offset);
        const auto current = member.mesh->transform->base;
        if (member.link.pinned) {
            editedLink(link_edits, member).pinned = false;
        }
        if (samePose(current, expected)) {
            continue;
        }
        if (promote) {
            updated[slot] = encodePose(offsetPose(current, member.link.offset * -1.f));
            (void)pose(updated[slot]);
        } else {
            edits.push_back({member.mesh, {current}, {expected}});
        }
    }
    if (promote && defaults != updated) {
        for (const auto &[other_id, other] : instances) {
            if (other_id == id || other.front().mesh->prefabSourceId != source_id) {
                continue;
            }
            for (const auto &member : other) {
                const auto &slot = member.link.member;
                const auto base = defaults.find(slot);
                if (base == defaults.end() || *base == updated[slot]) {
                    continue;
                }
                const auto current = member.mesh->transform->base;
                const auto before = offsetPose(pose(*base), member.link.offset);
                const auto after = offsetPose(pose(updated[slot]), member.link.offset);
                if (!member.link.pinned && samePose(current, before)) {
                    edits.push_back({member.mesh, {current}, {after}});
                } else if (!member.link.pinned && samePose(current, after)) {
                    // Keep an override when a new source value happens to match it.
                    editedLink(link_edits, member).pinned = true;
                }
            }
        }
    }
    const auto materials_before = source.value("materials", json::object());
    auto materials_after = materials_before;
    std::vector<MaterialEdit> material_edits;
    if (kind != "transform") {
        planInstanceMaterials(promote, id, instances, source, materials_after,
                              link_edits, material_edits);
    }
    const bool source_changed = defaults != updated || materials_before != materials_after;
    if (edits.empty() && link_edits.empty() && material_edits.empty() && !source_changed) {
        return;
    }
    record(promote ? "Apply prefab overrides to source" : "Revert prefab overrides",
        [source_id, defaults, updated, materials_before, materials_after, source_changed,
         links_to_edit = std::move(link_edits)](bool forward) {
            if (source_changed) {
                putDefaults(source_id, forward ? updated : defaults,
                            forward ? materials_after : materials_before);
            }
            for (const auto &[mesh, link] : links_to_edit) {
                setMeshLink(mesh, forward ? link.second : link.first);
            }
        }, std::move(edits), std::move(material_edits));
}
#endif

} // namespace

namespace Prefab {

void resetLinkedPrefabs() {
    const std::lock_guard lock(registry_mutex);
    sources = json::object();
    links.clear();
}

json saveLinkedSources() {
    const std::lock_guard lock(registry_mutex);
    return sources;
}

void loadLinkedSources(json loaded) {
    if (!loaded.is_object() || loaded.size() > kMaxSources) {
        return;
    }
    for (auto &[id, source] : loaded.items()) {
        if (PrefabSource::validId(id) && validSource(source)) {
            putSource(id, source);
        }
    }
}

void saveLinkedMesh(json &records, std::size_t ordinal, const TriangleMesh &mesh) {
    if (const auto link = meshLink(mesh)) {
        auto &record = records[std::to_string(ordinal)];
        record["linked"] = {{"instance", link->instance}, {"member", link->member},
            {"offset", {link->offset.x, link->offset.y, link->offset.z}},
            {"pinned", link->pinned}};
        if (!link->material_pins.empty()) {
            record["linked"]["material_pins"] = link->material_pins;
        }
    }
}

void loadLinkedMesh(const json &records, std::size_t ordinal, const Mesh &mesh) {
    if (mesh->prefabSourceId.empty() || !records.is_object()) {
        return;
    }
    const auto record = records.find(std::to_string(ordinal));
    if (record == records.end() || !record->contains("linked") ||
        !record->contains("name") || (*record)["name"] != mesh->nodeName) {
        return;
    }
    const auto &value = (*record)["linked"];
    Vec3 offset;
    if (!value.is_object() || !value.contains("instance") || !value["instance"].is_string() ||
        !value.contains("member") || !value["member"].is_string() ||
        !value.contains("offset") || !readOffset(value["offset"], offset)) {
        return;
    }
    const auto instance = value["instance"].get<std::string>();
    const auto member = value["member"].get<std::string>();
    if (PrefabSource::validId(instance) && Blueprint::validMeshName(member)) {
        const bool pinned = value.contains("pinned") && value["pinned"].is_boolean() &&
                            value["pinned"].get<bool>();
        Link link{instance, member, offset, pinned};
        const auto pins = value.find("material_pins");
        if (pins != value.end() && pins->is_array() &&
            pins->size() < MaterialManager::INVALID_MATERIAL_ID) {
            for (const auto &slot : *pins) {
                if (slot.is_number_unsigned() &&
                    slot.get<uint64_t>() < MaterialManager::INVALID_MATERIAL_ID) {
                    link.material_pins.insert(slot.get<std::size_t>());
                }
            }
        }
        setMeshLink(mesh, link);
    }
}

} // namespace Prefab

namespace rtapi {

Result linkedPrefabCommand(const std::string &operation, const json &config, json &output) {
    if (!g_ctx || !g_history) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("prefab.linked requires a config object");
    }
    if (operation == "status") {
        output = status(g_ctx->scene);
        return Result::success();
    }
#ifdef RT_PLAYER
    return Result::fail("Linked prefab editing is available in Studio");
#else
    if (renderJobActive() || Game::playtestActive() || Game::modulesSetupPending()) {
        return Result::fail("Finish loading or stop Playtest/rendering before editing prefabs");
    }
    try {
        if (operation == "source_create") {
            createSource(config, g_ctx->scene);
        } else if (operation == "instantiate") {
            const auto result = instantiate(config, sceneInstances(g_ctx->scene));
            if (!result.ok) {
                return result;
            }
        } else if (operation == "set_material") {
            setMaterialOverride(config, sceneInstances(g_ctx->scene));
        } else if (operation == "apply" || operation == "revert" || operation == "unlink") {
            editInstance(operation, config, sceneInstances(g_ctx->scene));
        } else {
            return Result::fail("unknown prefab.linked operation: " + operation);
        }
        output = status(g_ctx->scene);
        return Result::success();
    } catch (const std::exception &error) {
        return Result::fail(error.what());
    }
#endif
}

} // namespace rtapi
