#include "Api/RtApiBlueprint.h"
#include "Api/RtApi.h"
#include "Api/RtApiInternal.h"
#include "Blueprint/BlueprintYaml.h"
#include "Blueprint/WorldBlueprint.h"
#include "Game/GameDesign.h"
#include "Platform/Platform.h"
#include "Prefab/PrefabRegistry.h"
#include "ProjectManager.h"
#include "SceneHistory.h"
#include "SceneSelection.h"
#include "TriangleMesh.h"
#include "scene_ui.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <string_view>
#include <system_error>
#include <stdexcept>
#include <unordered_map>

namespace {

using json = nlohmann::json;
using Blueprint::MeshList;

std::filesystem::path prefabLibraryRoot() {
    const auto directory = Platform::executableDir();
    if (directory.empty()) {
        throw std::invalid_argument("cannot locate the Studio prefab library");
    }
    return directory / "assets" / "prefabs";
}

constexpr std::string_view kJsonSuffix = ".rtprefab.json";
constexpr std::string_view kYamlSuffix = ".rtprefab.yaml";
constexpr std::size_t kMaxPrefabBytes = 1024u * 1024u;

bool validPrefabId(const std::string& id) {
    if (id.empty() || id.size() > 64u || id[0] < 'a' || id[0] > 'z') {
        return false;
    }
    for (std::size_t index = 1; index < id.size(); ++index) {
        const char c = id[index];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
            return false;
        }
    }
    return true;
}

// Regular, non-symlink file directly inside the canonical library root.
std::filesystem::path libraryFile(const std::filesystem::path& root, const std::string& id,
                                  std::string_view suffix) {
    namespace fs = std::filesystem;
    std::error_code error;
    const fs::path resolvedRoot = fs::canonical(root, error);
    if (error) {
        return {};
    }
    const fs::path candidate = resolvedRoot / (id + std::string(suffix));
    if (!fs::is_regular_file(fs::symlink_status(candidate, error)) || error) {
        return {};
    }
    const fs::path resolved = fs::canonical(candidate, error);
    if (error || resolved.parent_path() != resolvedRoot ||
        resolved.filename() != candidate.filename()) {
        return {};
    }
    return resolved;
}

std::vector<std::string> yamlLibraryIds(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    std::vector<std::string> ids;
    std::error_code error;
    const fs::path resolvedRoot = fs::canonical(root, error);
    if (error) {
        return ids;
    }
    auto entry = fs::directory_iterator(resolvedRoot, error);
    const auto end = fs::directory_iterator{};
    for (; !error && entry != end; entry.increment(error)) {
        const std::string filename = entry->path().filename().string();
        if (filename.size() <= kYamlSuffix.size() || !filename.ends_with(kYamlSuffix)) {
            continue;
        }
        const std::string id = filename.substr(0, filename.size() - kYamlSuffix.size());
        if (validPrefabId(id) && !libraryFile(resolvedRoot, id, kYamlSuffix).empty()) {
            ids.push_back(id);
        }
    }
    return ids;
}

// Reads and converts one library YAML prefab. Failure text is user-facing.
bool readYamlPrefab(const std::filesystem::path& path, json& out, std::string& error) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        error = "Invalid prefab library: cannot open prefab file";
        return false;
    }
    std::string bytes(kMaxPrefabBytes + 1u, '\0');
    stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    const std::streamsize count = stream.gcount();
    if (stream.bad() || count < 0 || static_cast<std::size_t>(count) > kMaxPrefabBytes) {
        error = "Invalid prefab library: prefab file exceeds 1 MiB or cannot be read";
        return false;
    }
    bytes.resize(static_cast<std::size_t>(count));
    std::string parseError;
    if (!Blueprint::parseYamlSubset(bytes, out, parseError)) {
        error = "Invalid prefab library: " + parseError;
        return false;
    }
    return true;
}

class AddBlueprintContent final : public SceneCommand {
public:
    explicit AddBlueprintContent(Blueprint::CompiledDocument compiled)
        : meshes_(std::move(compiled.meshes)), additions_(std::move(compiled.components)) {
        for (const auto& entry : additions_.items()) {
            removals_[entry.key()] = nullptr;
        }
    }

    void execute(UIContext& ctx) override {
        auto& objects = ctx.scene.world.objects;
        objects.reserve(objects.size() + meshes_.size());
        applyComponentDelta(additions_);
        objects.insert(objects.end(), meshes_.begin(), meshes_.end());
        applied_ = true;
        refresh(ctx);
    }

    void undo(UIContext& ctx) override {
        if (!applied_) {
            return;
        }
        applyComponentDelta(removals_);
        auto& objects = ctx.scene.world.objects;
        for (const auto& mesh : meshes_) {
            if (ctx.selection.hasSelection() && ctx.selection.selected.mesh_object == mesh) {
                ctx.selection.clearSelection();
            }
            objects.erase(std::remove(objects.begin(), objects.end(), mesh), objects.end());
        }
        applied_ = false;
        refresh(ctx);
    }

    Type getType() const override { return Type::Heavy; }
    std::string getDescription() const override { return "Apply WorldBlueprint"; }

    bool isHeavyGeometry() const override { return true; }

    size_t getTriangleCount() const override {
        size_t count = 0;
        for (const auto& mesh : meshes_) {
            count += mesh->geometry->indices.size() / 3;
        }
        return count;
    }

private:
    static void applyComponentDelta(const json& delta) {
        std::string error;
        if (!Game::patchAuthoredComponents(delta, error)) {
            throw std::invalid_argument(error);
        }
    }

    static void refresh(UIContext& ctx) {
        scheduleSceneMutationRebuilds(ctx, true);
        ui.mesh_cache_valid = false;
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    MeshList meshes_;
    json additions_;
    json removals_ = json::object();
    bool applied_ = false;
};

} // namespace

namespace rtapi {

Result blueprintFromYaml(const std::string& yaml, json& output) {
    json converted;
    std::string error;
    if (!Blueprint::parseYamlSubset(yaml, converted, error)) {
        return Result::fail(error);
    }
    output = std::move(converted);
    return Result::success();
}

Result resolveAuthoringDocument(const json& object, const json& yaml, const char* objectName,
                                const char* yamlName, bool allowAbsent, json& output) {
    const bool haveObject = !object.is_null();
    const bool haveYaml = !yaml.is_null();
    if (haveObject && haveYaml) {
        return Result::fail(std::string("provide only one of ") + objectName + " or " + yamlName);
    }
    if (!haveObject && !haveYaml) {
        if (allowAbsent) {
            output = nullptr;
            return Result::success();
        }
        return Result::fail(std::string("provide exactly one of ") + objectName + " or " + yamlName);
    }
    if (haveObject) {
        output = object;
        return Result::success();
    }
    if (!yaml.is_string()) {
        return Result::fail(std::string(yamlName) + " must be a string");
    }
    json converted;
    const auto status = blueprintFromYaml(yaml.get_ref<const std::string&>(), converted);
    if (!status.ok) {
        return status;
    }
    if (!converted.is_object()) {
        return Result::fail(std::string(yamlName) + " root must be a mapping");
    }
    output = std::move(converted);
    return Result::success();
}

Result applyBlueprint(const json& document, json& output) {
    if (!g_ctx || !g_history) {
        return Result::fail("rtapi is not bound to SceneHistory");
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }

    try {
        auto compiled = Blueprint::compileDocument(document);
        if (compiled.meshes.empty()) {
            return Result::fail("WorldBlueprint apply requires at least one mesh");
        }
        json names = json::array();
        for (const auto& mesh : compiled.meshes) {
            const auto& name = mesh->nodeName;
            if (objectExists(name) || g_ctx->scene.isEditorPendingDeleteObjectName(name)) {
                return Result::fail("mesh name already exists: " + name);
            }
            names.push_back(name);
        }

        auto command = std::make_unique<AddBlueprintContent>(std::move(compiled));
        json result = {{"created", std::move(names)}};
        g_history->executeAndRecord(*g_ctx, std::move(command));
        output = std::move(result);
        return Result::success();
    } catch (const json::exception& e) {
        return Result::fail(std::string("invalid WorldBlueprint: ") + e.what());
    } catch (const std::invalid_argument& e) {
        return Result::fail(e.what());
    }
}

Result patchBlueprint(const json& document, const json& operations, json& output) {
    try {
        output = Blueprint::patchDocument(document, operations);
        return Result::success();
    } catch (const json::exception& e) {
        return Result::fail(std::string("invalid WorldBlueprint patch: ") + e.what());
    } catch (const std::invalid_argument& e) {
        return Result::fail(e.what());
    }
}

Result exportBlueprint(const json& names, json& output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!names.is_null() && (!names.is_array() || names.size() > Blueprint::MaxMeshes)) {
        return Result::fail("blueprint export names must be null or an array of at most 512 strings");
    }

    const auto& scene = g_ctx->scene;
    MeshList meshes;
    std::unordered_map<std::string, std::shared_ptr<TriangleMesh>> requested;
    if (names.is_array()) {
        for (const auto& name : names) {
            if (!name.is_string() || !Blueprint::validMeshName(name.get_ref<const std::string&>())) {
                return Result::fail("blueprint export requires valid mesh names");
            }
            if (!requested.emplace(name.get<std::string>(), nullptr).second) {
                return Result::fail("duplicate requested mesh name: " + name.get<std::string>());
            }
        }
    }

    for (const auto& object : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || mesh->transient || mesh->terrain_id >= 0 ||
            scene.isEditorPendingDeleteObjectName(mesh->nodeName)) {
            continue;
        }
        if (names.is_null()) {
            if (meshes.size() == Blueprint::MaxMeshes) {
                return Result::fail("WorldBlueprint mesh limit exceeded");
            }
            meshes.push_back(std::move(mesh));
        } else if (auto it = requested.find(mesh->nodeName); it != requested.end()) {
            if (it->second && it->second != mesh) {
                return Result::fail("ambiguous mesh name: " + mesh->nodeName);
            }
            it->second = std::move(mesh);
        }
    }
    if (names.is_array()) {
        for (const auto& value : names) {
            const auto& name = value.get_ref<const std::string&>();
            auto& mesh = requested.at(name);
            if (!mesh) {
                return Result::fail("exportable mesh not found: " + name);
            }
            meshes.push_back(std::move(mesh));
        }
    }

    try {
        auto document = Blueprint::exportMeshes(meshes);
        const auto& authored = Game::authoredComponents();
        json components = json::array();
        for (const auto& mesh : meshes) {
            if (const auto record = authored.find(mesh->nodeName); record != authored.end()) {
                components.push_back({{"entity", mesh->nodeName}, {"components", *record}});
            }
        }
        if (!components.empty()) {
            document["components"] = std::move(components);
        }
        output = std::move(document);
        return Result::success();
    } catch (const std::invalid_argument& e) {
        return Result::fail(e.what());
    }
}

Result listPrefabs(json& output) {
    try {
        const auto root = prefabLibraryRoot();
        std::set<std::string> ids;
        for (const auto& id : Blueprint::listLibraryPrefabIds(root)) {
            if (id.is_string()) {
                ids.insert(id.get_ref<const std::string&>());
            }
        }
        for (auto& id : yamlLibraryIds(root)) {
            ids.insert(std::move(id));
        }
        output = {{"ids", json(std::vector<std::string>(ids.begin(), ids.end()))}};
        return Result::success();
    } catch (const std::invalid_argument& e) {
        return Result::fail(e.what());
    }
}

Result instantiatePrefab(const json& prefab, const json& arguments, json& output) {
    return instantiatePrefab(prefab, nullptr, arguments, output);
}

Result instantiatePrefab(const json& prefab, const json& id, const json& arguments,
                         json& output) {
    if (prefab.is_null() == id.is_null()) {
        return Result::fail("provide exactly one of prefab, prefab_yaml or id");
    }
    if (!id.is_null() && !id.is_string()) {
        return Result::fail("prefab id must be a string");
    }
    try {
        if (!id.is_null()) {
            const auto& name = id.get_ref<const std::string&>();
            const auto root = prefabLibraryRoot();
            // A JSON and a YAML file with the same id is ambiguous: refuse
            // instead of silently preferring one.
            const bool haveYaml = validPrefabId(name) && !libraryFile(root, name, kYamlSuffix).empty();
            const bool haveJson = validPrefabId(name) && !libraryFile(root, name, kJsonSuffix).empty();
            if (haveYaml && haveJson) {
                return Result::fail("ambiguous prefab id '" + name +
                                    "': both .rtprefab.json and .rtprefab.yaml exist");
            }
            if (haveYaml) {
                json asset;
                std::string error;
                if (!readYamlPrefab(libraryFile(root, name, kYamlSuffix), asset, error)) {
                    return Result::fail(error);
                }
                return applyBlueprint(Blueprint::expandPrefab(asset, arguments), output);
            }
            const auto asset = Blueprint::loadLibraryPrefab(root, name);
            return applyBlueprint(Blueprint::expandPrefab(asset, arguments), output);
        }
        return applyBlueprint(Blueprint::expandPrefab(prefab, arguments), output);
    } catch (const std::invalid_argument& e) {
        return Result::fail(e.what());
    } catch (const json::exception& e) {
        return Result::fail(std::string("invalid prefab: ") + e.what());
    }
}

} // namespace rtapi
