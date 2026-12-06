#include "Template/TemplateBundle.h"

#include "Material.h"
#include "ProjectManager.h"
#include "Template/PathUtils.h"
#include "Template/TemplateRecipeStage.h"
#include "TriangleMesh.h"
#include "World.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

bool writeJson(const fs::path &path, const json &value) {
    std::ofstream stream(path, std::ios::binary);
    stream << value.dump(2);
    stream.close();
    return static_cast<bool>(stream);
}

} // namespace

bool ProjectManager::writeGeneratedProject(
    const fs::path &path, const raytrophi::templates::TemplateRecipeStage &staged,
    json metadata, json shared, std::string &error) {
    auto binary = path;
    binary += ".bin";
    auto library = path;
    library += ".shared";
    metadata["format_version"] = "3.0";
    metadata["has_geometry"] = true;
    metadata["lights"] = serializeLights({staged.light});
    metadata["cameras"] = serializeCameras({staged.camera}, 0);
    shared["format_version"] = "3.0";

    json prefabSources;
    std::ofstream geometry(binary, std::ios::binary);
    if (!geometry || !writeGeometryBinary(geometry, {staged.mesh}, prefabSources)) {
        error = "Cannot write generated geometry";
        return false;
    }
    geometry.close();
    if (!geometry || !writeJson(library, shared) || !writeJson(path, metadata)) {
        error = "Cannot write generated RTP or scene library";
        return false;
    }
    return true;
}

namespace raytrophi::templates {
namespace {

struct SceneRecipe {
    std::string id;
    std::string path;
    TemplateRecipeStage staged;
    json design;
    Vec3 color;
    Vec3 background;
};

struct BundleRecipe {
    std::string title;
    std::vector<SceneRecipe> scenes;
};

json readObject(const fs::path &file) {
    std::error_code ec;
    if (fs::file_size(file, ec) > 1024 * 1024 || ec) {
        throw std::runtime_error("Missing or oversized bundle recipe: " + pathutils::pathToUtf8(file));
    }
    std::ifstream stream(file, std::ios::binary);
    auto parsed = json::parse(stream, nullptr, false);
    if (!parsed.is_object()) {
        throw std::runtime_error("Invalid bundle recipe: " + pathutils::pathToUtf8(file));
    }
    return parsed;
}

bool safeToken(const std::string &value) {
    const auto initial = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    return !value.empty() && value.size() <= 64 && initial(value.front()) &&
           value.back() != '.' && std::all_of(value.begin(), value.end(), [&](char c) {
               return initial(c) || c == '.' || c == '-' || c == '_';
           });
}

fs::path safeRelative(const std::string &value, const char *extension) {
    const fs::path relative(value);
    if (relative.is_absolute() || relative.has_root_path() || relative.extension() != extension ||
        value.size() > 512 || value.find('\\') != std::string::npos ||
        value.find("//") != std::string::npos ||
        std::any_of(relative.begin(), relative.end(), [](const fs::path &part) {
            return !safeToken(part.string());
        })) {
        throw std::runtime_error("Invalid relative bundle path: " + value);
    }
    return relative;
}

Vec3 readColor(const json &appearance, const char *field, Vec3 fallback) {
    if (!appearance.contains(field)) {
        return fallback;
    }
    const auto &value = appearance[field];
    if (!value.is_array() || value.size() != 3 ||
        !std::all_of(value.begin(), value.end(), [](const json &component) {
            return component.is_number() && std::isfinite(component.get<float>()) &&
                   component.get<float>() >= 0.0f && component.get<float>() <= 1.0f;
        })) {
        throw std::runtime_error(std::string("Invalid recipe color: ") + field);
    }
    return Vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
}

BundleRecipe readBundle(const fs::path &source, bool stageGeometry) {
    const auto document = readObject(source);
    BundleRecipe bundle;
    bundle.title = document.value("title", std::string{});
    if (document.value("recipe_version", std::string{}) != "1.0" ||
        bundle.title.empty() || bundle.title.size() > 128 ||
        !document.contains("scenes") || !document["scenes"].is_array() ||
        document["scenes"].size() < 2 || document["scenes"].size() > 16) {
        throw std::runtime_error("A bundle needs a title and 2–16 scene recipes");
    }
    const auto root = fs::canonical(source).parent_path();
    const auto startup = document.at("startup_scene").get<std::string>();
    std::unordered_set<std::string> ids;
    std::unordered_set<std::string> paths;
    for (const auto &entry : document["scenes"]) {
        SceneRecipe scene;
        scene.id = entry.at("id").get<std::string>();
        scene.path = entry.at("path").get<std::string>();
        safeRelative(scene.path, ".rtp");
        if (!safeToken(scene.id) || !ids.insert(scene.id).second ||
            !paths.insert(scene.path).second) {
            throw std::runtime_error("Invalid or duplicate scene ID or path: " + scene.id);
        }
        const auto recipePath = fs::canonical(root / safeRelative(
            entry.at("recipe").get<std::string>(), ".json"));
        const auto within = recipePath.lexically_relative(root);
        if (within.empty() || *within.begin() == "..") {
            throw std::runtime_error("Recipe must stay in the bundle directory");
        }
        const auto recipe = readObject(recipePath);
        if (recipe.value("recipe_version", std::string{}) != "1.0" ||
            recipe.value("preset", std::string{}) != "general_scene") {
            throw std::runtime_error("Bundle scenes require the general_scene recipe");
        }
        scene.design = recipe.at("game_design");
        if (!scene.design.is_object() || scene.design.contains("game_identity") ||
            scene.design.contains("windows_build_profile")) {
            throw std::runtime_error("Bundle scenes require game_design with generated identity");
        }
        const auto appearance = recipe.value("appearance", json::object());
        if (!appearance.is_object()) {
            throw std::runtime_error("Scene appearance must be an object");
        }
        scene.color = readColor(appearance, "color", Vec3(0.6f, 0.6f, 0.6f));
        scene.background = readColor(appearance, "background", Vec3(0.1f, 0.1f, 0.1f));
        if (stageGeometry) {
            scene.staged = TemplateRecipeStager::stage(recipePath);
            if (!scene.staged.ready || !scene.staged.mesh || !scene.staged.light ||
                !scene.staged.camera) {
                throw std::runtime_error("Could not stage scene geometry: " + scene.id);
            }
            scene.staged.mesh->nodeName = appearance.value("name", scene.id);
        }
        bundle.scenes.push_back(std::move(scene));
    }
    const auto first = std::find_if(bundle.scenes.begin(), bundle.scenes.end(),
        [&](const auto &scene) { return scene.id == startup; });
    if (first == bundle.scenes.end()) {
        throw std::runtime_error("Startup scene ID is absent from the bundle");
    }
    std::rotate(bundle.scenes.begin(), first, first + 1);
    return bundle;
}

std::string newGameId() {
    constexpr char digits[] = "0123456789abcdef";
    std::random_device source;
    std::string id = "raytrophi.game-";
    for (int i = 0; i < 16; ++i) {
        const auto byte = source() & 0xffu;
        id += digits[byte >> 4];
        id += digits[byte & 0xfu];
    }
    return id;
}

json vectorJson(const Vec3 &v) {
    return json::array({v.x, v.y, v.z});
}

} // namespace

bool validateTemplateBundle(const fs::path &source, std::string &error) {
    try {
        readBundle(source, false);
        return true;
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}

bool createTemplateBundle(const fs::path &source, const fs::path &destination,
                          TemplateBundleResult &result, std::string &error) {
    try {
        if (!destination.is_absolute() || destination.filename().empty() ||
            destination.filename() == "." || destination.filename() == "..") {
            throw std::runtime_error("Choose an absolute path for a new project folder");
        }
        auto bundle = readBundle(source, true);
        json identity = {{"game_id", newGameId()}, {"scenes", json::array()}};
        json paths = json::array();
        for (const auto &scene : bundle.scenes) {
            identity["scenes"].push_back({{"id", scene.id}, {"path", scene.path}});
            paths.push_back(scene.path);
        }
        auto &owner = bundle.scenes.front();
        owner.design["game_identity"] = identity;
        owner.design["windows_build_profile"] = {{"title", bundle.title}, {"version", "1.0.0"},
                                                 {"scenes", paths}};
        if (!fs::create_directory(destination)) {
            throw std::runtime_error("Project folder already exists. Choose a new folder.");
        }
        struct FolderRollback {
            fs::path folder;
            bool committed = false;
            ~FolderRollback() {
                if (!committed) {
                    std::error_code ec;
                    fs::remove_all(folder, ec);
                }
            }
        } rollback{destination};
        TemplateBundleResult created;
        for (const auto &scene : bundle.scenes) {
            const auto output = destination / fs::path(scene.path);
            fs::create_directories(output.parent_path());
            World world;
            world.setMode(WORLD_MODE_COLOR);
            world.setColor(scene.background);
            json metadata = {{"project_name", bundle.title}, {"game_design", scene.design}};
            metadata["game_design"]["version"] = 1;
            world.serialize(metadata["world"]);
            const json color = vectorJson(scene.color);
            const json material = {{"id", 0}, {"name", scene.staged.mesh->nodeName},
                                   {"type", static_cast<int>(MaterialType::PrincipledBSDF)},
                                   {"albedo", color}, {"albedoProperty", {{"color", color}}}};
            json shared = {{"materials", {{"version", 1}, {"material_count", 1},
                                          {"materials", json::array({material})}}}};
            if (!ProjectManager::getInstance().writeGeneratedProject(
                    output, scene.staged, std::move(metadata), std::move(shared), error)) {
                return false;
            }
            created.scenes.push_back(scene.path);
        }
        created.startup = destination / fs::path(owner.path);
        result = std::move(created);
        rollback.committed = true;
        return true;
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}

} // namespace raytrophi::templates
