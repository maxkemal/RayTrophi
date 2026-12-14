#include "Game/GameIdentity.h"

#include "Api/RtApiInternal.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/GameBlackboard.h"
#include "Game/GameDesignEditCommand.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "ProjectManager.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <unordered_set>
#include "Api/RtApiProject.h"

namespace Game {
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

struct Catalog {
    json identity;
    fs::path root;
};

json authored;
Catalog active;

bool validId(const std::string &id) {
    const auto alnum = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    return !id.empty() && id.size() <= 64 && alnum(id.front()) && id.back() != '.' &&
           std::all_of(id.begin(), id.end(), [&](char c) {
               return alnum(c) || c == '-' || c == '_' || c == '.';
           });
}

bool validScenePath(const std::string &path) {
    if (path.empty() || path.size() > 1024 || path.front() == '/' ||
        path.find_first_of("\\:*?\"<>|") != std::string::npos ||
        std::any_of(path.begin(), path.end(), [](unsigned char c) { return c < 32; })) {
        return false;
    }
    if (path.find("//") != std::string::npos || path.back() == '/') {
        return false;
    }
    const auto file = AppRuntime::projectPathFromUtf8(path);
    return file.extension() == ".rtp" &&
           std::none_of(file.begin(), file.end(), [](const fs::path &part) {
               const auto value = part.native();
               return part == "." || part == ".." || value.empty() ||
                      value.back() == '.' || value.back() == ' ';
           });
}

std::string portablePathKey(std::string path) {
    std::transform(path.begin(), path.end(), path.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c);
    });
    return path;
}

bool validateIdentity(const json &identity, std::string &error) {
    if (!identity.is_object() || identity.size() != 2 ||
        !identity.contains("game_id") || !identity["game_id"].is_string() ||
        !validId(identity["game_id"].get_ref<const std::string &>())) {
        error = "game_identity_invalid_game_id";
        return false;
    }
    if (!identity.contains("scenes") || !identity["scenes"].is_array() ||
        identity["scenes"].empty() || identity["scenes"].size() > 256) {
        error = "game_identity_requires_1_to_256_scenes";
        return false;
    }
    std::unordered_set<std::string> ids;
    std::unordered_set<std::string> paths;
    for (const auto &scene : identity["scenes"]) {
        if (!scene.is_object() || scene.size() != 2 || !scene.contains("id") ||
            !scene["id"].is_string() || !scene.contains("path") || !scene["path"].is_string()) {
            error = "game_identity_scene_requires_id_and_path";
            return false;
        }
        const auto &id = scene["id"].get_ref<const std::string &>();
        const auto &path = scene["path"].get_ref<const std::string &>();
        if (!validId(id) || !ids.insert(id).second) {
            error = "game_identity_invalid_or_duplicate_scene_id: " + id;
            return false;
        }
        if (!validScenePath(path) || !paths.insert(portablePathKey(path)).second) {
            error = "game_identity_invalid_or_duplicate_scene_path: " + path;
            return false;
        }
    }
    return true;
}

fs::path resolveScene(const Catalog &catalog, const json &entry) {
    std::error_code ec;
    const auto root = fs::weakly_canonical(catalog.root, ec);
    if (ec || root.empty()) {
        return {};
    }
    const auto relative = AppRuntime::projectPathFromUtf8(entry["path"].get<std::string>());
    const auto path = fs::weakly_canonical(root / relative, ec);
    if (ec) {
        return {};
    }
    const auto inside = path.lexically_relative(root);
    if (inside.empty() || *inside.begin() == ".." || !fs::is_regular_file(path, ec)) {
        return {};
    }
    return path;
}

std::string findScene(const Catalog &catalog, const fs::path &scenePath) {
    if (catalog.identity.is_null() || scenePath.empty()) {
        return {};
    }
    std::error_code ec;
    const auto root = fs::absolute(catalog.root, ec).lexically_normal();
    if (ec) {
        return {};
    }
    const auto file = fs::absolute(scenePath, ec).lexically_normal().make_preferred();
    if (ec) {
        return {};
    }
    const auto local = portablePathKey(AppRuntime::projectPathToUtf8(file));
    for (const auto &entry : catalog.identity["scenes"]) {
        const auto relative = AppRuntime::projectPathFromUtf8(entry["path"].get<std::string>());
        const auto expected = (root / relative).make_preferred();
        if (portablePathKey(AppRuntime::projectPathToUtf8(expected)) != local) {
            continue;
        }
        const auto candidate = resolveScene(catalog, entry);
        if (!candidate.empty() && fs::equivalent(candidate, scenePath, ec)) {
            return entry["id"].get<std::string>();
        }
    }
    return {};
}

Catalog authoredCatalog(const fs::path &scenePath) {
    return {authored, scenePath.parent_path()};
}

Catalog packagedCatalog(const fs::path &scenePath) {
    for (auto dir = scenePath.parent_path(); !dir.empty();) {
        std::ifstream stream(dir / "player_scenes.json", std::ios::binary);
        if (stream) {
            const auto manifest = json::parse(stream, nullptr, false);
            if (manifest.is_object() && manifest.contains("game_identity")) {
                const auto &identity = manifest["game_identity"];
                std::string error;
                if (validateIdentity(identity, error)) {
                    Catalog catalog{identity, dir};
                    if (!findScene(catalog, scenePath).empty()) {
                        return catalog;
                    }
                }
            }
        }
        if (dir == dir.parent_path()) {
            break;
        }
        dir = dir.parent_path();
    }
    return {};
}

Catalog currentCatalog() {
#ifdef RT_PLAYER
    return active;
#else
    return authoredCatalog(AppRuntime::projectPathFromUtf8(rtapi::currentProjectPath()));
#endif
}

} // namespace

const json &authoredGameIdentity() {
    return authored;
}

bool setAuthoredGameIdentity(const json &identity, std::string &error) {
    if (!identity.is_null() && !validateIdentity(identity, error)) {
        return false;
    }
    authored = identity;
    return true;
}

void bindOpenedGameIdentity(const std::string &scenePath) {
    const auto before = progressGameId();
    std::error_code ec;
    const auto path = fs::absolute(AppRuntime::projectPathFromUtf8(scenePath), ec);
    if (ec) {
        active = {};
        return;
    }
    auto packaged = packagedCatalog(path);
    if (!packaged.identity.is_null()) {
        active = std::move(packaged);
    } else {
        auto catalog = authoredCatalog(path);
        if (!findScene(catalog, path).empty()) {
            active = std::move(catalog);
        } else if (findScene(active, path).empty()) {
            active = {};
        }
    }
    if (before != progressGameId()) {
        blackboard().clearScope("persistent");
    }
}

std::string progressGameId() {
    const auto catalog = currentCatalog();
    return catalog.identity.is_null() ? std::string{} :
                                        catalog.identity["game_id"].get<std::string>();
}

std::string progressSceneId() {
    const auto path = AppRuntime::projectPathFromUtf8(rtapi::currentProjectPath());
    return findScene(currentCatalog(), path);
}

std::string progressScenePath(const std::string &sceneId) {
    const auto catalog = currentCatalog();
    if (catalog.identity.is_null()) {
        return {};
    }
    for (const auto &entry : catalog.identity["scenes"]) {
        if (entry["id"] == sceneId) {
            return AppRuntime::projectPathToUtf8(resolveScene(catalog, entry));
        }
    }
    return {};
}

} // namespace Game

namespace rtapi {

Result gameIdentityCommand(const std::string &operation, const nlohmann::json &config,
                           nlohmann::json &output) {
    if (!config.is_object()) {
        return Result::fail("game.identity config must be an object");
    }
    if (operation == "status" && config.empty()) {
        const auto gameId = Game::progressGameId();
        output = {{"identity", Game::currentCatalog().identity},
                  {"game_id", gameId}, {"scene_id", Game::progressSceneId()}};
        return Result::success();
    }
    if ((operation != "configure" && operation != "validate") ||
        config.size() != 1 || !config.contains("identity")) {
        return Result::fail("game.identity expects status or configure/validate with identity");
    }
    const auto &identity = config["identity"];
    std::string error;
    if (!identity.is_null() && !Game::validateIdentity(identity, error)) {
        return Result::fail(error);
    }
    if (operation == "validate") {
        output = {{"identity", identity}};
        return Result::success();
    }
#ifdef RT_PLAYER
    return Result::fail("Configure game identity in Studio and save the owner RTP");
#else
    if (!g_ctx) {
        return notBound();
    }
    if (Game::modulesSetupPending() || Game::playtestActive() || renderJobActive()) {
        return Result::fail("Finish opening the project or stop Playtest/rendering first");
    }
    if (!identity.is_null()) {
        const auto path = AppRuntime::projectPathFromUtf8(currentProjectPath());
        if (Game::findScene({identity, path.parent_path()}, path).empty()) {
            return Result::fail("Save the owner RTP and include it in the scene catalog");
        }
    }
    const auto before = Game::authoredGameIdentity();
    if (!Game::setAuthoredGameIdentity(identity, error)) {
        return Result::fail(error);
    }
    if (before != identity) {
        ProjectManager::getInstance().markModified();
        Game::recordDesignEdit(g_history, "Game identity", before, identity,
            [](const nlohmann::json &state, std::string &message) {
                if (Game::playtestActive()) {
                    message = "Stop Playtest before editing game identity";
                    return false;
                }
                if (!Game::setAuthoredGameIdentity(state, message)) {
                    return false;
                }
                ProjectManager::getInstance().markModified();
                return true;
            });
    }
    return gameIdentityCommand("status", nlohmann::json::object(), output);
#endif
}

} // namespace rtapi
