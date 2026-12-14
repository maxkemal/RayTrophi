// Player game settings shell: the per-project profile store and the
// game.settings.* operations behind the operator console. The settings
// themselves belong to the game modules (Game::ModuleHooks settings_*); this
// file only routes patches to the module that owns each key. The camera
// settings (bounded camera, character controller) are engine-generic and
// live here as the "player" section.
#include "Core/PlayerGameSettings.h"
#include "Core/PlayerBoundedCamera.h"
#include "Core/PlayerCharacterController.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/GameModule.h"
#include "Api/RtApiResult.h"
#include "UIContext.h"
#include "globals.h"
#include "scene_data.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <cctype>
#include <cstddef>
#include <set>
#include <utility>
#include <vector>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace AppRuntime {
namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;
constexpr const char *kCoreSection = "player";
constexpr const char *kOperationPrefix = "game.settings.";
constexpr int kProfileVersion = 2;
struct Session {
    std::string project;
    std::uint64_t revision = std::numeric_limits<std::uint64_t>::max();
    bool ready = false;
    bool attempted_profile = false;
    std::string error;
};
Session session;
json emptyProfiles() {
    return {{"version", kProfileVersion}, {"games", json::object()}};
}
json profiles = emptyProfiles();
bool loaded = false;
std::string storage_error;
fs::path profile_path;
void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}
std::string projectKey(const fs::path &path) {
    auto value = projectPathToUtf8(fs::weakly_canonical(path));
#ifdef _WIN32
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    return value;
}
void loadProfiles() {
    if (loaded) {
        return;
    }
    loaded = true;
    profile_path = fs::absolute("player_game_settings.json");
    std::ifstream stream(profile_path, std::ios::binary);
    if (!stream) {
        return;
    }
    auto value = json::parse(stream, nullptr, false);
    if (value.is_object() && value.contains("version") && value["version"] == 1) {
        // Version 1 stored one flat snapshot per game. No migration path.
        SCENE_LOG_WARN("player game settings v1 profile ignored; re-save settings");
    } else if (value.is_object() && value.contains("version") &&
               value["version"] == kProfileVersion && value.contains("games") &&
               value["games"].is_object()) {
        profiles = std::move(value);
    } else {
        storage_error = "Saved game settings are invalid; authored settings kept";
        session.error = storage_error;
    }
}
void writeProfiles(const json &value) {
    auto temporary = profile_path;
    temporary += ".tmp";
    {
        std::ofstream stream(temporary, std::ios::binary);
        stream << value.dump(2);
        require(static_cast<bool>(stream), "Could not write game settings");
    }
#ifdef _WIN32
    require(MoveFileExW(temporary.c_str(), profile_path.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0,
            "Could not publish game settings");
#else
    fs::rename(temporary, profile_path);
#endif
    profiles = value;
    storage_error.clear();
}

// Modules that supply settings, in registration order.
std::vector<const Game::ModuleHooks *> settingsModules() {
    std::vector<const Game::ModuleHooks *> modules;
    for (const auto &hooks : Game::registry().hooks()) {
        if (!Game::registry().isModuleEnabled(hooks.module)) {
            continue;
        }
        if (hooks.settings_values) {
            modules.push_back(&hooks);
        }
    }
    return modules;
}

bool ensureSession(UIContext &context) {
    loadProfiles();
    const auto host = runtimeStatus(context);
    const auto revision = host.value("scene_revision", std::uint64_t{0});
    const auto path = host.value("project_path", std::string());
    if (!host.value("scene_ready", false) || path.empty()) {
        session.ready = false;
        return false;
    }
    const auto key = projectKey(projectPathFromUtf8(path));
    if (key != session.project || revision != session.revision) {
        session = Session{};
        session.project = key;
        session.revision = revision;
        session.error = storage_error;
    }
    if (session.ready) {
        return true;
    }
    const auto modules = settingsModules();
    if (modules.empty()) {
        return false;
    }
    for (const auto *module : modules) {
        if (module->settings_ready && !module->settings_ready(context.scene)) {
            return false;
        }
    }
    session.ready = true;
    return true;
}

// ---- engine-generic "player" section: camera settings ----
json coreValues() {
    json result = {{"bounded_camera", AppRuntime::boundedCamera().enabled}};
    result["character_controller"] =
        characterControllerConfigJson(AppRuntime::characterController().config());
    return result;
}
void validateCore(const json &patch, const json &current) {
    if (patch.contains("character_controller")) {
        const auto &controller = patch["character_controller"];
        require(controller.is_object(), "character_controller must be an object");
        auto merged = current["character_controller"];
        for (const auto &field : controller.items()) {
            require(field.key() != "input_bindings",
                    "Input bindings are authored in Studio and loaded from the project");
            require(merged.contains(field.key()),
                    "Unsupported character_controller field: " + field.key());
        }
        merged.merge_patch(controller);   // deep: a first_person/third_person patch keeps siblings
        (void)parseCharacterControllerConfig(merged);
    }
    if (patch.contains("bounded_camera")) {
        require(patch["bounded_camera"].is_boolean(), "bounded_camera must be boolean");
    }
}
void applyCore(SceneData &scene, const json &patch, const json &current) {
    if (patch.contains("bounded_camera")) {
        AppRuntime::boundedCamera().setEnabled(patch["bounded_camera"].get<bool>());
    }
    if (patch.contains("character_controller")) {
        auto value = current["character_controller"];
        value.merge_patch(patch["character_controller"]);
        if (value == current["character_controller"]) {
            return;
        }
        require(scene.camera != nullptr, "No active camera");
        auto &controller = AppRuntime::characterController();
        const auto old = controller.config();
        controller.configure(parseCharacterControllerConfig(value));
        if (!controller.prepare(scene, *scene.camera)) {
            controller.configure(old);
            controller.prepare(scene, *scene.camera);
            throw std::runtime_error("Character controller could not prepare its actor or colliders");
        }
        g_camera_dirty = true;
        g_gpu_refit_pending = true;
    }
}

json moduleValues(const Game::ModuleHooks &module, SceneData &scene) {
    auto values = module.settings_values(scene);
    require(values.is_object(), "Game settings of module " + module.module + " are unavailable");
    return values;
}
// Core section first, then every module's keys, flat.
json allValues(SceneData &scene) {
    json result = coreValues();
    for (const auto *module : settingsModules()) {
        // Bind the values first: items() of a temporary json dangles (range-for
        // extends only the proxy's lifetime) - this spun the Player main thread.
        const json values = moduleValues(*module, scene);
        for (const auto &field : values.items()) {
            if (!result.contains(field.key())) {
                result[field.key()] = field.value();
            }
        }
    }
    return result;
}

json applySettingsPatch(SceneData &scene, const json &patch, bool ignore_unknown = false) {
    require(patch.is_object(), "Game settings must be an object");
    // Route every key to the section that owns it (its current values list it).
    struct Section {
        const Game::ModuleHooks *module;
        json current;
        json patch = json::object();
    };
    const auto core_current = coreValues();
    json core_patch = json::object();
    std::vector<Section> sections;
    for (const auto *module : settingsModules()) {
        sections.push_back({module, moduleValues(*module, scene)});
    }
    for (const auto &field : patch.items()) {
        if (core_current.contains(field.key())) {
            core_patch[field.key()] = field.value();
            continue;
        }
        const auto owner = std::find_if(sections.begin(), sections.end(), [&](const Section &s) {
            return s.current.contains(field.key());
        });
        if (owner == sections.end()) {
            if (ignore_unknown) {
                SCENE_LOG_WARN("Ignoring unknown saved game setting: " + field.key());
                continue;
            }
            require(false, "unknown game setting: " + field.key());
        }
        owner->patch[field.key()] = field.value();
    }
    // Validate everything before anything changes.
    validateCore(core_patch, core_current);
    for (const auto &section : sections) {
        std::string error;
        if (section.module->settings_validate &&
            !section.module->settings_validate(scene, section.patch, section.current, error)) {
            throw std::invalid_argument(error);
        }
    }
    json output = {{"ok", true}};
    for (const auto &section : sections) {
        if (!section.module->settings_apply) {
            continue;
        }
        json report = json::object();
        std::string error;
        if (!section.module->settings_apply(scene, section.patch, report, error)) {
            throw std::runtime_error(error);
        }
        for (const auto &field : report.items()) {
            output[field.key()] = field.value();
        }
    }
    applyCore(scene, core_patch, core_current);
    return output;
}

json preset(SceneData &scene, const std::string &name) {
    json merged = json::object();
    bool known = false;
    for (const auto *module : settingsModules()) {
        if (!module->settings_preset) {
            continue;
        }
        json patch = json::object();
        std::string error;
        if (!module->settings_preset(scene, name, patch, error)) {
            throw std::invalid_argument(error);
        }
        known = true;
        if (patch.is_object()) {
            merged.update(patch);
        }
    }
    require(known, "Unknown preset: " + name);
    return merged;
}

// The saved profile of one game: {"<section>": {...}}; sections merge flat.
json profileAsPatch(const json &entry) {
    require(entry.is_object(), "Saved game settings are invalid");
    json patch = json::object();
    for (const auto &section : entry.items()) {
        require(section.value().is_object(), "Saved game settings are invalid");
        for (const auto &field : section.value().items()) {
            patch[field.key()] = field.value();
        }
    }
    return patch;
}
json snapshot(SceneData &scene) {
    const auto withoutNulls = [](json values) {
        for (auto it = values.begin(); it != values.end();) {
            if (it.value().is_null()) {
                it = values.erase(it);
            } else {
                ++it;
            }
        }
        return values;
    };
    json entry = json::object();
    auto core = coreValues();
    if (core.contains("character_controller")) {
        core["character_controller"].erase("input_bindings");
    }
    entry[kCoreSection] = withoutNulls(std::move(core));
    for (const auto *module : settingsModules()) {
        entry[module->module] = withoutNulls(moduleValues(*module, scene));
    }
    return entry;
}

json status(UIContext &context) {
    json result = {{"ready", session.ready},
                   {"project", session.project},
                   {"revision", session.revision},
                   {"values", session.ready ? allValues(context.scene) : json::object()},
                   {"saved", profiles["games"].contains(session.project)},
                   {"error", session.error},
                   {"storage", "player_game_settings.json"}};
    for (const auto *module : settingsModules()) {
        if (!module->settings_limits) {
            continue;
        }
        const auto limits = module->settings_limits(context.scene);
        if (limits.is_object()) {
            for (const auto &field : limits.items()) {
                result[field.key()] = field.value();
            }
        }
    }
    return result;
}

// game.settings.<name> operations a module registered (module-owned, e.g. a reset action).
const std::function<bool(SceneData &, const json &, json &, std::string &)> *
findAction(const std::string &name) {
    for (const auto &hooks : Game::registry().hooks()) {
        if (!Game::registry().isModuleEnabled(hooks.module)) {
            continue;
        }
        const auto found = hooks.settings_actions.find(name);
        if (found != hooks.settings_actions.end()) {
            return &found->second;
        }
    }
    return nullptr;
}
} // namespace

void tickPlayerGameSettings(UIContext &context) {
    try {
        if (!ensureSession(context) || session.attempted_profile) {
            return;
        }
        session.attempted_profile = true;
        if (profiles["games"].contains(session.project)) {
            applySettingsPatch(context.scene, profileAsPatch(profiles["games"][session.project]),
                               true);
        }
    } catch (const std::exception &error) {
        session.error = error.what();
    }
}
void resetPlayerGameSettings() {
    session = Session{};
    profiles = emptyProfiles();
    loaded = false;
    storage_error.clear();
}
rtapi::Result playerGameSettingsCommand(UIContext &context, const std::string &operation,
                                        const json &config, json &output) {
    try {
        require(config.is_object(), "Game settings config must be an object");
        ensureSession(context);
        if (operation == "game.settings.status") {
            require(config.empty(), "Status takes no settings");
            output = status(context);
            return rtapi::Result::success();
        }
        static const std::set<std::string> kBuiltin = {"preset", "apply", "save", "restore"};
        const std::string prefix(kOperationPrefix);
        const std::string name =
            operation.compare(0, prefix.size(), prefix) == 0 ? operation.substr(prefix.size())
                                                              : std::string();
        if (!name.empty() && kBuiltin.count(name) == 0) {
            const auto *action = findAction(name);
            if (!action) {
                return rtapi::Result::fail("Unknown game settings operation");
            }
            json result = json::object();
            std::string error;
            require((*action)(context.scene, config, result, error), error);
            output = std::move(result);
            session.error.clear();
            return rtapi::Result::success();
        }
        require(session.ready, "Wait for the game to finish loading");
        if (operation == "game.settings.preset") {
            require(config.size() == 1 && config.contains("name") && config["name"].is_string(),
                    "Preset requires only a name string");
            output = {{"patch", preset(context.scene, config["name"].get<std::string>())}};
        } else if (operation == "game.settings.apply" || operation == "game.settings.save") {
            output = applySettingsPatch(context.scene, config);
            session.attempted_profile = true;
            if (operation == "game.settings.save") {
                auto saved = profiles;
                saved["games"][session.project] = snapshot(context.scene);
                writeProfiles(saved);
                output["saved"] = true;
            }
        } else if (operation == "game.settings.restore") {
            require(config.empty(), "Restore takes no settings");
            auto saved = profiles;
            saved["games"].erase(session.project);
            writeProfiles(saved);
            output = {{"reload_project", context.active_model_path}, {"scheduled", true}};
        } else {
            return rtapi::Result::fail("Unknown game settings operation");
        }
        session.error.clear();
        return rtapi::Result::success();
    } catch (const std::exception &error) {
        session.error = error.what();
        return rtapi::Result::fail(error.what());
    }
}
} // namespace AppRuntime
