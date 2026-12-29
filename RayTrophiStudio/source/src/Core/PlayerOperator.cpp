#include "Core/PlayerOperator.h"
#include "Core/PlayerAtmosphere.h"
#include "UI/PlayerKidLauncher.h"
#include "Core/PlayerSceneLoad.h"
#include "Core/Localization.h"
#include "Core/PlayerCamera.h"
#include "PostProcess/PostService.h"
#include "Core/PlayerGameSettings.h"
#include "Game/GameModule.h"
#include "Core/RuntimeProjectHost.h"
#include "RayFusion/RasterQualityState.h"
#include "Game/GameFlow.h"
#include "Game/GameStateMachine.h"
#include "Game/HudCanvas.h"
#include "Api/RtApiPlayerOperator.h"
#include "UI/PlayerOperatorUI.h"
#include "Api/RtApiWorld.h"
#include "Api/RtApiAnimation.h"
#include "Api/RtApiProject.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiDenoiser.h"
#include "Api/RtApiRayFusion.h"
#include "Api/RtApiScreenGi.h"
#include "Api/RtApiBodyPose.h"
#include "Api/RtApiExternalBody.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiMotion.h"
#include "Api/RtApiPresentationTier.h"
#include "Api/RtApiRealtimeDenoiser.h"
#include "Api/RtApiUpscale.h"
#include "Core/RuntimeFrameStep.h"
#include "Core/RuntimePerfToggles.h"
#include "Audio/AudioService.h"
#include "UIContext.h"
#include "scene_data.h"
#include "TriangleMesh.h"
#include "Input/ExternalBodyRigMath.h"
#include "Input/BodyPoseRuntime.h"
#include "Core/PlayerBoundedCamera.h"
#include "Core/PlayerCameraMatch.h"
#include "Input/BodyProxy.h"
#include <SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <set>
#include <tuple>
#include <utility>
#include <cctype>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <stdexcept>

extern SDL_Window *window;

namespace RayFusion {
bool playerProbeFieldEnabled();
void setPlayerProbeFieldEnabled(bool enabled);
} // namespace RayFusion

namespace AppRuntime {
namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;
json read(const fs::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return json();
    }
    auto value = json::parse(stream, nullptr, false);
    return value.is_discarded() ? json() : value;
}
void require(bool valid, const std::string &error) {
    if (!valid) {
        throw std::invalid_argument(error);
    }
}
void keys(const json &config, std::initializer_list<const char *> names) {
    for (const auto &entry : config.items()) {
        require(std::any_of(names.begin(), names.end(),
                            [&](const char *name) { return entry.key() == name; }),
                "Unknown field: " + entry.key());
    }
}
std::string text(const json &value, const char *key) {
    require(value.contains(key) && value[key].is_string(), std::string(key) + " must be a string");
    return value[key].get<std::string>();
}
std::string pathKey(const fs::path &path) {
    return playerScenePathKey(path);
}
struct ScanResult {
    json games = json::array();
    json warnings = json::array();
};
ScanResult scan(const json &roots) {
    ScanResult result;
    std::set<std::string> seen;
    const auto add = [&](const fs::path &path, const std::string &title, bool packaged) {
        std::error_code error;
        if (!fs::is_regular_file(path, error)) {
            return;
        }
        const auto key = pathKey(path);
        if (!seen.insert(key).second) {
            return;
        }
        auto thumbnail = path;
        thumbnail.replace_extension(".preview.png");
        result.games.push_back(
            {{"name", title.empty() ? projectPathToUtf8(path.stem()) : title},
             {"path", projectPathToUtf8(fs::absolute(path))},
             {"key", key},
             {"packaged", packaged},
             {"thumbnail",
              fs::is_regular_file(thumbnail, error) ? projectPathToUtf8(thumbnail) : ""}});
    };
    const auto packaged = read("player_scenes.json");
    if (packaged.is_object() && packaged.contains("scenes") && packaged["scenes"].is_array()) {
        for (const auto &entry : packaged["scenes"]) {
            if (entry.is_object() && entry.contains("path") && entry["path"].is_string()) {
                add(projectPathFromUtf8(entry["path"]), entry.value("name", ""), true);
            }
        }
    }
    for (const auto &root : roots) {
        std::error_code error;
        const auto directory = projectPathFromUtf8(root.get<std::string>());
        if (!fs::is_directory(directory, error)) {
            result.warnings.push_back("Folder unavailable: " + root.get<std::string>());
            continue;
        }
        fs::recursive_directory_iterator it(directory,
                                            fs::directory_options::skip_permission_denied, error);
        const fs::recursive_directory_iterator end;
        size_t visited = 0;
        while (it != end && visited++ < 50000 && result.games.size() < 4096) {
            const auto entry = *it;
            const auto name = projectPathToUtf8(entry.path().filename());
            if (entry.is_directory(error) &&
                (it.depth() >= 6 || name == ".git" || name == ".archive" ||
                 name == "node_modules" || name == ".venv" || entry.is_symlink(error))) {
                it.disable_recursion_pending();
            }
            auto extension = projectPathToUtf8(entry.path().extension());
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (extension == ".rtp") {
                add(entry.path(), "", false);
            }
            it.increment(error);
            if (error) {
                result.warnings.push_back("Some entries could not be read: " +
                                          root.get<std::string>());
                error.clear();
            }
        }
        if (visited >= 50000 || result.games.size() >= 4096) {
            result.warnings.push_back("Library scan limit reached; choose a narrower folder");
        }
    }
    std::sort(result.games.begin(), result.games.end(), [](const json &a, const json &b) {
        return a["name"].get<std::string>() < b["name"].get<std::string>();
    });
    return result;
}
// Floor calibration v2 (docs/dev/PLAYER_BODY_ROOM_MAPPING.md): NAMED corners in camera space
// (front = edge nearest the camera, left/right = the unmirrored camera image). Room X runs
// left -> right, Z from the back edge (0) to the front edge, Y up - a right-handed frame, so
// a placement is a plain rotation. v1 files (corners "1..4", any order) are not ready: their
// axes depended on click order and twice put X into the depth.
constexpr const char *kCornerNames[] = {"back_left", "back_right", "front_right", "front_left"};

// The picture size after the rotation: what the operator clicks on and the bridge tracks.
json uprightSize(const json &camera) {
    const int rotation = camera.value("rotation", 0);
    return rotation == 90 || rotation == 270 ? json::array({camera["height"], camera["width"]})
                                             : json::array({camera["width"], camera["height"]});
}

bool calibrationReady(const json &camera) {
    const auto document = read(projectPathFromUtf8(camera.value("calibration", "")));
    return document.is_object() && document.value("version", 0) == 2 &&
           document.contains("device_id") && document["device_id"] == camera["device_id"] &&
           document.value("rotation", 0) == camera.value("rotation", 0) &&
           document.contains("image_size") && document["image_size"] == uprightSize(camera) &&
           document.contains("points") && document["points"].is_array() &&
           document["points"].size() == 4;
}

// The saved floor calibration as the panel needs it: rectangle size, advanced angles, the named
// corner pixels (to edit them again) and how much of the picture the rectangle covers. The panel
// used to start from 4 x 3 m and 0/0/0 whatever was saved, and a re-save wrote those back.
json calibrationSummary(const json &camera) {
    const auto document = read(projectPathFromUtf8(camera.value("calibration", "")));
    if (!document.is_object() || document.value("version", 0) != 2 ||
        !document.contains("points") || !document["points"].is_array() ||
        !document.contains("room_size") || !document["room_size"].is_array() ||
        document["room_size"].size() != 2 || !document["room_size"][0].is_number() ||
        !document["room_size"][1].is_number()) {
        return nullptr;
    }
    json corners = json::object();
    double v_min = 1e9, v_max = -1e9;
    for (const auto &point : document["points"]) {
        if (point.contains("corner") && point["corner"].is_string() && point.contains("pixel") &&
            point["pixel"].is_array() && point["pixel"].size() == 2 &&
            point["pixel"][0].is_number() && point["pixel"][1].is_number()) {
            corners[point["corner"].get<std::string>()] = point["pixel"];
            v_min = std::min(v_min, point["pixel"][1].get<double>());
            v_max = std::max(v_max, point["pixel"][1].get<double>());
        }
    }
    const auto angle = [&](const char *name) {
        return document.contains(name) && document[name].is_number() ? document[name].get<double>()
                                                                       : 0.0;
    };
    const double height = uprightSize(camera)[1].get<double>();
    return {{"room_size", document["room_size"]},
            {"corners", corners},
            // Share of the picture height the rectangle spans; below ~25 % positions get shaky.
            {"coverage", corners.size() == 4 ? (v_max - v_min) / std::max(1.0, height) : 0.0},
            {"camera_pitch_degrees", angle("camera_pitch_degrees")},
            {"camera_roll_degrees", angle("camera_roll_degrees")}};
}

// A new capture mode with the SAME picture shape (e.g. 640x480 -> 1280x960) keeps the floor:
// corner pixels scale with the picture, the room does not change. Rewrites the saved file and
// returns true; a different shape (4:3 -> 16:9 crops or pads differently per driver) returns
// false and the operator recalibrates.
bool rescaleCalibration(const json &camera, const json &old_size) {
    const auto path = projectPathFromUtf8(camera.value("calibration", ""));
    auto document = read(path);
    const auto size = uprightSize(camera);
    if (!document.is_object() || document.value("version", 0) != 2 ||
        !document.contains("image_size") || document["image_size"] != old_size ||
        !document.contains("points") || !document["points"].is_array()) {
        return false;
    }
    const double old_w = old_size[0].get<double>(), old_h = old_size[1].get<double>();
    const double new_w = size[0].get<double>(), new_h = size[1].get<double>();
    if (std::abs(old_w / old_h - new_w / new_h) > 0.01 * (new_w / new_h)) {
        return false;
    }
    for (auto &point : document["points"]) {
        if (!point.contains("pixel") || !point["pixel"].is_array() || point["pixel"].size() != 2 ||
            !point["pixel"][0].is_number() || !point["pixel"][1].is_number()) {
            return false;
        }
        point["pixel"] = {std::min(point["pixel"][0].get<double>() * new_w / old_w, new_w - 1),
                          std::min(point["pixel"][1].get<double>() * new_h / old_h, new_h - 1)};
    }
    document["image_size"] = size;
    std::ofstream stream(path, std::ios::binary);
    stream << document.dump(2);
    return static_cast<bool>(stream);
}

void validateCamera(const json &candidate) {
    require(candidate["device_id"].is_string(), "device_id must be a string");
    for (const auto &range : {std::tuple<const char *, int, int>{"width", 160, 8192},
                              {"height", 120, 8192},
                              {"people", 1, 10}}) {
        const auto *key = std::get<0>(range);
        require(candidate[key].is_number_integer() && !candidate[key].is_boolean() &&
                    candidate[key].get<double>() >= std::get<1>(range) &&
                    candidate[key].get<double>() <= std::get<2>(range),
                std::string("Invalid ") + key);
    }
    for (const auto &range :
         {std::tuple<const char *, double, double>{"fps", 1, 240}, {"confidence", 0.1, 1}}) {
        const auto *key = std::get<0>(range);
        require(candidate[key].is_number() && std::isfinite(candidate[key].get<double>()) &&
                    candidate[key].get<double>() >= std::get<1>(range) &&
                    candidate[key].get<double>() <= std::get<2>(range),
                std::string("Invalid ") + key);
    }
    require(candidate["mirror"].is_boolean(), "mirror must be boolean");
    require(candidate["rotation"].is_number_integer() &&
                (candidate["rotation"] == 0 || candidate["rotation"] == 90 ||
                 candidate["rotation"] == 180 || candidate["rotation"] == 270),
            "rotation must be 0, 90, 180 or 270");
    require(candidate.contains("calibration") && candidate["calibration"].is_string(),
            "calibration must be a path string");
}

rtapi::Result selectMonitor(int index) {
    require(index >= 0 && index < SDL_GetNumVideoDisplays(), "Display is unavailable");
    json previous;
    runtimeDisplayStatus(previous);
    auto result = setRuntimeDisplay({{"fullscreen", false}});
    if (!result.ok) {
        return result;
    }
    SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED_DISPLAY(index),
                          SDL_WINDOWPOS_CENTERED_DISPLAY(index));
    if (previous.value("fullscreen", false)) {
        result = setRuntimeDisplay({{"fullscreen", true}});
    }
    return result;
}

struct State {
    json preferences = {{"version", 1}, {"locale", "en"},
                        {"roots", json::array({"scenes"})},
                        {"camera",
                         {{"device_id", ""},
                          {"width", 1280},
                          {"height", 720},
                          {"fps", 30.0},
                          {"people", 4},
                          {"confidence", 0.5},
                          {"mirror", false},
                          // Degrees clockwise that turn the camera picture upright (a camera
                          // mounted on its side). Calibration and tracking use the upright size.
                          {"rotation", 0},
                          {"calibration", ""}}},
                        {"appearance", "camera"},
                        {"avatar_profiles", json::object()},
                        {"avatar_assignments", json::object()},
                        {"display", json::object()},
                        {"render", json::object()},
                        {"atmosphere", json::object()},
                        {"audio", json::object()},
                        {"monitor", json::object()},
                        // project path -> {center:[x,z], yaw_degrees}: where the calibrated
                        // floor sits in that game's scene. Missing = floor centre at origin.
                        {"room_placement", json::object()},
                        // Scene camera = real camera while tracking (PlayerCameraMatch.h).
                        // vfov_degrees 0 = estimated from the floor corners.
                        {"camera_match", {{"enabled", false}, {"vfov_degrees", 0.0}}},
                        // Share of the scene's ambient light the camera card takes (0..1).
                        {"card_light", 0.6}};
    json launch_display = json::object();
    ScanResult library;
    std::future<ScanResult> scanning;
    PlayerCamera camera;
    std::string pending_open;
    std::string active_async_open_path;
    std::optional<Game::SceneLoadRequest> active_scene_request;
    bool close_console_on_open = false; // set by library.open: the pick starts play
    std::string current_project;
    std::string error;
    bool display_restored = false;
    bool render_restored = false;
    bool loaded = false;
    bool saved_locale = false;
    bool camera_was_active = false;
    bool camera_owns_card = false;
    bool card_light_applied = false;
    std::string camera_match_error;
#ifdef __ANDROID__
    bool dof_enabled = false;
#else
    bool dof_enabled = true;
#endif
    std::string audio_project;
    std::string render_project;
    std::string authored_tone_mapping = "agx";
    rtpost::PlayerDisplayColor display_color;
    // Device-aware FSR/SVGF choice: re-resolved when the active presentation
    // tier, display height, quality tier or the saved preference changes.
    std::string smart_key;
    json smart_resolved = json::object();
    int smart_tick = 0;
    UIContext *context = nullptr;
    fs::path settings = fs::absolute("player_operator.json");
    void load() {
        if (loaded) {
            return;
        }
        loaded = true;
        const auto defaults = preferences;
        try {
            const auto saved = read(settings);
            if (saved.is_object() && saved.contains("version") &&
                saved["version"].is_number_integer() && saved["version"].get<int>() == 1) {
                for (const char *name : {"roots", "appearance", "avatar_profiles",
                                         "avatar_assignments", "display", "render", "audio",
                                         "monitor", "locale", "room_placement", "atmosphere"}) {
                    if (saved.contains(name) && saved[name].type() == preferences[name].type()) {
                        preferences[name] = saved[name];
                        saved_locale |= std::string(name) == "locale";
                    }
                }
                if (saved.contains("camera_match") && saved["camera_match"].is_object()) {
                    const auto &match = saved["camera_match"];
                    if (match.contains("enabled") && match["enabled"].is_boolean()) {
                        preferences["camera_match"]["enabled"] = match["enabled"];
                    }
                    if (match.contains("vfov_degrees") && match["vfov_degrees"].is_number() &&
                        match["vfov_degrees"].get<double>() >= 0.0 &&
                        match["vfov_degrees"].get<double>() <= 120.0) {
                        preferences["camera_match"]["vfov_degrees"] = match["vfov_degrees"];
                    }
                }
                if (saved.contains("card_light") && saved["card_light"].is_number() &&
                    saved["card_light"].get<double>() >= 0.0 &&
                    saved["card_light"].get<double>() <= 1.0) {
                    preferences["card_light"] = saved["card_light"];
                }
                if (saved.contains("camera") && saved["camera"].is_object()) {
                    preferences["camera"].update(saved["camera"]);
                }
                validateCamera(preferences["camera"]);
                require(preferences["roots"].size() <= 16, "Too many saved library folders");
                for (const auto &root : preferences["roots"]) {
                    require(root.is_string(), "Saved library folder must be a path string");
                }
                require(preferences["appearance"] == "camera" ||
                            preferences["appearance"] == "avatar",
                        "Unknown saved player appearance");
            }
        } catch (const std::exception &exception) {
            preferences = defaults;
            error =
                std::string("Operator settings were invalid; defaults loaded: ") + exception.what();
        }
        auto &render = preferences["render"];
        const auto previous_render = render;
        render.erase("presentation_tier");
        render.erase("rt_shadow");
        render.erase("probe_producer");
        if (render != previous_render) {
            try {
                save();
            } catch (const std::exception &exception) {
                error = exception.what();
            }
        }
        std::string language_error;
#ifdef __ANDROID__
        // Without a saved choice the OS language list (applied at startup) stays in force.
        if (saved_locale &&
            !Localization::setLocale(preferences.value("locale", std::string("en")), language_error)) {
#else
        if (!Localization::setLocale(preferences.value("locale", std::string("en")), language_error)) {
#endif
            const auto unavailable = language_error;
            std::string ignored;
            Localization::setLocale("en", ignored);
            error = unavailable;
        }
        scanning =
            std::async(std::launch::async, [roots = preferences["roots"]] { return scan(roots); });
    }
    void save() {
        auto temporary = settings;
        temporary += ".tmp";
        {
            std::ofstream stream(temporary, std::ios::binary);
            stream << preferences.dump(2);
            require(static_cast<bool>(stream), "Could not save operator settings");
        }
        std::error_code code;
#ifdef _WIN32
        // Windows replace preserves the old settings when publication fails.
        require(MoveFileExW(temporary.c_str(), settings.c_str(),
                            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0,
                "Could not publish operator settings");
#else
        fs::rename(temporary, settings, code);
        require(!code, "Could not publish operator settings");
#endif
    }
};
std::unique_ptr<State> instance;
State &state() {
    if (!instance) {
        instance = std::make_unique<State>();
    }
    instance->load();
    return *instance;
}
void avatarVisible(UIContext &context, const std::string &character, bool visible) {
    for (auto &model : context.scene.importedModelContexts) {
        if (model.importName != character) {
            continue;
        }
        for (const auto &member : model.members) {
            const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
            if (mesh) {
                const auto result = rtapi::setObjectVisible(mesh->nodeName, visible);
                require(result.ok, result.error);
            }
        }
        model.visible = visible;
    }
}

json characters(State &s, UIContext &context) {
    json result = json::array();
    json bindings;
    rtapi::getExternalBodyPoses(bindings);
    for (const auto &character : rtapi::listAnimCharacters()) {
        const std::string key = s.current_project + "|" + character.name;
        auto mapping = s.preferences["avatar_profiles"].value(key, json::object());
        for (const auto &binding : bindings.value("bindings", json::array())) {
            if (binding.value("character", "") == character.name) {
                mapping = binding["config"];
            }
        }
        bool ready = false;
        std::string reason = "Needs a prepared body-to-rig mapping";
        if (!mapping.empty()) {
            for (const auto &model : context.scene.importedModelContexts) {
                if (model.importName != character.name) {
                    continue;
                }
                Input::ExternalRigMapping parsed;
                ready = Input::parseExternalRigMapping(mapping, model.nodeHierarchy,
                                                       model.rigAnatomy.controls, parsed, reason);
                break;
            }
        }
        result.push_back({{"name", character.name},
                          {"bones", character.bone_count},
                          {"ready", ready},
                          {"reason", ready ? "Prepared mapping" : reason},
                          {"visible", character.visible}});
    }
    return result;
}

// Where the calibrated floor sits in the current game's scene; the camera worker applies it to
// every joint before poses reach Player. Saved per project as {mode, center, yaw_degrees,
// step_scale}. mode "auto" (also when nothing is saved) follows the scene camera's home pose,
// the broadcast model: the game camera stands where the webcam stands, so the room's front edge
// faces it and the room centre goes to where it looks on the floor. "manual" uses center/yaw.
// The result always carries the resolved center/yaw plus mirror (the camera mirror setting:
// one mirror for preview, positions and cutout).
json roomPlacement(const State &s) {
    const auto &all = s.preferences["room_placement"];
    json saved = !s.current_project.empty() && all.contains(s.current_project) &&
                         all[s.current_project].is_object()
                     ? all[s.current_project]
                     : json::object();
    const auto number = [&](const char *name, double fallback) {
        return saved.contains(name) && saved[name].is_number() ? saved[name].get<double>()
                                                               : fallback;
    };
    const bool manual = saved.value("mode", json("auto")) == "manual";
    json result = {{"mode", manual ? "manual" : "auto"},
                   {"step_scale", std::clamp(number("step_scale", 1.0), 1.0, 2.0)},
                   {"mirror", s.preferences["camera"].value("mirror", false)}};
    if (manual) {
        const auto center = saved.value("center", json::array({0.0, 0.0}));
        const bool valid = center.is_array() && center.size() == 2 && center[0].is_number() &&
                           center[1].is_number();
        result["center"] = valid ? center : json::array({0.0, 0.0});
        result["yaw_degrees"] = number("yaw_degrees", 0.0);
        return result;
    }
    const auto &camera = boundedCamera();
    Vec3 from = camera.home_pos, forward = camera.home_forward;
    float focus = camera.home_focus;
    // While the scene camera is matched to the webcam, keep following the GAME's camera.
    const bool authored = cameraMatchAuthoredHome(from, forward, focus);
    if (!authored && !camera.home_captured) {
        result["center"] = {0.0, 0.0};
        result["yaw_degrees"] = 0.0;
        result["auto_source"] = "no_scene_camera";
        return result;
    }
    // Where the home view meets the floor (y = 0); a level or upward view uses the focus point.
    Vec3 look = from + forward * focus;
    if (forward.y < -1e-3f) {
        const float t = -from.y / forward.y;
        if (t > 0.0f && t < 50.0f) {
            look = from + forward * t;
        }
    }
    const float fx = forward.x, fz = forward.z;
    const float flat = std::sqrt(fx * fx + fz * fz);
    // Room +X (camera right) -> scene camera right, room +Z (toward the webcam) -> toward the
    // scene camera: (cos, -sin) = right = (-fz, fx), so yaw = atan2(-fx, -fz).
    result["yaw_degrees"] =
        flat > 1e-4f ? std::atan2(-fx / flat, -fz / flat) * 180.0 / 3.14159265358979 : 0.0;
    result["center"] = {look.x, look.z};
    result["auto_source"] = "scene_camera";
    return result;
}

// The scene-space play area the placement produces (published while tracking runs).
Input::BodyPlayArea playArea(const json &placement, const json &summary) {
    Input::BodyPlayArea area;
    if (!summary.is_object()) {
        return area;
    }
    const double scale = placement.value("step_scale", 1.0);
    area.valid = true;
    area.center_x = placement["center"][0].get<float>();
    area.center_z = placement["center"][1].get<float>();
    area.width = static_cast<float>(summary["room_size"][0].get<double>() * scale);
    area.depth = static_cast<float>(summary["room_size"][1].get<double>() * scale);
    area.yaw_degrees = placement["yaw_degrees"].get<float>();
    return area;
}

// Camera match status for the panel: the pose estimated from the saved calibration (with the
// manual field of view when set), its plausibility verdicts and whether it is applied now.
json cameraMatchStatus(const State &s) {
    const auto &match = s.preferences["camera_match"];
    const double vfov = match.value("vfov_degrees", 0.0);
    double coverage = 0.0;
    const auto document = read(projectPathFromUtf8(s.preferences["camera"].value("calibration", "")));
    const auto pose = cameraPoseFromCalibration(document, vfov, coverage);
    auto issues = json::array();
    if (document.is_object()) {
        for (const auto &issue : CoreCamera::floorCalibrationIssues(pose, coverage)) {
            issues.push_back(issue);
        }
    }
    return {{"enabled", match.value("enabled", false)}, {"vfov_degrees", vfov},
            {"active", cameraMatchActive()}, {"coverage", coverage},
            {"error", s.camera_match_error},
            {"estimate", CoreCamera::floorCameraPoseJson(pose)}, {"issues", issues}};
}

bool applyCurrentCameraMatch(const State &s, UIContext &context, const json &placement,
                             std::string &error) {
    const auto document = read(projectPathFromUtf8(s.preferences["camera"].value("calibration", "")));
    double coverage = 0.0;
    const auto pose = cameraPoseFromCalibration(
        document, s.preferences["camera_match"].value("vfov_degrees", 0.0), coverage);
    json resolved = placement;
    resolved["mirror"] = s.preferences["camera"].value("mirror", false);
    return applyCameraMatch(context, pose, resolved,
                            document.is_object() ? document.value("room_size", json()) : json(),
                            error);
}

void applyCardLight(const State &s) {
    std::string ignored;
    Input::bodyProxies().setConfig({{"card_ambient_tint", s.preferences["card_light"]}}, ignored);
}

rtpost::PlayerDisplayColor readDisplayColor(const json &color) {
    require(color.is_object(), "color settings must be an object");
    keys(color, {"ev_compensation", "saturation", "gamma"});
    const auto read = [&](const char *key, double lower, double upper) -> std::optional<float> {
        const auto field = color.find(key);
        if (field == color.end()) {
            return std::nullopt;
        }
        require(field->is_number(), std::string(key) + " must be a number");
        const double value = field->get<double>();
        require(std::isfinite(value) && lower <= value && value <= upper,
                std::string(key) + " is outside its supported range");
        return static_cast<float>(value);
    };
    return {read("ev_compensation", -4, 4).value_or(0.0f),
            read("saturation", 0, 4), read("gamma", 0.1, 10)};
}

json colorStatus(const State &s, const rtapi::PostState &post) {
    const auto saved = s.preferences["render"].value("color", json::object());
    const auto &color = s.display_color;
    return {
        {"ev_compensation", color.ev_compensation},
        {"gain", rtpost::compensatedGain(post.exposure, color.ev_compensation)},
        {"saturation", color.saturation.value_or(post.saturation)},
        {"gamma", color.gamma.value_or(post.gamma)},
        {"scene", {{"gain", post.exposure}, {"saturation", post.saturation},
                   {"gamma", post.gamma}}},
        {"saved", saved.is_object() ? saved : json::object()},
    };
}

json renderStatusSnapshot(const State &s) {
    const auto quality = rtapi::viewportQuality();
    const auto lighting = rtapi::viewportPreviewLighting();
    const auto taa = rtapi::viewportTaa();
    const auto rtShadow = rtapi::rtShadow();
    const auto screenGi = rtapi::screenGiStatus();
    const auto probe = rtapi::rayFusionProbeFieldStatus();
    rtapi::PostState post;
    rtapi::getPost(post);
    const auto &saved_render = s.preferences["render"];
    const auto tone = saved_render.find("tone_mapping");
    return {
        {"quality", quality.preset.empty() ? "auto" : quality.preset},
        {"preview_lighting", lighting.preset.empty() ? "scene" : lighting.preset},
        {"taa", taa.enabled},
        {"taa_samples", taa.target_samples},
        {"taa_supported", taa.supported},
        {"dof", s.dof_enabled},
        {"color", colorStatus(s, post)},
        {"tone_mapping", {
            {"mode", tone != saved_render.end() && tone->is_string()
                ? tone->get<std::string>() : "scene"},
            {"active", post.tone_mapping},
            {"scene", s.authored_tone_mapping},
        }},
        {"rt_shadow", rtShadow.enabled},
        {"rt_shadow_supported", rtShadow.supported},
        {"rt_shadow_ready", rtShadow.ready},
        {"screen_gi", screenGi.settings.enabled},
        {"screen_gi_supported", screenGi.supported},
        {"screen_gi_ready", screenGi.ready},
        {"depth_prepass", rtapi::rasterDepthPrepass()},
        {"surface_normal_maps", AppRuntime::PerfToggles::surfacePaintPbrChannels()},
        {"probe_enabled", RayFusion::playerProbeFieldEnabled()},
        {"probe_supported", probe.supported},
        {"probe_producer", probe.producer_traced_requested ? "traced" : "sky_bake"},
        {"probe_producer_actual", probe.producer},
        {"probe_follow_camera", probe.follow_camera},
        {"probe_bounce", probe.bounce.requested},
        {"probe_shadow_fill", rtapi::rayFusionProbeShadowFill()},
        {"upscale", s.preferences["render"].value("upscale", std::string("auto"))},
        {"upscale_quality",
         s.preferences["render"].value("upscale_quality", std::string("auto"))},
        {"denoiser", s.preferences["render"].value("denoiser", std::string("auto"))},
        // What "auto" resolved to on this device right now, and why; plus the
        // observed engine state, which can differ (missing DLL, tier fallback).
        {"smart", s.smart_resolved},
        {"fsr_active", rtapi::upscaleStats(false).active},
        {"svgf_enabled", rtapi::realtimeDenoiserSettings().enabled},
        {"saved", s.preferences["render"]},
    };
}

bool oneOf(const std::string &value, std::initializer_list<const char *> options) {
    for (const char *option : options) {
        if (value == option) {
            return true;
        }
    }
    return false;
}

void validateRenderConfig(const json &config) {
    keys(config, {"quality", "preview_lighting", "taa", "taa_samples", "dof",
                  "rt_shadow", "screen_gi", "depth_prepass", "surface_normal_maps", "probe_enabled",
                  "probe_producer", "probe_follow_camera", "probe_bounce", "probe_shadow_fill",
                  "presentation_tier", "upscale", "upscale_quality", "denoiser"});
    if (config.contains("presentation_tier")) {
        require(config["presentation_tier"].is_string() &&
                    oneOf(config["presentation_tier"].get<std::string>(),
                          {"automatic", "fast_raster", "hybrid_rayfusion_rt", "full_vulkan_rt"}),
                "presentation_tier must be automatic, fast_raster, hybrid_rayfusion_rt or "
                "full_vulkan_rt");
    }
    if (config.contains("upscale")) {
        require(config["upscale"].is_string() &&
                    oneOf(config["upscale"].get<std::string>(), {"auto", "off", "fsr"}),
                "upscale must be auto, off or fsr");
    }
    if (config.contains("upscale_quality")) {
        require(config["upscale_quality"].is_string() &&
                    oneOf(config["upscale_quality"].get<std::string>(),
                          {"auto", "quality", "balanced", "performance", "ultra_performance",
                           "native_aa"}),
                "upscale_quality must be auto, quality, balanced, performance or "
                "ultra_performance or native_aa");
    }
    if (config.contains("denoiser")) {
        require(config["denoiser"].is_string() &&
                    oneOf(config["denoiser"].get<std::string>(), {"auto", "off", "svgf"}),
                "denoiser must be auto, off or svgf");
    }
    if (config.contains("quality")) {
        require(config["quality"].is_string(), "quality must be a string");
        const auto q = config["quality"].get<std::string>();
        require(q == "auto" || q == "performance" || q == "balanced" ||
                    q == "quality" || q == "full",
                "quality must be auto, performance, balanced, quality, or full");
    }
    if (config.contains("preview_lighting")) {
        require(config["preview_lighting"].is_string(), "preview_lighting must be a string");
        const auto p = config["preview_lighting"].get<std::string>();
        require(p == "scene" || p == "three_point",
                "preview_lighting must be scene or three_point");
    }
    if (config.contains("taa")) {
        require(config["taa"].is_boolean(), "taa must be a boolean");
    }
    if (config.contains("taa_samples")) {
        require(config["taa_samples"].is_number_integer(), "taa_samples must be an integer");
        const int n = config["taa_samples"].get<int>();
        require(n >= 1 && n <= 256, "taa_samples must be between 1 and 256");
    }
    if (config.contains("dof")) {
        require(config["dof"].is_boolean(), "dof must be a boolean");
    }
    if (config.contains("rt_shadow")) {
        require(config["rt_shadow"].is_boolean(), "rt_shadow must be a boolean");
    }
    if (config.contains("screen_gi")) {
        require(config["screen_gi"].is_boolean(), "screen_gi must be a boolean");
    }
    if (config.contains("depth_prepass")) {
        require(config["depth_prepass"].is_boolean(), "depth_prepass must be a boolean");
    }
    if (config.contains("surface_normal_maps")) {
        require(config["surface_normal_maps"].is_boolean(),
                "surface_normal_maps must be a boolean");
    }
    if (config.contains("probe_enabled")) {
        require(config["probe_enabled"].is_boolean(), "probe_enabled must be a boolean");
    }
    if (config.contains("probe_producer")) {
        require(config["probe_producer"] == "sky_bake" || config["probe_producer"] == "traced",
                "probe_producer must be sky_bake or traced");
    }
    if (config.contains("probe_follow_camera")) {
        require(config["probe_follow_camera"].is_boolean(),
                "probe_follow_camera must be a boolean");
    }
    if (config.contains("probe_bounce")) {
        require(config["probe_bounce"].is_boolean(), "probe_bounce must be a boolean");
    }
    if (config.contains("probe_shadow_fill")) {
        const json &fill = config["probe_shadow_fill"];
        require(fill.is_number() && fill.get<double>() >= 0.0 && fill.get<double>() <= 1.0,
                "probe_shadow_fill must be a number between 0 and 1");
    }
}

void applyRenderSettings(State &s, const json &patch) {
    if (patch.contains("quality")) {
        const auto res = rtapi::setViewportQuality(patch["quality"].get<std::string>());
        require(res.ok, res.error);
    }
    if (patch.contains("preview_lighting")) {
        const auto res =
            rtapi::setViewportPreviewLighting(patch["preview_lighting"].get<std::string>());
        require(res.ok, res.error);
    }
    if (patch.contains("taa") || patch.contains("taa_samples")) {
        const auto cur = rtapi::viewportTaa();
        const bool enabled = patch.contains("taa") ? patch["taa"].get<bool>() : cur.enabled;
        const int samples = patch.contains("taa_samples")
            ? patch["taa_samples"].get<int>()
            : (cur.target_samples > 0 ? cur.target_samples : 16);
        const auto res = rtapi::setViewportTaa(enabled, samples);
        require(res.ok, res.error);
    }
    if (patch.contains("dof")) {
        const bool dof = patch["dof"].get<bool>();
        const auto res = rtapi::setViewportDepthOfField(dof, 24.0f, 32);
        require(res.ok, res.error);
        s.dof_enabled = dof;
    }
    if (patch.contains("presentation_tier")) {
        json ignored;
        const auto res =
            rtapi::setPresentationTier(patch["presentation_tier"].get<std::string>(), ignored);
        require(res.ok, res.error);
    }
    if (patch.contains("rt_shadow")) {
        // The operator's choice wins over the project's and is never saved into it.
        const bool value = patch["rt_shadow"].get<bool>();
        const bool projectValue = RayFusion::projectRasterQuality().rtShadow;
        const auto res = rtapi::setRtShadow(value);
        require(res.ok, res.error);
        RayFusion::recordRasterQuality(
            [projectValue](RayFusion::RasterQuality &q) { q.rtShadow = projectValue; });
        RayFusion::changeRasterQualityOperator(
            [value](RayFusion::RasterQualityOperator &o) { o.rtShadow = value; });
    }
    if (patch.contains("screen_gi")) {
        const bool value = patch["screen_gi"].get<bool>();
        const auto projectValue = RayFusion::projectRasterQuality().screenGi;
        auto settings = projectValue;
        settings.enabled = value;
        std::string giError;
        const bool applied = rtapi::setScreenGi(settings, giError);
        require(applied || !value, giError);
        RayFusion::recordRasterQuality(
            [projectValue](RayFusion::RasterQuality &q) { q.screenGi = projectValue; });
        RayFusion::changeRasterQualityOperator(
            [value](RayFusion::RasterQualityOperator &o) { o.screenGi = value; });
    }
    if (patch.contains("depth_prepass")) {
#ifdef __ANDROID__
        const bool prepass = patch["depth_prepass"].get<bool>();
#else
        // A saved "off" would disable single-pass raster for good, and the
        // desktop settings page no longer offers a way back.
        const bool prepass = true;
#endif
        const auto res = rtapi::setRasterDepthPrepass(prepass);
        require(res.ok, res.error);
    }
    if (patch.contains("surface_normal_maps")) {
        AppRuntime::PerfToggles::setSurfacePaintPbrChannels(
            patch["surface_normal_maps"].get<bool>());
    }
    if (patch.contains("probe_enabled")) {
        RayFusion::setPlayerProbeFieldEnabled(patch["probe_enabled"].get<bool>());
    }
    if (patch.contains("probe_producer")) {
        rtapi::setRayFusionProbeProducer(patch["probe_producer"].get<std::string>() == "traced");
    }
    if (patch.contains("probe_follow_camera")) {
        const bool value = patch["probe_follow_camera"].get<bool>();
        const auto projectValue = RayFusion::projectRasterQuality().probeFollowCamera;
        rtapi::setRayFusionProbeFollowCamera(value);
        RayFusion::recordRasterQuality(
            [projectValue](RayFusion::RasterQuality &q) { q.probeFollowCamera = projectValue; });
        RayFusion::changeRasterQualityOperator(
            [value](RayFusion::RasterQualityOperator &o) { o.probeFollowCamera = value; });
    }
    if (patch.contains("probe_bounce")) {
        const bool value = patch["probe_bounce"].get<bool>();
        const bool projectValue = RayFusion::projectRasterQuality().probeBounce;
        rtapi::setRayFusionProbeBounce(value);
        RayFusion::recordRasterQuality(
            [projectValue](RayFusion::RasterQuality &q) { q.probeBounce = projectValue; });
        RayFusion::changeRasterQualityOperator(
            [value](RayFusion::RasterQualityOperator &o) { o.probeBounce = value; });
    }
    if (patch.contains("probe_shadow_fill")) {
        const float value = patch["probe_shadow_fill"].get<float>();
        rtapi::setRayFusionProbeShadowFill(value);
        RayFusion::changeRasterQualityOperator(
            [value](RayFusion::RasterQualityOperator &o) { o.probeShadowFill = value; });
    }
    // upscale / upscale_quality / denoiser are applied by applySmartRender,
    // which needs the whole saved preference plus the live device state.
}

struct SmartRenderInputs {
    std::string active_tier;
    uint32_t display_h = 0;
    AppRuntime::RuntimeQualityTier tier = AppRuntime::RuntimeQualityTier::DesktopBalanced;
    bool mobile = false;
};

std::string renderPreference(const json &render, const char *key) {
    const auto it = render.find(key);
    return it != render.end() && it->is_string() ? it->get<std::string>() : std::string("auto");
}

// Policy for "auto" (explicit choices always win):
// - Low-power devices (Android, mobile_low_power tier): FSR and SVGF off. The
//   FSR runtime is a Windows DLL and SVGF costs several ms on mobile GPUs.
// - Full Vulkan RT: SVGF on (the traced image is noisy without it) and FSR on;
//   FSR quality steps down with display height (>=2000 px performance, >=1400
//   balanced, else quality) and one step up on desktop_high.
// - Hybrid raster: SVGF does not apply. FSR only at >=1400 px or on
//   desktop_high; below that TAA is cheaper for the same picture.
// - Fast raster / automatic legacy path: FSR and SVGF off (TAA path).
json resolveSmartRender(const json &render, const SmartRenderInputs &in) {
    using AppRuntime::RuntimeQualityTier;
    const bool lowPower = in.mobile || in.tier == RuntimeQualityTier::MobileLowPower;
    const bool fullRt = in.active_tier == "full_vulkan_rt";
    const bool hybrid = in.active_tier == "hybrid_rayfusion_rt";
    std::string quality = in.display_h >= 2000 ? "performance"
                          : in.display_h >= 1400 ? "balanced"
                                                 : "quality";
    if (in.tier == RuntimeQualityTier::DesktopHigh) {
        quality = quality == "performance" ? "balanced" : "quality";
    }
    std::string upscale = "off";
    std::string reason;
    if (lowPower) {
        reason = "low-power device: FSR and SVGF stay off";
    } else if (fullRt) {
        upscale = "fsr";
        reason = "full RT: SVGF denoises and FSR upscales the traced image";
    } else if (hybrid && (in.display_h >= 1400 || in.tier == RuntimeQualityTier::DesktopHigh)) {
        upscale = "fsr";
        reason = "hybrid raster at high resolution: FSR replaces TAA";
    } else if (hybrid) {
        reason = "hybrid raster below 1440p: TAA is cheaper than FSR";
    } else {
        reason = "raster path: TAA, no upscaling or SVGF";
    }
    std::string denoiser = fullRt && !lowPower ? "svgf" : "off";

    const auto upscalePref = renderPreference(render, "upscale");
    const auto qualityPref = renderPreference(render, "upscale_quality");
    const auto denoiserPref = renderPreference(render, "denoiser");
    if (upscalePref != "auto") upscale = upscalePref;
    if (qualityPref != "auto") quality = qualityPref;
    if (denoiserPref != "auto") denoiser = denoiserPref;
    return {{"upscale", upscale},
            {"upscale_quality", quality},
            {"denoiser", denoiser},
            {"upscale_auto", upscalePref == "auto"},
            {"upscale_quality_auto", qualityPref == "auto"},
            {"denoiser_auto", denoiserPref == "auto"},
            {"reason", reason},
            {"active_tier", in.active_tier},
            {"display_h", in.display_h},
            {"device_tier", AppRuntime::qualityTierName(in.tier)}};
}

const char *upscaleQualityName(VulkanRT::UpscaleQuality quality) {
    switch (quality) {
    case VulkanRT::UpscaleQuality::Balanced: return "balanced";
    case VulkanRT::UpscaleQuality::Performance: return "performance";
    case VulkanRT::UpscaleQuality::UltraPerformance: return "ultra_performance";
    case VulkanRT::UpscaleQuality::NativeAA: return "native_aa";
    default: return "quality";
    }
}

// Never throws: called from the frame tick. Failures land in s.error and in
// the resolved block so the panel and IPC show them instead of a silent no-op.
void applySmartRender(State &s, bool force) {
    json presentation;
    if (!rtapi::getPresentationStatus(presentation).ok) {
        return;
    }
    SmartRenderInputs in;
    in.active_tier = presentation.value("active_tier", std::string("automatic"));
    in.display_h = rtapi::upscaleStats(false).display_h;
    in.tier = AppRuntime::currentQualityTier();
#ifdef __ANDROID__
    in.mobile = true;
#endif
    const json &render = s.preferences["render"];
    const std::string key = in.active_tier + "|" + std::to_string(in.display_h) + "|" +
        AppRuntime::qualityTierName(in.tier) + "|" + renderPreference(render, "upscale") + "|" +
        renderPreference(render, "upscale_quality") + "|" + renderPreference(render, "denoiser");
    if (!force && key == s.smart_key) {
        return;
    }
    s.smart_key = key;
    json resolved = resolveSmartRender(render, in);
    std::string failure;
    const auto upscale = resolved["upscale"].get<std::string>();
    const auto quality = resolved["upscale_quality"].get<std::string>();
    const auto denoiser = resolved["denoiser"].get<std::string>();
    if (upscale != "off" || denoiser != "off") {
        // FSR refuses to run without the motion AOV and SVGF needs it as well.
        const auto motion = rtapi::setMotion(true, std::nullopt);
        if (!motion.ok) failure = motion.error;
    }
    const auto current = rtapi::upscaleSettings();
    const bool currentOn = current.mode != VulkanRT::UpscaleMode::Off;
    // setUpscale resets accumulation: only call it on a real change.
    if (failure.empty() && ((upscale != "off") != currentOn ||
                            (upscale != "off" && quality != upscaleQualityName(current.quality)))) {
        const auto result = rtapi::setUpscale(upscale, quality, std::nullopt, std::nullopt);
        if (!result.ok) failure = result.error;
    }
    if (failure.empty() &&
        (denoiser == "svgf") != rtapi::realtimeDenoiserSettings().enabled) {
        const auto result = rtapi::setRealtimeDenoiser(denoiser, std::nullopt, std::nullopt,
                                                       std::nullopt, std::nullopt, std::nullopt,
                                                       std::nullopt);
        if (!result.ok) failure = result.error;
    }
    if (!failure.empty()) {
        resolved["error"] = failure;
        s.error = "Smart render setting unavailable: " + failure;
    }
    s.smart_resolved = std::move(resolved);
}

void restoreRenderSettings(State &s) {
    json effective = json::object();
    effective["probe_enabled"] = false;
#ifdef __ANDROID__
    effective["quality"] = "performance";
    effective["taa"] = false;
    effective["dof"] = false;
#endif
    if (s.preferences.contains("render") && s.preferences["render"].is_object()) {
        effective.update(s.preferences["render"]);
    }
    effective.erase("tone_mapping");
    effective.erase("color");
    try {
        validateRenderConfig(effective);
        applyRenderSettings(s, effective);
    } catch (const std::exception &error) {
        s.error = std::string("Saved render setting unavailable: ") + error.what();
    }
    applySmartRender(s, true);
}

void saveToneMapping(State &s, const std::string &mode) {
    rtapi::PostState previous;
    const auto read = rtapi::getPost(previous);
    require(read.ok, read.error);
    const auto saved_render = s.preferences["render"];
    const auto result = rtapi::setPostToneMapping(mode == "scene" ? s.authored_tone_mapping : mode);
    require(result.ok, result.error);

    try {
        if (mode == "scene") {
            s.preferences["render"].erase("tone_mapping");
        } else {
            rtapi::PostState active;
            rtapi::getPost(active);
            s.preferences["render"]["tone_mapping"] = active.tone_mapping;
        }
        s.save();
    } catch (...) {
        s.preferences["render"] = saved_render;
        rtapi::setPostToneMapping(previous.tone_mapping);
        throw;
    }
}

void publishDisplayColor(State &s, const rtpost::PlayerDisplayColor &color) {
    s.display_color = color;
    rtpost::setPlayerDisplayColor(color);
    if (s.context) {
        rtpost::syncDisplay(s.context->color_processor, s.context->scene.camera.get(), false);
        s.context->apply_tonemap = true;
    }
}

void saveDisplayColor(State &s, const json &config) {
    const auto previous = s.preferences["render"];
    auto next = previous;
    const bool reset = config.contains("reset");
    if (reset) {
        require(config.size() == 1 && config["reset"] == true, "use reset: true by itself");
        next.erase("color");
        next.erase("tone_mapping");
    } else {
        require(!config.empty(), "provide at least one color setting");
        readDisplayColor(config);
        auto saved = previous.value("color", json::object());
        if (!saved.is_object()) {
            saved = json::object();
        }
        saved.update(config);
        next["color"] = std::move(saved);
    }
    const auto color = readDisplayColor(next.value("color", json::object()));
    rtapi::PostState post;
    const bool restore_tone = reset && previous.contains("tone_mapping");
    if (restore_tone) {
        const auto read = rtapi::getPost(post);
        require(read.ok, read.error);
        const auto result = rtapi::setPostToneMapping(s.authored_tone_mapping);
        require(result.ok, result.error);
    }
    try {
        s.preferences["render"] = std::move(next);
        s.save();
    } catch (...) {
        s.preferences["render"] = previous;
        if (restore_tone) {
            rtapi::setPostToneMapping(post.tone_mapping);
        }
        throw;
    }
    publishDisplayColor(s, color);
}
} // namespace

void restorePlayerOperatorToneMapping() {
    auto &s = state();
    rtapi::PostState authored;
    if (!rtapi::getPost(authored).ok) {
        return;
    }
    s.authored_tone_mapping = authored.tone_mapping;
    const auto &render = s.preferences["render"];
    try {
        publishDisplayColor(s, readDisplayColor(render.value("color", json::object())));
    } catch (const std::exception &error) {
        publishDisplayColor(s, {});
        s.error = std::string("Saved display color setting unavailable: ") + error.what();
    }
    const auto saved = render.find("tone_mapping");
    if (saved != render.end()) {
        if (!saved->is_string()) {
            s.error = "Saved tone mapping mode must be a string";
        } else {
            const auto result = rtapi::setPostToneMapping(saved->get<std::string>());
            if (!result.ok) {
                s.error = result.error;
            }
        }
    }
}

void tickPlayerOperator() {
    auto &s = state();
    const auto restoreProjectRenderSettings = [&] {
        s.render_restored = true;
        s.render_project = s.current_project;
        restoreRenderSettings(s);
    };
    // Join before accessing scene-owned camera, audio or render settings.
    const auto finishOpen = [&](const std::string &path, const rtapi::Result &loaded,
                                std::optional<Game::SceneLoadRequest> &req) {
        if (req) {
            Game::finishSceneLoad(*req, loaded.ok);
            req.reset();
        }
        const bool close_console = std::exchange(s.close_console_on_open, false);
        if (loaded.ok) {
            s.current_project = pathKey(projectPathFromUtf8(path));
            // The first frame can run before the next tick. Its HDR pass fixes
            // the motion attachment layout for the lifetime of this viewport.
            restoreProjectRenderSettings();
            if (close_console) {
                closePlayerOperator();
            }
        } else {
            s.error = loaded.error;
        }
    };
    if (asyncRuntimeProjectInFlight()) {
        rtapi::Result finished;
        if (!pollAsyncRuntimeProject(&finished)) {
            const auto path = std::exchange(s.active_async_open_path, std::string());
            finishOpen(path, finished, s.active_scene_request);
        }
        return;
    }
    s.camera.tick();
    if (s.loaded && !s.card_light_applied) {
        s.card_light_applied = true;
        applyCardLight(s);
    }
    if (s.context && !s.context->active_model_path.empty()) {
        const auto project = pathKey(projectPathFromUtf8(s.context->active_model_path));
        if (!s.current_project.empty() && s.current_project != project) {
            forgetCameraMatch(); // never restore one game's camera onto another
        }
        if (!s.current_project.empty() && s.current_project != project &&
            s.camera.status().value("active", false)) {
            s.camera.command("stop", json::object());
            rtapi::clearBodyPoses();
            s.error = "Game changed; restart camera input for the new scene";
        }
        s.current_project = project;
    } else if (s.context) {
        s.current_project.clear();
    }
    if (s.context) {
        tickPlayerGameSettings(*s.context);
    }
    if (s.scanning.valid() &&
        s.scanning.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
            s.library = s.scanning.get();
        } catch (const std::exception &error) {
            s.error = error.what();
        }
    }
    const bool active = s.camera.status().value("active", false);
    if (s.camera_was_active && !active) {
        rtapi::clearBodyPoses();
        Input::setBodyPlayArea({}); // games fall back to their own room
        if (s.context) {
            restoreCameraMatch(*s.context); // the game's own camera comes back
        }
        if (s.camera_owns_card) {
            setRuntimeDisplay({{"video_card", false}});
            s.camera_owns_card = false;
        }
    }
    s.camera_was_active = active;
    if (!s.display_restored) {
        s.display_restored = true;
        try {
            const auto saved_monitor = s.preferences["monitor"].value("name", std::string());
            if (!saved_monitor.empty()) {
                int selected = -1;
                for (int index = 0; index < SDL_GetNumVideoDisplays(); ++index) {
                    const auto *name = SDL_GetDisplayName(index);
                    if (name && saved_monitor == name) {
                        selected = index;
                        break;
                    }
                }
                if (selected >= 0) {
                    const auto result = selectMonitor(selected);
                    require(result.ok, result.error);
                } else {
                    s.error = "Saved screen is unavailable; current screen kept";
                }
            }
            auto patch = s.preferences["display"];
            for (const auto &entry : s.launch_display.items()) {
                patch.erase(entry.key());
            }
            if (s.launch_display.contains("width") || s.launch_display.contains("height")) {
                patch.erase("fullscreen");
            }
#ifdef __ANDROID__
            // First launch on a phone: start at the cheapest picture level. A saved choice (or an
            // explicit --render-scale) always wins; the kid launcher's quality button persists it.
            if (!patch.contains("render_scale") && !s.launch_display.contains("render_scale")) {
                patch["render_scale"] = 0.5;
            }
#endif
            if (!patch.empty()) {
                const auto restored = setRuntimeDisplay(patch);
                require(restored.ok, restored.error);
            }
        } catch (const std::exception &error) {
            s.error = std::string("Saved display setting unavailable: ") + error.what();
        }
    }
    if (s.context && s.context->scene.audio && s.audio_project != s.current_project) {
        s.audio_project = s.current_project;
        if (!s.preferences["audio"].empty()) {
            try {
                auto patch = s.preferences["audio"];
                patch["bus"] = "Master";
                s.context->scene.audio->invoke("mixer_update", patch);
            } catch (const std::exception &error) {
                s.error = std::string("Saved room audio setting unavailable: ") + error.what();
            }
        }
    }
    if (!s.render_restored || s.render_project != s.current_project) {
        restoreProjectRenderSettings();
    } else if (++s.smart_tick >= 30) {
        // The active tier can change without a settings call (a full RT
        // fallback, a device that loses ray query); re-resolve "auto" cheaply.
        s.smart_tick = 0;
        applySmartRender(s, false);
    }
    // Game-requested level transition (rules `scene.load`, IPC `game.load_progress`).
    // Consumed here, between frames, never inside the rule that asked for it. The
    // Blackboard persistent scope is kept: only scene/entity scopes are reset by a
    // project open, and authored persistent defaults no longer overwrite live values.
    std::optional<Game::SceneLoadRequest> sceneRequest;
    if (s.pending_open.empty() && !playerSceneLoad().busy()) {
        sceneRequest = Game::takeSceneLoadRequest();
        if (sceneRequest) {
            Game::noteSceneLoadStarted(*sceneRequest);
            s.pending_open = sceneRequest->path;
        }
    }
    if (!s.pending_open.empty()) {
        const auto path = std::exchange(s.pending_open, std::string());
        const auto started = tryBeginAsyncRuntimeProject(path);
        if (started.has_value()) {
            if (!started->ok) {
                finishOpen(path, *started, sceneRequest);
            } else if (asyncRuntimeProjectInFlight()) {
                s.current_project.clear();
                s.audio_project.clear();
                s.render_project.clear();
                s.active_async_open_path = path;
                s.active_scene_request = std::move(sceneRequest);
            } else {
                finishOpen(path, *started, sceneRequest);
            }
        } else {
            const auto loaded = rtapi::openProject(path);
            finishOpen(path, loaded, sceneRequest);
        }
    }
}
void setPlayerOperatorLaunchOverrides(const json &display) {
    state().launch_display = display;
}
void loadOperatorAtmosphere(UIContext& context) {
    openPlayerAtmosphere(context, state().preferences["atmosphere"]);
}

void shutdownPlayerOperator() {
    resetPlayerGameSettings();
    instance.reset();
}
// UI preview is a borrowed texture; the camera service remains its sole owner.
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
ImTextureData *playerOperatorPreview(SDL_Renderer *renderer) {
#else
SDL_Texture *playerOperatorPreview(SDL_Renderer *renderer) {
#endif
    return state().camera.preview(renderer);
}

rtapi::Result playerOperatorCommand(UIContext &context, const std::string &operation,
                                    const json &config, json &output) {
    try {
        require(config.is_object(), "Operator config must be an object");
        if (operation == "scene_load.status") {
            keys(config, {});
            output = playerSceneLoad().status();
            return rtapi::Result::success();
        }
        auto &s = state();
        s.context = &context;
        if (!context.active_model_path.empty()) {
            s.current_project = pathKey(projectPathFromUtf8(context.active_model_path));
        }
        if (operation == "console.open" || operation == "console.close" ||
            operation == "console.status") {
            // The menu is a window onto this service, not a second authority: scripts and tests
            // open and read it the same way a finger does.
            if (operation == "console.open") {
                keys(config, {"page"});
                const auto page = config.value("page", std::string("games"));
                require(page == "games" || page == "settings" || page == "display" ||
                            page == "audio" || page == "camera" || page == "players" ||
                            page == "atmosphere",
                        "Unknown console page");
                showPlayerOperator(page);
            } else {
                keys(config, {});
                if (operation == "console.close") {
                    closePlayerOperator();
                }
            }
            output = {{"open", playerConsoleOpen()}, {"page", playerOperatorPage()}};
            return rtapi::Result::success();
        }
        if (operation == "launcher.status" || operation == "launcher.show" ||
            operation == "launcher.select" || operation == "launcher.exit") {
            // Android kid launcher (library / loading / pause): screen state as values, the same
            // state a finger changes. Other platforms have no launcher.
#ifdef __ANDROID__
            std::string launcher_error;
            if (operation == "launcher.status") {
                keys(config, {});
            } else if (operation == "launcher.exit") {
                keys(config, {});
                kidLauncherExit();
            } else if (operation == "launcher.show") {
                keys(config, {"screen"});
                if (!kidLauncherShow(text(config, "screen"), launcher_error)) {
                    return rtapi::Result::fail(launcher_error);
                }
            } else {
                keys(config, {"index"});
                require(config.contains("index") && config["index"].is_number_integer(),
                        "index must be an integer");
                if (!kidLauncherSelect(config["index"].get<int>(), launcher_error)) {
                    return rtapi::Result::fail(launcher_error);
                }
            }
            output = kidLauncherStatus();
            return rtapi::Result::success();
#else
            return rtapi::Result::fail("The kid launcher exists only in the Android Player");
#endif
        }
        if (operation == "language.status") {
            keys(config, {});
            output = Localization::status();
            return rtapi::Result::success();
        }
        if (operation == "language.set") {
            keys(config, {"locale"});
            const auto code = text(config, "locale");
            const auto previous = Localization::locale();
            std::string language_error;
            if (!Localization::setLocale(code, language_error)) {
                return rtapi::Result::fail(language_error);
            }
            const auto saved = s.preferences["locale"];
            s.preferences["locale"] = code;
            try {
                s.save();
            } catch (...) {
                s.preferences["locale"] = saved;
                Localization::setLocale(previous, language_error);
                throw;
            }
            output = Localization::status();
            return rtapi::Result::success();
        }
        // Module-owned operator operations: game.<operator_prefix>.<op>.
        for (const auto& hooks : Game::registry().hooks()) {
            if (hooks.operator_prefix.empty() || !hooks.operator_command) {
                continue;
            }
            const std::string prefix = "game." + hooks.operator_prefix + ".";
            if (operation.rfind(prefix, 0) != 0) {
                continue;
            }
            std::string error;
            return hooks.operator_command(context.scene, operation.substr(prefix.size()), config,
                                          output, error)
                ? rtapi::Result::success() : rtapi::Result::fail(error);
        }
        if (operation.rfind("atmosphere.", 0) == 0) {
            output = playerAtmosphereCommand(context, operation, config,
                                             s.preferences["atmosphere"], [&s] { s.save(); });
            if (operation != "atmosphere.status") {
                s.error.clear();
            }
            return rtapi::Result::success();
        }
        if (operation.rfind("game.settings.", 0) == 0) {
            if (operation == "game.settings.restore" && s.camera.status().value("active", false)) {
                return rtapi::Result::fail("Stop camera input before restoring the authored game");
            }
            const auto result = playerGameSettingsCommand(context, operation, config, output);
            if (result.ok && output.contains("reload_project")) {
                s.pending_open = output["reload_project"].get<std::string>();
            }
            return result;
        }
        if (operation == "status") {
            keys(config, {});
            json display, poses;
            runtimeDisplayStatus(display);
            rtapi::getBodyPoses(poses);
            output = {{"preferences", s.preferences},
                      {"games", s.library.games},
                      {"scan_warnings", s.library.warnings},
                      {"scanning", s.scanning.valid()},
                      {"camera", s.camera.status()},
                      {"display", display},
                      {"render", renderStatusSnapshot(s)},
                      {"body", poses},
                      {"characters", characters(s, context)},
                      {"project", s.current_project},
                      {"scene_load", playerSceneLoad().status()},
                      {"error", s.error}};
            json game_settings;
            const auto game_result = playerGameSettingsCommand(context, "game.settings.status",
                                                               json::object(), game_settings);
            output["game_settings"] = game_result.ok ? game_settings :
                json{{"ready", false}, {"error", game_result.error}};
            for (const auto& hooks : Game::registry().hooks()) {
                if (hooks.operator_status_key.empty() || !hooks.operator_status) {
                    continue;
                }
                json block = hooks.operator_status(context.scene);
                if (!block.is_null()) {
                    output[hooks.operator_status_key] = std::move(block);
                }
            }
            output["language"] = Localization::status();
            output["calibration_ready"] = calibrationReady(s.preferences["camera"]);
            output["calibration_summary"] = calibrationSummary(s.preferences["camera"]);
            output["camera_match"] = cameraMatchStatus(s);
            output["card_light"] = s.preferences["card_light"];
            output["room_placement"] = roomPlacement(s);
            output["room_placement"]["saved"] =
                s.preferences["room_placement"].contains(s.current_project);
            const auto area = Input::bodyPlayArea();
            output["play_area"] = area.valid
                ? json{{"center", {area.center_x, area.center_z}},
                       {"size", {area.width, area.depth}},
                       {"yaw_degrees", area.yaw_degrees}}
                : json(nullptr);
            output["monitors"] = json::array();
            for (int index = 0; index < SDL_GetNumVideoDisplays(); ++index) {
                const auto *name = SDL_GetDisplayName(index);
                SDL_DisplayMode dm{};
                const bool has_mode = SDL_GetDesktopDisplayMode(index, &dm) == 0;
                output["monitors"].push_back(
                    {{"index", index},
                     {"name", name ? name : "Display"},
                     {"width", has_mode ? dm.w : 0},
                     {"height", has_mode ? dm.h : 0},
                     {"refresh_rate", has_mode ? dm.refresh_rate : 0},
                     {"selected", SDL_GetWindowDisplayIndex(window) == index}});
            }
            if (context.scene.audio) {
                output["audio"] = context.scene.audio->invoke("mixer_get", json::object());
            }
        } else if (operation == "library.refresh" || operation == "library.add" ||
                   operation == "library.remove") {
            keys(config, operation == "library.refresh"
                             ? std::initializer_list<const char *>{}
                             : std::initializer_list<const char *>{"path"});
            require(!s.scanning.valid(), "Library scan is already running");
            auto roots = s.preferences["roots"];
            if (operation != "library.refresh") {
                const auto path = fs::absolute(projectPathFromUtf8(text(config, "path")));
                if (operation == "library.add") {
                    require(fs::is_directory(path), "Choose an existing game folder");
                    bool duplicate = false;
                    for (const auto &root : roots) {
                        duplicate |= pathKey(projectPathFromUtf8(root)) == pathKey(path);
                    }
                    require(!duplicate, "This folder is already in the library");
                    require(roots.size() < 16, "At most 16 library folders are supported");
                    roots.push_back(projectPathToUtf8(path));
                } else {
                    roots.erase(std::remove_if(roots.begin(), roots.end(),
                                               [&](const json &root) {
                                                   return pathKey(projectPathFromUtf8(root)) ==
                                                          pathKey(path);
                                               }),
                                roots.end());
                }
                s.preferences["roots"] = roots;
                s.save();
            }
            s.scanning = std::async(std::launch::async, [roots] { return scan(roots); });
        } else if (operation == "library.open") {
            keys(config, {"path"});
            require(s.pending_open.empty() && !playerSceneLoad().busy(),
                    "A game is already loading");
            const auto path = fs::absolute(projectPathFromUtf8(text(config, "path")));
            auto extension = projectPathToUtf8(path.extension());
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            require(fs::is_regular_file(path) && extension == ".rtp",
                    "Choose an existing .rtp project");
            require(!s.camera.status().value("active", false),
                    "Stop camera input before changing games");
            s.pending_open = projectPathToUtf8(path);
            s.close_console_on_open = true;
            output = {{"scheduled", true}, {"path", s.pending_open}};
        } else if (operation == "camera.refresh") {
            keys(config, {});
            const auto result = s.camera.command("refresh", s.preferences["camera"]);
            if (!result.ok) {
                return result;
            }
        } else if (operation == "camera.configure") {
            keys(config, {"device_id", "width", "height", "fps", "people", "confidence", "mirror",
                          "rotation"});
            require(!s.camera.status().value("active", false),
                    "Stop camera input before changing its settings");
            auto candidate = s.preferences["camera"];
            candidate.update(config);
            validateCamera(candidate);
            const auto &previous = s.preferences["camera"];
            if (candidate["device_id"] != previous["device_id"] ||
                candidate["rotation"] != previous["rotation"]) {
                candidate["calibration"] = "";
            } else if (uprightSize(candidate) != uprightSize(previous) &&
                       !rescaleCalibration(candidate, uprightSize(previous))) {
                candidate["calibration"] = "";
            }
            s.preferences["camera"] = candidate;
            s.save();
        } else if (operation == "camera.start" || operation == "camera.preview") {
            keys(config, {});
            auto request = s.preferences["camera"];
            require(!request.value("device_id", "").empty(), "Select a connected camera first");
            const auto catalog = s.camera.status();
            bool supported = false;
            for (const auto &device : catalog["catalog"]["devices"]) {
                if (device["id"] != request["device_id"]) {
                    continue;
                }
                for (const auto &mode : device["modes"]) {
                    supported |=
                        mode["width"] == request["width"] && mode["height"] == request["height"] &&
                        std::abs(mode["fps"].get<double>() - request["fps"].get<double>()) < 0.01;
                }
            }
            require(supported, "Refresh the selected camera and choose one of its supported modes");
            const bool tracking = operation == "camera.start";
            require(!tracking || calibrationReady(request),
                    "Calibrate the selected camera and resolution before starting tracking");
            fs::path base = fs::absolute("perception");
            fs::path python = base / "python/python.exe";
            fs::path worker = base / "bridge/operator_camera.py";
            fs::path model = base / "models/pose_landmarker.task";
            if (!fs::is_regular_file(python)) {
                for (const auto &root : {fs::path("../../tools/perception_bridge"),
                                         fs::path("tools/perception_bridge")}) {
                    if (fs::is_regular_file(root / ".venv/Scripts/python.exe")) {
                        base = fs::absolute(root);
                        python = base / ".venv/Scripts/python.exe";
                        worker = base / "operator_camera.py";
                        model = base / "models/pose_landmarker.task";
                        break;
                    }
                }
            }
            if (tracking && s.preferences["appearance"] == "avatar") {
                const auto assignments =
                    s.preferences["avatar_assignments"].value(s.current_project, json::object());
                require(!assignments.empty(),
                        "Choose an avatar for this game before starting tracking");
                for (const auto &assignment : assignments.items()) {
                    const auto key = s.current_project + "|" + assignment.key();
                    require(s.preferences["avatar_profiles"].contains(key),
                            "Avatar mapping is missing");
                    const auto bound = rtapi::setExternalBodyPose(
                        {{"character", assignment.key()},
                         {"person_id", assignment.value()},
                         {"config", s.preferences["avatar_profiles"][key]}});
                    require(bound.ok, bound.error);
                    avatarVisible(context, assignment.key(), true);
                }
            }
            request["python"] = projectPathToUtf8(python);
            request["worker"] = projectPathToUtf8(worker);
            request["model"] = projectPathToUtf8(model);
            request["tracking"] = tracking;
            const auto placement = roomPlacement(s);
            request["room_placement"] = {{"center", placement["center"]},
                                         {"yaw_degrees", placement["yaw_degrees"]},
                                         {"mirror", placement["mirror"]},
                                         {"step_scale", placement["step_scale"]}};
            request["video_card"] = tracking && s.preferences["appearance"] == "camera";
            request["pipe"] = R"(\\.\pipe\RayTrophiPlayer)";
            const bool previous_card = playerVideoCardEnabled();
            if (tracking) {
                const auto display_result =
                    setRuntimeDisplay({{"video_card", request["video_card"]}});
                if (!display_result.ok) {
                    return display_result;
                }
            }
            const auto result = s.camera.command("start", request);
            if (!result.ok) {
                if (tracking) {
                    setRuntimeDisplay({{"video_card", previous_card}});
                }
                return result;
            }
            s.camera_was_active = true;
            s.camera_owns_card = request["video_card"].get<bool>();
            if (tracking) {
                const auto summary = calibrationSummary(s.preferences["camera"]);
                Input::setBodyPlayArea(playArea(placement, summary));
                if (s.preferences["camera_match"].value("enabled", false) && summary.is_object()) {
                    std::string match_error;
                    // A failed match leaves tracking running with the game's camera; the reason
                    // stays in camera_match.error (s.error is cleared after every operation).
                    s.camera_match_error =
                        applyCurrentCameraMatch(s, context, placement, match_error) ? ""
                                                                                    : match_error;
                }
            }
        } else if (operation == "camera.stop") {
            keys(config, {});
            const auto result = s.camera.command("stop", config);
            if (!result.ok) {
                return result;
            }
        } else if (operation == "display.configure") {
            keys(config, {"fullscreen", "render_width", "render_height", "render_scale",
                          "pacing_hz", "hud"});
            const auto result = setRuntimeDisplay(config);
            if (!result.ok) {
                return result;
            }
            s.preferences["display"].update(config);
            s.save();
        } else if (operation == "render.status") {
            keys(config, {});
            output = renderStatusSnapshot(s);
        } else if (operation == "render.tone_mapping") {
            keys(config, {"mode"});
            require(config.contains("mode") && config["mode"].is_string(),
                    "mode must be a tone mapping name or scene");
            saveToneMapping(s, config["mode"].get<std::string>());
            output = renderStatusSnapshot(s);
        } else if (operation == "render.color") {
            saveDisplayColor(s, config);
            output = renderStatusSnapshot(s);
        } else if (operation == "render.configure") {
            validateRenderConfig(config);
            applyRenderSettings(s, config);
            auto saved = config;
            saved.erase("presentation_tier");
            saved.erase("rt_shadow");
            saved.erase("probe_producer");
            if (!saved.empty()) {
                s.preferences["render"].update(saved);
                s.save();
            }
            applySmartRender(s, true);
            output = renderStatusSnapshot(s);
        } else if (operation == "render.reset") {
            keys(config, {});
            saveDisplayColor(s, {{"reset", true}});
            s.preferences["render"] = json::object();
            s.save();
            json resetDefaults = {
#ifdef __ANDROID__
                {"quality", "performance"},
                {"taa", false},
                {"dof", false},
#else
                {"quality", "auto"},
                {"taa", true},
                {"dof", true},
#endif
                {"preview_lighting", "scene"},
                {"depth_prepass", true},
#ifdef __ANDROID__
                {"surface_normal_maps", false},
#else
                {"surface_normal_maps", true},
#endif
                {"rt_shadow", false},
                {"screen_gi", false},
                {"probe_enabled", false},
                {"probe_follow_camera", false},
                {"probe_bounce", false},
                {"probe_shadow_fill", 0.7},
                {"presentation_tier", "fast_raster"},
            };
            applyRenderSettings(s, resetDefaults);
            // No operator choice left: the project's value is the default again.
            RayFusion::changeRasterQualityOperator(
                [](RayFusion::RasterQualityOperator &o) { o = {}; });
            applySmartRender(s, true);
            output = renderStatusSnapshot(s);
        } else if (operation == "display.monitor") {
            keys(config, {"index"});
            require(config.contains("index") && config["index"].is_number_integer(),
                    "index must be an integer");
            const int index = config["index"];
            const auto result = selectMonitor(index);
            if (!result.ok) {
                return result;
            }
            const auto *name = SDL_GetDisplayName(index);
            s.preferences["monitor"] = {{"name", name ? name : ""}, {"index", index}};
            s.save();
        } else if (operation == "calibration.save") {
            const auto camera_state = s.camera.status();
            require(!camera_state.value("active", false) ||
                        camera_state.value("state", "") == "preview",
                    "Stop tracking before saving a new floor calibration");
            // config: corners {back_left, back_right, front_right, front_left: [u, v] camera
            // pixels, unmirrored}, room_size [width, depth] metres, optional advanced
            // camera_pitch_degrees / camera_roll_degrees. The room coordinates are assigned
            // here from the corner NAMES, so click order can no longer turn the axes.
            keys(config, {"corners", "room_size", "camera_pitch_degrees", "camera_roll_degrees"});
            const auto &camera = s.preferences["camera"];
            require(!camera.value("device_id", "").empty(), "Select a camera before calibration");
            require(config.contains("corners") && config["corners"].is_object() &&
                        config["corners"].size() == 4,
                    "Mark the four named floor corners");
            require(config.contains("room_size") && config["room_size"].is_array() &&
                        config["room_size"].size() == 2 && config["room_size"][0].is_number() &&
                        config["room_size"][1].is_number(),
                    "room_size must be [width, depth] in metres");
            const double width = config["room_size"][0].get<double>();
            const double depth = config["room_size"][1].get<double>();
            require(std::isfinite(width) && std::isfinite(depth) && width >= 0.2 &&
                        depth >= 0.2 && width <= 30 && depth <= 30,
                    "Floor width and depth must be 0.2..30 m");
            std::map<std::string, std::pair<double, double>> pixel;
            for (const auto *name : kCornerNames) {
                require(config["corners"].contains(name), std::string("Missing corner ") + name);
                const auto &p = config["corners"][name];
                require(p.is_array() && p.size() == 2 && p[0].is_number() && p[1].is_number() &&
                            std::isfinite(p[0].get<double>()) && std::isfinite(p[1].get<double>()),
                        "Corner pixels must be [u, v]");
                const double u = p[0].get<double>(), v = p[1].get<double>();
                const auto upright = uprightSize(camera);
                require(u >= 0 && u < upright[0].get<int>() && v >= 0 &&
                            v < upright[1].get<int>(),
                        "Floor corner is outside the camera image");
                pixel[name] = {u, v};
            }
            // The names must match the picture, or the axes come out turned or mirrored.
            require((pixel["front_left"].second + pixel["front_right"].second) * 0.5 >
                        (pixel["back_left"].second + pixel["back_right"].second) * 0.5 + 2.0,
                    "Front corners must be lower in the picture than back corners (front = "
                    "nearest the camera)");
            require(pixel["front_left"].first < pixel["front_right"].first &&
                        pixel["back_left"].first < pixel["back_right"].first,
                    "Left corners must be left of right corners");
            // Convex, non-degenerate quad in corner order (consistent turn direction).
            double turn = 0.0;
            for (int i = 0; i < 4; ++i) {
                const auto &a = pixel[kCornerNames[i]];
                const auto &b = pixel[kCornerNames[(i + 1) % 4]];
                const auto &c = pixel[kCornerNames[(i + 2) % 4]];
                const double cross = (b.first - a.first) * (c.second - b.second) -
                                     (b.second - a.second) * (c.first - b.first);
                require(std::abs(cross) > 1.0 && (turn == 0.0 || (cross > 0) == (turn > 0)),
                        "Floor corners must form a convex four-sided shape");
                turn = cross;
            }
            const std::map<std::string, std::pair<double, double>> room = {
                {"back_left", {0.0, 0.0}},
                {"back_right", {width, 0.0}},
                {"front_right", {width, depth}},
                {"front_left", {0.0, depth}}};
            json document = {{"version", 2}, {"room_size", {width, depth}}};
            document["points"] = json::array();
            for (const auto *name : kCornerNames) {
                document["points"].push_back(
                    {{"corner", name},
                     {"pixel", {pixel[name].first, pixel[name].second}},
                     {"room_xz", {room.at(name).first, room.at(name).second}}});
            }
            for (const auto *name : {"camera_pitch_degrees", "camera_roll_degrees"}) {
                const json value = config.contains(name) ? config[name] : json(0.0);
                require(value.is_number() && std::isfinite(value.get<double>()) &&
                            std::abs(value.get<double>()) <= 90,
                        "Camera pitch and roll must be within -90..90 degrees");
                document[name] = value;
            }
            document["image_size"] = uprightSize(camera);
            document["rotation"] = camera.value("rotation", 0);
            document["device_id"] = camera["device_id"];
            const auto path = s.settings.parent_path() / "player_floor_calibration.json";
            {
                std::ofstream stream(path, std::ios::binary);
                stream << document.dump(2);
                require(static_cast<bool>(stream), "Could not save floor calibration");
            }
            s.preferences["camera"]["calibration"] = projectPathToUtf8(path);
            s.save();
            output = {{"ok", true}, {"path", projectPathToUtf8(path)}};
        } else if (operation == "calibration.placement") {
            // Places the calibrated floor in the current game's scene. mode "auto" follows the
            // scene camera; giving center = [x, z] and/or yaw_degrees switches to "manual".
            // step_scale 1..2 stretches foot positions (limbs keep their size). reset = true
            // forgets this game's placement (auto, scale 1). Read back via status.
            keys(config, {"mode", "center", "yaw_degrees", "step_scale", "reset"});
            require(!s.current_project.empty(), "Open a game before placing the floor");
            require(!s.camera.status().value("active", false),
                    "Stop the camera before moving the floor placement");
            // value() on a non-boolean aborts (exceptions are off): check the type first.
            require(!config.contains("reset") || config["reset"].is_boolean(),
                    "reset must be a boolean");
            if (config.contains("reset") && config["reset"].get<bool>()) {
                require(config.size() == 1, "reset cannot be combined with other fields");
                s.preferences["room_placement"].erase(s.current_project);
            } else {
                const auto resolved = roomPlacement(s);
                json placement = {{"mode", resolved["mode"]},
                                  {"center", resolved["center"]},
                                  {"yaw_degrees", resolved["yaw_degrees"]},
                                  {"step_scale", resolved["step_scale"]}};
                if (config.contains("mode")) {
                    require(config["mode"] == "auto" || config["mode"] == "manual",
                            "mode must be auto or manual");
                    placement["mode"] = config["mode"];
                }
                if (config.contains("center") || config.contains("yaw_degrees")) {
                    require(!config.contains("mode") || config["mode"] == "manual",
                            "center/yaw_degrees are manual placement");
                    placement["mode"] = "manual";
                }
                if (config.contains("step_scale")) {
                    require(config["step_scale"].is_number() &&
                                config["step_scale"].get<double>() >= 1.0 &&
                                config["step_scale"].get<double>() <= 2.0,
                            "step_scale must be within 1..2");
                    placement["step_scale"] = config["step_scale"];
                }
                if (config.contains("center")) {
                    const auto &center = config["center"];
                    require(center.is_array() && center.size() == 2 && center[0].is_number() &&
                                center[1].is_number() &&
                                std::isfinite(center[0].get<double>()) &&
                                std::isfinite(center[1].get<double>()) &&
                                std::abs(center[0].get<double>()) <= 10000 &&
                                std::abs(center[1].get<double>()) <= 10000,
                            "center must be [x, z] in scene metres");
                    placement["center"] = center;
                }
                if (config.contains("yaw_degrees")) {
                    require(config["yaw_degrees"].is_number() &&
                                std::isfinite(config["yaw_degrees"].get<double>()) &&
                                std::abs(config["yaw_degrees"].get<double>()) <= 360,
                            "yaw_degrees must be within -360..360");
                    placement["yaw_degrees"] = config["yaw_degrees"];
                }
                s.preferences["room_placement"][s.current_project] = placement;
            }
            s.save();
            output = roomPlacement(s);
        } else if (operation == "audio.configure") {
            keys(config, {"gain", "muted"});
            require(context.scene.audio != nullptr, "Audio service unavailable");
            auto patch = config;
            patch["bus"] = "Master";
            output = context.scene.audio->invoke("mixer_update", patch);
            s.preferences["audio"].update(config);
            s.save();
        } else if (operation == "avatar.bind") {
            keys(config, {"character", "person_id", "mapping"});
            require(!s.camera.status().value("active", false),
                    "Stop camera input before changing player appearance");
            const auto character = text(config, "character");
            const auto key = s.current_project + "|" + character;
            json mapping = config.value("mapping", json::object());
            if (mapping.empty() && s.preferences["avatar_profiles"].contains(key)) {
                mapping = s.preferences["avatar_profiles"][key];
            }
            if (mapping.empty()) {
                json bindings;
                rtapi::getExternalBodyPoses(bindings);
                for (const auto &binding : bindings.value("bindings", json::array())) {
                    if (binding.value("character", "") == character) {
                        mapping = binding["config"];
                    }
                }
            }
            require(!mapping.empty(), "This character needs a prepared body-to-rig mapping");
            const auto result =
                rtapi::setExternalBodyPose({{"character", character},
                                            {"person_id", config.value("person_id", json(0))},
                                            {"config", mapping}});
            if (!result.ok) {
                return result;
            }
            avatarVisible(context, character, true);
            s.preferences["avatar_profiles"][key] = mapping;
            if (!s.preferences["avatar_assignments"].contains(s.current_project)) {
                s.preferences["avatar_assignments"][s.current_project] = json::object();
            }
            s.preferences["avatar_assignments"][s.current_project][character] =
                config.value("person_id", json(0));
            s.preferences["appearance"] = "avatar";
            setRuntimeDisplay({{"video_card", false}});
            s.save();
        } else if (operation == "calibration.camera_match") {
            // enabled: scene camera = real camera while tracking; vfov_degrees: 0 = estimate
            // from the floor corners, else the lens's vertical field of view (20..110).
            keys(config, {"enabled", "vfov_degrees"});
            require(!config.contains("enabled") || config["enabled"].is_boolean(),
                    "enabled must be a boolean");
            require(!config.contains("vfov_degrees") ||
                        (config["vfov_degrees"].is_number() &&
                         (config["vfov_degrees"].get<double>() == 0.0 ||
                          (config["vfov_degrees"].get<double>() >= 20.0 &&
                           config["vfov_degrees"].get<double>() <= 110.0))),
                    "vfov_degrees must be 0 (estimate) or 20..110");
            auto &match = s.preferences["camera_match"];
            if (config.contains("enabled")) match["enabled"] = config["enabled"];
            if (config.contains("vfov_degrees")) match["vfov_degrees"] = config["vfov_degrees"];
            s.save();
            if (s.camera.status().value("active", false) && s.context) {
                if (match.value("enabled", false)) {
                    std::string match_error;
                    require(applyCurrentCameraMatch(s, *s.context, roomPlacement(s), match_error),
                            match_error);
                } else {
                    restoreCameraMatch(*s.context);
                }
            }
            output = cameraMatchStatus(s);
        } else if (operation == "appearance.card_light") {
            keys(config, {"value"});
            require(config.contains("value") && config["value"].is_number() &&
                        config["value"].get<double>() >= 0.0 &&
                        config["value"].get<double>() <= 1.0,
                    "value must be a number in 0..1");
            s.preferences["card_light"] = config["value"];
            applyCardLight(s);
            s.save();
        } else if (operation == "appearance.camera") {
            keys(config, {});
            require(!s.camera.status().value("active", false),
                    "Stop camera input before changing player appearance");
            json bindings;
            rtapi::getExternalBodyPoses(bindings);
            for (const auto &binding : bindings.value("bindings", json::array())) {
                const auto result =
                    rtapi::clearExternalBodyPose({{"character", binding["character"]}});
                if (!result.ok) {
                    return result;
                }
                const auto character = binding["character"].get<std::string>();
                if (s.preferences["avatar_profiles"].contains(s.current_project + "|" +
                                                              character)) {
                    avatarVisible(context, character, false);
                }
            }
            s.preferences["appearance"] = "camera";
            setRuntimeDisplay({{"video_card", true}});
            s.save();
        } else if (operation == "game.pause" || operation == "game.resume") {
            keys(config, {});
            const bool pause = operation == "game.pause";
            Game::setRuntimePaused(pause);
            output = {{"ok", true}, {"paused", pause}, {"frozen", Game::gameplayFrozen()}};
        } else if (operation == "game.start" || operation == "game.stop" ||
                   operation == "game.reset") {
            keys(config, {});
            const auto command = operation.substr(5);
            // A game module may own the session commands (first that handles).
            bool handled = false;
            for (const auto& hooks : Game::registry().hooks()) {
                if (!hooks.session_command) {
                    continue;
                }
                std::string error;
                const bool ok = hooks.session_command(context.scene, command, output, error,
                                                      handled);
                if (handled) {
                    if (!ok) {
                        return rtapi::Result::fail(error);
                    }
                    break;
                }
            }
            if (!handled) {
                rtapi::Result result;
                json session;
                result = rtapi::gameSessionCommand("status", json::object(), session);
                if (!result.ok) {
                    return result;
                }
                if (session.value("configured", false)) {
                    if (command != "start" || session.value("state", "") == "attract") {
                        result = rtapi::gameSessionCommand(command, json::object(), output);
                        if (!result.ok) {
                            return result;
                        }
                    }
                } else {
                    if (command == "stop") {
                        Game::setRuntimeStopped(true);
                    } else if (command == "reset") {
                        Game::requestRuntimeSoftRestart();
                        Game::hudCanvas().closeMenu();
                    } else if (command == "start") {
                        Game::setRuntimePaused(false);
                        Game::hudCanvas().closeMenu();
                    }
                    output = {{"ok", true},
                              {"mode", "runtime_control"},
                              {"command", command},
                              {"frozen", Game::gameplayFrozen()}};
                }
            }
        } else {
            return rtapi::Result::fail("Unknown operator operation: " + operation);
        }
        if (operation != "status") {
            s.error.clear();
        }
        if (output.is_null()) {
            output = {{"ok", true}};
        }
        return rtapi::Result::success();
    } catch (const std::exception &error) {
        if (instance) {
            instance->error = error.what();
        }
        return rtapi::Result::fail(error.what());
    }
}
} // namespace AppRuntime
