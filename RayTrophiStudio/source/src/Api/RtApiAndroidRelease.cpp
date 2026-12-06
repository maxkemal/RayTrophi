#include "Api/RtApiAndroidRelease.h"

#include "RtApiInternal.h"
#include "Api/RtApiPackageProcess.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/AndroidReleaseProfile.h"
#include "Game/GameDesignEditCommand.h"
#include "Game/GameIdentity.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "ProjectManager.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <set>
#include <stdexcept>

namespace rtapi {

#if defined(_WIN32) && !defined(RT_PLAYER)
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

struct Job {
    std::future<json> output;
    std::string project;
    json report = {{"state", "idle"}};
};

Job job;

bool signingEnvironmentReady() {
    const char *password = std::getenv("RT_ANDROID_STORE_PASSWORD");
    return password && *password;
}

struct RequestFiles {
    fs::path dir;
    fs::path request;
    fs::path result;

    RequestFiles() {
        const auto base = fs::temp_directory_path();
        std::random_device random;
        for (int attempt = 0; attempt < 8; ++attempt) {
            const auto candidate = base / ("rt-android-" + std::to_string(random()) +
                                           "-" + std::to_string(random()));
            const auto input_path = candidate / "profile.json";
            const auto output_path = candidate / "result.json";
            if (fs::create_directory(candidate)) {
                dir = candidate;
                request = input_path;
                result = output_path;
                return;
            }
        }
        throw std::runtime_error("Cannot allocate temporary Android packaging request");
    }

    ~RequestFiles() {
        std::error_code ec;
        fs::remove(request, ec);
        fs::remove(result, ec);
        fs::remove(dir, ec);
    }
};

json runRelease(const fs::path &script, const json &payload, bool preflight) {
    const RequestFiles files;
    {
        std::ofstream stream(files.request, std::ios::binary);
        stream << payload.dump(-1, ' ', true);
        stream.close();
        if (!stream) {
            throw std::runtime_error("Cannot write temporary Android packaging request");
        }
    }
    auto arguments = L" -ReleaseProfileJson \"" + files.request.native() +
                     L"\" -ResultJson \"" + files.result.native() + L"\"";
    if (preflight) {
        arguments += L" -PreflightOnly";
    }
    auto result = package::runScript(script, arguments);
    // Build tools may use the console code page on Windows. Preserve UTF-8 and
    // replace undecodable bytes before publishing the log to IPC.
    auto log = json::parse(json(result.log).dump(-1, ' ', false, json::error_handler_t::replace));
    std::ifstream report_stream(files.result, std::ios::binary);
    auto report = report_stream ? json::parse(report_stream, nullptr, false) : json();
    const bool ok = result.exit_code == 0 && report.is_object() &&
                    report.contains("ok") && report["ok"].is_boolean() &&
                    report["ok"].get<bool>() && report.contains("artifacts") &&
                    report["artifacts"].is_array() && (preflight || !report["artifacts"].empty());
    json output{{"state", ok ? "succeeded" : "failed"}, {"ok", ok},
                {"preflight_only", preflight}, {"exit_code", result.exit_code},
                {"log", std::move(log)}, {"artifacts", json::array()}};
    if (ok) {
        output["artifacts"] = std::move(report["artifacts"]);
    } else if (report.is_object() && report.contains("error") && report["error"].is_string()) {
        output["error"] = std::move(report["error"]);
    } else if (result.exit_code == 0) {
        output["error"] = "Android packager returned no verified result";
    }
    return output;
}

bool resolveRequest(const std::string &current, json &request, std::string &error) {
    std::error_code ec;
    const auto project = fs::canonical(AppRuntime::projectPathFromUtf8(current), ec);
    if (ec || !fs::is_regular_file(project, ec)) {
        error = "Saved project file is unavailable";
        return false;
    }
    const auto root = project.parent_path();
    auto scenes = json::array();
    std::set<fs::path> resolved_scenes;
    for (const auto &scene : request["scenes"]) {
        const auto path = fs::canonical(root / AppRuntime::projectPathFromUtf8(
            scene.get_ref<const std::string &>()), ec);
        if (ec || !fs::is_regular_file(path, ec)) {
            error = "Android profile scene is missing: " + scene.get<std::string>();
            return false;
        }
        const auto relative = path.lexically_relative(root);
        if (relative.empty() || *relative.begin() == L".." || !resolved_scenes.insert(path).second) {
            error = "Android profile scene must be unique and inside the project folder: " +
                    scene.get<std::string>();
            return false;
        }
        scenes.push_back(AppRuntime::projectPathToUtf8(path));
    }
    const auto key = AppRuntime::projectPathFromUtf8(request["keystore"].get<std::string>());
    const auto key_path = fs::canonical(key.is_absolute() ? key : root / key, ec);
    if (ec || !fs::is_regular_file(key_path, ec)) {
        error = "Android signing keystore is missing";
        return false;
    }
    request["keystore"] = AppRuntime::projectPathToUtf8(key_path);
    request["scenes"] = std::move(scenes);
    request["root"] = AppRuntime::projectPathToUtf8(root);
    return true;
}

void pollJob() {
    if (!job.output.valid() ||
        job.output.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    try {
        job.report = job.output.get();
    } catch (const std::exception &exception) {
        job.report = {{"state", "failed"}, {"error", exception.what()}};
    }
}

} // namespace
#endif

Result androidReleaseCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output) {
#if !defined(_WIN32) || defined(RT_PLAYER)
    return Result::fail("Android release profiles are authored in Windows Studio");
#else
    if (!g_ctx || !g_history) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("Android release config must be an object");
    }
    auto &projects = ProjectManager::getInstance();
    const auto current = projects.getCurrentFilePath();
    pollJob();
    if (operation == "status" && config.empty()) {
        output = current == job.project ? job.report : json{{"state", "idle"}};
        output["busy"] = job.output.valid();
        output["profile"] = Game::authoredAndroidReleaseProfile();
        output["project"] = current;
        output["signing_ready"] = signingEnvironmentReady();
        return Result::success();
    }
    if (operation == "validate" || operation == "configure") {
        if (config.size() != 1 || !config.contains("profile")) {
            return Result::fail("Expected a profile object or null");
        }
        json after;
        std::string error;
        if (!Game::validateAndroidReleaseProfile(config["profile"], after, error)) {
            return Result::fail(error);
        }
        if (operation == "configure" && after != Game::authoredAndroidReleaseProfile()) {
            if (Game::modulesSetupPending() || Game::playtestActive() || renderJobActive()) {
                return Result::fail("Finish opening the project or stop Playtest/rendering first");
            }
            const auto before = Game::authoredAndroidReleaseProfile();
            if (!Game::setAuthoredAndroidReleaseProfile(after, error)) {
                return Result::fail(error);
            }
            projects.markModified();
            Game::recordDesignEdit(g_history, "Android Release Profile", before, after,
                [](const json &state, std::string &issue) {
                    if (!Game::setAuthoredAndroidReleaseProfile(state, issue)) {
                        return false;
                    }
                    ProjectManager::getInstance().markModified();
                    return true;
                });
        }
        output = {{"profile", std::move(after)}};
        return Result::success();
    }
    if ((operation != "preflight" && operation != "build") || !config.empty()) {
        return Result::fail("Expected status, validate, configure, preflight or build");
    }
    auto payload = Game::authoredAndroidReleaseProfile();
    if (payload.is_null() || current.empty() || projects.hasUnsavedChanges() ||
        projects.isSaveInProgress()) {
        return Result::fail("Apply the Android Release Profile and save the project first");
    }
    if (Game::modulesSetupPending() || Game::playtestActive() || renderJobActive()) {
        return Result::fail("Finish opening the project or stop Playtest/rendering first");
    }
    if (job.output.valid()) {
        return Result::fail("An Android release job is already running");
    }
    std::string error;
    if (!resolveRequest(current, payload, error)) {
        return Result::fail(error);
    }
    const auto &identity = Game::authoredGameIdentity();
    if (!identity.is_null()) {
        const auto owner = AppRuntime::projectPathFromUtf8(current);
        const auto startup = AppRuntime::projectPathFromUtf8(
            payload["scenes"][0].get<std::string>());
        std::error_code ec;
        if (!fs::equivalent(owner, startup, ec)) {
            return Result::fail("The game identity owner must be the first profile scene");
        }
        payload["game_identity"] = identity;
    }
    const auto script = package::locateScript(L"Build-PlayerApk.ps1");
    if (script.empty()) {
        return Result::fail("Cannot find scripts/Build-PlayerApk.ps1 from Studio");
    }
    if (!signingEnvironmentReady()) {
        return Result::fail("Set RT_ANDROID_STORE_PASSWORD in Studio's launch environment");
    }
    try {
        job.output = std::async(std::launch::async, runRelease, script, std::move(payload),
                                operation == "preflight");
    } catch (const std::exception &exception) {
        return Result::fail(exception.what());
    }
    job.project = current;
    job.report = {{"state", "running"}, {"operation", operation}};
    output = job.report;
    return Result::success();
#endif
}

} // namespace rtapi
