#include "UI/AndroidReleasePanel.h"

#include "Api/RtApiProject.h"
#include "Api/RtApiAndroidRelease.h"
#include "Core/RuntimeProjectHost.h"
#include "MaterialManager.h"
#include "ProjectManager.h"
#include "UI/AuthoringKit.h"

#include <algorithm>
#include <cstdint>

namespace AndroidReleasePanel {
namespace {

using json = nlohmann::json;
namespace Form = UI::Authoring;

constexpr const char *formats[] = {"apk", "aab", "both"};
constexpr const char *formatLabels[] = {"APK", "AAB", "APK and AAB"};
constexpr const char *abis[] = {"arm64", "x86_64", "both"};
constexpr const char *abiLabels[] = {"ARM64", "x86-64", "ARM64 and x86-64"};

struct Draft {
    std::string title;
    std::string application_id;
    std::string version_name = "1.0.0";
    std::string keystore;
    std::string alias;
    int version_code = 1;
    int max_texture = 512;
    int format = 0;
    int abi = 0;
    std::vector<std::string> scenes;

    json encode() const {
        return {{"title", title}, {"application_id", application_id},
                {"version_name", version_name}, {"version_code", version_code},
                {"keystore", keystore}, {"alias", alias}, {"max_texture", max_texture},
                {"format", formats[format]}, {"abi", abis[abi]}, {"scenes", scenes}};
    }
};

struct PanelState {
    Draft draft;
    json base;
    json initial;
    std::string scene_entry;
    std::string message;
    std::string project;
    bool error = false;
    std::uint64_t generation = 0;
};

PanelState state;

void loadDraft(const json &profile) {
    state.draft = {};
    auto &draft = state.draft;
    if (profile.is_object()) {
        draft.title = profile.value("title", std::string());
        draft.application_id = profile.value("application_id", std::string());
        draft.version_name = profile.value("version_name", std::string("1.0.0"));
        draft.version_code = profile.value("version_code", 1);
        draft.keystore = profile.value("keystore", std::string());
        draft.alias = profile.value("alias", std::string());
        draft.max_texture = profile.value("max_texture", 512);
        draft.scenes = profile["scenes"].get<std::vector<std::string>>();
        for (int i = 0; i < IM_ARRAYSIZE(formats); ++i) {
            if (profile["format"].get_ref<const std::string &>() == formats[i]) {
                draft.format = i;
            }
            if (profile["abi"].get_ref<const std::string &>() == abis[i]) {
                draft.abi = i;
            }
        }
    }
    state.base = profile;
    state.initial = draft.encode();
    state.scene_entry.clear();
}

void report(const rtapi::Result &result, const char *success) {
    state.error = !result.ok;
    state.message = result.ok ? success : result.error;
}

void addScene(const std::string &path) {
    auto &scenes = state.draft.scenes;
    if (!path.empty() && std::find(scenes.begin(), scenes.end(), path) == scenes.end()) {
        scenes.push_back(path);
    }
}

void drawScenes() {
    auto &scenes = state.draft.scenes;
    ImGui::SeparatorText("Scenes");
    Form::textRow("android_scene", "Scene path", state.scene_entry, "levels/start.rtp");
    ImGui::BeginDisabled(state.scene_entry.empty());
    if (ImGui::Button("Add Scene")) {
        addScene(state.scene_entry);
        state.scene_entry.clear();
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(state.project.empty());
    if (ImGui::Button("Add Current Scene")) {
        addScene(AppRuntime::projectPathToUtf8(
            AppRuntime::projectPathFromUtf8(state.project).filename()));
    }
    ImGui::EndDisabled();
    for (std::size_t index = 0; index < scenes.size(); ++index) {
        ImGui::PushID(static_cast<int>(index));
        ImGui::TextWrapped("%s%s", index == 0 ? "Startup  " : "", scenes[index].c_str());
        ImGui::BeginDisabled(index == 0);
        const bool up = ImGui::ArrowButton("up", ImGuiDir_Up);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(index + 1 == scenes.size());
        const bool down = ImGui::ArrowButton("down", ImGuiDir_Down);
        ImGui::EndDisabled();
        ImGui::SameLine();
        const bool remove = ImGui::Button("Remove");
        ImGui::PopID();
        if (remove) {
            scenes.erase(scenes.begin() + index);
            break;
        }
        if (up || down) {
            std::swap(scenes[index], scenes[up ? index - 1 : index + 1]);
            break;
        }
    }
}

void drawJob(const json &status) {
    const auto phase = status.value("state", std::string("idle"));
    if (status.value("busy", false)) {
        Form::validationBanner(Form::Severity::Info, "Android release job running.");
    } else if (phase == "failed") {
        const auto error = status.value("error", std::string("Android release job failed."));
        Form::validationBanner(Form::Severity::Error, error.c_str());
    } else if (phase == "succeeded") {
        Form::validationBanner(Form::Severity::Success, status.value("preflight_only", false)
            ? "Android preflight passed." : "Signed Android release ready.");
        for (const auto &path : status.value("artifacts", json::array())) {
            ImGui::TextWrapped("%s", path.get_ref<const std::string &>().c_str());
        }
    }
    const auto log = status.value("log", std::string());
    if (!log.empty() && ImGui::TreeNode("Build Output")) {
        ImGui::TextWrapped("%s", log.c_str());
        ImGui::TreePop();
    }
}

} // namespace

void draw() {
    json status;
    const auto result = rtapi::androidReleaseCommand("status", json::object(), status);
    if (!result.ok) {
        Form::validationBanner(Form::Severity::Error, result.error.c_str());
        return;
    }
    const auto &project = status["project"].get_ref<const std::string &>();
    const auto generation = MaterialManager::getInstance().generation();
    if (state.initial.is_null() || state.project != project || state.generation != generation) {
        state = {};
        state.project = project;
        state.generation = generation;
        loadDraft(status["profile"]);
    } else if (state.base != status["profile"] && state.draft.encode() == state.initial) {
        loadDraft(status["profile"]);
    }

    if (ImGui::CollapsingHeader("Android build requirements", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextWrapped(
            "Install JDK 17 and use Android SDK Manager to install Platform 36, Build Tools "
            "35.0.0, NDK (Side by side) 28.2.13676358 and CMake 3.22.1.");
        ImGui::TextWrapped(
            "Launch Studio with the RayTrophi source workspace as its working directory. "
            "Set JAVA_HOME, ANDROID_SDK_ROOT, RT_ANDROID_SDL2_DIR and RT_ANDROID_SDL2_IMAGE_DIR "
            "before launch. Setup guide: docs/dev/PLAYER_PACKAGING.md.");
    }

    auto &draft = state.draft;
    Form::textRow("android_title", "Game title", draft.title);
    Form::textRow("android_application_id", "Package ID", draft.application_id, "com.example.game");
    Form::intRow("android_version_code", "Version code", &draft.version_code, 1, 2100000000);
    Form::textRow("android_version_name", "Version name", draft.version_name);
    Form::comboRow("android_format", "Output", &draft.format, formatLabels, IM_ARRAYSIZE(formats));
    Form::comboRow("android_abi", "Architecture", &draft.abi, abiLabels, IM_ARRAYSIZE(abis));
    Form::intRow("android_texture", "Max texture edge", &draft.max_texture, 32, 4096,
                 {.unit = "px"});
    Form::textRow("android_keystore", "Keystore path", draft.keystore);
    Form::textRow("android_alias", "Key alias", draft.alias);
    if (!status.value("signing_ready", false)) {
        Form::validationBanner(Form::Severity::Info,
            "Set RT_ANDROID_STORE_PASSWORD in Studio's launch environment before preflight.");
    }
    drawScenes();
    const auto profile = draft.encode();
    const bool dirty = profile != state.initial;
    const bool stale = state.base != status["profile"];
    const bool busy = status.value("busy", false);
    if (stale) {
        Form::validationBanner(Form::Severity::Warning,
            "The saved profile changed. Discard the draft to load the current settings.");
    }
    ImGui::Spacing();
    ImGui::BeginDisabled(!dirty || stale);
    if (ImGui::Button("Apply Profile")) {
        json output;
        const auto applied = rtapi::androidReleaseCommand("configure", {{"profile", profile}}, output);
        report(applied, "Profile applied. Save the project before packaging.");
        if (applied.ok) {
            loadDraft(output["profile"]);
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!dirty && !stale);
    if (ImGui::Button("Discard Draft")) {
        loadDraft(status["profile"]);
        state.message.clear();
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(dirty || stale || state.project.empty() || state.base.is_null());
    if (ImGui::Button("Save Project")) {
        report(rtapi::saveProject(), "Profile saved to the RTP.");
    }
    ImGui::EndDisabled();
    const bool ready = !dirty && !stale && !state.project.empty() && !state.base.is_null() &&
                       !ProjectManager::getInstance().hasUnsavedChanges() && !busy &&
                       status.value("signing_ready", false);
    ImGui::BeginDisabled(!ready);
    if (ImGui::Button("Preflight")) {
        json output;
        report(rtapi::androidReleaseCommand("preflight", json::object(), output),
               "Android preflight started.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Build Signed Release")) {
        json output;
        report(rtapi::androidReleaseCommand("build", json::object(), output),
               "Signed Android release started.");
    }
    ImGui::EndDisabled();
    if (!state.message.empty()) {
        Form::validationBanner(state.error ? Form::Severity::Error : Form::Severity::Success,
                               state.message.c_str());
    }
    drawJob(status);
}

} // namespace AndroidReleasePanel
