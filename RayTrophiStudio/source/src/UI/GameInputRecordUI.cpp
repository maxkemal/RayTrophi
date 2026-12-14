#include "UI/GameInputRecordUI.h"

#include "Api/RtApiGameInputRecord.h"
#include "imgui.h"
#include "json.hpp"

#include <cstdio>
#include <string>
#include <utility>

namespace GameInputRecordUI {
namespace {

using json = nlohmann::json;

std::string last_error; // a message of the last failed call, cleared by the next success
char path_buffer[512] = "input_recording.json";

bool call(const char *operation, json config = json::object(), json *out = nullptr) {
    json result;
    const auto status = rtapi::gameInputRecordCommand(operation, config, result);
    last_error = status.ok ? std::string() : status.error;
    if (out) {
        *out = std::move(result);
    }
    return status.ok;
}

} // namespace

void drawMenu() {
    if (!ImGui::BeginMenu("Input Rec###input_record_menu")) {
        return;
    }
    json status;
    call("status", json::object(), &status);
    const bool recording = status.value("recording", false);
    const bool replaying = status.value("replaying", false);
    const bool has_recording = status.value("has_recording", false);
    const json &replay = status.contains("last_replay") ? status["last_replay"] : json::object();

    ImGui::BeginDisabled(replaying);
    if (ImGui::MenuItem(recording ? "Stop recording" : "Record", nullptr, false)) {
        if (recording) {
            call("stop");
        } else {
            call("start");
        }
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!has_recording || recording || replaying);
    if (ImGui::MenuItem("Replay", nullptr, false)) {
        call("replay");
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!replaying);
    if (ImGui::MenuItem("Stop replay", nullptr, false)) {
        call("replay_stop");
    }
    ImGui::EndDisabled();

    ImGui::Separator();
    ImGui::SetNextItemWidth(260.0f);
    ImGui::InputText("##input_record_path", path_buffer, sizeof(path_buffer));
    ImGui::BeginDisabled(!has_recording || recording || replaying);
    if (ImGui::Button("Save...")) {
        call("save", {{"path", std::string(path_buffer)}});
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(recording || replaying);
    if (ImGui::Button("Load")) {
        call("load", {{"path", std::string(path_buffer)}});
    }
    ImGui::EndDisabled();

    ImGui::Separator();
    ImGui::TextDisabled("%s", recording ? "Recording" : replaying ? "Replaying" : "Idle");
    ImGui::TextDisabled("Frames: %llu   Duration: %.2f s   Checkpoints: %llu",
                        static_cast<unsigned long long>(status.value("frames", std::uint64_t(0))),
                        status.value("duration_s", 0.0),
                        static_cast<unsigned long long>(
                            status.value("checkpoints", std::uint64_t(0))));
    if (replay.value("finished", false) || replaying) {
        ImGui::TextDisabled("Replay: %llu / %llu ticks, checked %llu",
                            static_cast<unsigned long long>(replay.value("tick", std::uint64_t(0))),
                            static_cast<unsigned long long>(
                                replay.value("frames_total", std::uint64_t(0))),
                            static_cast<unsigned long long>(
                                replay.value("checked", std::uint64_t(0))));
        ImGui::TextDisabled("Max position error: %.4f m   Divergent: %s",
                            replay.value("max_position_error_m", 0.0),
                            replay.value("diverged", false) ? "yes" : "no");
        if (replay.contains("first_divergent_tick") && replay["first_divergent_tick"].is_number()) {
            ImGui::TextDisabled("First divergent tick: %lld",
                                static_cast<long long>(
                                    replay["first_divergent_tick"].get<std::int64_t>()));
        }
    }
    if (!last_error.empty()) {
        ImGui::TextWrapped("%s", last_error.c_str());
    }
    ImGui::EndMenu();
}

} // namespace GameInputRecordUI
