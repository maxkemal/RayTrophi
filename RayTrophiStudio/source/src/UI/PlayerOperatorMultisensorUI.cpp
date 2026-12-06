#include "PlayerOperatorWidgets.h"
#include "Api/RtApiBodyPose.h"
#include "Input/PerceptionState.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace PlayerConsole {
namespace {

constexpr ImU32 kWarnText = IM_COL32(255, 173, 128, 255);
constexpr ImU32 kPrivacyBg = IM_COL32(20, 44, 46, 255);
constexpr ImU32 kPrivacyBorder = IM_COL32(62, 148, 127, 255);

struct MultisensorDraft {
    bool initialized = false;
    std::string topology = "local";
    char remote_host[128]{};
    std::string representation = "proxy_only";
    bool want_skeleton = true;
    bool want_card = false;
    int card_max_side = 640;
    int card_fps = 30;
    std::string feedback;
    bool feedback_is_error = false;
};

MultisensorDraft g_draft;

json fetchPerceptionStatus() {
    json status;
    const auto result = rtapi::getPerceptionStatus(status);
    if (result.ok && status.is_object()) {
        return status;
    }
    return Input::perceptionState().statusJson();
}

void syncDraftFromStatus(const json &status) {
    const std::string topo = status.value("topology", std::string("offline"));
    g_draft.topology = (topo == "remote") ? "remote" : "local";

    std::string host = status.value("remote_host", std::string());
    if (host.empty() && g_draft.topology == "local") {
        host = "127.0.0.1";
    }
    std::snprintf(g_draft.remote_host, sizeof(g_draft.remote_host), "%s", host.c_str());

    g_draft.representation = status.value("representation", std::string("proxy_only"));
    g_draft.want_skeleton = status.value("want_skeleton", true);
    g_draft.want_card = status.value("want_card", false);
    g_draft.card_max_side = status.value("card_max_side", 640);
    g_draft.card_fps = status.value("card_fps", 30);
    g_draft.initialized = true;
}

bool beginStyledCard(const char *id, ImU32 bg_color = panel, ImU32 border_color = border) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, color(bg_color));
    ImGui::PushStyleColor(ImGuiCol_Border, color(border_color));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, S(10.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(S(14.0f), S(10.0f)));
    return ImGui::BeginChild(id, ImVec2(0.0f, 0.0f),
                             ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_Borders);
}

void endStyledCard() {
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
}

std::string joinKinds(const json &status) {
    if (!status.contains("kinds") || !status["kinds"].is_array() || status["kinds"].empty()) {
        return "-";
    }
    std::string out;
    for (const auto &entry : status["kinds"]) {
        if (!entry.is_string()) {
            continue;
        }
        if (!out.empty()) {
            out += ", ";
        }
        out += entry.get<std::string>();
    }
    return out.empty() ? "-" : out;
}

void drawStatusRow(const char *name, const std::string &value, ImU32 value_tint = ink) {
    label(name, muted);
    ImGui::SameLine();
    label(value.c_str(), value_tint);
}

void drawRepresentationSelector(float avail_width) {
    struct Option {
        const char *id;
        const char *title;
    };
    const Option options[] = {
        {"proxy_only", tr("player.rep_proxy_only", "Physics Proxy (proxy_only)")},
        {"card", tr("player.rep_card", "Camera Card (card)")},
        {"avatar", tr("player.rep_avatar", "3D Avatar (avatar)")},
        {"hybrid", tr("player.rep_hybrid", "Hybrid (hybrid)")},
    };

    const int columns = avail_width >= S(620.0f) ? 4 : (avail_width >= S(340.0f) ? 2 : 1);
    const float spacing = S(8.0f);
    const float btn_width =
        columns > 1 ? std::max(S(120.0f), (avail_width - spacing * (columns - 1)) / columns)
                    : avail_width;

    for (int i = 0; i < 4; ++i) {
        if (i > 0 && (i % columns) != 0) {
            ImGui::SameLine(0.0f, spacing);
        }
        ImGui::PushID(options[i].id);
        const bool selected = g_draft.representation == options[i].id;
        if (action(options[i].title, ImVec2(btn_width, 34.0f), selected)) {
            g_draft.representation = options[i].id;
        }
        ImGui::PopID();
    }
}

} // namespace

void drawMultisensorCameraPanel() {
    ImGui::PushID("multisensor_panel");

    const json live_status = fetchPerceptionStatus();
    if (!g_draft.initialized) {
        syncDraftFromStatus(live_status);
    }

    const float avail_width = ImGui::GetContentRegionAvail().x;
    const bool wide_layout = avail_width >= S(460.0f);

    if (beginStyledCard("privacy_banner", kPrivacyBg, kPrivacyBorder)) {
        label(tr("player.multisensor_privacy_heading", "CHILD PRIVACY & LOCAL LAN PROTECTION"),
              mint);
        wrapped(tr("player.multisensor_privacy_notice",
                   "Local LAN Only · Recording Disabled: Camera images are never written to disk "
                   "or exposed to the internet."));
    }
    endStyledCard();

    ImGui::Spacing();

    if (beginStyledCard("multisensor_config")) {
        label(tr("player.multisensor_topology", "PERCEPTION SERVER TOPOLOGY"), mint);
        const float topo_btn_w = wide_layout ? S(210.0f) : avail_width;
        const bool is_local = (g_draft.topology == "local");
        const bool is_remote = (g_draft.topology == "remote");

        if (action(trId("player.topology_local", "Same PC (127.0.0.1)"),
                   ImVec2(topo_btn_w, 34.0f), is_local)) {
            g_draft.topology = "local";
            std::snprintf(g_draft.remote_host, sizeof(g_draft.remote_host), "%s", "127.0.0.1");
        }
        if (wide_layout) {
            ImGui::SameLine(0.0f, S(8.0f));
        }
        if (action(trId("player.topology_remote", "Separate PC (Local LAN IP)"),
                   ImVec2(topo_btn_w, 34.0f), is_remote)) {
            g_draft.topology = "remote";
            if (std::strcmp(g_draft.remote_host, "127.0.0.1") == 0) {
                g_draft.remote_host[0] = '\0';
            }
        }

        if (g_draft.topology == "remote") {
            ImGui::SetNextItemWidth(std::min(S(300.0f), ImGui::GetContentRegionAvail().x));
            ImGui::InputTextWithHint(trId("player.multisensor_remote_host", "Remote Server IP / Host"),
                                     "192.168.1.50 / localhost", g_draft.remote_host,
                                     sizeof(g_draft.remote_host));
        } else {
            label(tr("player.multisensor_local_host_info", "Target address: 127.0.0.1 (local loopback)"),
                  muted);
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        label(tr("player.multisensor_representation", "REPRESENTATION MODE"), mint);
        drawRepresentationSelector(ImGui::GetContentRegionAvail().x);
        if (g_draft.representation == "avatar" || g_draft.representation == "hybrid") {
            ImGui::Spacing();
            const auto characters = ui.status.value("characters", json::array());
            if (!characters.empty()) {
                wrapped(tr("player.multisensor_avatar_hint_ready",
                           "3D rigged character(s) are available in this scene. Open Players to bind "
                           "an avatar to a tracked person ID."));
                if (action(trId("player.multisensor_open_avatars", "Choose 3D Avatar (Players)"),
                           ImVec2(wide_layout ? S(240.0f) : ImGui::GetContentRegionAvail().x, 34.0f),
                           false)) {
                    ui.page = "players";
                    ui.next_refresh = 0;
                }
            } else {
                ImGui::PushStyleColor(ImGuiCol_Text, color(muted));
                wrapped(tr("player.multisensor_avatar_hint_empty",
                           "This scene has no rigged 3D character yet. Author and save one in Studio "
                           "for avatar mode, or use Camera Card / Physics Proxy."));
                ImGui::PopStyleColor();
            }
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        label(tr("player.multisensor_streams", "STREAM OPTIONS"), mint);
        ImGui::Checkbox(trId("player.multisensor_want_skeleton", "Skeleton stream (want_skeleton)"),
                        &g_draft.want_skeleton);
        if (wide_layout) {
            ImGui::SameLine(0.0f, S(16.0f));
        }
        ImGui::Checkbox(trId("player.multisensor_want_card", "Camera card stream (want_card)"),
                        &g_draft.want_card);

        const float input_w = std::min(S(180.0f), ImGui::GetContentRegionAvail().x);
        ImGui::SetNextItemWidth(input_w);
        ImGui::InputInt(trId("player.multisensor_card_max_side", "Card max side (64..1024)"),
                        &g_draft.card_max_side, 32, 128);
        ImGui::SetNextItemWidth(input_w);
        ImGui::InputInt(trId("player.multisensor_card_fps", "Card FPS (1..60)"),
                        &g_draft.card_fps, 1, 5);

        ImGui::Spacing();
        const float apply_w = wide_layout ? S(150.0f) : avail_width;
        if (action(trId("player.multisensor_apply", "Apply"), ImVec2(apply_w, 36.0f), true)) {
            const json cfg = {
                {"topology", g_draft.topology},
                {"remote_host", std::string(g_draft.remote_host)},
                {"representation", g_draft.representation},
                {"want_skeleton", g_draft.want_skeleton},
                {"want_card", g_draft.want_card},
                {"card_max_side", g_draft.card_max_side},
                {"card_fps", g_draft.card_fps},
            };
            json out;
            const auto result = rtapi::setPerceptionStreams(cfg, out);
            if (!result.ok) {
                g_draft.feedback_is_error = true;
                g_draft.feedback = result.error;
            } else {
                g_draft.feedback_is_error = false;
                g_draft.feedback =
                    tr("player.multisensor_applied", "Perception stream settings applied.");
                if (out.is_object()) {
                    syncDraftFromStatus(out);
                }
            }
        }
        if (wide_layout) {
            ImGui::SameLine(0.0f, S(8.0f));
        }
        if (action(trId("player.multisensor_refresh", "Refresh"), ImVec2(apply_w, 36.0f), false)) {
            syncDraftFromStatus(fetchPerceptionStatus());
            g_draft.feedback.clear();
            g_draft.feedback_is_error = false;
        }

        if (!g_draft.feedback.empty()) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_Text, color(g_draft.feedback_is_error ? kWarnText : mint));
            wrapped(translatedMessage(g_draft.feedback).c_str());
            ImGui::PopStyleColor();
        }
    }
    endStyledCard();

    ImGui::Spacing();

    if (beginStyledCard("multisensor_status")) {
        label(tr("player.multisensor_live_status", "LIVE PERCEPTION STATUS"), mint);
        const bool connected = live_status.value("connected", false);
        drawStatusRow(tr("player.multisensor_connected", "Connection:"),
                      connected ? tr("player.connected", "Connected")
                                : tr("player.disconnected", "Disconnected"),
                      connected ? mint : kWarnText);
        drawStatusRow(tr("player.multisensor_stream_mode", "Stream mode:"),
                      live_status.value("stream_mode", std::string("disabled")));
        drawStatusRow(tr("player.multisensor_camera_count", "Camera count:"),
                      std::to_string(live_status.value("camera_count", 0)));
        drawStatusRow(tr("player.multisensor_kinds", "Camera types:"), joinKinds(live_status));
        drawStatusRow(tr("player.multisensor_has_depth", "Depth sensor:"),
                      live_status.value("has_depth", false) ? tr("player.yes", "Yes")
                                                            : tr("player.no", "No"));
        drawStatusRow(tr("player.multisensor_supports_card", "Card support:"),
                      live_status.value("supports_card", false) ? tr("player.yes", "Yes")
                                                                : tr("player.no", "No"));
        const std::string hero_id = live_status.value("hero_camera_id", std::string());
        drawStatusRow(tr("player.multisensor_hero_camera", "Hero camera ID:"),
                      hero_id.empty() ? "-" : hero_id);

        char fps_buf[64]{};
        std::snprintf(fps_buf, sizeof(fps_buf), "%.1f", live_status.value("skeleton_fps", 0.0));
        drawStatusRow(tr("player.multisensor_skeleton_fps", "Skeleton FPS:"), fps_buf);
        std::snprintf(fps_buf, sizeof(fps_buf), "%.1f", live_status.value("card_fps_actual", 0.0));
        drawStatusRow(tr("player.multisensor_card_fps_actual", "Actual Card FPS:"), fps_buf);

        ImGui::Spacing();
        const std::string display_host =
            (g_draft.topology == "remote" && g_draft.remote_host[0] != '\0')
                ? std::string(g_draft.remote_host)
                : std::string("127.0.0.1");
        const std::string web_hint =
            std::string(tr("player.multisensor_calibration_web_hint",
                           "For multi-camera calibration, open in browser:")) +
            " http://" + display_host + ":9710  (multisensor/cli.py)";
        ImGui::PushStyleColor(ImGuiCol_Text, color(muted));
        wrapped(web_hint.c_str());
        ImGui::PopStyleColor();
    }
    endStyledCard();

    ImGui::PopID();
}

} // namespace PlayerConsole
