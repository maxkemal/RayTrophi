#include "PlayerOperatorDisplayVisualUI.h"
#include "PlayerOperatorWidgets.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace PlayerConsole {

namespace {

std::string aspectLabel(int w, int h) {
    if (w <= 0 || h <= 0) {
        return "";
    }
    const int g = std::gcd(w, h);
    const int aw = w / g;
    const int ah = h / g;
    if (aw == 8 && ah == 5) {
        return "16:10";
    }
    if (aw == 64 && ah == 27) {
        return "21:9";
    }
    if (aw == 43 && ah == 18) {
        return "21:9";
    }
    if (aw <= 32 && ah <= 32) {
        return std::to_string(aw) + ":" + std::to_string(ah);
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%.2f:1", static_cast<float>(w) / static_cast<float>(h));
    return buf;
}

std::string resolutionTierBadge(int h) {
    if (h >= 2160) {
        return "4K";
    }
    if (h >= 1440) {
        return "1440p";
    }
    if (h >= 1080) {
        return "1080p";
    }
    if (h >= 720) {
        return "720p";
    }
    return std::to_string(h) + "p";
}

void drawMonitorCard(const json &monitor) {
    const int index = monitor.value("index", 0);
    const std::string name = monitor.value("name", std::string(tr("player.display", "Display")));
    const int mw = monitor.value("width", 0);
    const int mh = monitor.value("height", 0);
    const int hz = monitor.value("refresh_rate", 0);
    const bool selected = monitor.value("selected", false);

    const float w = std::max(S(140), ImGui::GetContentRegionAvail().x);
    const float h = S(104);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const std::string id = "##vis_monitor_" + std::to_string(index);
    if (ImGui::InvisibleButton(id.c_str(), ImVec2(w, h), ImGuiButtonFlags_EnableNav)) {
        call("display.monitor", {{"index", index}});
    }
    const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
    auto *draw = ImGui::GetWindowDrawList();
    const ImVec2 end = add(pos, w, h);

    draw->AddRectFilled(pos, end, panel, S(12));

    // Miniature monitor bezel + screen + stand on the left
    const float monW = S(58);
    const float monH = S(38);
    const ImVec2 m0 = add(pos, S(14), S(16));
    const ImVec2 m1 = add(m0, monW, monH);
    draw->AddRectFilledMultiColor(
        m0, m1,
        selected ? IM_COL32(34, 88, 92, 255) : IM_COL32(34, 44, 64, 255),
        selected ? IM_COL32(46, 118, 116, 255) : IM_COL32(42, 54, 78, 255),
        selected ? IM_COL32(24, 56, 66, 255) : IM_COL32(22, 30, 46, 255),
        selected ? IM_COL32(20, 46, 58, 255) : IM_COL32(18, 24, 38, 255));
    draw->AddRect(m0, m1, selected ? mint : IM_COL32(96, 114, 146, 200), S(5), 0, 1.5f);
    // Stand neck and base
    const float cx = (m0.x + m1.x) * 0.5f;
    draw->AddLine(ImVec2(cx, m1.y), ImVec2(cx, m1.y + S(7)), selected ? mint : muted, S(2.5f));
    draw->AddLine(ImVec2(cx - S(12), m1.y + S(8)), ImVec2(cx + S(12), m1.y + S(8)),
                  selected ? mint : muted, S(2.5f));
    // Monitor index inside miniature screen
    const std::string num = "#" + std::to_string(index + 1);
    const ImVec2 numSize = ImGui::CalcTextSize(num.c_str());
    draw->AddText(ImVec2(cx - numSize.x * 0.5f, (m0.y + m1.y - numSize.y) * 0.5f),
                  selected ? ink : muted, num.c_str());

    // Text metadata on the right
    const float textX = m1.x + S(14);
    const std::string header =
        std::string(tr("player.screen", "Screen ")) + std::to_string(index + 1);
    draw->AddText(add(pos, textX - pos.x, S(14)), selected ? mint : ink, header.c_str());

    std::string spec;
    if (mw > 0 && mh > 0) {
        spec = std::to_string(mw) + " x " + std::to_string(mh);
        if (hz > 0) {
            spec += " · " + std::to_string(hz) + " Hz";
        }
    } else {
        spec = name;
    }
    draw->AddText(add(pos, textX - pos.x, S(36)), ink, spec.c_str());

    const std::string sub = selected ? tr("player.active_display", "Active display") : name;
    draw->AddText(add(pos, textX - pos.x, S(58)), selected ? mint : muted, sub.c_str());

    if (selected) {
        draw->AddCircleFilled(add(end, -S(14), S(14) - h), S(4.5f), mint, 12);
    }
    draw->AddRect(pos, end, selected ? mint : (hovered ? violet : border),
                  S(12), 0, selected ? 2.0f : 1.0f);
}

void drawWindowModeCard(const char *id, const char *title, const char *subtitle,
                        bool fullscreenIcon, bool active, bool onClickValue) {
    const float w = std::max(S(130), ImGui::GetContentRegionAvail().x);
    const float h = S(68);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    if (ImGui::InvisibleButton(id, ImVec2(w, h), ImGuiButtonFlags_EnableNav)) {
        call("display.configure", {{"fullscreen", onClickValue}});
    }
    const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
    auto *draw = ImGui::GetWindowDrawList();
    const ImVec2 end = add(pos, w, h);
    draw->AddRectFilled(pos, end, panel, S(12));

    // Vector display icon
    const ImVec2 i0 = add(pos, S(14), S(16));
    const ImVec2 i1 = add(i0, S(38), S(28));
    const ImU32 ic = active ? mint : muted;
    draw->AddRect(i0, i1, ic, S(4), 0, 1.5f);
    if (fullscreenIcon) {
        // 4 inward corner brackets
        const float k = S(6);
        draw->AddLine(add(i0, S(4), S(4)), add(i0, S(4) + k, S(4)), ic, 1.6f);
        draw->AddLine(add(i0, S(4), S(4)), add(i0, S(4), S(4) + k), ic, 1.6f);
        draw->AddLine(add(i1, -S(4), -S(4)), add(i1, -S(4) - k, -S(4)), ic, 1.6f);
        draw->AddLine(add(i1, -S(4), -S(4)), add(i1, -S(4), -S(4) - k), ic, 1.6f);
    } else {
        // Window titlebar + 3 dots
        draw->AddLine(add(i0, 0, S(8)), ImVec2(i1.x, i0.y + S(8)), ic, 1.2f);
        draw->AddCircleFilled(add(i0, S(6), S(4)), S(1.5f), ic, 8);
        draw->AddCircleFilled(add(i0, S(11), S(4)), S(1.5f), ic, 8);
        draw->AddCircleFilled(add(i0, S(16), S(4)), S(1.5f), ic, 8);
    }

    draw->AddText(add(pos, S(62), S(14)), active ? mint : ink, title);
    draw->AddText(add(pos, S(62), S(36)), muted, subtitle);
    draw->AddRect(pos, end, active ? mint : (hovered ? violet : border),
                  S(12), 0, active ? 2.0f : 1.0f);
}

void drawPacingCard(int hz, int currentHz) {
    const float w = std::max(S(88), ImGui::GetContentRegionAvail().x);
    const float h = S(58);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const bool active = hz == currentHz;
    const std::string id = "##vis_pacing_" + std::to_string(hz);
    if (ImGui::InvisibleButton(id.c_str(), ImVec2(w, h), ImGuiButtonFlags_EnableNav)) {
        call("display.configure", {{"pacing_hz", hz}});
    }
    const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
    auto *draw = ImGui::GetWindowDrawList();
    const ImVec2 end = add(pos, w, h);
    draw->AddRectFilled(pos, end, panel, S(10));

    const std::string title =
        hz > 0 ? (std::to_string(hz) + " FPS") : std::string(tr("player.uncapped", "Uncapped"));
    char sub[32];
    if (hz > 0) {
        std::snprintf(sub, sizeof(sub), "%.1f ms", 1000.0f / static_cast<float>(hz));
    } else {
        std::snprintf(sub, sizeof(sub), "%s", tr("player.max_speed", "No limit"));
    }
    const ImVec2 tsz = ImGui::CalcTextSize(title.c_str());
    const ImVec2 ssz = ImGui::CalcTextSize(sub);
    draw->AddText(ImVec2(pos.x + (w - tsz.x) * 0.5f, pos.y + S(12)),
                  active ? mint : ink, title.c_str());
    draw->AddText(ImVec2(pos.x + (w - ssz.x) * 0.5f, pos.y + S(33)),
                  muted, sub);
    draw->AddRect(pos, end, active ? mint : (hovered ? violet : border),
                  S(10), 0, active ? 2.0f : 1.0f);
}

} // namespace

void drawVisualScreenResolution(const json &status) {
    const float avail = ImGui::GetContentRegionAvail().x;

    // 1. Visual Monitor Cards
    const auto monitors = ui.status.value("monitors", json::array());
    if (!monitors.empty()) {
        label(tr("player.monitors_section", "MONITORS"), mint);
        const int mCols = std::min<int>(
            static_cast<int>(monitors.size()),
            avail >= S(540) ? 3 : (avail >= S(320) ? 2 : 1));
        if (ImGui::BeginTable("##vis_monitors", std::max(1, mCols),
                              ImGuiTableFlags_SizingStretchSame)) {
            for (const auto &monitor : monitors) {
                ImGui::TableNextColumn();
                drawMonitorCard(monitor);
            }
            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // 2. Visual Display Mode (Fullscreen / Windowed)
    label(tr("player.display_mode", "DISPLAY MODE"), mint);
    const bool fullscreen = status.value("fullscreen", false);
    const int wmCols = avail >= S(320) ? 2 : 1;
    if (ImGui::BeginTable("##vis_window_mode", wmCols, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        drawWindowModeCard("##wm_fullscreen",
                           tr("player.mode_fullscreen", "Fullscreen"),
                           tr("player.mode_fullscreen_sub", "Borderless full display"),
                           true, fullscreen, true);
        ImGui::TableNextColumn();
        drawWindowModeCard("##wm_windowed",
                           tr("player.mode_windowed", "Windowed"),
                           tr("player.mode_windowed_sub", "Resizable desktop window"),
                           false, !fullscreen, false);
        ImGui::EndTable();
    }
    ImGui::Spacing();

    // 3. Visual Resolution & Live Render Scale Preview
    label(tr("player.resolution_and_scale", "RESOLUTION & RENDER SCALE"), mint);
    const auto size = status.value("render_base", json::array({1920, 1080}));
    const int curW = size.size() >= 2 ? size[0].get<int>() : 1920;
    const int curH = size.size() >= 2 ? size[1].get<int>() : 1080;
    const auto resolutions = status.value("resolutions", json::array());

    // Pick up to 4 quick resolution cards (720p / 1080p / 1440p / 4K or top available)
    std::vector<std::pair<int, int>> quickModes;
    for (const auto &mode : resolutions) {
        if (!mode.is_array() || mode.size() < 2) {
            continue;
        }
        const int mw = mode[0].get<int>();
        const int mh = mode[1].get<int>();
        if (mh == 720 || mh == 1080 || mh == 1440 || mh == 2160) {
            bool dup = false;
            for (const auto &q : quickModes) {
                if (q.first == mw && q.second == mh) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                quickModes.emplace_back(mw, mh);
            }
        }
    }
    if (quickModes.size() > 4) {
        quickModes.resize(4);
    }
    if (!quickModes.empty()) {
        const int rCols = std::min<int>(
            static_cast<int>(quickModes.size()),
            avail >= S(460) ? 4 : (avail >= S(240) ? 2 : 1));
        if (ImGui::BeginTable("##vis_res_cards", std::max(1, rCols),
                              ImGuiTableFlags_SizingStretchSame)) {
            for (const auto &mode : quickModes) {
                ImGui::TableNextColumn();
                const float cw = std::max(S(92), ImGui::GetContentRegionAvail().x);
                const float ch = S(58);
                const ImVec2 pos = ImGui::GetCursorScreenPos();
                const bool active = mode.first == curW && mode.second == curH;
                const std::string bid =
                    "##res_" + std::to_string(mode.first) + "x" + std::to_string(mode.second);
                if (ImGui::InvisibleButton(bid.c_str(), ImVec2(cw, ch),
                                           ImGuiButtonFlags_EnableNav)) {
                    call("display.configure",
                         {{"render_width", mode.first}, {"render_height", mode.second}});
                }
                const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
                auto *draw = ImGui::GetWindowDrawList();
                const ImVec2 end = add(pos, cw, ch);
                draw->AddRectFilled(pos, end, panel, S(10));
                const std::string tier =
                    resolutionTierBadge(mode.second) + " · " + aspectLabel(mode.first, mode.second);
                const std::string dims =
                    std::to_string(mode.first) + " x " + std::to_string(mode.second);
                draw->AddText(add(pos, S(12), S(10)), active ? mint : ink, tier.c_str());
                draw->AddText(add(pos, S(12), S(32)), muted, dims.c_str());
                draw->AddRect(pos, end, active ? mint : (hovered ? violet : border),
                              S(10), 0, active ? 2.0f : 1.0f);
            }
            ImGui::EndTable();
        }
        ImGui::Spacing();
    }

    // Full mode dropdown for all monitor-supported resolutions
    const std::string curTitle =
        std::to_string(curW) + " x " + std::to_string(curH) + " (" + aspectLabel(curW, curH) + ")";
    ImGui::SetNextItemWidth(std::min(S(280), avail));
    if (ImGui::BeginCombo(trId("player.game_resolution", "All resolutions"), curTitle.c_str())) {
        for (const auto &mode : resolutions) {
            if (!mode.is_array() || mode.size() < 2) {
                continue;
            }
            const int mw = mode[0].get<int>();
            const int mh = mode[1].get<int>();
            const std::string name =
                std::to_string(mw) + " x " + std::to_string(mh) + " (" + aspectLabel(mw, mh) + ")";
            if (ImGui::Selectable(name.c_str(), mw == curW && mh == curH)) {
                call("display.configure", {{"render_width", mw}, {"render_height", mh}});
            }
        }
        ImGui::EndCombo();
    }
    ImGui::Spacing();

    // Live Render Scale visual proportion card
    float scale = status.value("render_scale", 1.0f);
    const int scaledW = std::max(1, static_cast<int>(std::lround(curW * scale)));
    const int scaledH = std::max(1, static_cast<int>(std::lround(curH * scale)));
    {
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const float boxW = avail;
        const float boxH = S(64);
        ImGui::Dummy(ImVec2(boxW, boxH));
        auto *draw = ImGui::GetWindowDrawList();
        const ImVec2 end = add(pos, boxW, boxH);
        draw->AddRectFilled(pos, end, panel, S(10));
        draw->AddRect(pos, end, border, S(10), 0, 1.0f);

        // Nested output vs internal render rectangle diagram
        const float outerW = S(68);
        const float outerH = S(40);
        const ImVec2 o0 = add(pos, S(14), (boxH - outerH) * 0.5f);
        const ImVec2 o1 = add(o0, outerW, outerH);
        draw->AddRectFilled(o0, o1, IM_COL32(28, 38, 56, 255), S(4));
        draw->AddRect(o0, o1, muted, S(4), 0, 1.2f);
        const float innerW = std::max(S(14), outerW * scale);
        const float innerH = std::max(S(9), outerH * scale);
        const ImVec2 i0 = ImVec2(o0.x, o1.y - innerH);
        const ImVec2 i1 = ImVec2(o0.x + innerW, o1.y);
        draw->AddRectFilled(i0, i1, IM_COL32(52, 146, 134, 180), S(3));
        draw->AddRect(i0, i1, mint, S(3), 0, 1.5f);

        char line1[96];
        std::snprintf(line1, sizeof(line1), "%s: %d%%  (%d x %d)",
                      tr("player.internal_render", "Internal render"),
                      static_cast<int>(std::lround(scale * 100.0f)), scaledW, scaledH);
        char line2[96];
        std::snprintf(line2, sizeof(line2), "%s: %d x %d",
                      tr("player.output_target", "Output"), curW, curH);
        draw->AddText(add(pos, S(96), S(13)), ink, line1);
        draw->AddText(add(pos, S(96), S(35)), muted, line2);
    }

    int scalePct = static_cast<int>(std::lround(scale * 100.0f));
    ImGui::SetNextItemWidth(std::min(S(280), avail));
    if (ImGui::SliderInt(trId("player.render_scale", "Render scale"), &scalePct, 25, 100, "%d%%")) {
        call("display.configure", {{"render_scale", static_cast<float>(scalePct) / 100.0f}});
    }
    for (int presetPct : {50, 75, 85, 100}) {
        ImGui::SameLine();
        char btn[24];
        std::snprintf(btn, sizeof(btn), "%d%%##rs_%d", presetPct, presetPct);
        if (action(btn, ImVec2(48, 28), std::abs(scalePct - presetPct) <= 1)) {
            call("display.configure",
                 {{"render_scale", static_cast<float>(presetPct) / 100.0f}});
        }
    }
    ImGui::Spacing();

    // 4. Visual Frame Pacing Cards
    label(tr("player.frame_pacing_section", "FRAME PACING"), mint);
    const int pacing = status.value("pacing_hz", 60);
    const int pCols = avail >= S(420) ? 4 : 2;
    if (ImGui::BeginTable("##vis_pacing", pCols, ImGuiTableFlags_SizingStretchSame)) {
        for (int hz : {30, 60, 120, 0}) {
            ImGui::TableNextColumn();
            drawPacingCard(hz, pacing);
        }
        ImGui::EndTable();
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // 5. Compact Language & Developer HUD
    label(tr("common.language", "Language / Dil"));
    languagePicker(230);
    const auto locale_error = ui.status.value("language", json::object()).value("error", "");
    if (!locale_error.empty()) {
        ImGui::TextWrapped("%s", translatedMessage(locale_error).c_str());
    }
    ImGui::Spacing();
    bool hud = status.value("hud", true);
    if (ImGui::Checkbox(trId("player.developer_performance_hud", "Developer performance HUD"),
                        &hud)) {
        call("display.configure", {{"hud", hud}});
    }
    label(tr("player.window_resizing_keeps_the_chosen_game_resolution",
             "Window resizing keeps the chosen game resolution."),
          muted);
}

void drawVisualColorPresets(const json &render) {
    struct ColorLook {
        const char *id;
        const char *key;
        const char *fallback;
        const char *mode;
        float ev;
        float sat;
        float gamma;
        ImU32 swatches[4];
    };
    static constexpr ColorLook kLooks[] = {
        {"scene", "player.look_scene", "Scene Default", "scene", 0.0f, 1.0f, 1.0f,
         {IM_COL32(34, 42, 56, 255), IM_COL32(84, 114, 134, 255),
          IM_COL32(168, 186, 198, 255), IM_COL32(236, 240, 244, 255)}},
        {"cinematic", "player.look_cinematic", "Cinematic (AgX)", "agx", 0.0f, 1.0f, 1.0f,
         {IM_COL32(28, 34, 46, 255), IM_COL32(72, 108, 122, 255),
          IM_COL32(198, 154, 118, 255), IM_COL32(246, 224, 198, 255)}},
        {"filmic", "player.look_filmic", "Filmic (ACES)", "aces_fitted", 0.0f, 1.06f, 1.0f,
         {IM_COL32(20, 24, 34, 255), IM_COL32(62, 92, 132, 255),
          IM_COL32(182, 142, 106, 255), IM_COL32(252, 244, 232, 255)}},
        {"vivid", "player.look_vivid", "Vivid", "uncharted", 0.12f, 1.24f, 0.96f,
         {IM_COL32(26, 38, 62, 255), IM_COL32(58, 158, 152, 255),
          IM_COL32(232, 174, 82, 255), IM_COL32(255, 248, 224, 255)}},
    };
    const auto tone = render.value("tone_mapping", json::object());
    const std::string curMode = tone.value("mode", std::string("scene"));
    const float avail = ImGui::GetContentRegionAvail().x;
    const int cols = avail >= S(480) ? 4 : 2;
    label(tr("player.color_looks", "VISUAL COLOR LOOKS"), mint);
    if (ImGui::BeginTable("##vis_color_looks", cols, ImGuiTableFlags_SizingStretchSame)) {
        for (const auto &look : kLooks) {
            ImGui::TableNextColumn();
            const float cw = std::max(S(110), ImGui::GetContentRegionAvail().x);
            const float ch = S(68);
            const ImVec2 pos = ImGui::GetCursorScreenPos();
            const bool active = curMode == look.mode;
            const std::string bid = std::string("##look_") + look.id;
            if (ImGui::InvisibleButton(bid.c_str(), ImVec2(cw, ch), ImGuiButtonFlags_EnableNav)) {
                if (std::string(look.id) == "scene") {
                    call("render.color", {{"reset", true}});
                    call("render.tone_mapping", {{"mode", "scene"}});
                } else {
                    call("render.tone_mapping", {{"mode", look.mode}});
                    call("render.color", {{"ev_compensation", look.ev},
                                          {"saturation", look.sat},
                                          {"gamma", look.gamma}});
                }
            }
            const bool hovered = ImGui::IsItemHovered() || ImGui::IsItemFocused();
            auto *draw = ImGui::GetWindowDrawList();
            const ImVec2 end = add(pos, cw, ch);
            draw->AddRectFilled(pos, end, panel, S(10));
            // 4-swatch tonal gradient strip
            const float pad = S(8);
            const float stripW = cw - pad * 2.0f;
            const float segW = stripW / 4.0f;
            for (int s = 0; s < 4; ++s) {
                const ImVec2 s0 = add(pos, pad + segW * s, pad);
                const ImVec2 s1 = add(pos, pad + segW * (s + 1), pad + S(18));
                draw->AddRectFilled(s0, s1, look.swatches[s], s == 0 || s == 3 ? S(3) : 0.0f);
            }
            draw->AddText(add(pos, pad, S(36)), active ? mint : ink, tr(look.key, look.fallback));
            draw->AddRect(pos, end, active ? mint : (hovered ? violet : border),
                          S(10), 0, active ? 2.0f : 1.0f);
        }
        ImGui::EndTable();
    }
    ImGui::Spacing();
}

} // namespace PlayerConsole
