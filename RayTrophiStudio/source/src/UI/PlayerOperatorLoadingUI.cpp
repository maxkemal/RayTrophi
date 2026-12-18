#include "UI/PlayerOperatorLoadingUI.h"

#include "Core/Localization.h"
#include "Core/PlayerSceneLoad.h"
#include "UI/PlayerOperatorUI.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

namespace AppRuntime {

namespace {

const char *friendlyStageTitle(const std::string &stage) {
    if (stage == "check_project") {
        return Localization::text("player.load.check", "Checking project...");
    }
    if (stage == "prepare_device") {
        return Localization::text("player.load.device", "Preparing graphics device...");
    }
    if (stage == "read_geometry") {
        return Localization::text("player.load.geometry", "Loading geometry...");
    }
    if (stage == "read_textures") {
        return Localization::text("player.load.textures", "Preparing textures...");
    }
    if (stage == "read_materials") {
        return Localization::text("player.load.materials", "Loading materials...");
    }
    if (stage == "restore_audio") {
        return Localization::text("player.load.audio", "Restoring audio...");
    }
    if (stage == "prepare_particles") {
        return Localization::text("player.load.particles", "Preparing particles...");
    }
    if (stage == "restore_physics") {
        return Localization::text("player.load.physics", "Restoring physics...");
    }
    if (stage == "game_setup") {
        return Localization::text("player.load.game_setup", "Initializing game modules...");
    }
    if (stage == "scene_setup") {
        return Localization::text("player.load.scene_setup", "Preparing scene...");
    }
    if (stage == "upload_materials") {
        return Localization::text("player.load.upload_materials", "Uploading materials to GPU...");
    }
    if (stage == "prepare_viewport") {
        return Localization::text("player.load.prepare_viewport", "Building viewport scene...");
    }
    if (stage == "game_design") {
        return Localization::text("player.load.game_design", "Preparing game systems...");
    }
    if (stage == "first_frame") {
        return Localization::text("player.load.first_frame", "Rendering first frame...");
    }
    return Localization::text("player.load.project_data", "Loading project...");
}

std::string projectDisplayName(const std::string &path) {
    if (path.empty()) {
        return "RayTrophi";
    }
    std::error_code ec;
    const auto p = projectPathFromUtf8(path);
    std::string stem = projectPathToUtf8(p.stem());
    if (stem.empty()) {
        stem = path;
    }
    std::replace(stem.begin(), stem.end(), '_', ' ');
    return stem;
}

} // namespace

void drawPlayerLoadingOverlay() {
    if (!playerSceneLoad().busy()) {
        return;
    }
#ifdef __ANDROID__
    if (playerOperatorOpen()) {
        return;
    }
#else
    if (playerOperatorOpen()) {
        return;
    }
#endif

    const auto status = playerSceneLoad().status();
    const int target_pct = std::clamp(status.value("progress", 0), 0, 100);
    const std::string stage = status.value("stage", std::string{});
    const std::string detail = status.value("detail", std::string{});
    const std::string path = status.value("path", std::string{});
    const double elapsed_s = status.value("elapsed_ms", 0.0) * 0.001;
    const std::uint64_t attempt = status.value("attempt", std::uint64_t{0});

    static std::uint64_t last_attempt = 0;
    static float smooth_pct = 0.0f;
    if (attempt != last_attempt) {
        last_attempt = attempt;
        smooth_pct = static_cast<float>(target_pct);
    } else {
        const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.001f, 0.1f);
        const float diff = static_cast<float>(target_pct) - smooth_pct;
        smooth_pct += diff * std::min(1.0f, dt * 10.0f);
    }

    const ImGuiViewport *vp = ImGui::GetMainViewport();
    const ImVec2 vp_pos = vp->Pos;
    const ImVec2 vp_size = vp->Size;
    const float scale = std::max(1.0f, playerOperatorScale());
    auto S = [scale](float v) { return v * scale; };

    ImGui::SetNextWindowPos(vp_pos);
    ImGui::SetNextWindowSize(vp_size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.04f, 0.055f, 0.095f, 0.92f));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav;
    if (ImGui::Begin("##player_live_loading_overlay", nullptr, flags)) {
        auto *draw = ImGui::GetWindowDrawList();
        const float card_w = std::min(S(460.0f), vp_size.x - S(32.0f));
        const float card_h = S(210.0f);
        const ImVec2 c0(vp_pos.x + (vp_size.x - card_w) * 0.5f,
                        vp_pos.y + (vp_size.y - card_h) * 0.5f);
        const ImVec2 c1(c0.x + card_w, c0.y + card_h);

        const ImU32 col_card = IM_COL32(16, 22, 36, 245);
        const ImU32 col_border = IM_COL32(58, 76, 104, 210);
        const ImU32 col_mint = IM_COL32(91, 226, 189, 255);
        const ImU32 col_mint_dim = IM_COL32(91, 226, 189, 95);
        const ImU32 col_ink = IM_COL32(236, 242, 252, 255);
        const ImU32 col_muted = IM_COL32(148, 164, 190, 255);
        const ImU32 col_track = IM_COL32(28, 38, 56, 255);

        draw->AddRectFilled(c0, c1, col_card, S(14.0f));
        draw->AddRect(c0, c1, col_border, S(14.0f), 0, 1.5f);
        draw->AddRectFilled(ImVec2(c0.x + S(14.0f), c0.y),
                            ImVec2(c1.x - S(14.0f), c0.y + S(3.0f)), col_mint, S(1.5f));

        // 60 FPS animated dual-arc orbital spinner
        const float t = static_cast<float>(ImGui::GetTime());
        const ImVec2 sc(c0.x + S(42.0f), c0.y + S(54.0f));
        const float r_outer = S(18.0f);
        const float r_inner = S(11.0f);
        draw->AddCircle(sc, r_outer, col_track, 32, S(3.0f));
        draw->PathClear();
        draw->PathArcTo(sc, r_outer, t * 4.2f, t * 4.2f + 2.35f, 24);
        draw->PathStroke(col_mint, 0, S(3.0f));
        draw->PathClear();
        draw->PathArcTo(sc, r_inner, -t * 3.1f, -t * 3.1f + 1.85f, 18);
        draw->PathStroke(col_mint_dim, 0, S(2.2f));

        // Project title & stage label
        const std::string title = projectDisplayName(path);
        const float text_x = c0.x + S(76.0f);
        draw->AddText(ImVec2(text_x, c0.y + S(34.0f)), col_ink, title.c_str());
        draw->AddText(ImVec2(text_x, c0.y + S(58.0f)), col_mint, friendlyStageTitle(stage));

        // Detail line (truncated softly by clip rect)
        if (!detail.empty()) {
            draw->PushClipRect(ImVec2(c0.x + S(24.0f), c0.y + S(92.0f)),
                               ImVec2(c1.x - S(24.0f), c0.y + S(116.0f)), true);
            draw->AddText(ImVec2(c0.x + S(24.0f), c0.y + S(94.0f)), col_muted, detail.c_str());
            draw->PopClipRect();
        }

        // Smooth progress bar
        const float bar_x0 = c0.x + S(24.0f);
        const float bar_x1 = c1.x - S(24.0f);
        const float bar_y0 = c0.y + S(132.0f);
        const float bar_h = S(12.0f);
        const float frac = std::clamp(smooth_pct * 0.01f, 0.0f, 1.0f);
        draw->AddRectFilled(ImVec2(bar_x0, bar_y0), ImVec2(bar_x1, bar_y0 + bar_h),
                            col_track, S(6.0f));
        const float fill_w = std::max(S(10.0f), (bar_x1 - bar_x0) * frac);
        draw->AddRectFilled(ImVec2(bar_x0, bar_y0),
                            ImVec2(std::min(bar_x1, bar_x0 + fill_w), bar_y0 + bar_h),
                            col_mint, S(6.0f));

        // Footer: percentage on left, live elapsed seconds on right
        char pct_buf[24];
        std::snprintf(pct_buf, sizeof(pct_buf), "%d%%",
                      static_cast<int>(std::lround(smooth_pct)));
        char time_buf[32];
        std::snprintf(time_buf, sizeof(time_buf), "%.1f s", std::max(0.0, elapsed_s));
        const ImVec2 time_sz = ImGui::CalcTextSize(time_buf);
        draw->AddText(ImVec2(bar_x0, bar_y0 + S(22.0f)), col_ink, pct_buf);
        draw->AddText(ImVec2(bar_x1 - time_sz.x, bar_y0 + S(22.0f)), col_muted, time_buf);
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
}

} // namespace AppRuntime
