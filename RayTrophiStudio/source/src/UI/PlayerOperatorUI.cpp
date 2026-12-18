#include "UI/PlayerOperatorUI.h"
#include "UI/PlayerKidLauncher.h"
#include "Game/HudDeviceInsets.h"
#include "Input/PerceptionState.h"
#include "PlayerOperatorWidgets.h"
#include <algorithm>
#include <filesystem>

namespace PlayerConsole {
Console ui;
namespace {
void badge(const char *title, bool ready) {
    const auto point = ImGui::GetCursorScreenPos();
    const float width = ImGui::CalcTextSize(title).x + 30;
    ImGui::Dummy(ImVec2(width, 25));
    auto *draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(point, add(point, width, 25),
                        ready ? IM_COL32(37, 66, 64, 255) : IM_COL32(55, 49, 65, 255), 12);
    draw->AddCircleFilled(add(point, 11, 12), 3, ready ? mint : IM_COL32(241, 188, 112, 255));
    draw->AddText(add(point, 20, 4), ready ? mint : muted, title);
}
} // namespace
} // namespace PlayerConsole

namespace AppRuntime {
using namespace PlayerConsole;

namespace {
#ifdef __ANDROID__
ImVec4 touch_move_area{};
ImVec4 touch_resize_area{};
ImVec2 touch_resize_start{};
ImVec2 pending_touch_size{};

const char *systemBoldFont() {
    // Same candidates as the Player body font (PlayerMain), bold first. Not every Android
    // image ships every file; a missing font leaves heading/title null, which the widgets
    // already handle.
    for (const char *path :
         {"/system/fonts/RobotoStatic-Bold.ttf", "/system/fonts/Roboto-Bold.ttf",
          "/system/fonts/NotoSans-Bold.ttf", "/system/fonts/RobotoStatic-Regular.ttf",
          "/system/fonts/Roboto-Regular.ttf", "/system/fonts/RobotoFlex-Regular.ttf",
          "/system/fonts/NotoSans-Regular.ttf"}) {
        std::error_code error;
        if (std::filesystem::is_regular_file(path, error)) {
            return path;
        }
    }
    return nullptr;
}
// Phones are ~2-3x denser than the desktop layout assumes. Layout pixels scale with the display
// density (a little under 1:1 so the 1160x780 console still fits a landscape phone) and every
// finger target is at least 48 dp.
void updateTouchScale() {
    float dpi = 0.0f;
    if (SDL_GetDisplayDPI(0, &dpi, nullptr, nullptr) != 0 || dpi < 80.0f) {
        dpi = 320.0f;
    }
    const float density = dpi / 160.0f;
    ui.scale = std::clamp(density * 0.6f, 1.0f, 3.0f);
    ui.touch_min = 48.0f * density;
}
#endif
} // namespace

#ifdef __ANDROID__
bool playerOperatorTouchDragAt(float x, float y) {
    const auto contains = [=](const ImVec4 &rect) {
        return x >= rect.x && x < rect.z && y >= rect.y && y < rect.w;
    };
    return contains(touch_move_area) || contains(touch_resize_area);
}
#endif

float playerOperatorScale() {
    return ui.scale;
}

bool playerConsoleOpen() {
    return ui.open;
}

void loadPlayerOperatorFonts() {
    ImFontConfig config;
    config.OversampleH = 2;
    config.OversampleV = 2;
    static const ImWchar glyphs[] = {0x0020, 0x017F, 0};
#ifdef __ANDROID__
    if (const char *path = systemBoldFont()) {
        ui.heading = ImGui::GetIO().Fonts->AddFontFromFileTTF(path, 27, &config, glyphs);
        ui.title = ImGui::GetIO().Fonts->AddFontFromFileTTF(path, 21, &config, glyphs);
    }
#else
    ui.heading = ImGui::GetIO().Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeuib.ttf", 27,
                                                          &config, glyphs);
    ui.title = ImGui::GetIO().Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeuib.ttf", 21,
                                                        &config, glyphs);
#endif
}
void showPlayerOperator(const std::string &page) {
    ui.open = true;
    ui.page = page;
    ui.next_refresh = 0;
}
bool playerOperatorOpen() {
#ifdef __ANDROID__
    return ui.open || kidLauncherActive();
#else
    return ui.open;
#endif
}
std::string playerOperatorPage() {
    return ui.page;
}
void closePlayerOperator() {
    ui.open = false;
}
void releasePlayerOperatorUI() {
    releaseArtwork();
}
void drawPlayerOperator(SDL_Renderer *renderer) {
#ifdef __ANDROID__
    if (!ui.open) {
        // Android's visible library/loading/pause screens (an IPC-opened console wins).
        kidLauncherDraw(renderer);
        return;
    }
    updateTouchScale();
#else
    if (!ui.open) {
        return;
    }
#endif
    const bool presenting_load = playerSceneLoad().presenting();
    if (!presenting_load && ImGui::GetTime() >= ui.next_refresh) {
        json status;
        const auto result = rtapi::playerOperator("status", json::object(), status);
        if (result.ok) {
            if (!ui.status.is_null() &&
                ui.status.value("project", "") != status.value("project", "")) {
                ui.avatar.clear();
                ui.corners.clear();
                ui.calibrating = false;
                ui.game_settings_dirty = false;
            }
            ui.status = std::move(status);
        } else {
            ui.error = result.error;
        }
        ui.next_refresh = ImGui::GetTime() + .25;
    }
    if (ui.status.is_null()) {
        return;
    }
    const bool touch = ui.touch_min > 0.0f;
    const auto *viewport = ImGui::GetMainViewport();
    const auto insets = Game::hudDeviceInsets(viewport->WorkSize.x, viewport->WorkSize.y);
    const ImVec2 work_pos = add(viewport->WorkPos, insets[0], insets[1]);
    const ImVec2 work_size(viewport->WorkSize.x - insets[0] - insets[2],
                           viewport->WorkSize.y - insets[1] - insets[3]);
    if (work_size.x <= 1.0f || work_size.y <= 1.0f) {
        return;
    }
    const ImVec2 minimum(std::min(S(420), work_size.x), std::min(S(340), work_size.y));
    const ImVec2 initial(std::max(minimum.x, std::min(S(1160), work_size.x - S(24))),
                         std::max(minimum.y, std::min(S(780), work_size.y - S(24))));
    ImGui::SetNextWindowPos(add(work_pos, (work_size.x - initial.x) * .5f,
                              (work_size.y - initial.y) * .5f), ImGuiCond_Once);
    ImGui::SetNextWindowSize(initial, ImGuiCond_Once);
    ImGui::SetNextWindowSizeConstraints(minimum, work_size);
#ifdef __ANDROID__
    if (pending_touch_size.x > 0.0f) {
        ImGui::SetNextWindowSize(pending_touch_size);
        pending_touch_size = {};
    }
#endif
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(.025f, .04f, .07f, .98f));
    const ImGuiWindowFlags input_flags = presenting_load ? ImGuiWindowFlags_NoInputs : 0;
    auto flags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoScrollbar |
                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking | input_flags;
#ifdef __ANDROID__
    flags |= ImGuiWindowFlags_NoResize;
    // Let a finger grab the native title bar comfortably. A separate grip below
    // gives resizing the same target size.
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(S(8), ui.touch_min * .35f));
#endif
    // Font scale is applied to every window opened below (children, popups); restored after End.
    const float previous_font_scale = ImGui::GetStyle().FontScaleMain;
    ImGui::GetStyle().FontScaleMain = previous_font_scale * ui.scale;
    const bool visible = ImGui::Begin(trId("player.operator_controls", "Player controls"),
                                      &ui.open, flags);
    const auto window_size = ImGui::GetWindowSize();
    const auto position = ImGui::GetWindowPos();
    const ImVec2 fitted(std::clamp(position.x, work_pos.x,
                                  work_pos.x + std::max(0.0f, work_size.x - window_size.x)),
                        std::clamp(position.y, work_pos.y,
                                  work_pos.y + std::max(0.0f, work_size.y - window_size.y)));
    if (position.x != fitted.x || position.y != fitted.y) {
        ImGui::SetWindowPos(fitted);
    }
    const auto content_size = ImGui::GetContentRegionAvail();
    const float width = content_size.x;
    const float height = content_size.y;
#ifdef __ANDROID__
    ImGui::PopStyleVar();
    const auto content_origin = ImGui::GetCursorScreenPos();
    const float title_height = content_origin.y - fitted.y;
    touch_move_area = ImVec4(fitted.x, fitted.y,
                             fitted.x + std::max(0.0f, window_size.x - title_height),
                             content_origin.y);
    touch_resize_area = {};
#endif
    if (!visible || width <= 1.0f || height <= 1.0f) {
        ImGui::End();
        ImGui::GetStyle().FontScaleMain = previous_font_scale;
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();
        return;
    }
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, S(18));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, S(8));
    // Frame height (checkbox, slider, combo) reaches the finger-target minimum on touch screens.
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                        ImVec2(S(12), std::max(S(8), (ui.touch_min - ImGui::GetFontSize()) * .5f)));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(S(12), S(10)));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(.055f, .075f, .12f, 1));
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(.10f, .14f, .21f, 1));
    ImGui::PushStyleColor(ImGuiCol_Text, color(ink));
    const auto shell_origin = ImGui::GetCursorScreenPos();
    ImGui::BeginChild("shell", ImVec2(width, height), 0,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMove | input_flags);
    const auto origin = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddRectFilled(origin, add(origin, width, 3), mint, 2);
    // Touch screens (landscape phones are short): a slimmer header, no side status, and the
    // action row only on the settings page.
    const float top = std::min(S(touch ? 64.0f : 82.0f), height * .25f);
    const bool actions = !touch || ui.page == "settings";
    const float foot = std::min(actions ? std::max(S(44), ui.touch_min) + S(16)
                                        : ui.touch_min + S(6), height * .4f);
    ImGui::SetCursorPos(ImVec2(S(24), touch ? S(12) : S(20)));
    if (auto *logo = brand(renderer)) {
        ImGui::Image(artworkRef(logo), ImVec2(S(42), S(42)));
        ImGui::SameLine();
    }
    ImGui::BeginGroup();
    if (ui.title) {
        ImGui::PushFont(ui.title);
    }
    label(tr("player.raytrophi_player", "RayTrophi Player"));
    if (ui.title) {
        ImGui::PopFont();
    }
#ifdef __ANDROID__
    label(tr("player.game_menu", "GAME MENU"), muted);
#else
    label(width < S(950) ? tr("player.operator_console", "OPERATOR CONSOLE")
                      : tr("player.operator_console_developer_edition",
                           "OPERATOR CONSOLE  /  DEVELOPER EDITION"),
          muted);
#endif
    ImGui::EndGroup();
    // On touch screens the language lives on the Display page only (the header is too short).
    if (width >= S(760) && !touch) {
        ImGui::SetCursorPos(ImVec2(width - S(200), S(25)));
        languagePicker(S(175));
    }
    const bool compact = touch || width < S(650);
    const float nav_width = compact ? std::min(std::max(S(52), ui.touch_min), width * .25f)
                                    : S(190);
    const float pad = std::min(S(14), width * .05f);
    const float body_height = std::max(1.0f, height - top - foot);
    ImGui::SetCursorPos(ImVec2(pad, top));
    ImGui::BeginChild("navigation", ImVec2(nav_width, body_height), 0, input_flags);
    const char *ids[] = {"games", "settings", "camera", "players", "display", "atmosphere", "audio"};
    const char *titles[] = {
        tr("player.game_library", "Game library"), tr("player.game_settings", "Game settings"),
        tr("player.camera_room", "Camera & room"), tr("player.players", "Players"),
        tr("player.display", "Display"), tr("player.atm.title", "Atmosphere"),
        tr("player.room_audio", "Room audio")};
    // Keep the touch targets usable when the navigation child needs to scroll.
    const float row = touch ? ui.touch_min : S(56);
    for (int i = 0; i < static_cast<int>(sizeof(ids) / sizeof(ids[0])); ++i) {
#ifdef __ANDROID__
        if (ids[i] == std::string("camera") || ids[i] == std::string("players")) {
            continue; // camera/perception bridge is not part of the Android build
        }
#endif
        const auto point = ImGui::GetCursorScreenPos();
        const bool chosen = ui.page == ids[i];
        if (ImGui::InvisibleButton(ids[i], ImVec2(nav_width, row),
                                   ImGuiButtonFlags_EnableNav)) {
            ui.page = ids[i];
            ui.next_refresh = 0;
        }
        auto *navigation = ImGui::GetWindowDrawList();
        if (chosen || ImGui::IsItemHovered() || ImGui::IsItemFocused()) {
            navigation->AddRectFilled(point, add(point, nav_width, row),
                                      chosen ? IM_COL32(34, 62, 65, 255) : panel, S(10));
        }
        icon(navigation, add(point, compact ? nav_width * .5f : S(22), row * .5f),
             ids[i], chosen ? mint : muted, S(10));
        if (!compact) {
            navigation->AddText(add(point, S(43), (row - ImGui::GetFontSize()) * .5f),
                                chosen ? mint : muted, titles[i]);
        } else if (ImGui::IsItemHovered() || ImGui::IsItemFocused()) {
            ImGui::SetTooltip("%s", titles[i]);
        }
    }
    if (!compact) {
        ImGui::Spacing();
        ImGui::Separator();
        label(tr("player.quick_check", "QUICK CHECK"), muted);
        const auto camera_state = ui.status["camera"].value("state", "stopped");
        const bool project_ready = !ui.status.value("project", "").empty();
        badge(project_ready ? tr("player.game_loaded", "Game loaded")
                            : tr("player.choose_game", "Choose game"),
              project_ready);
        const bool perception_connected =
            Input::perceptionState().statusJson().value("connected", false);
        const bool tracking_live = camera_state == "tracking" || perception_connected;
        badge(tracking_live ? tr("player.tracking_live", "Tracking live")
                            : tr("player.camera_optional", "Camera optional"),
              tracking_live);
        const bool calibrated = ui.status.value("calibration_ready", false);
        badge(calibrated ? tr("player.floor_saved", "Floor saved")
                         : tr("player.floor_not_set", "Floor not set"),
              calibrated);
    }
    ImGui::EndChild();
    ImGui::SetCursorPos(ImVec2(nav_width + pad * 2, top));
    ImGui::BeginChild("content", ImVec2(width - nav_width - pad * 3, body_height),
                      0, input_flags | ImGuiWindowFlags_HorizontalScrollbar);
    const auto error = ui.error.empty() ? ui.status.value("error", "") : ui.error;
    if (!error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, .68f, .5f, 1));
        wrapped(translatedMessage(error).c_str());
        ImGui::PopStyleColor();
    }
    if (ui.page == "games") {
        games(renderer);
    } else if (ui.page == "settings") {
        gameSettings();
    } else if (ui.page == "camera") {
        camera(renderer);
    } else if (ui.page == "players") {
        players();
    } else if (ui.page == "display") {
        display();
    } else if (ui.page == "atmosphere") {
        atmospherePanel();
    } else {
        audio();
    }
    ImGui::EndChild();
    if (actions) {
        const float right = touch ? ui.touch_min + pad : S(22);
        const float left = std::max(pad, width - right - S(396));
        ImGui::SetCursorPos(ImVec2(left, height - foot + S(4)));
        ImGui::BeginChild("actions", ImVec2(width - left - right, foot - S(4)), 0,
                          input_flags | ImGuiWindowFlags_HorizontalScrollbar);
        ImGui::BeginDisabled(ui.status.value("project", "").empty());
        const ImVec2 button_size(compact ? 46.0f : 72.0f, 44.0f);
        if (ui.page == "settings") {
            const auto settings = ui.status.value("game_settings", json::object());
            ImGui::BeginDisabled(!settings.value("ready", false));
            if (action(trId("player.apply", "Apply"), button_size)) {
                applyGameSettingsDraft(false);
            }
            ImGui::SameLine();
            if (action(trId("player.save", "Save"), button_size)) {
                applyGameSettingsDraft(true);
            }
            ImGui::EndDisabled();
        } else {
            if (action(trId("player.stop", "Stop"), button_size)) {
                call("game.stop");
            }
            ImGui::SameLine();
            if (action(trId("player.reset", "Reset"), button_size)) {
                call("game.reset");
            }
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(ui.game_settings_dirty);
        const char *play = compact ? trId("player.play", "Play")
                                   : trId("player.play_experience", "Play experience");
        if (action(play, ImVec2(compact ? 60.0f : 180.0f, 44.0f), true) && call("game.start")) {
            ui.open = false;
        }
        ImGui::EndDisabled();
        if (ui.game_settings_dirty && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            tooltipText(tr("player.apply_save_or_discard_game_settings_edits_before_playing",
                           "Apply, save or discard Game settings edits before playing."));
        }
        ImGui::EndDisabled();
        ImGui::EndChild();
    }
    if (!presenting_load) {
        const float grip = std::min({touch ? ui.touch_min : S(24), width * .2f, foot});
        const auto corner = add(shell_origin, width, height);
#ifdef __ANDROID__
        ImGui::SetCursorScreenPos(add(corner, -grip, -grip));
        ImGui::InvisibleButton("resize", ImVec2(grip, grip));
        touch_resize_area = ImVec4(corner.x - grip, corner.y - grip, corner.x, corner.y);
        if (ImGui::IsItemActivated()) {
            touch_resize_start = window_size;
        }
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
            const auto delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
            pending_touch_size = {
                std::clamp(touch_resize_start.x + delta.x, minimum.x, work_size.x),
                std::clamp(touch_resize_start.y + delta.y, minimum.y, work_size.y),
            };
        }
#endif
        const float margin = grip * .22f;
        const auto end = add(corner, -margin, -margin);
        auto *draw = ImGui::GetWindowDrawList();
        for (float length : {grip * .2f, grip * .36f, grip * .52f}) {
            draw->AddLine(add(end, -length, 0), add(end, 0, -length), mint, S(2));
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(4);
    ImGui::End();
    ImGui::GetStyle().FontScaleMain = previous_font_scale;
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
}
} // namespace AppRuntime
