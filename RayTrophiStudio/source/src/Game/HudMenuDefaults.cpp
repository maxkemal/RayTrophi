#include "Game/HudMenuDefaults.h"

#include "Game/GameEvents.h"
#include "Game/GameHostRequests.h"
#include "Game/GameStateMachine.h"
#include "Game/HudCanvas.h"

namespace Game {

namespace {

nlohmann::json rgba(int r, int g, int b, int a) {
    return nlohmann::json::array({r, g, b, a});
}

nlohmann::json makeCardPanel(const char *id, const char *page, float w, float h) {
    return nlohmann::json{
        {"id", id},
        {"type", "panel"},
        {"menu_page", page},
        {"safe_area", true},
        {"anchor", "center"},
        {"offset", {0.0f, 0.0f}},
        {"size", {w, h}},
        {"bg_color", rgba(15, 21, 34, 232)},
        {"border_color", rgba(91, 226, 189, 110)},
        {"style",
         {{"radius", 14.0f},
          {"border_width", 1.5f},
          {"accent",
           {{"side", "top"},
            {"width", 3.0f},
            {"color", rgba(91, 226, 189, 235)}}}}},
    };
}

nlohmann::json makeHeaderText(const char *id, const char *page, const char *parent,
                              const char *text, float y) {
    return nlohmann::json{
        {"id", id},
        {"type", "text"},
        {"menu_page", page},
        {"parent", parent},
        {"anchor", "top_center"},
        {"offset", {0.0f, y}},
        {"size", {280.0f, 36.0f}},
        {"text", text},
        {"text_align", "center"},
        {"font_scale", 1.35f},
        {"color", rgba(235, 242, 252, 255)},
        {"style", {{"text_effect", {{"mode", "shadow"}}}}},
    };
}

nlohmann::json makeMenuButton(const char *id, const char *page, const char *parent,
                              const char *text, float y, const char *action,
                              bool primary = false, bool danger = false) {
    nlohmann::json bg = primary ? rgba(36, 98, 92, 235)
                                : (danger ? rgba(92, 34, 44, 215) : rgba(28, 38, 56, 220));
    nlohmann::json border = primary ? rgba(91, 226, 189, 220)
                                    : (danger ? rgba(235, 110, 120, 175) : rgba(78, 96, 128, 150));
    return nlohmann::json{
        {"id", id},
        {"type", "button"},
        {"menu_page", page},
        {"parent", parent},
        {"anchor", "top_center"},
        {"offset", {0.0f, y}},
        {"size", {272.0f, 42.0f}},
        {"text", text},
        {"text_align", "center"},
        {"font_scale", 1.05f},
        {"style", {{"radius", 10.0f}, {"border_width", 1.25f}}},
        {"color", rgba(238, 244, 252, 255)},
        {"bg_color", std::move(bg)},
        {"border_color", std::move(border)},
        {"event_type", "hud.menu"},
        {"event_target", action},
    };
}

} // namespace

nlohmann::json buildDefaultPlayerMenuTemplate() {
    using json = nlohmann::json;
    auto widgets = json::array();

    // 1. Main / Stopped menu page
    widgets.push_back(makeCardPanel("menu_main_card", "main", 340.0f, 376.0f));
    widgets.push_back(makeHeaderText("menu_main_title", "main", "menu_main_card",
                                     "Main Menu", 24.0f));
    widgets.push_back(makeMenuButton("menu_start", "main", "menu_main_card",
                                     "Play", 78.0f, "start", true));
    widgets.push_back(makeMenuButton("menu_continue", "main", "menu_main_card",
                                     "Continue", 130.0f, "continue"));
    widgets.push_back(makeMenuButton("menu_main_select", "main", "menu_main_card",
                                     "Select Scene", 182.0f, "select_game"));
    widgets.push_back(makeMenuButton("menu_main_settings", "main", "menu_main_card",
                                     "Settings", 234.0f, "settings"));
    widgets.push_back(makeMenuButton("menu_main_quit", "main", "menu_main_card",
                                     "Exit", 296.0f, "quit", false, true));

    // 2. Pause menu page (Esc / Start)
    widgets.push_back(makeCardPanel("menu_pause_card", "pause", 340.0f, 428.0f));
    widgets.push_back(makeHeaderText("menu_pause_title", "pause", "menu_pause_card",
                                     "Paused", 24.0f));
    widgets.push_back(makeMenuButton("menu_resume", "pause", "menu_pause_card",
                                     "Resume", 76.0f, "resume", true));
    widgets.push_back(makeMenuButton("menu_restart", "pause", "menu_pause_card",
                                     "Restart Game", 128.0f, "restart"));
    widgets.push_back(makeMenuButton("menu_stop", "pause", "menu_pause_card",
                                     "Stop Game", 180.0f, "stop"));
    widgets.push_back(makeMenuButton("menu_pause_select", "pause", "menu_pause_card",
                                     "Select Scene", 232.0f, "select_game"));
    widgets.push_back(makeMenuButton("menu_pause_settings", "pause", "menu_pause_card",
                                     "Settings", 284.0f, "settings"));
    widgets.push_back(makeMenuButton("menu_pause_quit", "pause", "menu_pause_card",
                                     "Exit", 346.0f, "quit", false, true));

    // 3. Settings page
    widgets.push_back(makeCardPanel("menu_settings_card", "settings", 340.0f, 324.0f));
    widgets.push_back(makeHeaderText("menu_settings_title", "settings", "menu_settings_card",
                                     "Settings", 24.0f));
    widgets.push_back(makeMenuButton("menu_settings_display", "settings", "menu_settings_card",
                                     "Display & Graphics", 78.0f, "open_display", true));
    widgets.push_back(makeMenuButton("menu_settings_atmosphere", "settings", "menu_settings_card",
                                     "Atmosphere", 130.0f, "open_atmosphere"));
    widgets.push_back(makeMenuButton("menu_toggle_hud", "settings", "menu_settings_card",
                                     "Toggle Gameplay HUD", 182.0f, "toggle_hud"));
    widgets.push_back(makeMenuButton("menu_back", "settings", "menu_settings_card",
                                     "Back", 246.0f, "back"));

    // 4. Death / Lost menu page (editable by author in Studio HUD Editor)
    auto lostCard = makeCardPanel("menu_lost_card", "lost", 340.0f, 332.0f);
    lostCard["border_color"] = rgba(235, 110, 120, 165);
    lostCard["style"]["accent"]["color"] = rgba(235, 96, 108, 235);
    widgets.push_back(std::move(lostCard));
    widgets.push_back(makeHeaderText("menu_lost_title", "lost", "menu_lost_card",
                                     "You Died", 24.0f));
    widgets.push_back(makeMenuButton("menu_lost_checkpoint", "lost", "menu_lost_card",
                                     "Last Checkpoint", 78.0f, "respawn_checkpoint", true));
    widgets.push_back(makeMenuButton("menu_lost_restart", "lost", "menu_lost_card",
                                     "Restart Level", 130.0f, "restart"));
    widgets.push_back(makeMenuButton("menu_lost_stop", "lost", "menu_lost_card",
                                     "Main Menu", 182.0f, "stop"));
    widgets.push_back(makeMenuButton("menu_lost_quit", "lost", "menu_lost_card",
                                     "Exit", 244.0f, "quit", false, true));

#ifdef __ANDROID__
    // 5. Gameplay HUD corner pause button (touch devices only; PC uses Esc)
    widgets.push_back(json{
        {"id", "menu_pause"},
        {"type", "button"},
        {"text", "Pause"},
        {"safe_area", true},
        {"anchor", "top_right"},
        {"offset", {12.0f, 12.0f}},
        {"size", {96.0f, 36.0f}},
        {"text_align", "center"},
        {"style", {{"radius", 8.0f}}},
        {"bg_color", rgba(15, 21, 34, 170)},
        {"border_color", rgba(91, 226, 189, 100)},
        {"color", rgba(235, 242, 252, 240)},
        {"event_type", "hud.menu"},
        {"event_target", "pause"},
    });
#endif

    return widgets;
}

bool executeHudMenuRuntimeAction(std::string_view action, std::string &error) {
    (void)error;
    if (action == "respawn_checkpoint") {
        requestRuntimeCheckpointRespawn();
        Event event;
        event.type = "hud.respawned_checkpoint";
        event.target = "respawn_checkpoint";
        postEvent(std::move(event));
        return true;
    }
    if (action == "restart") {
        requestRuntimeSoftRestart();
        Event event;
        event.type = "hud.restarted";
        event.target = "restart";
        postEvent(std::move(event));
        return true;
    }
    if (action == "stop") {
        setRuntimeStopped(true);
        Event event;
        event.type = "hud.stopped";
        event.target = "stop";
        postEvent(std::move(event));
        return true;
    }
    if (action == "select_game") {
        postHostRequest({"operator", "games"});
        return true;
    }
    if (action == "open_display") {
        postHostRequest({"operator", "display"});
        return true;
    }
    if (action == "open_atmosphere") {
        postHostRequest({"operator", "atmosphere"});
        return true;
    }
    if (action == "quit") {
        postHostRequest({"quit", ""});
        return true;
    }
    return false;
}

void syncHudMenuRuntimeState(std::string_view new_page, std::string_view action) {
    if (action == "start" || action == "resume" || action == "restart" ||
        action == "respawn_checkpoint") {
        setRuntimePaused(false);
        return;
    }
    if (action == "stop") {
        setRuntimeStopped(true);
        return;
    }
    if (new_page == "pause" || new_page == "lost") {
        setRuntimePaused(true);
    } else if (new_page.empty()) {
        setRuntimePaused(false);
    }
}

void ensureDefaultPlayerMenu(HudCanvas &canvas) {
    if (canvas.hasMenuPages()) {
        return;
    }
    const auto widgets = buildDefaultPlayerMenuTemplate();
    std::string ignored;
    for (const auto &widget : widgets) {
        (void)canvas.setWidget(widget, ignored);
    }
    // Keep gameplay immediately active on launch; Esc / Start opens Pause.
    canvas.closeMenu();
}

} // namespace Game
