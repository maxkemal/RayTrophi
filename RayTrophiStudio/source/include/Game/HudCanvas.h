#pragma once

#include "json.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct ImDrawList;
struct ImVec2;
union SDL_Event;

namespace Game {

void hudAnchorNormalized(std::string_view anchor, float& x, float& y);
void drawHudText(ImDrawList &draw, const ImVec2 &origin, const ImVec2 &bounds,
                 std::uint32_t color, const std::string &text, float font_scale,
                 std::string_view alignment, bool wrap);

struct HudColor {
    std::uint8_t r = 255;
    std::uint8_t g = 255;
    std::uint8_t b = 255;
    std::uint8_t a = 255;
};

struct HudWidget {
    std::string id;
    std::string type = "text"; // text | progress_bar | interaction_prompt | crosshair | toast | button
    bool visible = true;
    std::string visible_expr;  // optional: "var" | "!var" | "scope:var" | "!scope:var"
    std::string menu_page;
    bool safe_area = false;
    std::string anchor = "top_left"; // 9-point: top/middle/bottom x left/center/right (or "center")
    float offset_x = 16.0f;
    float offset_y = 16.0f;
    float width = 220.0f;
    float height = 36.0f;
    std::string text;
    float font_scale = 1.0f;
    std::string text_align = "left";
    bool text_wrap = false;
    float fade_in_s = 0.0f;
    float fade_out_s = 0.4f;
    float slide_y = 0.0f;
    float entry_scale = 1.0f;

    HudColor color{255, 255, 255, 255};
    HudColor bg_color{20, 24, 30, 185};
    HudColor border_color{255, 255, 255, 90};
    HudColor fill_color{82, 196, 130, 235};

    // ProgressBar binding
    std::string value_var;
    std::string max_var;
    double max_value = 100.0;

    // Button binding
    std::string event_type = "interaction.use";
    std::string event_target;

    // Reusable per-frame text formatting scratch (avoids steady-state heap allocs).
    mutable std::string formatted_cache;
};

struct HudToast {
    std::string text;
    double remaining_s = 3.0;
    double duration_s = 3.0;
};

class HudCanvas {
public:
    bool configureFromJson(const nlohmann::json &spec, std::string &error);
    bool setWidget(const nlohmann::json &widget_json, std::string &error);
    bool removeWidget(std::string_view id);
    void clear();
    bool empty() const { return widgets_.empty() && toasts_.empty(); }

    void pushToast(const std::string &text, double duration_s = 3.0);
    void clearToasts();
    void tick(double dt);
    void draw() const;
    void draw(const ImVec2 &origin, const ImVec2 &display) const;

    nlohmann::json snapshot() const;
    bool preview(float width, float height, const nlohmann::json *draft,
                 nlohmann::json &output, std::string &error, float message_time_s = -1.0f,
                 const std::array<float, 4> &safe_insets = {},
                 std::string_view menu_page = {}) const;
    nlohmann::json toAuthoredJson() const;
    static nlohmann::json playerMenuTemplate();
    static std::array<float, 4> safeRect(float width, float height,
                                        const std::array<float, 4> &insets);
    bool menuAction(std::string_view action, std::string &error);
    bool routeMenuInput(const SDL_Event &event, bool blocked);
    bool menuBlocksGameplay() const { return !menu_page_.empty(); }
    std::uint64_t revision() const { return revision_; }
    void resetMenu();
    // Closes a menu after a cross-scene operation without reopening its main page.
    void closeMenu();

private:
    struct MenuButton {
        std::array<float, 4> bounds{};
        std::string action;
    };
    std::vector<HudWidget> widgets_;
    std::vector<HudToast> toasts_;
    std::uint64_t revision_ = 1;
    std::string menu_page_;
    std::string settings_origin_;
    bool show_gameplay_hud_ = true;
    bool has_main_ = false;
    bool has_pause_ = false;
    bool has_settings_ = false;
    std::size_t menu_focus_ = 0;
    mutable std::vector<MenuButton> menu_buttons_;
    mutable std::array<float, 2> display_size_{};

    void updateMenuPages();
    bool widgetVisible(const HudWidget &widget, std::string_view page) const;
    static bool parseWidget(const nlohmann::json &j, HudWidget &out, std::string &error);
    static nlohmann::json serializeWidget(const HudWidget &w);
    static bool evaluateVisibleExpr(std::string_view expr);
};

HudCanvas &hudCanvas();

} // namespace Game
