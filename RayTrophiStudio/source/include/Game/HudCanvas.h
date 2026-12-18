#pragma once

#include "json.hpp"

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct ImDrawList;
struct ImVec2;
union SDL_Event;

namespace Game {

void hudAnchorNormalized(std::string_view anchor, float& x, float& y);
void drawHudText(ImDrawList &draw, const ImVec2 &origin, const ImVec2 &bounds,
                 std::uint32_t color, const std::string &text, float font_scale,
                 std::string_view alignment, bool wrap);
void drawHudCrosshair(ImDrawList &draw, const ImVec2 &center, float width, float height,
                      std::uint32_t color, std::string_view style, float scale = 1.0f);

struct HudColor {
    std::uint8_t r = 255;
    std::uint8_t g = 255;
    std::uint8_t b = 255;
    std::uint8_t a = 255;
};

// Data-driven widget animation (the `anim` block). All of it is optional and engine-generic:
//   on_change: pulse/flash when the bound value (value_var) changes;
//   below:     blink while the bound value is under a threshold (absolute, or ratio of max);
//   enter/exit: fade/slide on visibility edges (visible_expr, parent, menu page).
// Runtime state lives in HudAnimState (per widget), never in the authored widget.
struct HudAnimChange {
    bool enabled = false;
    std::string kind = "pulse"; // pulse | flash
    float scale = 1.25f;        // peak scale (pulse; 1 = no scale change)
    HudColor color{255, 255, 255, 255};
    bool has_color = false;     // pulse tints only when a colour is authored; flash always tints
    bool flash_opacity = false; // scales widget opacity by active flash envelope (0 when idle)
    float duration_s = 0.3f;
};

struct HudAnimBelow {
    bool enabled = false;
    double threshold = 0.0;     // absolute value, or fraction of max when `ratio`
    bool ratio = false;
    float rate_hz = 2.0f;
    HudColor color{255, 64, 64, 255};
    bool has_color = false;     // without a colour the widget's opacity blinks instead
};

struct HudAnimTransition {
    bool enabled = false;
    std::string kind = "fade";  // fade | slide (slide also fades)
    float from_x = 0.0f;        // canvas px offset the widget slides in from / out to
    float from_y = 0.0f;
    float duration_s = 0.25f;
};

struct HudAnim {
    HudAnimChange on_change;
    HudAnimBelow below;
    HudAnimTransition enter;
    HudAnimTransition exit;
    bool any() const { return on_change.enabled || below.enabled || enter.enabled || exit.enabled; }
};

struct HudWidget {
    std::string id;
    // text | panel | progress_bar | interaction_prompt | crosshair | toast | button |
    // icon | icon_counter
    // icon = one project image (optional atlas cell / uv sub-rect, tint).
    // icon_counter = `max` icon slots, the first floor(value) drawn with tint, the rest with
    // empty_tint (or empty_icon): the discrete form of progress_bar (e.g. one icon per round).
    // panel = a backdrop only (fill + border); group children under it with `parent`.
    std::string type = "text";
    bool visible = true;
    // optional boolean expression over bindings: terms "ref", "!ref", "ref <op> number"
    // (op: == != < <= > >=) joined by && and ||, e.g. "entity:player.ammo == 0 && !x".
    std::string visible_expr;
    // optional id of another widget: anchor/offset are then relative to the parent's rect
    // (safe_area is ignored), and the widget is hidden while the parent is hidden.
    std::string parent;
    std::string menu_page;
    bool safe_area = false;
    std::string anchor = "top_left"; // 9-point: top/middle/bottom x left/center/right (or "center")
    float offset_x = 16.0f;
    float offset_y = 16.0f;
    float width = 220.0f;
    float height = 36.0f;
    std::string text;
    std::string crosshair_style = "classic"; // classic | gap | hit
    float font_scale = 1.0f;
    std::string text_align = "left";
    bool text_wrap = false;
    float fade_in_s = 0.0f;
    float fade_out_s = 0.4f;
    float slide_y = 0.0f;
    float entry_scale = 1.0f;

    // Box style (canvas pixels). Text sits inside the padding, aligned by text_valign.
    float padding_x = 10.0f;
    float padding_y = 6.0f;
    float radius = 6.0f;
    float border_width = 1.0f;
    std::string text_valign = "middle"; // top | middle | bottom
    // Game-HUD look without opaque boxes (style.fill / style.accent / style.text_effect):
    // a backdrop can fade to transparent, carry a thin accent bar, and text can float on
    // the scene with a drop shadow or outline instead of a dark plate behind it.
    std::string fill = "solid";          // solid | fade_right | fade_left | fade_up | fade_down
    HudColor fill_end{20, 24, 30, 0};    // fade_* end colour (default: bg_color, alpha 0)
    std::string accent_side;             // "" = none | left | right | top | bottom
    float accent_width = 3.0f;           // canvas px
    HudColor accent_color{255, 255, 255, 255};
    std::string text_effect = "none";    // none | shadow | outline (text widgets default shadow)
    HudColor text_effect_color{0, 0, 0, 170};
    float text_effect_offset = 1.5f;     // canvas px

    HudColor color{255, 255, 255, 255};
    HudColor bg_color{20, 24, 30, 185};
    HudColor border_color{255, 255, 255, 90};
    HudColor fill_color{82, 196, 130, 235};
    HudColor low_fill_color{235, 64, 52, 235};
    HudColor mid_fill_color{245, 200, 56, 235};
    bool has_low_fill_color = false;
    bool has_mid_fill_color = false;
    bool fullscreen = false;

    // Icon / icon_counter (project-relative image path; the engine knows no icon names).
    std::string icon;
    std::string empty_icon;              // optional image for unfilled counter slots
    bool has_uv = false;
    std::array<float, 4> uv{0.0f, 0.0f, 1.0f, 1.0f}; // u0 v0 u1 v1 sub-rect of the image
    bool has_cell = false;               // atlas cell: grid = [cols, rows], cell = [col, row]
    std::array<int, 2> cell{0, 0};
    std::array<int, 2> grid{1, 1};
    bool has_empty_cell = false;
    std::array<int, 2> empty_cell{0, 0}; // default: same cell as `cell`
    HudColor tint{255, 255, 255, 255};
    HudColor empty_tint{255, 255, 255, 70};
    bool has_empty_tint = false;
    bool keep_aspect = true;
    // icon_counter layout
    float spacing = 4.0f;
    std::string direction = "right";     // right | left | up | down
    int wrap = 0;                        // slots per row/column before wrapping (0 = never)
    float slot_w = 0.0f;                 // 0 = min(width, height)
    float slot_h = 0.0f;

    HudAnim anim;

    // ProgressBar / icon_counter / animation binding
    std::string value_var;
    std::string max_var;
    double max_value = 100.0;

    // Button binding
    std::string event_type = "interaction.use";
    std::string event_target;

    // Reusable per-frame text formatting scratch (avoids steady-state heap allocs).
    mutable std::string formatted_cache;
};

// One drawing path for the runtime HUD and the Studio HUD editor preview, so the editor
// cannot show a box the game does not draw. scale multiplies sizes (editor zoom).
struct HudWidgetDraw {
    float scale = 1.0f;
    float opacity = 1.0f;
    const std::string *text = nullptr; // resolved text; null = none
    float fraction = 0.0f;             // progress_bar fill 0..1
    bool highlighted = false;          // button hover/focus
    int slots = 0;                     // icon_counter: slot count (<= kHudMaxCounterSlots)
    int filled = 0;                    // icon_counter: filled slot count
    HudColor flash{255, 255, 255, 255}; // animation colour; mixed into every colour by flash_mix
    float flash_mix = 0.0f;
};
constexpr int kHudMaxCounterSlots = 64;
void drawHudWidget(ImDrawList &draw, const HudWidget &widget, const ImVec2 &p0,
                   const ImVec2 &p1, const HudWidgetDraw &options);

// Result of evaluating a widget's animation for one frame.
struct HudAnimPose {
    bool draw = true;       // false: skip the widget (invisible, exit finished or held hidden)
    float opacity = 1.0f;
    float scale = 1.0f;
    float dx = 0.0f;        // canvas px
    float dy = 0.0f;
    HudColor flash{255, 255, 255, 255};
    float flash_mix = 0.0f;
};

// Per-widget runtime animation state (previous value, visibility edge, manual triggers).
// Owned by the HUD runtime (HudCanvas) or by the editor preview; reset on playtest stop.
class HudAnimState {
public:
    void reset() { *this = HudAnimState(); }
    // kind: pulse | flash | blink | enter | exit. duration_s <= 0 uses the authored block
    // (or the kind's default). Starts at the next evaluate(). A manual "exit" keeps the
    // widget hidden until a manual "enter" or the next visibility edge.
    static bool validKind(std::string_view kind);
    void trigger(std::string_view kind, double duration_s);
    HudAnimPose evaluate(const HudWidget &widget, double now_s, bool visible, bool has_value,
                         double value, double max_value);
    bool active() const { return !active_.empty() || held_hidden_; }
    nlohmann::json describe() const;

private:
    bool initialised_ = false;
    bool prev_visible_ = false;
    bool has_prev_value_ = false;
    double prev_value_ = 0.0;
    double change_start_ = -1.0;
    double enter_start_ = -1.0;
    double exit_start_ = -1.0;
    double manual_start_ = -1.0;
    double manual_duration_ = 0.0;
    double enter_duration_override_ = 0.0;
    double exit_duration_override_ = 0.0;
    std::string manual_kind_;
    bool held_hidden_ = false;
    bool manual_exit_ = false;
    std::vector<std::string> active_;
};

// Shared colour/anim JSON helpers (also used by the editor and the anim parser).
bool parseHudColor(const nlohmann::json &j, HudColor &out);
nlohmann::json hudColorToJson(const HudColor &c);
bool parseHudAnim(const nlohmann::json &j, HudAnim &out, const std::string &widget_id,
                  std::string &error);
nlohmann::json hudAnimToJson(const HudAnim &anim);
HudColor resolveProgressBarFill(const HudWidget &w, float fraction);
void drawHudVignette(ImDrawList &draw, const ImVec2 &p0, const ImVec2 &p1,
                     std::uint32_t edge, std::uint32_t center);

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

    // Starts a manual animation on a widget (rule action / IPC hud.animate). kind: pulse |
    // flash | blink | enter | exit. Runtime state only; never changes the authored HUD.
    bool animate(std::string_view widget_id, std::string_view kind, double duration_s,
                 std::string &error);
    void resetAnimations();

    void pushToast(const std::string &text, double duration_s = 3.0);
    void clearToasts();
    void tick(double dt);
    void draw() const;
    void draw(const ImVec2 &origin, const ImVec2 &display) const;

    // Parses one authored widget (same validation as setWidget; parent existence is not
    // checked here). Used by the editor to draw a draft through drawHudWidget.
    static bool parseWidgetJson(const nlohmann::json &j, HudWidget &out, std::string &error) {
        return parseWidget(j, out, error);
    }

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
    bool hasMenuPages() const { return has_main_ || has_pause_ || has_settings_ || has_lost_; }
    bool openMenuPage(std::string_view page);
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
    bool has_lost_ = false;
    std::size_t menu_focus_ = 0;
    mutable std::vector<MenuButton> menu_buttons_;
    mutable std::array<float, 2> display_size_{};
    mutable std::mutex anim_mutex_;
    mutable std::unordered_map<std::string, HudAnimState> anim_states_;

    void updateMenuPages();
    bool widgetVisible(const HudWidget &widget, std::string_view page,
                       const HudWidget *override = nullptr) const;
    const HudWidget *findWidget(std::string_view id, const HudWidget *override) const;
    std::array<float, 4> widgetRect(const HudWidget &widget, float width, float height,
                                    const std::array<float, 4> &safe,
                                    const HudWidget *override = nullptr, int depth = 0) const;
    static bool validateParents(const std::vector<HudWidget> &widgets, std::string &error);
    static bool parseWidget(const nlohmann::json &j, HudWidget &out, std::string &error);
    static nlohmann::json serializeWidget(const HudWidget &w);
    static bool evaluateVisibleExpr(std::string_view expr);
};

HudCanvas &hudCanvas();

} // namespace Game
