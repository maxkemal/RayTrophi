#pragma once

#include "json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Game {

void hudAnchorNormalized(std::string_view anchor, float& x, float& y);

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
    std::string anchor = "top_left"; // 9-point: top/middle/bottom x left/center/right (or "center")
    float offset_x = 16.0f;
    float offset_y = 16.0f;
    float width = 220.0f;
    float height = 36.0f;
    std::string text;
    float font_scale = 1.0f;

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

    nlohmann::json snapshot() const;
    nlohmann::json toAuthoredJson() const;

private:
    std::vector<HudWidget> widgets_;
    std::vector<HudToast> toasts_;
    std::uint64_t revision_ = 1;

    static bool parseWidget(const nlohmann::json &j, HudWidget &out, std::string &error);
    static nlohmann::json serializeWidget(const HudWidget &w);
    static bool evaluateVisibleExpr(std::string_view expr);
};

HudCanvas &hudCanvas();

} // namespace Game
