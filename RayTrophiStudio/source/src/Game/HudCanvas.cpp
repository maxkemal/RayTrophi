#include "Game/HudCanvas.h"
#include "Core/PlayerThirdPersonController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameFlow.h"
#include "Game/GameRuntime.h"
#include "Game/HudDeviceInsets.h"
#include "imgui.h"
#include <SDL.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace Game {
namespace {

constexpr size_t kMaxHudWidgets = 128;
constexpr size_t kMaxActiveToasts = 8;

bool isMenuPage(std::string_view page) {
    return page == "main" || page == "pause" || page == "settings";
}

bool isMenuAction(std::string_view action) {
    return action == "start" || action == "resume" || action == "pause" ||
           action == "continue" || action == "settings" || action == "back" ||
           action == "toggle_hud";
}

bool isValidWidgetType(std::string_view t) {
    return t == "text" || t == "progress_bar" || t == "interaction_prompt" || t == "crosshair" ||
           t == "toast" || t == "button";
}

bool isValidAnchor(std::string_view a) {
    return a == "top_left" || a == "top_center" || a == "top_right" || a == "middle_left" ||
           a == "center" || a == "middle_center" || a == "middle_right" || a == "bottom_left" ||
           a == "bottom_center" || a == "bottom_right";
}

} // namespace

void hudAnchorNormalized(std::string_view anchor, float& ax, float& ay) {
    ax = 0.0f;
    ay = 0.0f;
    if (anchor == "top_center" || anchor == "center" || anchor == "middle_center" ||
        anchor == "bottom_center") {
        ax = 0.5f;
    } else if (anchor == "top_right" || anchor == "middle_right" || anchor == "bottom_right") {
        ax = 1.0f;
    }
    if (anchor == "middle_left" || anchor == "center" || anchor == "middle_center" ||
        anchor == "middle_right") {
        ay = 0.5f;
    } else if (anchor == "bottom_left" || anchor == "bottom_center" || anchor == "bottom_right") {
        ay = 1.0f;
    }
}

namespace {

bool parseColor(const nlohmann::json &j, HudColor &out) {
    if (!j.is_array() || (j.size() != 3 && j.size() != 4)) {
        return false;
    }
    double vals[4] = {255.0, 255.0, 255.0, 255.0};
    bool normalized = true;
    for (size_t i = 0; i < j.size(); ++i) {
        if (!j[i].is_number()) {
            return false;
        }
        vals[i] = j[i].get<double>();
        if (!std::isfinite(vals[i]) || vals[i] < 0.0) {
            return false;
        }
        if (vals[i] > 1.0) {
            normalized = false;
        }
    }
    const double scale = normalized ? 255.0 : 1.0;
    out.r = static_cast<std::uint8_t>(std::clamp(std::lround(vals[0] * scale), 0L, 255L));
    out.g = static_cast<std::uint8_t>(std::clamp(std::lround(vals[1] * scale), 0L, 255L));
    out.b = static_cast<std::uint8_t>(std::clamp(std::lround(vals[2] * scale), 0L, 255L));
    out.a = j.size() == 4
        ? static_cast<std::uint8_t>(std::clamp(std::lround(vals[3] * scale), 0L, 255L))
        : 255;
    return true;
}

nlohmann::json colorToJson(const HudColor &c) {
    nlohmann::json arr = nlohmann::json::array();
    arr.push_back(c.r);
    arr.push_back(c.g);
    arr.push_back(c.b);
    arr.push_back(c.a);
    return arr;
}

ImU32 toImU32(const HudColor &c, float alpha_mul = 1.0f) {
    const int a = std::clamp(static_cast<int>(std::lround(c.a * alpha_mul)), 0, 255);
    return IM_COL32(c.r, c.g, c.b, a);
}

// Scales emitted draw-list vertices around a pivot so scaled HUD text stays atlas-cache-friendly
// (avoids ImGui 1.92 dynamic font atlas rebuilds and synchronous vkQueueWaitIdle stalls).
void scaleDrawListVertices(ImDrawList *dl, int vtx_begin, ImVec2 pivot, float scale) {
    if (!dl || std::fabs(scale - 1.0f) <= 0.001f) {
        return;
    }
    const int vtx_end = dl->VtxBuffer.Size;
    for (int i = vtx_begin; i < vtx_end; ++i) {
        ImVec2 &p = dl->VtxBuffer[i].pos;
        p.x = pivot.x + (p.x - pivot.x) * scale;
        p.y = pivot.y + (p.y - pivot.y) * scale;
    }
}

void drawScaledText(ImDrawList *dl, ImFont *font, ImVec2 pos, ImU32 color, const std::string &text,
                    float scale, float wrap_width = 0.0f) {
    if (!dl || text.empty()) {
        return;
    }
    const float base_size = ImGui::GetFontSize();
    const int vtx_begin = dl->VtxBuffer.Size;
    dl->AddText(font, base_size, pos, color, text.c_str(), text.c_str() + text.size(), wrap_width);
    scaleDrawListVertices(dl, vtx_begin, pos, scale);
}

std::optional<BlackboardValue> lookupVar(std::string_view ref) {
    const size_t split = ref.rfind(':');
    if (split != std::string_view::npos) {
        return blackboard().get(ref.substr(0, split), ref.substr(split + 1));
    }
    auto val = blackboard().get("scene", ref);
    if (!val) {
        val = blackboard().get("persistent", ref);
    }
    return val;
}

std::array<float, 4> widgetRect(const HudWidget &w, float width, float height,
                                const std::array<float, 4> &safe) {
    float ax = 0.0f;
    float ay = 0.0f;
    hudAnchorNormalized(w.anchor, ax, ay);
    if (!w.safe_area) {
        return {(width - w.width) * ax + w.offset_x,
                (height - w.height) * ay + w.offset_y, w.width, w.height};
    }
    const float w_fit = (std::min)(w.width, safe[2]);
    const float h_fit = (std::min)(w.height, safe[3]);
    return {safe[0] + std::clamp((safe[2] - w_fit) * ax + w.offset_x, 0.0f, safe[2] - w_fit),
            safe[1] + std::clamp((safe[3] - h_fit) * ay + w.offset_y, 0.0f, safe[3] - h_fit),
            w_fit, h_fit};
}

float progressFraction(const HudWidget &w) {
    double current = 0.0;
    if (!w.value_var.empty()) {
        if (const auto value = lookupVar(w.value_var)) {
            (void)Blackboard::asDouble(*value, current);
        }
    }
    double maximum = w.max_value;
    if (!w.max_var.empty()) {
        if (const auto value = lookupVar(w.max_var)) {
            double parsed = 0.0;
            if (Blackboard::asDouble(*value, parsed) && parsed > 1e-6) {
                maximum = parsed;
            }
        }
    }
    return static_cast<float>(std::clamp(current / (std::max)(maximum, 1e-6), 0.0, 1.0));
}

void resolveText(const HudWidget &w, std::string &output) {
    if (w.type == "interaction_prompt" && w.text.empty()) {
        output = "[E] Interact";
    } else {
        blackboard().formatTemplate(w.text, output);
    }
}

struct MessagePose {
    float opacity;
    float slide;
    float scale;
};

MessagePose messagePose(const HudWidget &widget, double elapsed, double duration) {
    const double transition = static_cast<double>(widget.fade_in_s) + widget.fade_out_s;
    const double fit = widget.fade_in_s > 0.0f && transition > duration
        ? duration / transition
        : 1.0;
    const double enter = widget.fade_in_s * fit;
    const double exit = widget.fade_out_s * fit;
    const float in = enter > 0.0 ? static_cast<float>(std::clamp(elapsed / enter, 0.0, 1.0))
                                 : 1.0f;
    const float out = exit > 0.0
        ? static_cast<float>(std::clamp((duration - elapsed) / exit, 0.0, 1.0))
        : 1.0f;
    const float lead = (1.0f - in) * (1.0f - in);
    return {in * out, widget.slide_y * (lead - (1.0f - out)),
            1.0f + (widget.entry_scale - 1.0f) * lead};
}

} // namespace

void drawHudText(ImDrawList &draw, const ImVec2 &origin, const ImVec2 &bounds,
                 std::uint32_t color, const std::string &text, float font_scale,
                 std::string_view alignment, bool wrap) {
    ImFont *font = ImGui::GetFont();
    const float available = (std::max)(0.0f, bounds.x - origin.x);
    if (available <= 0.0f || text.empty() || font_scale <= 0.0f) {
        return;
    }
    const float wrap_width = wrap ? available / font_scale : 0.0f;
    ImVec2 pos = origin;
    if (alignment != "left") {
        const float width = font->CalcTextSizeA(ImGui::GetFontSize(), FLT_MAX, wrap_width,
                                                text.c_str()).x * font_scale;
        const float space = (std::max)(0.0f, available - width);
        pos.x += alignment == "center" ? space * 0.5f : space;
    }
    drawScaledText(&draw, font, pos, color, text, font_scale, wrap_width);
}

bool HudCanvas::parseWidget(const nlohmann::json &j, HudWidget &out, std::string &error) {
    if (!j.is_object()) {
        error = "hud_widget_must_be_object";
        return false;
    }
    if (!j.contains("id") || !j["id"].is_string() || j["id"].get<std::string>().empty()) {
        error = "hud_widget_requires_id";
        return false;
    }
    HudWidget w;
    w.id = j["id"].get<std::string>();
    for (const char *key : {"type", "anchor", "visible_expr", "menu_page"}) {
        const auto field = j.find(key);
        if (field != j.end() && !field->is_string()) {
            error = std::string("invalid_hud_") + key + ": " + w.id;
            return false;
        }
    }
    if (j.contains("visible") && !j["visible"].is_boolean()) {
        error = "invalid_hud_visible: " + w.id;
        return false;
    }
    w.type = j.value("type", std::string("text"));
    if (!isValidWidgetType(w.type)) {
        error = "invalid_hud_widget_type: " + w.type;
        return false;
    }
    w.visible = j.value("visible", true);
    w.visible_expr = j.value("visible_expr", std::string());
    w.menu_page = j.value("menu_page", std::string());
    if (!w.menu_page.empty() && !isMenuPage(w.menu_page)) {
        error = "invalid_hud_menu_page: " + w.id;
        return false;
    }
    if (j.contains("safe_area") && !j["safe_area"].is_boolean()) {
        error = "invalid_hud_safe_area: " + w.id;
        return false;
    }
    w.safe_area = j.value("safe_area", false);
    w.anchor = j.value("anchor", std::string("top_left"));
    if (!isValidAnchor(w.anchor)) {
        error = "invalid_hud_anchor: " + w.anchor;
        return false;
    }
    if (j.contains("offset")) {
        const auto &o = j["offset"];
        if (!o.is_array() || o.size() != 2 || !o[0].is_number() || !o[1].is_number()) {
            error = "invalid_hud_offset: " + w.id;
            return false;
        }
        w.offset_x = o[0].get<float>();
        w.offset_y = o[1].get<float>();
        if (!std::isfinite(w.offset_x) || !std::isfinite(w.offset_y)) {
            error = "invalid_hud_offset: " + w.id;
            return false;
        }
    }
    if (j.contains("size")) {
        const auto &s = j["size"];
        if (!s.is_array() || s.size() != 2 || !s[0].is_number() || !s[1].is_number() ||
            s[0].get<float>() <= 0.0f || s[1].get<float>() <= 0.0f) {
            error = "invalid_hud_size: " + w.id;
            return false;
        }
        w.width = s[0].get<float>();
        w.height = s[1].get<float>();
        if (!std::isfinite(w.width) || !std::isfinite(w.height)) {
            error = "invalid_hud_size: " + w.id;
            return false;
        }
    }
    if (j.contains("text")) {
        if (!j["text"].is_string()) {
            error = "invalid_hud_text: " + w.id;
            return false;
        }
        w.text = j["text"].get<std::string>();
    }
    if (j.contains("font_scale")) {
        if (!j["font_scale"].is_number() || !std::isfinite(j["font_scale"].get<float>()) ||
            j["font_scale"].get<float>() < 0.25f ||
            j["font_scale"].get<float>() > 6.0f) {
            error = "invalid_hud_font_scale: " + w.id;
            return false;
        }
        w.font_scale = j["font_scale"].get<float>();
    }
    if (j.contains("text_align")) {
        const auto &alignment = j["text_align"];
        if (!alignment.is_string() ||
            (alignment != "left" && alignment != "center" && alignment != "right")) {
            error = "invalid_hud_text_align: " + w.id;
            return false;
        }
        w.text_align = alignment.get<std::string>();
    }
    if (j.contains("text_wrap")) {
        if (!j["text_wrap"].is_boolean()) {
            error = "invalid_hud_text_wrap: " + w.id;
            return false;
        }
        w.text_wrap = j["text_wrap"].get<bool>();
    }
    if (j.contains("color") && !parseColor(j["color"], w.color)) {
        error = "invalid_hud_color: " + w.id;
        return false;
    }
    if (j.contains("bg_color") && !parseColor(j["bg_color"], w.bg_color)) {
        error = "invalid_hud_bg_color: " + w.id;
        return false;
    }
    if (j.contains("border_color") && !parseColor(j["border_color"], w.border_color)) {
        error = "invalid_hud_border_color: " + w.id;
        return false;
    }
    if (j.contains("fill_color") && !parseColor(j["fill_color"], w.fill_color)) {
        error = "invalid_hud_fill_color: " + w.id;
        return false;
    }
    if (j.contains("value_var") && j["value_var"].is_string()) {
        w.value_var = j["value_var"].get<std::string>();
    }
    if (j.contains("max_var") && j["max_var"].is_string()) {
        w.max_var = j["max_var"].get<std::string>();
    }
    if (j.contains("max_value")) {
        if (!j["max_value"].is_number() || !std::isfinite(j["max_value"].get<double>()) ||
            j["max_value"].get<double>() <= 0.0) {
            error = "invalid_hud_max_value: " + w.id;
            return false;
        }
        w.max_value = j["max_value"].get<double>();
    }
    if (j.contains("event_type") && j["event_type"].is_string()) {
        w.event_type = j["event_type"].get<std::string>();
    }
    if (j.contains("event_target") && j["event_target"].is_string()) {
        w.event_target = j["event_target"].get<std::string>();
    }
    if (w.type == "button" &&
        ((w.event_type == "hud.menu" && !isMenuAction(w.event_target)) ||
         (!w.menu_page.empty() && w.event_type != "hud.menu"))) {
        error = "invalid_hud_menu_button_action: " + w.id;
        return false;
    }
    if (const auto message = j.find("message"); message != j.end()) {
        if (w.type != "toast" || !message->is_object()) {
            error = "invalid_hud_message: " + w.id;
            return false;
        }
        const auto read = [&](const char *key, float minimum, float maximum, float &value) {
            const auto found = message->find(key);
            if (found == message->end()) {
                return true;
            }
            if (found->is_number()) {
                const float next = found->get<float>();
                if (std::isfinite(next) && next >= minimum && next <= maximum) {
                    value = next;
                    return true;
                }
            }
            error = std::string("invalid_hud_message_") + key + ": " + w.id;
            return false;
        };
        if (!read("fade_in_s", 0.0f, 10.0f, w.fade_in_s) ||
            !read("fade_out_s", 0.0f, 10.0f, w.fade_out_s) ||
            !read("slide_y", -1024.0f, 1024.0f, w.slide_y) ||
            !read("entry_scale", 0.1f, 3.0f, w.entry_scale)) {
            return false;
        }
    }
    out = std::move(w);
    return true;
}

nlohmann::json HudCanvas::serializeWidget(const HudWidget &w) {
    nlohmann::json j = nlohmann::json::object();
    j["id"] = w.id;
    j["type"] = w.type;
    j["visible"] = w.visible;
    if (!w.visible_expr.empty()) {
        j["visible_expr"] = w.visible_expr;
    }
    if (!w.menu_page.empty()) {
        j["menu_page"] = w.menu_page;
    }
    if (w.safe_area) {
        j["safe_area"] = true;
    }
    j["anchor"] = w.anchor;
    nlohmann::json off = nlohmann::json::array();
    off.push_back(w.offset_x);
    off.push_back(w.offset_y);
    j["offset"] = std::move(off);
    nlohmann::json sz = nlohmann::json::array();
    sz.push_back(w.width);
    sz.push_back(w.height);
    j["size"] = std::move(sz);
    if (!w.text.empty()) {
        j["text"] = w.text;
    }
    j["font_scale"] = w.font_scale;
    if (w.text_align != "left") {
        j["text_align"] = w.text_align;
    }
    if (w.text_wrap) {
        j["text_wrap"] = true;
    }
    j["color"] = colorToJson(w.color);
    j["bg_color"] = colorToJson(w.bg_color);
    j["border_color"] = colorToJson(w.border_color);
    j["fill_color"] = colorToJson(w.fill_color);
    if (!w.value_var.empty()) {
        j["value_var"] = w.value_var;
    }
    if (!w.max_var.empty()) {
        j["max_var"] = w.max_var;
    }
    if (w.type == "progress_bar") {
        j["max_value"] = w.max_value;
    }
    if (w.type == "button") {
        j["event_type"] = w.event_type;
        j["event_target"] = w.event_target;
    }
    if (w.type == "toast" && (w.fade_in_s != 0.0f || w.fade_out_s != 0.4f ||
                              w.slide_y != 0.0f || w.entry_scale != 1.0f)) {
        j["message"] = {{"fade_in_s", w.fade_in_s}, {"fade_out_s", w.fade_out_s},
                        {"slide_y", w.slide_y}, {"entry_scale", w.entry_scale}};
    }
    return j;
}

bool HudCanvas::evaluateVisibleExpr(std::string_view expr) {
    if (expr.empty()) {
        return true;
    }
    bool negate = false;
    if (expr[0] == '!') {
        negate = true;
        expr.remove_prefix(1);
    }
    const auto val = lookupVar(expr);
    const bool truthy = val ? Blackboard::asBool(*val) : false;
    return negate ? !truthy : truthy;
}

bool HudCanvas::configureFromJson(const nlohmann::json &spec, std::string &error) {
    if (spec.is_null()) {
        widgets_.clear();
        updateMenuPages();
        ++revision_;
        return true;
    }
    const nlohmann::json *arr = nullptr;
    if (spec.is_array()) {
        arr = &spec;
    } else if (spec.is_object() && spec.contains("widgets") && spec["widgets"].is_array()) {
        arr = &spec["widgets"];
    } else {
        error = "hud_config_requires_widgets_array";
        return false;
    }
    if (arr->size() > kMaxHudWidgets) {
        error = "hud_widget_limit_exceeded";
        return false;
    }
    std::vector<HudWidget> staged;
    staged.reserve(arr->size());
    for (const auto &item : *arr) {
        HudWidget w;
        if (!parseWidget(item, w, error)) {
            return false;
        }
        for (const auto &existing : staged) {
            if (existing.id == w.id) {
                error = "duplicate_hud_widget_id: " + w.id;
                return false;
            }
        }
        staged.push_back(std::move(w));
    }
    widgets_ = std::move(staged);
    updateMenuPages();
    ++revision_;
    return true;
}

bool HudCanvas::setWidget(const nlohmann::json &widget_json, std::string &error) {
    HudWidget w;
    if (!parseWidget(widget_json, w, error)) {
        return false;
    }
    for (auto &existing : widgets_) {
        if (existing.id == w.id) {
            existing = std::move(w);
            updateMenuPages();
            ++revision_;
            return true;
        }
    }
    if (widgets_.size() >= kMaxHudWidgets) {
        error = "hud_widget_limit_exceeded";
        return false;
    }
    widgets_.push_back(std::move(w));
    updateMenuPages();
    ++revision_;
    return true;
}

bool HudCanvas::removeWidget(std::string_view id) {
    const auto it = std::find_if(widgets_.begin(), widgets_.end(),
                                 [id](const HudWidget &w) { return w.id == id; });
    if (it == widgets_.end()) {
        return false;
    }
    widgets_.erase(it);
    updateMenuPages();
    ++revision_;
    return true;
}

void HudCanvas::clear() {
    widgets_.clear();
    toasts_.clear();
    updateMenuPages();
    resetMenu();
    ++revision_;
}

std::array<float, 4> HudCanvas::safeRect(float width, float height,
                                       const std::array<float, 4> &insets) {
    const auto edge = [](float size, float inset) {
        return std::clamp(inset, size * 0.05f, size * 0.45f);
    };
    const float left = edge(width, insets[0]);
    const float top = edge(height, insets[1]);
    return {left, top, width - left - edge(width, insets[2]),
            height - top - edge(height, insets[3])};
}

nlohmann::json HudCanvas::playerMenuTemplate() {
    using json = nlohmann::json;
    auto widgets = json::array();
    const auto add = [&widgets](const char *id, const char *page, const char *text,
                                float y, const char *action = nullptr) {
        json widget{{"id", id}, {"type", action ? "button" : "text"}, {"menu_page", page},
            {"safe_area", true}, {"anchor", "center"}, {"offset", {0.0f, y}},
            {"size", {240.0f, 44.0f}}, {"text", text}, {"text_align", "center"}};
        if (action) {
            widget["event_type"] = "hud.menu";
            widget["event_target"] = action;
        } else {
            widget["font_scale"] = 1.25;
        }
        widgets.push_back(std::move(widget));
    };
    add("menu_main_title", "main", "Main menu", -56.0f);
    add("menu_continue", "main", "Continue", 0.0f, "continue");
    add("menu_start", "main", "Play", 56.0f, "start");
    add("menu_main_settings", "main", "Settings", 112.0f, "settings");
    add("menu_pause_title", "pause", "Paused", -56.0f);
    add("menu_resume", "pause", "Resume", 0.0f, "resume");
    add("menu_pause_settings", "pause", "Settings", 56.0f, "settings");
    add("menu_settings_title", "settings", "Settings", -56.0f);
    add("menu_toggle_hud", "settings", "Toggle gameplay HUD", 0.0f, "toggle_hud");
    add("menu_back", "settings", "Back", 56.0f, "back");
    widgets.push_back(json{{"id", "menu_pause"}, {"type", "button"}, {"text", "Pause"},
        {"safe_area", true}, {"anchor", "top_right"}, {"offset", {0.0f, 0.0f}},
        {"size", {100.0f, 40.0f}}, {"text_align", "center"},
        {"event_type", "hud.menu"}, {"event_target", "pause"}});
    return widgets;
}

void HudCanvas::updateMenuPages() {
    const bool had_main = has_main_;
    const bool had_menu = has_main_ || has_pause_ || has_settings_;
    has_main_ = false;
    has_pause_ = false;
    has_settings_ = false;
    for (const auto &widget : widgets_) {
        has_main_ |= widget.menu_page == "main";
        has_pause_ |= widget.menu_page == "pause";
        has_settings_ |= widget.menu_page == "settings";
    }
    menu_buttons_.clear();
    if ((had_menu && !has_main_ && !has_pause_ && !has_settings_) ||
        (!had_main && has_main_) || (menu_page_ == "main" && !has_main_) ||
        (menu_page_ == "pause" && !has_pause_) ||
        (menu_page_ == "settings" && !has_settings_)) {
        resetMenu();
    }
}

void HudCanvas::resetMenu() {
    menu_page_ = has_main_ ? "main" : "";
    settings_origin_.clear();
    show_gameplay_hud_ = true;
    menu_focus_ = 0;
    menu_buttons_.clear();
    ++revision_;
}

void HudCanvas::closeMenu() {
    menu_page_.clear();
    settings_origin_.clear();
    menu_focus_ = 0;
    menu_buttons_.clear();
    ++revision_;
}

bool HudCanvas::widgetVisible(const HudWidget &widget, std::string_view page) const {
    if (page == "gameplay") {
        page = {};
    }
    return widget.visible && widget.menu_page == page &&
           (!page.empty() || show_gameplay_hud_ ||
            (widget.type == "button" && widget.event_type == "hud.menu")) &&
           evaluateVisibleExpr(widget.visible_expr);
}

bool HudCanvas::menuAction(std::string_view action, std::string &error) {
    const bool at_main = menu_page_ == "main";
    const bool at_pause = menu_page_ == "pause";
    const bool at_settings = menu_page_ == "settings";
    if (action == "start" && at_main) {
        closeMenu();
        Event event;
        event.type = "hud.started";
        event.target = "start";
        postEvent(std::move(event));
    } else if (action == "continue" && at_main) {
        nlohmann::json output;
        if (!loadProgress("checkpoint", output, error)) {
            pushToast(error, 3.0f);
            return false;
        }
        if (output["scene_load"].is_null()) {
            closeMenu();
        }
    } else if (action == "resume" && at_pause) {
        menu_page_.clear();
    } else if (action == "pause" && menu_page_.empty() && has_pause_) {
        menu_page_ = "pause";
    } else if (action == "settings" && has_settings_ && (at_main || at_pause)) {
        settings_origin_ = menu_page_;
        menu_page_ = "settings";
    } else if (action == "back" && at_settings) {
        if ((settings_origin_ == "main" && has_main_) ||
            (settings_origin_ == "pause" && has_pause_)) {
            menu_page_ = settings_origin_;
        } else {
            menu_page_.clear();
        }
        settings_origin_.clear();
    } else if (action == "toggle_hud" && at_settings) {
        show_gameplay_hud_ = !show_gameplay_hud_;
        ++revision_;
        return true;
    } else {
        error = "HUD menu action unavailable on the current page";
        return false;
    }
    menu_focus_ = 0;
    menu_buttons_.clear();
    ++revision_;
    return true;
}

bool HudCanvas::routeMenuInput(const SDL_Event &event, bool blocked) {
    if (blocked || (!has_main_ && !has_pause_ && !has_settings_)) {
        return false;
    }
    std::string error;
    const bool key = event.type == SDL_KEYDOWN && !event.key.repeat;
    const auto scancode = key ? event.key.keysym.scancode : SDL_SCANCODE_UNKNOWN;
    const bool pad = event.type == SDL_CONTROLLERBUTTONDOWN;
    const int button = pad ? event.cbutton.button : -1;
    if (scancode == SDL_SCANCODE_ESCAPE || scancode == SDL_SCANCODE_AC_BACK ||
        button == SDL_CONTROLLER_BUTTON_B) {
        if (menu_page_.empty()) {
            return menuAction("pause", error);
        }
        if (menu_page_ == "pause") {
            return menuAction("resume", error);
        }
        if (menu_page_ == "settings") {
            return menuAction("back", error);
        }
        return true;
    }
    const bool finger = event.type == SDL_FINGERDOWN;
    const bool mouse = event.type == SDL_MOUSEBUTTONDOWN &&
                       event.button.button == SDL_BUTTON_LEFT;
    if (finger || mouse) {
        const float x = finger ? event.tfinger.x * display_size_[0] : event.button.x;
        const float y = finger ? event.tfinger.y * display_size_[1] : event.button.y;
        for (auto it = menu_buttons_.rbegin(); it != menu_buttons_.rend(); ++it) {
            const auto [left, top, right, bottom] = it->bounds;
            if (x >= left && x < right && y >= top && y < bottom) {
                const auto action = it->action;
                (void)menuAction(action, error);
                return true;
            }
        }
    }
    if (menu_page_.empty()) {
        return false;
    }
    if (!menu_buttons_.empty()) {
        const std::size_t count = menu_buttons_.size();
        menu_focus_ = (std::min)(menu_focus_, count - 1);
        if (scancode == SDL_SCANCODE_UP || button == SDL_CONTROLLER_BUTTON_DPAD_UP ||
            (scancode == SDL_SCANCODE_TAB && (event.key.keysym.mod & KMOD_SHIFT))) {
            menu_focus_ = (menu_focus_ + count - 1) % count;
        } else if (scancode == SDL_SCANCODE_DOWN || scancode == SDL_SCANCODE_TAB ||
                   button == SDL_CONTROLLER_BUTTON_DPAD_DOWN) {
            menu_focus_ = (menu_focus_ + 1) % count;
        } else if (scancode == SDL_SCANCODE_RETURN || scancode == SDL_SCANCODE_KP_ENTER ||
                   scancode == SDL_SCANCODE_SPACE || button == SDL_CONTROLLER_BUTTON_A) {
            const auto action = menu_buttons_[menu_focus_].action;
            (void)menuAction(action, error);
        }
    }
    switch (event.type) {
    case SDL_KEYDOWN: case SDL_KEYUP:
    case SDL_MOUSEBUTTONDOWN: case SDL_MOUSEBUTTONUP: case SDL_MOUSEMOTION: case SDL_MOUSEWHEEL:
    case SDL_CONTROLLERBUTTONDOWN: case SDL_CONTROLLERBUTTONUP: case SDL_CONTROLLERAXISMOTION:
    case SDL_FINGERDOWN: case SDL_FINGERUP: case SDL_FINGERMOTION:
        return true;
    default:
        return false;
    }
}

void HudCanvas::pushToast(const std::string &text, double duration_s) {
    if (text.empty() || !std::isfinite(duration_s)) {
        return;
    }
    if (toasts_.size() >= kMaxActiveToasts) {
        toasts_.erase(toasts_.begin());
    }
    HudToast t;
    t.text = text;
    t.duration_s = std::clamp(duration_s, 0.2, 60.0);
    t.remaining_s = t.duration_s;
    toasts_.push_back(std::move(t));
}

void HudCanvas::clearToasts() {
    toasts_.clear();
}

void HudCanvas::tick(double dt) {
    if (toasts_.empty() || !std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    const double step = (std::min)(dt, 0.25);
    for (auto it = toasts_.begin(); it != toasts_.end();) {
        it->remaining_s -= step;
        if (it->remaining_s <= 0.0) {
            it = toasts_.erase(it);
        } else {
            ++it;
        }
    }
}

void HudCanvas::draw() const {
    if (ImGui::GetCurrentContext()) {
        draw(ImVec2(0.0f, 0.0f), ImGui::GetIO().DisplaySize);
    }
}

void HudCanvas::draw(const ImVec2 &origin, const ImVec2 &display) const {
    if ((widgets_.empty() && toasts_.empty()) || !ImGui::GetCurrentContext()) {
        return;
    }
    const ImGuiIO &io = ImGui::GetIO();
    if (display.x <= 1.0f || display.y <= 1.0f) {
        return;
    }
    ImDrawList *dl = ImGui::GetForegroundDrawList();
    if (!dl) {
        return;
    }
    ImFont *font = ImGui::GetFont();
    const auto safe = safeRect(display.x, display.y, hudDeviceInsets(display.x, display.y));
    menu_buttons_.clear();
    display_size_ = {io.DisplaySize.x, io.DisplaySize.y};
    bool has_toast_widget = false;
    const ImVec2 end(origin.x + display.x, origin.y + display.y);
    dl->PushClipRect(origin, end, true);
    if (menuBlocksGameplay()) {
        dl->AddRectFilled(origin, end, IM_COL32(8, 12, 20, 174));
    }

    for (const auto &w : widgets_) {
        if (!widgetVisible(w, menu_page_)) {
            continue;
        }
        const auto [left, top, width, height] = widgetRect(w, display.x, display.y, safe);
        const ImVec2 p0(origin.x + left, origin.y + top);
        const float x = p0.x;
        const float y = p0.y;
        const ImVec2 p1(x + width, y + height);

        if (w.type == "text") {
            resolveText(w, w.formatted_cache);
            if (w.bg_color.a > 0) {
                dl->AddRectFilled(p0, p1, toImU32(w.bg_color), 6.0f);
            }
            if (w.border_color.a > 0) {
                dl->AddRect(p0, p1, toImU32(w.border_color), 6.0f, 0, 1.0f);
            }
            drawHudText(*dl, {x + 10.0f, y + 8.0f}, {p1.x - 10.0f, p1.y},
                        toImU32(w.color), w.formatted_cache, w.font_scale, w.text_align,
                        w.text_wrap);
        } else if (w.type == "progress_bar") {
            const float frac = progressFraction(w);
            dl->AddRectFilled(p0, p1, toImU32(w.bg_color), 6.0f);
            if (frac > 0.001f) {
                dl->AddRectFilled(p0, ImVec2(x + width * frac, y + height),
                                  toImU32(w.fill_color), 6.0f);
            }
            dl->AddRect(p0, p1, toImU32(w.border_color), 6.0f, 0, 1.5f);
            if (!w.text.empty()) {
                resolveText(w, w.formatted_cache);
                drawHudText(*dl, {x + 10.0f, y + 6.0f}, {p1.x - 10.0f, p1.y},
                            toImU32(w.color), w.formatted_cache, w.font_scale, w.text_align,
                            w.text_wrap);
            }
        } else if (w.type == "interaction_prompt") {
            const auto &target = AppRuntime::thirdPersonController().interactionTarget();
            if (!target) {
                continue;
            }
            resolveText(w, w.formatted_cache);
            dl->AddRectFilled(p0, p1, toImU32(w.bg_color), 8.0f);
            dl->AddRect(p0, p1, toImU32(w.border_color), 8.0f, 0, 1.5f);
            drawHudText(*dl, {x + 12.0f, y + 8.0f}, {p1.x - 12.0f, p1.y},
                        toImU32(w.color), w.formatted_cache, w.font_scale, w.text_align,
                        w.text_wrap);
        } else if (w.type == "crosshair") {
            const ImVec2 c(x + width * 0.5f, y + height * 0.5f);
            const float arm = (std::min)(width, height) * 0.4f;
            const ImU32 col = toImU32(w.color);
            dl->AddLine(ImVec2(c.x - arm, c.y), ImVec2(c.x + arm, c.y), col, 2.0f);
            dl->AddLine(ImVec2(c.x, c.y - arm), ImVec2(c.x, c.y + arm), col, 2.0f);
        } else if (w.type == "toast") {
            has_toast_widget = true;
            float ty = y;
            for (const auto &toast : toasts_) {
                const auto pose = messagePose(w, toast.duration_s - toast.remaining_s,
                                              toast.duration_s);
                const float fade = pose.opacity;
                const float tx = x + width * (1.0f - pose.scale) * 0.5f;
                const float top = ty + pose.slide + height * (1.0f - pose.scale) * 0.5f;
                const ImVec2 tp0(tx, top);
                const ImVec2 tp1(tx + width * pose.scale, top + height * pose.scale);
                dl->AddRectFilled(tp0, tp1, toImU32(w.bg_color, fade), 8.0f);
                dl->AddRect(tp0, tp1, toImU32(w.border_color, fade), 8.0f, 0, 1.0f);
                drawHudText(*dl, {tx + 12.0f * pose.scale, top + 8.0f * pose.scale},
                            {tp1.x - 12.0f * pose.scale, tp1.y}, toImU32(w.color, fade),
                            toast.text, w.font_scale * pose.scale, w.text_align, w.text_wrap);
                ty += height + 8.0f;
            }
        } else if (w.type == "button") {
            const ImVec2 mp = io.MousePos;
            const bool in_viewport = mp.x >= origin.x && mp.x < end.x &&
                                     mp.y >= origin.y && mp.y < end.y;
            const bool hovered = in_viewport && mp.x >= p0.x && mp.x <= p1.x &&
                                 mp.y >= p0.y && mp.y <= p1.y;
            const bool menu_button = w.event_type == "hud.menu";
            const bool focused = menu_button && menuBlocksGameplay() &&
                                 menu_buttons_.size() == menu_focus_;
            if (menu_button) {
                menu_buttons_.push_back({{p0.x, p0.y, p1.x, p1.y}, w.event_target});
            }
            const bool highlighted = hovered || focused;
            const ImU32 bg = highlighted ? toImU32(w.fill_color) : toImU32(w.bg_color);
            dl->AddRectFilled(p0, p1, bg, 8.0f);
            dl->AddRect(p0, p1, toImU32(w.border_color), 8.0f, 0, highlighted ? 2.0f : 1.0f);
            resolveText(w, w.formatted_cache);
            if (menu_button && w.event_target == "toggle_hud" && w.text == "Toggle gameplay HUD") {
                w.formatted_cache = show_gameplay_hud_ ? "Hide gameplay HUD" : "Show gameplay HUD";
            }
            drawHudText(*dl, {x + 12.0f, y + 8.0f}, {p1.x - 12.0f, p1.y},
                        toImU32(w.color), w.formatted_cache, w.font_scale, w.text_align,
                        w.text_wrap);
            if (!menu_button && hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
                !w.event_type.empty()) {
                Event ev;
                ev.type = w.event_type;
                ev.target = w.event_target.empty() ? w.id : w.event_target;
                ev.value = 1.0f;
                postEvent(std::move(ev));
            }
        }
    }

    // Default toast stack if toasts were pushed via hud.toast without an explicit toast widget.
    if (!has_toast_widget && !toasts_.empty() && !menuBlocksGameplay() && show_gameplay_hud_) {
        const float w = (std::min)(420.0f, display.x * 0.6f);
        const float h = 38.0f;
        const float x = origin.x + (display.x - w) * 0.5f;
        float ty = origin.y + 24.0f;
        for (const auto &toast : toasts_) {
            const float fade = static_cast<float>(std::clamp(toast.remaining_s * 2.5, 0.0, 1.0));
            dl->AddRectFilled(ImVec2(x, ty), ImVec2(x + w, ty + h),
                              IM_COL32(20, 24, 30, static_cast<int>(210 * fade)), 8.0f);
            dl->AddRect(ImVec2(x, ty), ImVec2(x + w, ty + h),
                        IM_COL32(255, 255, 255, static_cast<int>(110 * fade)), 8.0f, 0, 1.0f);
            drawScaledText(dl, font, ImVec2(x + 14.0f, ty + 10.0f),
                           IM_COL32(255, 255, 255, static_cast<int>(255 * fade)), toast.text, 1.0f);
            ty += h + 8.0f;
        }
    }
    dl->PopClipRect();
}

bool HudCanvas::preview(float width, float height, const nlohmann::json *draft,
                        nlohmann::json &output, std::string &error, float message_time_s,
                        const std::array<float, 4> &safe_insets,
                        std::string_view menu_page) const {
    if (!std::isfinite(width) || !std::isfinite(height) || width <= 0.0f || height <= 0.0f) {
        error = "hud.status canvas_size requires positive finite dimensions";
        return false;
    }
    HudWidget proposed;
    if (draft && !parseWidget(*draft, proposed, error)) {
        return false;
    }

    const auto safe = safeRect(width, height, safe_insets);
    const auto page = menu_page.empty() ? std::string_view(menu_page_) : menu_page;
    output = nlohmann::json::array();
    const auto append = [&](const HudWidget &widget) {
        const auto rect = widgetRect(widget, width, height, safe);
        const auto [x, y, widget_width, widget_height] = rect;
        constexpr float tolerance = 0.001f;
        const bool inside = x >= safe[0] - tolerance && y >= safe[1] - tolerance &&
                            x + widget_width <= safe[0] + safe[2] + tolerance &&
                            y + widget_height <= safe[1] + safe[3] + tolerance;
        std::string text;
        resolveText(widget, text);
        nlohmann::json item{
            {"id", widget.id},
            {"rect", rect},
            {"visible", widgetVisible(widget, page)},
            {"inside_safe_area", inside},
            {"text", std::move(text)},
        };
        if (widget.type == "progress_bar") {
            item["fraction"] = progressFraction(widget);
        }
        if (widget.type == "toast" && message_time_s >= 0.0f) {
            const auto pose = messagePose(widget, message_time_s, 3.0);
            item["message_pose"] = {{"opacity", pose.opacity}, {"slide_y", pose.slide},
                                    {"scale", pose.scale}};
        }
        output.push_back(std::move(item));
    };
    bool replaced = false;
    for (const HudWidget &widget : widgets_) {
        if (draft && widget.id == proposed.id) {
            append(proposed);
            replaced = true;
        } else {
            append(widget);
        }
    }
    if (draft && !replaced) {
        append(proposed);
    }
    return true;
}

nlohmann::json HudCanvas::snapshot() const {
    nlohmann::json out = nlohmann::json::object();
    nlohmann::json widgets_arr = nlohmann::json::array();
    for (const auto &w : widgets_) {
        widgets_arr.push_back(serializeWidget(w));
    }
    out["widgets"] = std::move(widgets_arr);
    out["count"] = widgets_.size();
    out["revision"] = revision_;
    out["menu"] = {{"page", menu_page_.empty() ? "gameplay" : menu_page_},
                   {"gameplay_hud", show_gameplay_hud_}};

    nlohmann::json toasts_arr = nlohmann::json::array();
    for (const auto &t : toasts_) {
        nlohmann::json item = nlohmann::json::object();
        item["text"] = t.text;
        item["remaining_s"] = t.remaining_s;
        item["duration_s"] = t.duration_s;
        toasts_arr.push_back(std::move(item));
    }
    out["toasts"] = std::move(toasts_arr);
    return out;
}

nlohmann::json HudCanvas::toAuthoredJson() const {
    nlohmann::json widgets_arr = nlohmann::json::array();
    for (const auto &w : widgets_) {
        widgets_arr.push_back(serializeWidget(w));
    }
    return widgets_arr;
}

HudCanvas &hudCanvas() {
    static HudCanvas instance;
    return instance;
}

} // namespace Game
