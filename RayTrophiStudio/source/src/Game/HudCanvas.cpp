#include "Game/HudCanvas.h"
#include "Core/PlayerThirdPersonController.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameRuntime.h"
#include "imgui.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace Game {
namespace {

constexpr size_t kMaxHudWidgets = 128;
constexpr size_t kMaxActiveToasts = 8;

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

ImVec2 widgetPosition(const HudWidget &w, float width, float height) {
    float ax = 0.0f;
    float ay = 0.0f;
    hudAnchorNormalized(w.anchor, ax, ay);
    return {(width - w.width) * ax + w.offset_x,
            (height - w.height) * ay + w.offset_y};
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
    for (const char *key : {"type", "anchor", "visible_expr"}) {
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
            ++revision_;
            return true;
        }
    }
    if (widgets_.size() >= kMaxHudWidgets) {
        error = "hud_widget_limit_exceeded";
        return false;
    }
    widgets_.push_back(std::move(w));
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
    ++revision_;
    return true;
}

void HudCanvas::clear() {
    widgets_.clear();
    toasts_.clear();
    ++revision_;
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
    bool has_toast_widget = false;
    const ImVec2 end(origin.x + display.x, origin.y + display.y);
    dl->PushClipRect(origin, end, true);

    for (const auto &w : widgets_) {
        if (!w.visible || !evaluateVisibleExpr(w.visible_expr)) {
            continue;
        }
        ImVec2 p0 = widgetPosition(w, display.x, display.y);
        p0.x += origin.x;
        p0.y += origin.y;
        const float x = p0.x;
        const float y = p0.y;
        const ImVec2 p1(x + w.width, y + w.height);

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
                dl->AddRectFilled(p0, ImVec2(x + w.width * frac, y + w.height),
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
            const ImVec2 c(x + w.width * 0.5f, y + w.height * 0.5f);
            const float arm = (std::min)(w.width, w.height) * 0.4f;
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
                const float tx = x + w.width * (1.0f - pose.scale) * 0.5f;
                const float top = ty + pose.slide + w.height * (1.0f - pose.scale) * 0.5f;
                const ImVec2 tp0(tx, top);
                const ImVec2 tp1(tx + w.width * pose.scale, top + w.height * pose.scale);
                dl->AddRectFilled(tp0, tp1, toImU32(w.bg_color, fade), 8.0f);
                dl->AddRect(tp0, tp1, toImU32(w.border_color, fade), 8.0f, 0, 1.0f);
                drawHudText(*dl, {tx + 12.0f * pose.scale, top + 8.0f * pose.scale},
                            {tp1.x - 12.0f * pose.scale, tp1.y}, toImU32(w.color, fade),
                            toast.text, w.font_scale * pose.scale, w.text_align, w.text_wrap);
                ty += w.height + 8.0f;
            }
        } else if (w.type == "button") {
            const ImVec2 mp = io.MousePos;
            const bool in_viewport = mp.x >= origin.x && mp.x < end.x &&
                                     mp.y >= origin.y && mp.y < end.y;
            const bool hovered = in_viewport && mp.x >= p0.x && mp.x <= p1.x &&
                                 mp.y >= p0.y && mp.y <= p1.y;
            const bool clicked = hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
            const ImU32 bg = hovered ? toImU32(w.fill_color) : toImU32(w.bg_color);
            dl->AddRectFilled(p0, p1, bg, 8.0f);
            dl->AddRect(p0, p1, toImU32(w.border_color), 8.0f, 0, hovered ? 2.0f : 1.0f);
            resolveText(w, w.formatted_cache);
            drawHudText(*dl, {x + 12.0f, y + 8.0f}, {p1.x - 12.0f, p1.y},
                        toImU32(w.color), w.formatted_cache, w.font_scale, w.text_align,
                        w.text_wrap);
            if (clicked && !w.event_type.empty()) {
                Event ev;
                ev.type = w.event_type;
                ev.target = w.event_target.empty() ? w.id : w.event_target;
                ev.value = 1.0f;
                postEvent(std::move(ev));
            }
        }
    }

    // Default toast stack if toasts were pushed via hud.toast without an explicit toast widget.
    if (!has_toast_widget && !toasts_.empty()) {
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
                        nlohmann::json &output, std::string &error, float message_time_s) const {
    if (!std::isfinite(width) || !std::isfinite(height) || width <= 0.0f || height <= 0.0f) {
        error = "hud.status canvas_size requires positive finite dimensions";
        return false;
    }
    HudWidget proposed;
    if (draft && !parseWidget(*draft, proposed, error)) {
        return false;
    }

    output = nlohmann::json::array();
    const auto append = [&](const HudWidget &widget) {
        const ImVec2 position = widgetPosition(widget, width, height);
        std::string text;
        resolveText(widget, text);
        nlohmann::json item{
            {"id", widget.id},
            {"rect", {position.x, position.y, widget.width, widget.height}},
            {"visible", widget.visible && evaluateVisibleExpr(widget.visible_expr)},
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
