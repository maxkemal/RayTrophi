#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "UI/HudCanvasEditorUI.h"

#include "Api/RtApiCore.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiHud.h"
#include "Game/GameModule.h"
#include "Game/HudCanvas.h"
#include "UI/AuthoringKit.h"
#include "UI/Canvas2D.h"
#include "UI/HudCanvasEditorIconAnim.h"
#include "UIContext.h"
#include "imgui.h"
#include "json.hpp"
#include "ui_modern.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace HudCanvasEditorUI {
namespace {

using json = nlohmann::json;

struct CanvasPreset {
    const char *label;
    float width;
    float height;
};

constexpr CanvasPreset presets[] = {
    {"960 × 540", 960.0f, 540.0f},
    {"1920 × 1080", 1920.0f, 1080.0f},
    {"1024 × 768", 1024.0f, 768.0f},
    {"540 × 960", 540.0f, 960.0f},
};

struct Gesture {
    bool active = false;
    int edge_x = 0;
    int edge_y = 0;
    ImVec2 world_mouse;
    ImVec2 offset;
    ImVec2 size;
};

struct State {
    float message_time_s = 1.5f;
    bool preview_message_playing = false;
    float preview_height_em = 15.0f;
    json snapshot;
    std::string selected_id;
    std::string project;
    std::string error;
    Gesture gesture;
    UI::Canvas2D::State canvas_2d;
    int preset = 0;
    int preview_page = 0;
    int preview_cutout = 0;
    float canvas_width = 0.0f;
    float canvas_height = 0.0f;
    bool dirty = false;
    bool show_hidden = true;
    bool left_collapsed = false;
    float left_width = 180.0f;
    bool right_collapsed = false;
    float right_width = 300.0f;
    json draft;
    json original;
    std::string text;
    std::string visible_expr;
    std::string value_var;
    std::string max_var;
    std::string event_type;
    std::string event_target;
};

constexpr const char *menu_page_ids[] = {"gameplay", "main", "pause", "settings", "lost"};
constexpr const char *menu_page_labels[] = {"Gameplay", "Main menu", "Pause", "Settings", "Death / Lost"};
constexpr const char *menu_primary_actions[] = {"pause", "start", "resume", "back", "respawn_checkpoint"};

State &state() {
    static State value;
    return value;
}

ImU32 withAlphaU32(const ImVec4 &color, float alpha) {
    return ImGui::ColorConvertFloat4ToU32(
        ImVec4(color.x, color.y, color.z, std::clamp(alpha, 0.0f, 1.0f)));
}

void defaultColorFloat4(const char *key, float out[4]) {
    const std::string_view k(key ? key : "");
    if (k == "bg_color") {
        out[0] = 20.0f / 255.0f;
        out[1] = 24.0f / 255.0f;
        out[2] = 30.0f / 255.0f;
        out[3] = 185.0f / 255.0f;
    } else if (k == "border_color") {
        out[0] = 1.0f;
        out[1] = 1.0f;
        out[2] = 1.0f;
        out[3] = 90.0f / 255.0f;
    } else if (k == "empty_tint") {
        out[0] = 1.0f;
        out[1] = 1.0f;
        out[2] = 1.0f;
        out[3] = 70.0f / 255.0f;
    } else if (k == "fill_color") {
        out[0] = 82.0f / 255.0f;
        out[1] = 196.0f / 255.0f;
        out[2] = 130.0f / 255.0f;
        out[3] = 235.0f / 255.0f;
    } else {
        out[0] = 1.0f;
        out[1] = 1.0f;
        out[2] = 1.0f;
        out[3] = 1.0f;
    }
}

void readWidgetColorFloat4(const json &widget, const char *key, float out[4]) {
    defaultColorFloat4(key, out);
    // Core: a text widget without an explicit bg/border is transparent (matches HudCanvas).
    const std::string widget_type = widget.value("type", std::string("text"));
    if ((widget_type == "text" || widget_type == "icon" || widget_type == "icon_counter") &&
        !widget.contains(key) &&
        (std::string_view(key) == "bg_color" || std::string_view(key) == "border_color")) {
        out[3] = 0.0f;
    }
    const auto it = widget.find(key);
    if (it == widget.end() || !it->is_array() || (it->size() != 3 && it->size() != 4)) {
        return;
    }
    double vals[4] = {1.0, 1.0, 1.0, 1.0};
    bool normalized = true;
    for (std::size_t i = 0; i < it->size(); ++i) {
        if (!(*it)[i].is_number()) {
            return;
        }
        vals[i] = (*it)[i].get<double>();
        if (!std::isfinite(vals[i]) || vals[i] < 0.0) {
            return;
        }
        if (vals[i] > 1.0) {
            normalized = false;
        }
    }
    const double scale = normalized ? 1.0 : (1.0 / 255.0);
    out[0] = std::clamp(static_cast<float>(vals[0] * scale), 0.0f, 1.0f);
    out[1] = std::clamp(static_cast<float>(vals[1] * scale), 0.0f, 1.0f);
    out[2] = std::clamp(static_cast<float>(vals[2] * scale), 0.0f, 1.0f);
    out[3] = it->size() == 4
        ? std::clamp(static_cast<float>(vals[3] * scale), 0.0f, 1.0f)
        : 1.0f;
}

void loadSelection(State &s, const json &widget) {
    s.selected_id = widget.value("id", std::string());
    s.draft = widget;
    s.original = widget;
    s.text = widget.value("text", std::string());
    s.visible_expr = widget.value("visible_expr", std::string());
    s.value_var = widget.value("value_var", std::string());
    s.max_var = widget.value("max_var", std::string());
    s.event_type = widget.value("event_type", std::string("interaction.use"));
    s.event_target = widget.value("event_target", std::string());
    const auto page = widget.value("menu_page", std::string());
    s.preview_page = 0;
    for (int i = 1; i < IM_ARRAYSIZE(menu_page_ids); ++i) {
        if (page == menu_page_ids[i]) {
            s.preview_page = i;
            break;
        }
    }
    s.dirty = false;
    s.gesture = {};
    s.error.clear();
}

void loadSelectionById(State &s, const std::string &id) {
    const json widgets = s.snapshot.value("widgets", json::array());
    for (const auto &item : widgets) {
        if (item.value("id", std::string{}) == id) {
            loadSelection(s, item);
            return;
        }
    }
    s.selected_id.clear();
    s.draft = nullptr;
    s.dirty = false;
}

bool refresh(State &s, bool with_preview = false) {
    json output;
    json config = json::object();
    if (with_preview) {
        config["canvas_size"] = {s.canvas_width, s.canvas_height};
        config["message_time_s"] = s.message_time_s;
        config["menu_page"] = menu_page_ids[s.preview_page];
        if (s.preview_cutout == 1) {
            config["safe_insets"] = {s.canvas_width * 0.10f, 0, 0, 0};
        } else if (s.preview_cutout == 2) {
            config["safe_insets"] = {0, s.canvas_height * 0.10f, 0, 0};
        }
        if (s.dirty) {
            config["widget"] = s.draft;
        }
    }
    auto result = rtapi::hudCommand("status", config, output);
    if (!result.ok && config.erase("widget") != 0) {
        s.error = result.error;
        result = rtapi::hudCommand("status", config, output);
    }
    if (!result.ok) {
        s.error = result.error;
        return false;
    }
    s.snapshot = std::move(output);
    return true;
}

void report(State &s, const rtapi::Result &result) {
    s.error = result.ok ? std::string() : result.error;
    if (result.ok) {
        refresh(s);
    }
}

bool applyWidget(State &s, const json &widget) {
    json output;
    const rtapi::Result result = rtapi::hudCommand(
        "set_widget", json{{"widget", widget}}, output);
    report(s, result);
    return result.ok;
}

bool selectWidget(State &s, const json &widget) {
    if (widget.value("id", std::string()) == s.selected_id) {
        return true;
    }
    if (s.dirty) {
        s.error = "Apply or revert the selected widget before switching.";
        return false;
    }
    loadSelection(s, widget);
    return true;
}

template <std::size_t N>
int findChoiceIndex(const char *const (&choices)[N], std::string_view value, int fallback = 0) {
    for (std::size_t i = 0; i < N; ++i) {
        if (value == choices[i]) {
            return static_cast<int>(i);
        }
    }
    return fallback;
}

std::string pickVariable(const char *label) {
    std::string selected;
    if (ImGui::BeginCombo(label, "Blackboard variables")) {
        static ImGuiTextFilter filter;
        if (ImGui::IsWindowAppearing()) {
            filter.Clear();
        }
        filter.Draw("Search", ImGui::GetFontSize() * 12.0f);
        json output;
        const auto result = rtapi::gameBlackboardCommand("status", json::object(), output);
        if (!result.ok) {
            ImGui::TextWrapped("%s", result.error.c_str());
        } else {
            const auto scopes = output.value("scopes", json::object());
            bool any = false;
            for (const auto &[scope, values] : scopes.items()) {
                if (values.empty()) {
                    continue;
                }
                bool heading = false;
                for (const auto &[name, value] : values.items()) {
                    const std::string reference = scope + ":" + name;
                    if (!filter.PassFilter(reference.c_str())) {
                        continue;
                    }
                    if (!heading) {
                        ImGui::SeparatorText(scope.c_str());
                        heading = true;
                    }
                    any = true;
                    if (ImGui::Selectable(reference.c_str())) {
                        selected = reference;
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("%s", value.dump().c_str());
                    }
                }
            }
            if (!any) {
                ImGui::TextDisabled("No matching Blackboard variables");
            }
        }
        ImGui::EndCombo();
    }
    return selected;
}

void alignUnderControlColumn() {
    const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    if (!UI::Authoring::isStackedLayout(avail)) {
        const float indent = UI::Authoring::labelColumnWidth(avail) +
                             ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + indent);
        ImGui::SetNextItemWidth((std::max)(1.0f, ImGui::GetContentRegionAvail().x));
    } else {
        ImGui::SetNextItemWidth(-1.0f);
    }
}

void bindingField(State &s, const char *id, const char *label, std::string &value,
                  const char *key, const char *placeholder = nullptr,
                  const char *tooltip = nullptr) {
    ImGui::PushID(key);
    UI::Authoring::FieldMeta meta;
    meta.tooltip = tooltip;
    if (UI::Authoring::textRow(id, label, value, placeholder, meta)) {
        s.draft[key] = value;
        s.dirty = true;
    }
    alignUnderControlColumn();
    if (const std::string reference = pickVariable("Choose variable"); !reference.empty()) {
        value = reference;
        s.draft[key] = value;
        s.dirty = true;
    }
    ImGui::PopID();
}

// Colour row editing obj[key] (the widget draft, or a nested object such as style.accent).
bool colorRowIn(State &s, nlohmann::json &obj, const char *id, const char *label,
                const char *key, const char *tooltip = nullptr) {
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    const ImGuiStyle &style = ImGui::GetStyle();
    const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const bool stacked = UI::Authoring::isStackedLayout(avail);

    float col[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    readWidgetColorFloat4(obj, key, col);

    ImGui::PushID(id);
    if (stacked) {
        ImGui::TextColored(t.text, "%s", label);
        if (tooltip && tooltip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("%s", tooltip);
        }
        ImGui::SetNextItemWidth(avail);
    } else {
        const float labelW = UI::Authoring::labelColumnWidth(avail);
        const float startX = ImGui::GetCursorPosX();
        ImGui::AlignTextToFramePadding();
        ImGui::PushTextWrapPos(startX + labelW);
        ImGui::TextColored(t.text, "%s", label);
        ImGui::PopTextWrapPos();
        if (tooltip && tooltip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("%s", tooltip);
        }
        ImGui::SameLine(startX + labelW + style.ItemSpacing.x);
        ImGui::SetNextItemWidth((std::max)(1.0f, ImGui::GetContentRegionAvail().x));
    }

    const ImGuiColorEditFlags flags =
        ImGuiColorEditFlags_AlphaBar | ImGuiColorEditFlags_AlphaPreviewHalf;
    const bool changed = ImGui::ColorEdit4("##val", col, flags);
    if (tooltip && tooltip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    if (changed) {
        obj[key] = {col[0], col[1], col[2], col[3]};
        s.dirty = true;
    }
    ImGui::PopID();
    return changed;
}

bool colorRow(State &s, const char *id, const char *label, const char *key,
              const char *tooltip = nullptr) {
    return colorRowIn(s, s.draft, id, label, key, tooltip);
}

int resizeTextBuffer(ImGuiInputTextCallbackData *data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto &text = *static_cast<std::string *>(data->UserData);
        text.resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = text.data();
    }
    return 0;
}

void textField(State &s) {
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    ImGui::TextColored(t.text, "Text content");
    const ImVec2 size(-1.0f, 3.0f * ImGui::GetTextLineHeightWithSpacing());
    if (ImGui::InputTextMultiline("##text", s.text.data(), s.text.capacity() + 1, size,
                                 ImGuiInputTextFlags_CallbackResize, resizeTextBuffer, &s.text)) {
        s.draft["text"] = s.text;
        s.dirty = true;
    }
    ImGui::SetNextItemWidth(-1.0f);
    if (const std::string reference = pickVariable("Insert text binding"); !reference.empty()) {
        s.text += "{" + reference + "}";
        s.draft["text"] = s.text;
        s.dirty = true;
    }
}

std::vector<std::string> registeredEventCandidates() {
    std::vector<std::string> candidates;
    const json desc = Game::registry().describe();
    if (desc.is_object() && desc.contains("events") && desc["events"].is_array()) {
        for (const auto &entry : desc["events"]) {
            if (entry.is_object() && entry.contains("type") && entry["type"].is_string()) {
                candidates.push_back(entry["type"].get<std::string>());
            }
        }
    }
    return candidates;
}

struct PreviewItem {
    const json *widget = nullptr;
    ImVec2 world_min;
    ImVec2 world_max;
    ImVec2 min;
    ImVec2 max;
    bool selected = false;
};

bool contains(ImVec2 point, ImVec2 min, ImVec2 max) {
    return point.x >= min.x && point.x <= max.x && point.y >= min.y && point.y <= max.y;
}

bool isOverCanvasToolbar(const UI::Canvas2D::View &view,
                         const UI::Canvas2D::State &canvasState,
                         ImVec2 mouse) {
    if (!canvasState.show_toolbar) {
        return false;
    }
    const float fontSize = ImGui::GetFontSize();
    const float margin = fontSize * 0.45f;
    const float padX = fontSize * 0.45f;
    const float padY = fontSize * 0.18f;
    const float btnH = fontSize + padY * 2.0f;
    const float gap = fontSize * 0.22f;
    const float innerPadX = fontSize * 0.30f;
    const float innerPadY = fontSize * 0.22f;

    const float fitW = ImGui::CalcTextSize("Fit").x + padX * 2.0f;
    const float oneW = ImGui::CalcTextSize("1:1").x + padX * 2.0f;
    const float zoomW = ImGui::CalcTextSize("1000%").x + padX * 1.4f;
    const float gridW = ImGui::CalcTextSize("Grid").x + padX * 2.0f;

    const float tbWidth = innerPadX * 2.0f + fitW + oneW + zoomW + gridW + gap * 3.0f;
    const float tbHeight = innerPadY * 2.0f + btnH;
    if (view.size.x < tbWidth + margin * 2.0f || view.size.y < tbHeight + margin * 2.0f) {
        return false;
    }

    const ImVec2 tbMax(view.rect_max.x - margin, view.rect_min.y + margin + tbHeight);
    const ImVec2 tbMin(tbMax.x - tbWidth, view.rect_min.y + margin);
    return contains(mouse, tbMin, tbMax);
}

// Editor-side animation state of the selected widget ("Preview animation"). The runtime HUD
// keeps its own per-widget states; this one only drives the preview of the draft.
struct PreviewAnimation {
    Game::HudAnimState state;
    std::string id;
};

PreviewAnimation &previewAnimation() {
    static PreviewAnimation value;
    return value;
}

HudCanvasEditorUI::IconAnimRows iconAnimRows(State &s) {
    HudCanvasEditorUI::IconAnimRows rows;
    rows.color = [&s](json &obj, const char *id, const char *label, const char *key) {
        return colorRowIn(s, obj, id, label, key);
    };
    rows.binding = [&s](const char *id, const char *label, const char *key) {
        std::string &target = std::string_view(key) == "max_var" ? s.max_var : s.value_var;
        bindingField(s, id, label, target, key,
                     std::string_view(key) == "max_var" ? "optional variable" : "entity:player.ammo");
    };
    return rows;
}

void drawPreviewItem(ImDrawList &draw, const PreviewItem &item, const json &resolved,
                     float scale, const UI::Authoring::ThemeTokens &tokens) {
    const json &widget = *item.widget;
    ImVec2 p0 = item.min;
    ImVec2 p1 = item.max;
    const bool visible = resolved.value("visible", true);
    const std::string type = widget.value("type", std::string("text"));
    float opacity = 1.0f;
    float message_scale = 1.0f;
    if (const auto pose = resolved.find("message_pose"); pose != resolved.end()) {
        opacity = pose->value("opacity", 1.0f);
        message_scale = pose->value("scale", 1.0f);
        const float slide = pose->value("slide_y", 0.0f) * scale;
        const float dx = (p1.x - p0.x) * (1.0f - message_scale) * 0.5f;
        const float dy = (p1.y - p0.y) * (1.0f - message_scale) * 0.5f;
        p0 = {p0.x + dx, p0.y + dy + slide};
        p1 = {p1.x - dx, p1.y - dy + slide};
    }

    const ImU32 outline = item.selected
        ? tokens.accent_u32
        : withAlphaU32(tokens.text_muted, 0.50f);

    if (!visible) {
        draw.AddRect(p0, p1, outline, 3.0f);
        draw.AddText(ImVec2(p0.x + 4.0f, p0.y + 3.0f), outline, "Hidden");
        return;
    }

    // One drawing path shared with the runtime HUD (Game::drawHudWidget).
    Game::HudWidget parsed;
    std::string parseError;
    if (Game::HudCanvas::parseWidgetJson(widget, parsed, parseError)) {
        std::string label = resolved.value("text", std::string());
        if (label.empty() && type == "toast") {
            label = "Message preview";
        }
        Game::HudWidgetDraw options;
        options.scale = scale * message_scale;
        options.opacity = opacity;
        options.text = &label;
        options.fraction = resolved.value("fraction", 0.0f);
        options.slots = resolved.value("slots", 0);
        options.filled = resolved.value("filled", 0);
        bool skip = false;
        if (item.selected && type != "toast") {
            PreviewAnimation &anim = previewAnimation();
            if (anim.id != parsed.id) {
                anim.state.reset();
                anim.id = parsed.id;
            }
            const bool has_value = resolved.contains("value");
            const Game::HudAnimPose pose = anim.state.evaluate(
                parsed, ImGui::GetTime(), true, has_value, resolved.value("value", 0.0),
                resolved.value("max", 100.0));
            if (pose.draw) {
                const ImVec2 center((p0.x + p1.x) * 0.5f + pose.dx * scale,
                                    (p0.y + p1.y) * 0.5f + pose.dy * scale);
                const float half_w = (p1.x - p0.x) * 0.5f * pose.scale;
                const float half_h = (p1.y - p0.y) * 0.5f * pose.scale;
                p0 = {center.x - half_w, center.y - half_h};
                p1 = {center.x + half_w, center.y + half_h};
                options.scale *= pose.scale;
                options.opacity *= pose.opacity;
                options.flash = pose.flash;
                options.flash_mix = pose.flash_mix;
            } else {
                skip = true; // exit finished: only the selection box remains
            }
        }
        if (!skip) {
            Game::drawHudWidget(draw, parsed, p0, p1, options);
        }
    } else {
        draw.AddRect(p0, p1, withAlphaU32(tokens.error, 0.9f), 3.0f);
        draw.AddText(ImVec2(p0.x + 4.0f, p0.y + 3.0f), withAlphaU32(tokens.error, 0.9f),
                     parseError.c_str());
    }

    if (item.selected) {
        draw.AddRect(item.min, item.max, outline, 3.0f, 0, 1.5f);
    }
}

void updateGesture(State &s, const UI::Canvas2D::View &view, ImVec2 mouse) {
    const Gesture &gesture = s.gesture;
    const ImVec2 worldMouse = view.screenToWorld(mouse);
    const float dx = worldMouse.x - gesture.world_mouse.x;
    const float dy = worldMouse.y - gesture.world_mouse.y;
    if (gesture.edge_x == 0) {
        s.draft["offset"] = {gesture.offset.x + dx, gesture.offset.y + dy};
    } else {
        const float width = (std::max)(1.0f, gesture.size.x + gesture.edge_x * dx);
        const float height = (std::max)(1.0f, gesture.size.y + gesture.edge_y * dy);
        const float dw = width - gesture.size.x;
        const float dh = height - gesture.size.y;
        float ax = 0.0f;
        float ay = 0.0f;
        Game::hudAnchorNormalized(s.draft.value("anchor", std::string("top_left")), ax, ay);
        // Move the anchored offset so the opposite corner remains stationary.
        s.draft["size"] = {width, height};
        s.draft["offset"] = {gesture.offset.x + dw * (ax - (gesture.edge_x < 0 ? 1.0f : 0.0f)),
                             gesture.offset.y + dh * (ay - (gesture.edge_y < 0 ? 1.0f : 0.0f))};
    }
    s.dirty = s.draft != s.original;
}

void drawPreview(State &s, const json &widgets, const json &preview, float targetHeight) {
    const float width = (std::max)(1.0f, s.canvas_width);
    const float height = (std::max)(1.0f, s.canvas_height);
    const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
    const Theme &theme = ThemeManager::instance().current();

    s.canvas_2d.min_zoom = 0.02f;

    UI::Canvas2D::Options opts;
    opts.height = targetHeight;
    opts.grid_step = 64.0f;
    opts.allow_wheel_zoom = true;
    opts.allow_pan = !s.gesture.active;
    opts.allow_keyboard_shortcuts = !s.gesture.active;
    opts.draw_border = true;
    opts.has_content_bounds = true;
    opts.content_min = ImVec2(0.0f, 0.0f);
    opts.content_max = ImVec2(width, height);
    opts.fit_padding = ImGui::GetFontSize() * 1.25f;

    UI::Canvas2D::View view;
    if (!UI::Canvas2D::begin("hud_canvas_2d", s.canvas_2d, view, opts)) {
        return;
    }

    ImDrawList &draw = *view.draw_list;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool overToolbar = isOverCanvasToolbar(view, s.canvas_2d, mouse);
    const bool pointerOnCanvas = view.hovered && !overToolbar &&
                                 !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
    const ImVec2 worldMouse = view.screenToWorld(mouse);

    const ImVec2 canvasMin = view.worldToScreen(ImVec2(0.0f, 0.0f));
    const ImVec2 canvasMax = view.worldToScreen(ImVec2(width, height));
    const ImU32 stageBg = withAlphaU32(theme.colors.background, 1.0f);
    draw.AddRectFilled(canvasMin, canvasMax, stageBg, 4.0f);
    draw.AddRect(canvasMin, canvasMax, tokens.card_border_u32, 4.0f);

    if (const auto safe = s.snapshot.find("safe_rect"); safe != s.snapshot.end()) {
        const float left = (*safe)[0].get<float>();
        const float top = (*safe)[1].get<float>();
        const ImVec2 safeMin = view.worldToScreen({left, top});
        const ImVec2 safeMax = view.worldToScreen(
            {left + (*safe)[2].get<float>(), top + (*safe)[3].get<float>()});
        draw.AddRect(safeMin, safeMax, withAlphaU32(tokens.accent, 0.65f));
    }

    // 8x8 composition grid inside the HUD canvas bounds.
    const ImU32 gridCol = withAlphaU32(tokens.text_muted, 0.22f);
    for (int i = 1; i < 8; ++i) {
        const float gx = width * static_cast<float>(i) / 8.0f;
        const float gy = height * static_cast<float>(i) / 8.0f;
        draw.AddLine(view.worldToScreen(ImVec2(gx, 0.0f)),
                     view.worldToScreen(ImVec2(gx, height)), gridCol);
        draw.AddLine(view.worldToScreen(ImVec2(0.0f, gy)),
                     view.worldToScreen(ImVec2(width, gy)), gridCol);
    }

    PreviewItem selected;
    const json *under_mouse = nullptr;
    for (std::size_t i = 0; i < widgets.size() && i < preview.size(); ++i) {
        const auto &item = widgets[i];
        const auto &resolved = preview[i];
        const bool is_selected = item.value("id", std::string()) == s.selected_id;
        const auto &style = is_selected && s.dirty ? s.draft : item;
        const auto page = style.value("menu_page", std::string());
        const auto wanted_page = s.preview_page == 0 ? "" : menu_page_ids[s.preview_page];
        if (page != wanted_page) {
            continue;
        }
        if (!s.show_hidden && !is_selected && !resolved.value("visible", true)) {
            continue;
        }
        const auto &rect = resolved["rect"];
        const float rx = rect[0].get<float>();
        const float ry = rect[1].get<float>();
        const float rw = rect[2].get<float>();
        const float rh = rect[3].get<float>();
        const ImVec2 worldMin(rx, ry);
        const ImVec2 worldMax(rx + rw, ry + rh);
        PreviewItem box{
            &item,
            worldMin,
            worldMax,
            view.worldToScreen(worldMin),
            view.worldToScreen(worldMax),
            is_selected,
        };
        drawPreviewItem(draw, {&style, box.world_min, box.world_max, box.min, box.max, box.selected},
                        resolved, view.zoom, tokens);
        if (is_selected) {
            selected = box;
        }
        if (pointerOnCanvas && contains(worldMouse, worldMin, worldMax)) {
            under_mouse = &item;
        }
    }

    int edge_x = 0;
    int edge_y = 0;
    if (selected.widget) {
        float ax = 0.0f;
        float ay = 0.0f;
        Game::hudAnchorNormalized(s.draft.value("anchor", std::string("top_left")), ax, ay);
        // With a parent, the anchor point lies on the parent's rect (resolved by core preview()).
        ImVec2 anchorOrigin(0.0f, 0.0f);
        ImVec2 anchorSize(width, height);
        if (const std::string parentId = s.draft.value("parent", std::string());
            !parentId.empty()) {
            for (const auto &entry : preview) {
                if (entry.value("id", std::string()) == parentId && entry.contains("rect") &&
                    entry["rect"].is_array() && entry["rect"].size() == 4) {
                    anchorOrigin = ImVec2(entry["rect"][0].get<float>(),
                                          entry["rect"][1].get<float>());
                    anchorSize = ImVec2(entry["rect"][2].get<float>(),
                                        entry["rect"][3].get<float>());
                    break;
                }
            }
        }
        const ImVec2 anchorWorld(anchorOrigin.x + ax * anchorSize.x,
                                 anchorOrigin.y + ay * anchorSize.y);
        const ImVec2 pivotWorld(
            selected.world_min.x + ax * (selected.world_max.x - selected.world_min.x),
            selected.world_min.y + ay * (selected.world_max.y - selected.world_min.y));
        const ImVec2 anchor = view.worldToScreen(anchorWorld);
        const ImVec2 pivot = view.worldToScreen(pivotWorld);
        draw.AddLine(anchor, pivot, withAlphaU32(tokens.accent, 0.55f));
        draw.AddCircleFilled(anchor, (std::max)(3.0f, ImGui::GetFontSize() * 0.21f),
                             tokens.accent_u32);

        const float handle = ImGui::GetFontSize() * 0.28f;
        for (const int x : {-1, 1}) {
            for (const int y : {-1, 1}) {
                const ImVec2 worldCorner(
                    x < 0 ? selected.world_min.x : selected.world_max.x,
                    y < 0 ? selected.world_min.y : selected.world_max.y);
                const ImVec2 corner = view.worldToScreen(worldCorner);
                const ImVec2 hMin(corner.x - handle, corner.y - handle);
                const ImVec2 hMax(corner.x + handle, corner.y + handle);
                draw.AddRectFilled(hMin, hMax, tokens.accent_u32, 2.0f);
                if (pointerOnCanvas && contains(mouse, hMin, hMax)) {
                    edge_x = x;
                    edge_y = y;
                }
            }
        }
        if (pointerOnCanvas && !view.panning && !ImGui::IsKeyDown(ImGuiKey_Space)) {
            if (edge_x != 0) {
                ImGui::SetMouseCursor(edge_x == edge_y ? ImGuiMouseCursor_ResizeNWSE
                                                      : ImGuiMouseCursor_ResizeNESW);
                under_mouse = selected.widget;
            } else if (under_mouse) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
            }
        }
    }

    const bool clicked = pointerOnCanvas && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
                         !ImGui::IsKeyDown(ImGuiKey_Space) && !view.panning;
    if (clicked && under_mouse && selectWidget(s, *under_mouse)) {
        ImVec2 startOffset(16.0f, 16.0f);
        ImVec2 startSize(220.0f, 36.0f);
        if (s.draft.contains("offset") && s.draft["offset"].is_array() &&
            s.draft["offset"].size() == 2) {
            startOffset = ImVec2(s.draft["offset"][0].get<float>(),
                                 s.draft["offset"][1].get<float>());
        }
        if (s.draft.contains("size") && s.draft["size"].is_array() &&
            s.draft["size"].size() == 2) {
            startSize = ImVec2(s.draft["size"][0].get<float>(),
                               s.draft["size"][1].get<float>());
        }
        s.gesture = {
            true,
            edge_x,
            edge_y,
            worldMouse,
            startOffset,
            startSize,
        };
    }

    if (s.gesture.active) {
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            s.draft["offset"] = {s.gesture.offset.x, s.gesture.offset.y};
            s.draft["size"] = {s.gesture.size.x, s.gesture.size.y};
            s.dirty = s.draft != s.original;
            s.gesture = {};
        } else {
            const ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
            if (delta.x != 0.0f || delta.y != 0.0f ||
                ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                updateGesture(s, view, mouse);
            }
        }
        if (!view.active) {
            s.gesture = {};
        }
    }

    UI::Canvas2D::end();
}

void drawInspector(State &s, const json &widgets, const json &preview) {
    const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
    if (s.draft.is_null() || s.draft.value("id", std::string()) != s.selected_id) {
        ImGui::TextColored(tokens.text_muted,
                           "Select a widget to edit its authored properties.");
        return;
    }

    const std::string type = s.draft.value("type", std::string("text"));
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(tokens.text, "%s", s.selected_id.c_str());
    ImGui::SameLine();
    if (s.dirty) {
        UI::Authoring::chip("Unsaved", tokens.warning);
    } else {
        UI::Authoring::chip(type.c_str(), tokens.accent);
    }

    const auto resolved = std::find_if(preview.begin(), preview.end(), [&s](const json &item) {
        return item.value("id", std::string()) == s.selected_id;
    });
    if (resolved != preview.end()) {
        const std::string live_text = resolved->value("text", std::string());
        if (!live_text.empty()) {
            ImGui::TextWrapped("Live text: %s", live_text.c_str());
        }
        if (resolved->contains("fraction")) {
            ImGui::TextColored(tokens.text_muted, "Live progress: %.0f%%",
                               (*resolved)["fraction"].get<float>() * 100.0f);
        }
        if (!resolved->value("visible", true)) {
            ImGui::TextColored(tokens.warning, "Hidden in live HUD");
        }
    }

    ImGui::Spacing();

    if (UI::Authoring::beginCard("hud_layout", "Layout & Identity",
                                 {.badge = type.c_str(), .default_open = true})) {
        constexpr const char *types[] = {
            "text", "panel", "progress_bar", "interaction_prompt", "crosshair", "toast", "button",
            "icon", "icon_counter",
        };
        constexpr const char *anchors[] = {
            "top_left", "top_center", "top_right", "middle_left", "center",
            "middle_right", "bottom_left", "bottom_center", "bottom_right",
        };

        int typeIdx = findChoiceIndex(types, type, 0);
        if (UI::Authoring::comboRow("widget_type", "Type", &typeIdx, types,
                                    IM_ARRAYSIZE(types))) {
            s.draft["type"] = types[typeIdx];
            if (std::string_view(types[typeIdx]) != "toast") {
                s.draft.erase("message");
            }
            const int page = findChoiceIndex(menu_page_ids,
                s.draft.value("menu_page", std::string()), 0);
            if (std::string_view(types[typeIdx]) == "button" && page != 0) {
                s.event_type = "hud.menu";
                s.event_target = menu_primary_actions[page];
                s.draft["event_type"] = s.event_type;
                s.draft["event_target"] = s.event_target;
            }
            s.dirty = true;
        }

        // Parent: anchor/offset become relative to the parent's rect (same menu page only).
        {
            std::vector<std::string> parentIds{"(screen)"};
            const std::string thisPage = s.draft.value("menu_page", std::string());
            for (const auto &item : widgets) {
                const std::string id = item.value("id", std::string());
                if (id.empty() || id == s.selected_id ||
                    item.value("menu_page", std::string()) != thisPage) {
                    continue;
                }
                parentIds.push_back(id);
            }
            const std::string currentParent = s.draft.value("parent", std::string());
            int parentIdx = 0;
            for (std::size_t i = 1; i < parentIds.size(); ++i) {
                if (parentIds[i] == currentParent) {
                    parentIdx = static_cast<int>(i);
                    break;
                }
            }
            std::vector<const char *> parentLabels;
            for (const auto &id : parentIds) {
                parentLabels.push_back(id.c_str());
            }
            if (UI::Authoring::comboRow("widget_parent", "Parent", &parentIdx,
                                        parentLabels.data(),
                                        static_cast<int>(parentLabels.size()),
                                        {.tooltip = "Anchor and offset are relative to the "
                                                    "parent's rectangle; safe area is ignored."})) {
                if (parentIdx == 0) {
                    s.draft.erase("parent");
                } else {
                    s.draft["parent"] = parentIds[static_cast<std::size_t>(parentIdx)];
                }
                s.dirty = true;
            }
        }

        const std::string anchor = s.draft.value("anchor", std::string("top_left"));
        int anchorIdx = findChoiceIndex(anchors, anchor, 0);
        if (UI::Authoring::comboRow("widget_anchor", "Anchor", &anchorIdx, anchors,
                                    IM_ARRAYSIZE(anchors))) {
            s.draft["anchor"] = anchors[anchorIdx];
            s.dirty = true;
        }

        bool visible = s.draft.value("visible", true);
        if (UI::Authoring::checkboxRow("widget_visible", "Visible", &visible)) {
            s.draft["visible"] = visible;
            s.dirty = true;
        }
        bool safe_area = s.draft.value("safe_area", false);
        if (UI::Authoring::checkboxRow("widget_safe_area", "Keep inside safe area", &safe_area)) {
            s.draft["safe_area"] = safe_area;
            s.dirty = true;
        }
        int page_index = findChoiceIndex(menu_page_ids,
            s.draft.value("menu_page", std::string()), 0);
        if (UI::Authoring::comboRow("widget_menu_page", "Menu page", &page_index,
                                   menu_page_labels, IM_ARRAYSIZE(menu_page_labels))) {
            s.draft["menu_page"] = page_index == 0 ? "" : menu_page_ids[page_index];
            if ((page_index != 0 || s.event_type == "hud.menu") &&
                s.draft.value("type", std::string()) == "button") {
                s.event_type = "hud.menu";
                s.event_target = menu_primary_actions[page_index];
                s.draft["event_type"] = s.event_type;
                s.draft["event_target"] = s.event_target;
            }
            s.preview_page = page_index;
            s.dirty = true;
        }

        bindingField(s, "visible_expr", "Show when", s.visible_expr, "visible_expr",
                     "var or !scope:var");

        float offset[2] = {16.0f, 16.0f};
        float size[2] = {220.0f, 36.0f};
        if (s.draft.contains("offset") && s.draft["offset"].is_array() &&
            s.draft["offset"].size() == 2) {
            offset[0] = s.draft["offset"][0].get<float>();
            offset[1] = s.draft["offset"][1].get<float>();
        }
        if (s.draft.contains("size") && s.draft["size"].is_array() &&
            s.draft["size"].size() == 2) {
            size[0] = s.draft["size"][0].get<float>();
            size[1] = s.draft["size"][1].get<float>();
        }

        bool offsetChanged = false;
        offsetChanged |= UI::Authoring::floatRow("offset_x", "Offset X", &offset[0], 1.0f,
                                                 -8192.0f, 8192.0f, "%.1f", {.unit = "px"});
        offsetChanged |= UI::Authoring::floatRow("offset_y", "Offset Y", &offset[1], 1.0f,
                                                 -8192.0f, 8192.0f, "%.1f", {.unit = "px"});
        if (offsetChanged) {
            s.draft["offset"] = {offset[0], offset[1]};
            s.dirty = true;
        }

        bool sizeChanged = false;
        sizeChanged |= UI::Authoring::floatRow("size_w", "Width", &size[0], 1.0f,
                                               1.0f, 8192.0f, "%.1f", {.unit = "px"});
        sizeChanged |= UI::Authoring::floatRow("size_h", "Height", &size[1], 1.0f,
                                               1.0f, 8192.0f, "%.1f", {.unit = "px"});
        if (sizeChanged) {
            size[0] = (std::max)(1.0f, size[0]);
            size[1] = (std::max)(1.0f, size[1]);
            s.draft["size"] = {size[0], size[1]};
            s.dirty = true;
        }

        UI::Authoring::endCard();
    }

    if (UI::Authoring::beginCard("hud_style", "Style & Colors", {.default_open = true})) {
        float fontScale = s.draft.value("font_scale", 1.0f);
        if (UI::Authoring::floatRow("font_scale", "Font scale", &fontScale, 0.01f, 0.25f, 6.0f,
                                    "%.2f", {.unit = "x"})) {
            s.draft["font_scale"] = fontScale;
            s.dirty = true;
        }

        if (type != "crosshair") {
            // Box style: written as a "style" object only when different from defaults.
            float padding[2] = {10.0f, 6.0f};
            float radius = 6.0f;
            float borderWidth = 1.0f;
            if (const auto st = s.draft.find("style"); st != s.draft.end() && st->is_object()) {
                if (const auto pad = st->find("padding");
                    pad != st->end() && pad->is_array() && pad->size() == 2 &&
                    (*pad)[0].is_number() && (*pad)[1].is_number()) {
                    padding[0] = (*pad)[0].get<float>();
                    padding[1] = (*pad)[1].get<float>();
                }
                radius = st->value("radius", radius);
                borderWidth = st->value("border_width", borderWidth);
            }
            bool styleChanged = false;
            styleChanged |= UI::Authoring::floatRow("style_pad_x", "Padding X", &padding[0], 0.5f,
                                                    0.0f, 256.0f, "%.1f", {.unit = "px"});
            styleChanged |= UI::Authoring::floatRow("style_pad_y", "Padding Y", &padding[1], 0.5f,
                                                    0.0f, 256.0f, "%.1f", {.unit = "px"});
            styleChanged |= UI::Authoring::floatRow("style_radius", "Corner radius", &radius, 0.5f,
                                                    0.0f, 128.0f, "%.1f", {.unit = "px"});
            styleChanged |= UI::Authoring::floatRow("style_border", "Border width", &borderWidth,
                                                    0.1f, 0.0f, 32.0f, "%.1f", {.unit = "px"});
            // Edits merge into the existing style object so the box rows never wipe the
            // fill / accent / text_effect entries (and vice versa).
            nlohmann::json style = s.draft.contains("style") && s.draft["style"].is_object()
                                       ? s.draft["style"] : nlohmann::json::object();
            if (styleChanged) {
                const bool isDefault = padding[0] == 10.0f && padding[1] == 6.0f &&
                                       radius == 6.0f && borderWidth == 1.0f;
                if (isDefault) {
                    style.erase("padding");
                    style.erase("radius");
                    style.erase("border_width");
                } else {
                    style["padding"] = {padding[0], padding[1]};
                    style["radius"] = radius;
                    style["border_width"] = borderWidth;
                }
            }

            constexpr const char *fills[] = {"solid", "fade_right", "fade_left", "fade_up",
                                             "fade_down"};
            constexpr const char *fillLabels[] = {"Solid", "Fade right", "Fade left", "Fade up",
                                                  "Fade down"};
            int fillIdx = findChoiceIndex(fills, style.value("fill", std::string("solid")), 0);
            if (UI::Authoring::segmentedRow("style_fill", "Backdrop fill", &fillIdx, fillLabels,
                                            IM_ARRAYSIZE(fillLabels))) {
                if (fillIdx == 0) {
                    style.erase("fill");
                    style.erase("fill_end");
                } else {
                    style["fill"] = fills[fillIdx];
                }
                styleChanged = true;
            }
            if (style.contains("fill")) {
                styleChanged |= colorRowIn(s, style, "style_fill_end", "Fade end colour",
                                           "fill_end",
                                           "Colour the backdrop fades to (default: the "
                                           "background colour, fully transparent)");
            }

            constexpr const char *sides[] = {"", "left", "right", "top", "bottom"};
            constexpr const char *sideLabels[] = {"None", "Left", "Right", "Top", "Bottom"};
            nlohmann::json accent = style.contains("accent") && style["accent"].is_object()
                                        ? style["accent"] : nlohmann::json::object();
            int sideIdx = findChoiceIndex(sides, accent.value("side", std::string()), 0);
            bool accentChanged = UI::Authoring::segmentedRow(
                "style_accent", "Accent bar", &sideIdx, sideLabels, IM_ARRAYSIZE(sideLabels));
            if (sideIdx != 0) {
                float accentWidth = accent.value("width", 3.0f);
                accentChanged |= UI::Authoring::floatRow("style_accent_w", "Accent width",
                                                         &accentWidth, 0.1f, 0.5f, 64.0f,
                                                         "%.1f", {.unit = "px"});
                accent["side"] = sides[sideIdx];
                accent["width"] = accentWidth;
                if (!accent.contains("color")) {
                    accent["color"] = {1.0f, 1.0f, 1.0f, 1.0f};
                }
                accentChanged |= colorRowIn(s, accent, "style_accent_c", "Accent colour",
                                            "color");
            }
            if (accentChanged) {
                if (sideIdx == 0) {
                    style.erase("accent");
                } else {
                    style["accent"] = accent;
                }
                styleChanged = true;
            }

            if (type != "panel") {
                constexpr const char *effects[] = {"none", "shadow", "outline"};
                constexpr const char *effectLabels[] = {"None", "Shadow", "Outline"};
                const char *defaultEffect = type == "text" ? "shadow" : "none";
                nlohmann::json effect =
                    style.contains("text_effect") && style["text_effect"].is_object()
                        ? style["text_effect"] : nlohmann::json::object();
                int effectIdx = findChoiceIndex(
                    effects, effect.value("mode", std::string(defaultEffect)),
                    type == "text" ? 1 : 0);
                bool effectChanged = UI::Authoring::segmentedRow(
                    "style_text_fx", "Text effect", &effectIdx, effectLabels,
                    IM_ARRAYSIZE(effectLabels));
                if (effectIdx != 0) {
                    float offset = effect.value("offset", 1.5f);
                    effectChanged |= UI::Authoring::floatRow("style_text_fx_o", "Effect offset",
                                                             &offset, 0.05f, 0.1f, 16.0f,
                                                             "%.2f", {.unit = "px"});
                    effect["offset"] = offset;
                    if (!effect.contains("color")) {
                        effect["color"] = {0.0f, 0.0f, 0.0f, 170.0f / 255.0f};
                    }
                    effectChanged |= colorRowIn(s, effect, "style_text_fx_c", "Effect colour",
                                                "color");
                }
                if (effectChanged) {
                    effect["mode"] = effects[effectIdx];
                    if (!effect.contains("color")) {
                        effect["color"] = {0.0f, 0.0f, 0.0f, 170.0f / 255.0f};
                    }
                    if (!effect.contains("offset")) {
                        effect["offset"] = 1.5f;
                    }
                    style["text_effect"] = effect;
                    styleChanged = true;
                }
            }

            if (styleChanged) {
                if (style.empty()) {
                    s.draft.erase("style");
                } else {
                    s.draft["style"] = std::move(style);
                }
                s.dirty = true;
            }
        }

        if (type != "crosshair" && type != "panel") {
            constexpr const char *valigns[] = {"top", "middle", "bottom"};
            constexpr const char *valignLabels[] = {"Top", "Middle", "Bottom"};
            int valignIdx = findChoiceIndex(valigns,
                s.draft.value("text_valign", std::string("middle")), 1);
            if (UI::Authoring::segmentedRow("text_valign", "Text vertical align", &valignIdx,
                                            valignLabels, IM_ARRAYSIZE(valignLabels))) {
                if (valignIdx == 1) {
                    s.draft.erase("text_valign");
                } else {
                    s.draft["text_valign"] = valigns[valignIdx];
                }
                s.dirty = true;
            }
        }

        if (type != "crosshair" && type != "panel") {
            constexpr const char *alignments[] = {"left", "center", "right"};
            constexpr const char *alignLabels[] = {"Left", "Center", "Right"};
            const std::string align = s.draft.value("text_align", std::string("left"));
            int alignIdx = findChoiceIndex(alignments, align, 0);
            if (UI::Authoring::segmentedRow("text_align", "Text alignment", &alignIdx,
                                            alignLabels, IM_ARRAYSIZE(alignLabels))) {
                s.draft["text_align"] = alignments[alignIdx];
                s.dirty = true;
            }

            bool wrap = s.draft.value("text_wrap", false);
            if (UI::Authoring::checkboxRow("text_wrap", "Wrap text", &wrap)) {
                s.draft["text_wrap"] = wrap;
                s.dirty = true;
            }
        }

        if (type != "panel") {
            colorRow(s, "color", type == "crosshair" ? "Crosshair color" : "Text / Foreground",
                     "color", "Primary foreground or text color");
        }
        if (type == "crosshair") {
            constexpr const char *styles[] = {"classic", "gap", "hit"};
            constexpr const char *labels[] = {"Classic", "Gapped arms", "Hit marker"};
            int styleIdx = findChoiceIndex(styles,
                s.draft.value("crosshair_style", std::string("classic")), 0);
            if (UI::Authoring::comboRow("crosshair_style", "Crosshair style", &styleIdx,
                                        labels, IM_ARRAYSIZE(labels))) {
                s.draft["crosshair_style"] = styles[styleIdx];
                s.dirty = true;
            }
        }
        if (type != "crosshair") {
            colorRow(s, "bg_color", "Background", "bg_color", "Widget panel fill color");
            colorRow(s, "border_color", "Border", "border_color", "Widget outline color");
        }
        if (type == "progress_bar" || type == "button") {
            colorRow(s, "fill_color",
                     type == "button" ? "Hover fill" : "Fill color",
                     "fill_color",
                     type == "button"
                         ? "Background fill when hovered"
                         : "Progress bar active fill color");
        }

        UI::Authoring::endCard();
    }

    if (type != "crosshair" && type != "toast" && type != "panel") {
        if (UI::Authoring::beginCard("hud_text", "Text & Bindings", {.default_open = true})) {
            textField(s);
            UI::Authoring::endCard();
        }
    }

    if (type == "progress_bar") {
        if (UI::Authoring::beginCard("hud_progress", "Progress Binding",
                                     {.default_open = true})) {
            bindingField(s, "value_var", "Value", s.value_var, "value_var", "entity:player.health");
            bindingField(s, "max_var", "Maximum", s.max_var, "max_var", "optional variable");
            float maxValue = static_cast<float>(s.draft.value("max_value", 100.0));
            if (UI::Authoring::floatRow("max_value", "Max value", &maxValue, 1.0f, 0.001f,
                                        1000000.0f, "%.2f")) {
                s.draft["max_value"] = static_cast<double>((std::max)(0.001f, maxValue));
                s.dirty = true;
            }
            UI::Authoring::endCard();
        }
    }

    if (type == "icon" || type == "icon_counter") {
        const HudCanvasEditorUI::IconAnimRows rows = iconAnimRows(s);
        if (HudCanvasEditorUI::drawIconCard(s.draft, type, rows)) {
            s.dirty = true;
        }
        if (type == "icon_counter" && HudCanvasEditorUI::drawCounterCard(s.draft, rows)) {
            s.dirty = true;
        }
    }
    if (type != "toast") {
        std::string preview_kind;
        if (HudCanvasEditorUI::drawAnimationCard(s.draft, type, iconAnimRows(s), preview_kind)) {
            s.dirty = true;
        }
        if (!preview_kind.empty()) {
            PreviewAnimation &anim = previewAnimation();
            if (anim.id != s.selected_id) {
                anim.state.reset();
                anim.id = s.selected_id;
            }
            anim.state.trigger(preview_kind, 0.0);
        }
    }

    if (type == "toast") {
        if (UI::Authoring::beginCard("hud_toast", "Message Timing & Effects",
                                     {.default_open = true})) {
            if (ImGui::Button(s.preview_message_playing ? "Pause preview" : "Play preview")) {
                if (!s.preview_message_playing && s.message_time_s >= 3.0f) {
                    s.message_time_s = 0.0f;
                }
                s.preview_message_playing = !s.preview_message_playing;
            }
            ImGui::SameLine();
            if (ImGui::Button("Restart preview")) {
                s.message_time_s = 0.0f;
                s.preview_message_playing = true;
            }

            if (UI::Authoring::sliderFloatRow("message_time", "Preview time", &s.message_time_s,
                                              0.0f, 3.0f, "%.2f", {.unit = "s"})) {
                s.preview_message_playing = false;
            }

            json message = s.draft.value("message", json::object());
            const auto msgField = [&](const char *id, const char *label, const char *key,
                                      float fallback, float minimum, float maximum, float speed,
                                      const char *unit) {
                float value = message.value(key, fallback);
                if (UI::Authoring::floatRow(id, label, &value, speed, minimum, maximum, "%.2f",
                                            {.unit = unit})) {
                    message[key] = std::clamp(value, minimum, maximum);
                    s.draft["message"] = message;
                    s.dirty = true;
                }
            };
            msgField("fade_in_s", "Fade in", "fade_in_s", 0.0f, 0.0f, 10.0f, 0.02f, "s");
            msgField("fade_out_s", "Fade out", "fade_out_s", 0.4f, 0.0f, 10.0f, 0.02f, "s");
            msgField("slide_y", "Vertical slide", "slide_y", 0.0f, -1024.0f, 1024.0f, 1.0f, "px");
            msgField("entry_scale", "Entry scale", "entry_scale", 1.0f, 0.1f, 3.0f, 0.01f, "x");
            UI::Authoring::endCard();
        }
    }

    if (type == "button") {
        if (UI::Authoring::beginCard("hud_button", "Button Action", {.default_open = true})) {
            if (s.event_type == "hud.menu") {
                const int page = findChoiceIndex(menu_page_ids,
                    s.draft.value("menu_page", std::string()), 0);
                const char *actions[] = {
                    menu_primary_actions[page],
                    page == 1 ? "continue" : (page == 3 ? "toggle_hud" : "settings"),
                    "settings"};
                const int count = page == 1 ? 3 : (page == 0 ? 1 : 2);
                int action = findChoiceIndex(actions, s.event_target, 0);
                if (UI::Authoring::comboRow("menu_action", "Menu action", &action, actions, count)) {
                    s.event_target = actions[action];
                    s.draft["event_target"] = s.event_target;
                    s.dirty = true;
                }
            } else {
                const std::vector<std::string> events = registeredEventCandidates();
                if (UI::Authoring::referencePickerRow(
                    "event_type_pick", "Event type", s.event_type, events, "Custom / None",
                    {.tooltip = "Registered Game module event types"})) {
                    s.draft["event_type"] = s.event_type;
                    s.dirty = true;
                }
                if (UI::Authoring::textRow(
                    "event_type_custom", "Custom event", s.event_type, "interaction.use",
                    {.tooltip = "Enter a custom event string or override the picked event"})) {
                    s.draft["event_type"] = s.event_type;
                    s.dirty = true;
                }
                if (UI::Authoring::textRow("event_target", "Event target", s.event_target,
                                           "optional target id")) {
                    s.draft["event_target"] = s.event_target;
                    s.dirty = true;
                }
            }
            UI::Authoring::endCard();
        }
    }

    ImGui::Spacing();
    ImGui::BeginDisabled(!s.dirty || s.gesture.active);
    if (ImGui::Button("Apply changes")) {
        const auto current = std::find_if(widgets.begin(), widgets.end(), [&s](const json &item) {
            return item.value("id", std::string{}) == s.selected_id;
        });
        if (current == widgets.end() || *current != s.original) {
            s.error = "This widget changed. Revert the local draft before editing again.";
        } else if (applyWidget(s, s.draft)) {
            loadSelectionById(s, s.selected_id);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Revert changes")) {
        loadSelectionById(s, s.selected_id);
        s.error.clear();
    }
    ImGui::EndDisabled();

    if (ImGui::GetContentRegionAvail().x >= ImGui::GetFontSize() * 26.0f) {
        ImGui::SameLine();
    }
    ImGui::BeginDisabled(s.dirty);
    if (ImGui::Button("Remove widget")) {
        ImGui::OpenPopup("Remove widget?");
    }
    ImGui::EndDisabled();

    if (ImGui::BeginPopupModal("Remove widget?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextWrapped("Remove %s from the HUD?", s.selected_id.c_str());
        json output;
        if (ImGui::Button("Remove")) {
            const auto result = rtapi::hudCommand("remove_widget", {{"id", s.selected_id}}, output);
            report(s, result);
            if (result.ok) {
                s.selected_id.clear();
                s.draft = nullptr;
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

std::string uniqueWidgetId(const json &widgets, const char *base) {
    std::string id(base);
    int suffix = 1;
    while (std::any_of(widgets.begin(), widgets.end(), [&id](const json &item) {
        return item.value("id", std::string()) == id;
    })) {
        id = std::string(base) + "_" + std::to_string(suffix++);
    }
    return id;
}

void drawTopBar(State &s, const json &widgets, const UI::Authoring::ThemeTokens &tokens) {
    const float font = ImGui::GetFontSize();
    const ImGuiStyle &style = ImGui::GetStyle();
    const float rowScreenMaxX = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float frameH = ImGui::GetFrameHeight();

    const auto sameLineIfFits = [&](float neededWidth) {
        const float prevRightX = ImGui::GetItemRectMax().x;
        if (prevRightX + style.ItemSpacing.x + neededWidth <= rowScreenMaxX) {
            ImGui::SameLine();
            return true;
        }
        return false;
    };

    ImGui::BeginDisabled(s.dirty);
    if (ImGui::Button("Add Player Menu")) {
        json output;
        const auto result = rtapi::hudCommand("apply_template",
            {{"template", "player_menu"}}, output);
        report(s, result);
        if (result.ok) {
            s.preview_page = 1;
            loadSelectionById(s, "menu_main_title");
        }
    }
    sameLineIfFits(ImGui::CalcTextSize("+ Text").x + style.FramePadding.x * 2.0f);
    if (ImGui::Button("+ Text")) {
        const std::string id = uniqueWidgetId(widgets, "hud_text");
        const json widget{{"id", id},
                          {"type", "text"},
                          {"anchor", "top_left"},
                          {"text", "New HUD text"}};
        if (applyWidget(s, widget)) {
            loadSelectionById(s, id);
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Add text widget");
    }

    const float progressBtnW = ImGui::CalcTextSize("+ Progress").x + style.FramePadding.x * 2.0f;
    sameLineIfFits(progressBtnW);
    if (ImGui::Button("+ Progress")) {
        const std::string id = uniqueWidgetId(widgets, "hud_progress");
        const json widget{{"id", id},
                          {"type", "progress_bar"},
                          {"anchor", "top_left"},
                          {"size", {220.0f, 24.0f}},
                          {"value_var", "entity:player.health"},
                          {"max_value", 100.0}};
        if (applyWidget(s, widget)) {
            loadSelectionById(s, id);
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Add progress bar widget");
    }

    const float msgBtnW = ImGui::CalcTextSize("+ Message").x + style.FramePadding.x * 2.0f;
    sameLineIfFits(msgBtnW);
    if (ImGui::Button("+ Message")) {
        const std::string id = uniqueWidgetId(widgets, "hud_message");
        const json widget{{"id", id},
                          {"type", "toast"},
                          {"anchor", "top_center"},
                          {"size", {360.0f, 48.0f}},
                          {"message",
                           {{"fade_in_s", 0.2f},
                            {"fade_out_s", 0.4f},
                            {"slide_y", -24.0f},
                            {"entry_scale", 0.9f}}}};
        if (applyWidget(s, widget)) {
            loadSelectionById(s, id);
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Add toast message widget");
    }
    ImGui::EndDisabled();

    const float presetW = font * 7.8f;
    const float dividerW = 1.0f + style.ItemSpacing.x;
    if (sameLineIfFits(dividerW + presetW)) {
        const ImVec2 divPos = ImGui::GetCursorScreenPos();
        const float divX = std::floor(divPos.x) + 0.5f;
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(divX, divPos.y + 2.0f),
            ImVec2(divX, divPos.y + frameH - 2.0f),
            withAlphaU32(tokens.card_border, 0.85f),
            1.0f);
        ImGui::Dummy(ImVec2(1.0f, frameH));
        ImGui::SameLine();
    }

    const char *presetLabels[IM_ARRAYSIZE(presets)]{};
    for (int i = 0; i < IM_ARRAYSIZE(presets); ++i) {
        presetLabels[i] = presets[i].label;
    }
    ImGui::SetNextItemWidth(presetW);
    if (ImGui::Combo("##hud_preset", &s.preset, presetLabels, IM_ARRAYSIZE(presets))) {
        s.canvas_width = presets[s.preset].width;
        s.canvas_height = presets[s.preset].height;
        s.gesture = {};
        s.canvas_2d.initialized = false;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Canvas resolution preset");
    }

    const float dimInputW = font * 4.2f;
    const float crossW = ImGui::CalcTextSize("x").x;
    const float dimsGroupW = dimInputW * 2.0f + crossW + style.ItemSpacing.x * 0.9f;
    sameLineIfFits(dimsGroupW);

    int canvasW = static_cast<int>(std::lround(s.canvas_width));
    ImGui::SetNextItemWidth(dimInputW);
    const bool wSubmitted = ImGui::InputInt(
        "##hud_canvas_w", &canvasW, 0, 0, ImGuiInputTextFlags_EnterReturnsTrue);
    const bool wCommitted = wSubmitted || ImGui::IsItemDeactivatedAfterEdit();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Target canvas width (px)");
    }
    if (wCommitted) {
        const float nextW = static_cast<float>(std::clamp(canvasW, 1, 8192));
        if (std::abs(nextW - s.canvas_width) > 0.5f) {
            s.canvas_width = nextW;
            s.gesture = {};
            s.canvas_2d.initialized = false;
        }
    }

    ImGui::SameLine(0.0f, style.ItemSpacing.x * 0.45f);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(tokens.text_muted, "x");
    ImGui::SameLine(0.0f, style.ItemSpacing.x * 0.45f);

    int canvasH = static_cast<int>(std::lround(s.canvas_height));
    ImGui::SetNextItemWidth(dimInputW);
    const bool hSubmitted = ImGui::InputInt(
        "##hud_canvas_h", &canvasH, 0, 0, ImGuiInputTextFlags_EnterReturnsTrue);
    const bool hCommitted = hSubmitted || ImGui::IsItemDeactivatedAfterEdit();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Target canvas height (px)");
    }
    if (hCommitted) {
        const float nextH = static_cast<float>(std::clamp(canvasH, 1, 8192));
        if (std::abs(nextH - s.canvas_height) > 0.5f) {
            s.canvas_height = nextH;
            s.gesture = {};
            s.canvas_2d.initialized = false;
        }
    }

    const float hiddenW =
        frameH + style.ItemInnerSpacing.x + ImGui::CalcTextSize("Hidden").x;
    sameLineIfFits(hiddenW);
    ImGui::Checkbox("Hidden", &s.show_hidden);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Show hidden widgets");
    }

    const float optionsW = ImGui::CalcTextSize("Options...").x + style.FramePadding.x * 2.0f;
    if (sameLineIfFits(optionsW)) {
        const float extraSpace =
            rowScreenMaxX - (ImGui::GetItemRectMax().x + style.ItemSpacing.x + optionsW);
        if (extraSpace > 0.0f) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + extraSpace);
        }
    }
    if (ImGui::Button("Options...")) {
        ImGui::OpenPopup("hud_canvas_options");
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Viewport and preview options");
    }

    if (ImGui::BeginPopup("hud_canvas_options")) {
        ImGui::SetNextItemWidth(font * 10.0f);
        ImGui::SliderFloat("Preview height", &s.preview_height_em, 6.0f, 30.0f, "%.0f rows");
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Canvas height in stacked (narrow) layout");
        }
        ImGui::Checkbox("Background grid", &s.canvas_2d.show_grid);
        ImGui::Checkbox("Corner toolbar", &s.canvas_2d.show_toolbar);
        ImGui::Separator();
        if (ImGui::Button("Reset Zoom / Fit")) {
            s.canvas_2d.pan = ImVec2(0.0f, 0.0f);
            s.canvas_2d.zoom = 1.0f;
            s.canvas_2d.initialized = false;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("1:1")) {
            s.canvas_2d.pan = ImVec2(0.0f, 0.0f);
            s.canvas_2d.zoom = 1.0f;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void drawWidgetListItems(State &s, const json &widgets, const UI::Authoring::ThemeTokens &tokens) {
    if (widgets.empty()) {
        ImGui::TextColored(tokens.text_muted, "No widgets yet");
        return;
    }
    for (const auto &widget : widgets) {
        const auto id = widget.value("id", std::string("(unnamed)"));
        const auto type = widget.value("type", std::string("text"));
        const std::string label = id + " [" + type + "]";
        if (ImGui::Selectable(label.c_str(), id == s.selected_id)) {
            selectWidget(s, widget);
        }
    }
}

bool drawPaneHeader(const char *title,
                    const char *btnLabel,
                    const char *btnTooltip,
                    const UI::Authoring::ThemeTokens &tokens) {
    const ImGuiStyle &style = ImGui::GetStyle();
    const float btnSide = ImGui::GetFrameHeight();
    const float availW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float titleMaxW = (std::max)(1.0f, availW - btnSide - style.ItemSpacing.x);
    const float startX = ImGui::GetCursorPosX();
    const ImVec2 titleScreenMin = ImGui::GetCursorScreenPos();
    const ImVec2 titleScreenMax(titleScreenMin.x + titleMaxW, titleScreenMin.y + btnSide);

    ImGui::PushClipRect(titleScreenMin, titleScreenMax, true);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(tokens.text, "%s", title);
    ImGui::PopClipRect();

    ImGui::SameLine(startX + availW - btnSide);
    const bool clicked = ImGui::Button(btnLabel, ImVec2(btnSide, btnSide));
    if (btnTooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("%s", btnTooltip);
    }
    return clicked;
}

bool drawVerticalSplitter(const char *id,
                          ImVec2 pos,
                          float width,
                          float height,
                          const UI::Authoring::ThemeTokens &tokens,
                          float &deltaX) {
    deltaX = 0.0f;
    ImGui::SetCursorPos(pos);
    const ImVec2 screenMin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(id, ImVec2(width, height));
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    if (hovered || active) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }
    const bool dragged = active && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f);
    if (dragged) {
        deltaX = ImGui::GetIO().MouseDelta.x;
    }

    const ImU32 lineCol = active
        ? tokens.accent_u32
        : (hovered
               ? withAlphaU32(tokens.accent, 0.75f)
               : withAlphaU32(tokens.card_border, 0.70f));
    const float lineX = std::floor(screenMin.x + width * 0.5f) + 0.5f;
    const float thickness = (hovered || active) ? 2.0f : 1.0f;
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(lineX, screenMin.y + 4.0f),
        ImVec2(lineX, screenMin.y + height - 4.0f),
        lineCol,
        thickness);
    return dragged;
}

void drawLeftPane(State &s,
                  const json &widgets,
                  ImVec2 pos,
                  float width,
                  float height,
                  const UI::Authoring::ThemeTokens &tokens) {
    ImGui::SetCursorPos(pos);
    if (s.left_collapsed) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 6.0f));
        ImGui::BeginChild("hud_widget_list_pane", ImVec2(width, height), true,
                          ImGuiWindowFlags_NoScrollbar);
        const ImVec2 stripMin = ImGui::GetWindowPos();
        const ImVec2 stripSize = ImGui::GetWindowSize();
        const float btnSide = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        if (ImGui::Button(">##expand_left", ImVec2(btnSide, ImGui::GetFrameHeight()))) {
            s.left_collapsed = false;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Expand widget list");
        }

        char countText[16];
        std::snprintf(countText, sizeof(countText), "%zu", widgets.size());
        const ImVec2 textSize = ImGui::CalcTextSize(countText);
        const float badgePadX = ImGui::GetFontSize() * 0.30f;
        const float badgePadY = ImGui::GetFontSize() * 0.18f;
        const float badgeW = (std::min)(stripSize.x - 4.0f, textSize.x + badgePadX * 2.0f);
        const float badgeH = textSize.y + badgePadY * 2.0f;
        const float headerBottom = ImGui::GetItemRectMax().y;
        const float centerY = (std::max)(
            headerBottom + badgeH * 0.5f + 6.0f,
            stripMin.y + stripSize.y * 0.5f);
        const ImVec2 badgeMin(stripMin.x + (stripSize.x - badgeW) * 0.5f,
                              centerY - badgeH * 0.5f);
        const ImVec2 badgeMax(badgeMin.x + badgeW, badgeMin.y + badgeH);
        ImDrawList *drawList = ImGui::GetWindowDrawList();
        drawList->AddRectFilled(badgeMin, badgeMax, tokens.card_header_bg_u32, tokens.rounding);
        drawList->AddRect(badgeMin, badgeMax, tokens.card_border_u32, tokens.rounding);
        drawList->AddText(
            ImVec2(stripMin.x + (stripSize.x - textSize.x) * 0.5f,
                   centerY - textSize.y * 0.5f),
            tokens.text_u32,
            countText);
        if (ImGui::IsMouseHoveringRect(badgeMin, badgeMax)) {
            ImGui::SetTooltip("Widgets: %zu", widgets.size());
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        return;
    }

    ImGui::BeginChild("hud_widget_list_pane", ImVec2(width, height), true,
                      ImGuiWindowFlags_NoScrollbar);
    if (drawPaneHeader("Widgets", "<##collapse_left", "Collapse widget list", tokens)) {
        s.left_collapsed = true;
    }
    ImGui::Separator();
    ImGui::BeginChild("hud_widget_list", ImVec2(0.0f, 0.0f), false);
    drawWidgetListItems(s, widgets, tokens);
    ImGui::EndChild();
    ImGui::EndChild();
}

void drawRightPane(State &s,
                   const json &widgets,
                   const json &preview,
                   ImVec2 pos,
                   float width,
                   float height,
                   const UI::Authoring::ThemeTokens &tokens) {
    ImGui::SetCursorPos(pos);
    if (s.right_collapsed) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 6.0f));
        ImGui::BeginChild("hud_widget_inspector", ImVec2(width, height), true,
                          ImGuiWindowFlags_NoScrollbar);
        const float btnSide = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        if (ImGui::Button("<##expand_right", ImVec2(btnSide, ImGui::GetFrameHeight()))) {
            s.right_collapsed = false;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Expand inspector");
        }
        if (s.dirty) {
            const ImVec2 stripMin = ImGui::GetWindowPos();
            const ImVec2 stripSize = ImGui::GetWindowSize();
            const float radius = (std::max)(3.5f, ImGui::GetFontSize() * 0.24f);
            const ImVec2 dotPos(stripMin.x + stripSize.x * 0.5f,
                                ImGui::GetItemRectMax().y + ImGui::GetFontSize());
            ImGui::GetWindowDrawList()->AddCircleFilled(dotPos, radius, tokens.warning_u32);
            if (ImGui::IsMouseHoveringRect(
                    ImVec2(dotPos.x - radius * 2.0f, dotPos.y - radius * 2.0f),
                    ImVec2(dotPos.x + radius * 2.0f, dotPos.y + radius * 2.0f))) {
                ImGui::SetTooltip("Unsaved widget changes");
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        return;
    }

    ImGui::BeginChild("hud_widget_inspector", ImVec2(width, height), true,
                      ImGuiWindowFlags_NoScrollbar);
    const char *headerTitle = s.selected_id.empty() ? "Inspector" : s.selected_id.c_str();
    if (drawPaneHeader(headerTitle, ">##collapse_right", "Collapse inspector", tokens)) {
        s.right_collapsed = true;
    }
    ImGui::Separator();
    ImGui::BeginChild("hud_inspector_scroll", ImVec2(0.0f, 0.0f), false);
    drawInspector(s, widgets, preview);
    ImGui::EndChild();
    ImGui::EndChild();
}

} // namespace

void draw() {
    State &s = state();
    const auto *context = rtapi::boundContext();
    if (!context) {
        return;
    }
    if (context->active_model_path != s.project) {
        s = State{};
        s.project = context->active_model_path;
    }
    if (s.canvas_width <= 0.0f || s.canvas_height <= 0.0f) {
        s.canvas_width = presets[s.preset].width;
        s.canvas_height = presets[s.preset].height;
        s.canvas_2d.initialized = false;
    }
    if (s.preview_message_playing) {
        s.message_time_s = (std::min)(3.0f, s.message_time_s + ImGui::GetIO().DeltaTime);
        s.preview_message_playing = s.message_time_s < 3.0f;
    }
    if (!refresh(s, true)) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, s.error.c_str());
        return;
    }

    if (!s.error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, s.error.c_str());
    }

    const json widgets = s.snapshot.value("widgets", json::array());
    const json preview = s.snapshot.value("preview", json::array());
    if (!s.dirty && !s.gesture.active && !s.selected_id.empty()) {
        const std::string selected_id = s.selected_id;
        for (const auto &widget : widgets) {
            if (widget.value("id", std::string()) == selected_id && widget != s.original) {
                loadSelection(s, widget);
                break;
            }
        }
    }

    const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
    const float font = ImGui::GetFontSize();
    const ImGuiStyle &style = ImGui::GetStyle();

    drawTopBar(s, widgets, tokens);
    UI::Authoring::comboRow("preview_menu_page", "Preview page", &s.preview_page,
                            menu_page_labels, IM_ARRAYSIZE(menu_page_labels));
    constexpr const char *cutouts[] = {"Standard margins", "Left cutout", "Top cutout"};
    UI::Authoring::comboRow("preview_cutout", "Preview safe area", &s.preview_cutout,
                            cutouts, IM_ARRAYSIZE(cutouts));
    ImGui::Separator();

    const char *hintText = "Drag to move. Drag corners to resize. Esc cancels. "
                           "Wheel zooms, Middle or Space+Drag pans, F fits, 1 resets 1:1.";

    const ImVec2 areaAvail = ImGui::GetContentRegionAvail();
    const float availW = (std::max)(1.0f, areaAvail.x);
    const float availH = (std::max)(1.0f, areaAvail.y);
    const bool wideLayout = availW >= font * 42.0f;

    if (wideLayout) {
        const float dpiScale = (std::max)(0.85f, font / 14.0f);
        const float minLeftW = 120.0f * dpiScale;
        const float maxLeftW = 360.0f * dpiScale;
        const float minRightW = 220.0f * dpiScale;
        const float maxRightW = 520.0f * dpiScale;
        s.left_width = std::clamp(s.left_width, minLeftW, maxLeftW);
        s.right_width = std::clamp(s.right_width, minRightW, maxRightW);

        const float collapsedStripW = (std::max)(28.0f, ImGui::GetFrameHeight() + 8.0f);
        const float splitterW = 6.0f;
        const float leftGapW = s.left_collapsed ? style.ItemSpacing.x : splitterW;
        const float rightGapW = s.right_collapsed ? style.ItemSpacing.x : splitterW;
        const float minCenterW = font * 12.0f;

        float leftPaneW = s.left_collapsed ? collapsedStripW : s.left_width;
        float rightPaneW = s.right_collapsed ? collapsedStripW : s.right_width;
        const float maxSidesW = (std::max)(0.0f, availW - leftGapW - rightGapW - minCenterW);
        if (leftPaneW + rightPaneW > maxSidesW) {
            const float fixedW =
                (s.left_collapsed ? leftPaneW : 0.0f) +
                (s.right_collapsed ? rightPaneW : 0.0f);
            const float expandedBudget = (std::max)(0.0f, maxSidesW - fixedW);
            const float expandedSum =
                (s.left_collapsed ? 0.0f : leftPaneW) +
                (s.right_collapsed ? 0.0f : rightPaneW);
            if (expandedSum > 1.0f) {
                const float ratio = expandedBudget / expandedSum;
                if (!s.left_collapsed) {
                    leftPaneW *= ratio;
                }
                if (!s.right_collapsed) {
                    rightPaneW *= ratio;
                }
            }
        }

        const float centerW =
            (std::max)(1.0f, availW - leftPaneW - rightPaneW - leftGapW - rightGapW);

        const float startX = ImGui::GetCursorPosX();
        const float rowY = ImGui::GetCursorPosY();
        const float leftX = startX;
        const float leftSplitX = leftX + leftPaneW;
        const float centerX = leftSplitX + leftGapW;
        const float rightSplitX = centerX + centerW;
        const float rightX = rightSplitX + rightGapW;

        drawLeftPane(s, widgets, ImVec2(leftX, rowY), leftPaneW, availH, tokens);

        if (!s.left_collapsed) {
            float deltaX = 0.0f;
            if (drawVerticalSplitter("##hud_left_splitter", ImVec2(leftSplitX, rowY),
                                     splitterW, availH, tokens, deltaX)) {
                s.left_width = std::clamp(s.left_width + deltaX, minLeftW, maxLeftW);
            }
        }

        ImGui::SetCursorPos(ImVec2(centerX, rowY));
        ImGui::BeginChild("hud_canvas_column", ImVec2(centerW, availH), false,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        const float innerW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        const float hintHeight =
            ImGui::CalcTextSize(hintText, nullptr, false, innerW).y + style.ItemSpacing.y;
        const float innerAvailY = ImGui::GetContentRegionAvail().y;
        const float targetHeight = (std::max)(ImGui::GetFrameHeight() * 4.0f,
                                              innerAvailY - hintHeight);
        drawPreview(s, widgets, preview, targetHeight);
        ImGui::PushStyleColor(ImGuiCol_Text, tokens.text_muted);
        ImGui::TextWrapped("%s", hintText);
        ImGui::PopStyleColor();
        ImGui::EndChild();

        if (!s.right_collapsed) {
            float deltaX = 0.0f;
            if (drawVerticalSplitter("##hud_right_splitter", ImVec2(rightSplitX, rowY),
                                     splitterW, availH, tokens, deltaX)) {
                s.right_width = std::clamp(s.right_width - deltaX, minRightW, maxRightW);
            }
        }

        drawRightPane(s, widgets, preview, ImVec2(rightX, rowY), rightPaneW, availH, tokens);
        return;
    }

    if (ImGui::BeginCombo("Widget", s.selected_id.empty() ? "Select" : s.selected_id.c_str())) {
        drawWidgetListItems(s, widgets, tokens);
        ImGui::EndCombo();
    }

    ImGui::BeginChild("hud_widget_inspector", ImVec2(0.0f, 0.0f), false);
    drawPreview(s, widgets, preview, ImGui::GetFrameHeight() * s.preview_height_em);
    ImGui::PushStyleColor(ImGuiCol_Text, tokens.text_muted);
    ImGui::TextWrapped("%s", hintText);
    ImGui::PopStyleColor();
    ImGui::Separator();
    drawInspector(s, widgets, preview);
    ImGui::EndChild();
}

} // namespace HudCanvasEditorUI
