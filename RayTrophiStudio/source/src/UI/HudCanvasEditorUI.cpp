#include "UI/HudCanvasEditorUI.h"

#include "Api/RtApi.h"
#include "Api/RtApiHud.h"
#include "Game/HudCanvas.h"
#include "UIContext.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <string>

namespace HudCanvasEditorUI {
namespace {

using json = nlohmann::json;

struct State {
    json snapshot;
    std::string selected_id;
    std::string project;
    std::string error;
    std::string dragged_id;
    bool dirty = false;
    json draft;
    json original;
    char type[32]{};
    char anchor[32]{};
    char text[256]{};
    char visible_expr[128]{};
    char value_var[128]{};
    char max_var[128]{};
    char event_type[128]{};
    char event_target[128]{};
};

State &state() {
    static State value;
    return value;
}

void copyText(char *destination, size_t capacity, const json &value, const char *fallback = "") {
    const std::string text = value.is_string() ? value.get<std::string>() : fallback;
    std::snprintf(destination, capacity, "%s", text.c_str());
}

void loadSelection(State &s, const json &widget) {
    s.selected_id = widget.value("id", std::string());
    s.draft = widget;
    s.original = widget;
    copyText(s.type, sizeof(s.type), widget.value("type", std::string("text")));
    copyText(s.anchor, sizeof(s.anchor), widget.value("anchor", std::string("top_left")));
    copyText(s.text, sizeof(s.text), widget.value("text", std::string()));
    copyText(s.visible_expr, sizeof(s.visible_expr), widget.value("visible_expr", std::string()));
    copyText(s.value_var, sizeof(s.value_var), widget.value("value_var", std::string()));
    copyText(s.max_var, sizeof(s.max_var), widget.value("max_var", std::string()));
    copyText(s.event_type, sizeof(s.event_type),
             widget.value("event_type", std::string("interaction.use")));
    copyText(s.event_target, sizeof(s.event_target), widget.value("event_target", std::string()));
    s.dirty = false;
}

void loadSelectionById(State& s, const std::string& id) {
    for (const auto& item : s.snapshot["widgets"]) {
        if (item.value("id", std::string{}) == id) {
            loadSelection(s, item);
            return;
        }
    }
    s.selected_id.clear();
    s.draft = nullptr;
    s.dirty = false;
}

bool refresh(State &s) {
    json output;
    const rtapi::Result result = rtapi::hudCommand("status", json::object(), output);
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

void stringField(State &s, const char *label, char *buffer, size_t capacity, const char *key) {
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputText(label, buffer, capacity)) {
        s.draft[key] = buffer;
        s.dirty = true;
    }
}

void drawPreview(State &s, const json &widgets) {
    constexpr float logical_width = 960.0f;
    constexpr float logical_height = 540.0f;
    const float available_width = (std::max)(320.0f, ImGui::GetContentRegionAvail().x);
    const float scale = (std::min)(available_width / logical_width, 300.0f / logical_height);
    const ImVec2 canvas_size(logical_width * scale, logical_height * scale);

    ImGui::TextDisabled("Canvas preview  960 x 540  |  drag the selected widget");
    ImGui::BeginChild("hud_canvas_preview", ImVec2(0.0f, canvas_size.y + 8.0f), true,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("hud_canvas_surface", canvas_size,
                           ImGuiButtonFlags_MouseButtonLeft);
    const bool canvas_active = ImGui::IsItemActive();
    const bool canvas_clicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);
    ImDrawList *draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(origin, ImVec2(origin.x + canvas_size.x, origin.y + canvas_size.y),
                        IM_COL32(22, 27, 35, 255), 4.0f);
    for (int x = 0; x <= 8; ++x) {
        const float px = origin.x + canvas_size.x * static_cast<float>(x) / 8.0f;
        draw->AddLine(ImVec2(px, origin.y), ImVec2(px, origin.y + canvas_size.y),
                      IM_COL32(55, 62, 73, 100));
    }
    for (int y = 0; y <= 6; ++y) {
        const float py = origin.y + canvas_size.y * static_cast<float>(y) / 6.0f;
        draw->AddLine(ImVec2(origin.x, py), ImVec2(origin.x + canvas_size.x, py),
                      IM_COL32(55, 62, 73, 100));
    }

    json hovered_widget;
    for (const auto &item : widgets) {
        const json &widget = item.value("id", std::string()) == s.selected_id && s.dirty
                                 ? s.draft
                                 : item;
        const float width = widget.value("size", json::array({220.0f, 36.0f}))[0].get<float>();
        const float height = widget.value("size", json::array({220.0f, 36.0f}))[1].get<float>();
        const auto offset = widget.value("offset", json::array({16.0f, 16.0f}));
        const float ox = offset[0].get<float>();
        const float oy = offset[1].get<float>();
        float ax = 0.0f;
        float ay = 0.0f;
        Game::hudAnchorNormalized(widget.value("anchor", std::string("top_left")), ax, ay);
        const float x = logical_width * ax - width * ax + ox;
        const float y = logical_height * ay - height * ay + oy;
        const ImVec2 p0(origin.x + x * scale, origin.y + y * scale);
        const ImVec2 p1(origin.x + (x + width) * scale, origin.y + (y + height) * scale);
        const bool selected = widget.value("id", std::string()) == s.selected_id;
        const ImU32 fill = widget.value("type", std::string("text")) == "progress_bar"
                               ? IM_COL32(54, 142, 100, 220)
                               : IM_COL32(60, 82, 112, 230);
        draw->AddRectFilled(p0, p1, fill, 4.0f);
        draw->AddRect(p0, p1, selected ? IM_COL32(255, 205, 80, 255)
                                      : IM_COL32(160, 180, 205, 180),
                      4.0f, 0, selected ? 2.0f : 1.0f);
        std::string label = widget.value("text", std::string());
        if (label.empty()) {
            label = widget.value("id", std::string("widget"));
        }
        draw->AddText(ImVec2(p0.x + 5.0f, p0.y + 4.0f), IM_COL32(240, 245, 250, 255),
                      label.c_str());
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        const bool mouse_inside = mouse.x >= p0.x && mouse.x <= p1.x && mouse.y >= p0.y &&
                                  mouse.y <= p1.y;
        if (selected && s.dragged_id == s.selected_id && canvas_active &&
            ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
            const ImVec2 delta = ImGui::GetIO().MouseDelta;
            s.draft["offset"] = {ox + delta.x / scale, oy + delta.y / scale};
            s.dirty = true;
        }
        if (mouse_inside && canvas_clicked) {
            hovered_widget = widget;
        }
    }
    if (canvas_clicked && !hovered_widget.is_null()) {
        const std::string id = hovered_widget.value("id", std::string{});
        if (id != s.selected_id) {
            loadSelection(s, hovered_widget);
        }
        s.dragged_id = id;
    } else if (!canvas_active) {
        s.dragged_id.clear();
    }
    ImGui::EndChild();
}

} // namespace

void draw() {
    State &s = state();
    const auto* context = rtapi::boundContext();
    if (!context) {
        return;
    }
    if (context->active_model_path != s.project) {
        s = State{};
        s.project = context->active_model_path;
    }
    if (!refresh(s)) {
        ImGui::TextWrapped("%s", s.error.c_str());
        return;
    }

    if (!s.error.empty()) {
        ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.4f, 1.0f), "%s", s.error.c_str());
    }
    const json widgets = s.snapshot.value("widgets", json::array());
    if (ImGui::Button("Add text")) {
        std::string id = "hud_text";
        int suffix = 1;
        while (std::any_of(widgets.begin(), widgets.end(), [&id](const json &item) {
            return item.value("id", std::string()) == id;
        })) {
            id = "hud_text_" + std::to_string(suffix++);
        }
        json widget{{"id", id}, {"type", "text"}, {"anchor", "top_left"},
                    {"text", "New HUD text"}};
        if (applyWidget(s, widget)) {
            loadSelectionById(s, id);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Add progress")) {
        std::string id = "hud_progress";
        int suffix = 1;
        while (std::any_of(widgets.begin(), widgets.end(), [&id](const json &item) {
            return item.value("id", std::string()) == id;
        })) {
            id = "hud_progress_" + std::to_string(suffix++);
        }
        json widget{{"id", id}, {"type", "progress_bar"},
                    {"anchor", "top_left"}, {"size", {220.0f, 24.0f}},
                    {"value_var", "player.health"}, {"max_value", 100.0}};
        if (applyWidget(s, widget)) {
            loadSelectionById(s, id);
        }
    }
    ImGui::Separator();
    ImGui::BeginChild("hud_widget_list", ImVec2(190.0f, 0.0f), true);
    for (const auto &widget : widgets) {
        const std::string id = widget.value("id", std::string("(unnamed)"));
        const std::string label = id + "  [" + widget.value("type", std::string("text")) + "]";
        if (ImGui::Selectable(label.c_str(), id == s.selected_id)) {
            loadSelection(s, widget);
        }
    }
    ImGui::EndChild();
    ImGui::SameLine();

    ImGui::BeginChild("hud_widget_inspector", ImVec2(0.0f, 0.0f), false);
    drawPreview(s, widgets);
    ImGui::Separator();
    if (s.draft.is_null() || s.draft.value("id", std::string()) != s.selected_id) {
        ImGui::TextDisabled("Select a widget to edit its authored properties.");
        ImGui::EndChild();
        return;
    }
    ImGui::Text("Widget: %s", s.selected_id.c_str());
    stringField(s, "Type", s.type, sizeof(s.type), "type");
    stringField(s, "Anchor", s.anchor, sizeof(s.anchor), "anchor");
    stringField(s, "Text", s.text, sizeof(s.text), "text");
    stringField(s, "Visible expression", s.visible_expr, sizeof(s.visible_expr), "visible_expr");

    float offset[2] = {16.0f, 16.0f};
    float size[2] = {220.0f, 36.0f};
    if (s.draft.contains("offset") && s.draft["offset"].is_array() && s.draft["offset"].size() == 2) {
        offset[0] = s.draft["offset"][0].get<float>();
        offset[1] = s.draft["offset"][1].get<float>();
    }
    if (s.draft.contains("size") && s.draft["size"].is_array() && s.draft["size"].size() == 2) {
        size[0] = s.draft["size"][0].get<float>();
        size[1] = s.draft["size"][1].get<float>();
    }
    if (ImGui::DragFloat2("Offset", offset, 1.0f)) {
        s.draft["offset"] = {offset[0], offset[1]};
        s.dirty = true;
    }
    if (ImGui::DragFloat2("Size", size, 1.0f, 1.0f, 4096.0f)) {
        s.draft["size"] = {size[0], size[1]};
        s.dirty = true;
    }
    float scale = s.draft.value("font_scale", 1.0f);
    if (ImGui::DragFloat("Font scale", &scale, 0.01f, 0.25f, 6.0f)) {
        s.draft["font_scale"] = scale;
        s.dirty = true;
    }
    if (s.draft.value("type", std::string("text")) == "progress_bar") {
        stringField(s, "Value variable", s.value_var, sizeof(s.value_var), "value_var");
        stringField(s, "Max variable", s.max_var, sizeof(s.max_var), "max_var");
        double max_value = s.draft.value("max_value", 100.0);
        if (ImGui::DragScalar("Max value", ImGuiDataType_Double, &max_value, 1.0f, nullptr,
                              nullptr, "%.2f")) {
            s.draft["max_value"] = std::max(0.001, max_value);
            s.dirty = true;
        }
    }
    if (s.draft.value("type", std::string("text")) == "button") {
        stringField(s, "Event type", s.event_type, sizeof(s.event_type), "event_type");
        stringField(s, "Event target", s.event_target, sizeof(s.event_target), "event_target");
    }
    if (ImGui::Button("Apply changes") && s.dirty) {
        const auto current = std::find_if(widgets.begin(), widgets.end(), [&s](const json& item) {
            return item.value("id", std::string{}) == s.selected_id;
        });
        if (current == widgets.end() || *current != s.original) {
            s.error = "This widget changed. Revert the local draft before editing again.";
        } else if (applyWidget(s, s.draft)) {
            loadSelectionById(s, s.selected_id);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Revert changes") && s.dirty) {
        loadSelectionById(s, s.selected_id);
        s.error.clear();
    }
    ImGui::SameLine();
    if (ImGui::Button("Remove widget")) {
        json output;
        report(s, rtapi::hudCommand("remove_widget", json{{"id", s.selected_id}}, output));
        s.selected_id.clear();
    }
    ImGui::EndChild();
}

} // namespace HudCanvasEditorUI
