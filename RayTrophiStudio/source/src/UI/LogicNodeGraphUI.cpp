#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "UI/LogicNodeGraphUI.h"

#include "Api/RtApiScene.h"
#include "Api/RtApiGame.h"
#include "Game/GameDesign.h"
#include "Game/GameEffects.h"
#include "Game/GameModule.h"
#include "Game/GamePools.h"
#include "Game/GameRuntime.h"
#include "UI/AuthoringKit.h"
#include "UI/Canvas2D.h"
#include "imgui.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace LogicNodeGraphUI {
namespace {

using Json = nlohmann::json;

enum class SelectedNodeKind {
    When,
    Action
};

struct EditorState {
    Json last_authored = Json::array();
    Json draft_rules = Json::array();
    bool has_draft = false;
    bool pending_commit = false;
    std::string error_message;

    std::size_t selected_rule_index = 0;
    SelectedNodeKind selected_node_kind = SelectedNodeKind::When;
    std::size_t selected_action_index = 0;

    std::string last_fitted_rule_key;
    UI::Canvas2D::State canvas_state;

    bool left_collapsed = false;
    float left_width = 185.0f;
    bool right_collapsed = false;
    float right_width = 320.0f;
    bool blackboard_open = false;

    std::unordered_map<std::string, ImVec2> node_positions;
    std::string dragging_node_key;
    bool dragging_node_moved = false;

    bool wiring_active = false;
    std::string wiring_rule_id;
    bool wiring_from_when = true;
    std::size_t wiring_from_action = 0;
    ImVec2 wiring_start_world = ImVec2(0.0f, 0.0f);

    bool wire_add_popup_pending = false;
    ImVec2 wire_drop_world = ImVec2(0.0f, 0.0f);

    std::string cond_json_buf;
    std::string cond_json_source;
    std::string cond_json_error;

    std::string action_json_buf;
    std::string action_json_source;
    std::string action_json_error;

    std::string bb_new_name;
    int bb_new_type = 0;
    int bb_new_scope = 0;
    int bb_val_int = 0;
    float bb_val_float = 0.0f;
    bool bb_val_bool = false;
    std::string bb_val_str;
    std::string bb_error;
};

EditorState& editorState() {
    static EditorState state;
    return state;
}

int resizeStringCallback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        str->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = str->data();
    }
    return 0;
}

ImVec4 withAlpha(const ImVec4& color, float alpha) {
    return ImVec4(color.x, color.y, color.z, std::clamp(alpha, 0.0f, 1.0f));
}

ImVec4 lerpColor(const ImVec4& a, const ImVec4& b, float t) {
    const float k = std::clamp(t, 0.0f, 1.0f);
    return ImVec4(
        a.x + (b.x - a.x) * k,
        a.y + (b.y - a.y) * k,
        a.z + (b.z - a.z) * k,
        a.w + (b.w - a.w) * k
    );
}

ImU32 toU32(const ImVec4& color) {
    return ImGui::ColorConvertFloat4ToU32(color);
}

std::string makeUniqueRuleId(const Json& rules, const std::string& base) {
    std::unordered_set<std::string> used;
    if (rules.is_array()) {
        for (const auto& rule : rules) {
            if (rule.is_object() && rule.contains("id") && rule["id"].is_string()) {
                used.insert(rule["id"].get<std::string>());
            }
        }
    }
    const std::string stem = base.empty() ? std::string("rule") : base;
    if (used.find(stem) == used.end()) {
        return stem;
    }
    for (int index = 1; index < 10000; ++index) {
        const std::string candidate = stem + "_" + std::to_string(index);
        if (used.find(candidate) == used.end()) {
            return candidate;
        }
    }
    return stem + "_new";
}

void commitRules(EditorState& state) {
    state.pending_commit = false;
    if (Game::playtestActive()) {
        return;
    }
    Json output;
    const auto result = rtapi::gameRulesV2Command(
        "configure", {{"rules", state.draft_rules}}, output
    );
    if (result.ok) {
        state.error_message.clear();
        if (output.contains("authored") && output["authored"].is_array()) {
            state.last_authored = output["authored"];
            state.draft_rules = state.last_authored;
        } else {
            state.last_authored = state.draft_rules;
        }
    } else {
        state.error_message = result.error;
    }
}

std::vector<std::string> collectRegistryNames(const Json& entries) {
    std::vector<std::string> names;
    if (!entries.is_array()) {
        return names;
    }
    for (const auto& entry : entries) {
        if (!entry.is_object()) {
            continue;
        }
        const std::string type = entry.value("type", std::string{});
        if (!type.empty()) {
            names.push_back(type);
        }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

std::vector<std::string> buildEntityCandidates(const std::vector<std::string>& sceneObjects,
                                               bool includePlaceholders) {
    std::vector<std::string> candidates;
    if (includePlaceholders) {
        candidates.emplace_back("$target");
        candidates.emplace_back("$other");
    }
    for (const auto& name : sceneObjects) {
        candidates.push_back(name);
    }
    return candidates;
}

Json defaultActionJson(const std::string& type) {
    if (type == "hud.toast") {
        return {{"type", type}, {"text", "Event triggered"}, {"duration_s", 2.5}};
    }
    if (type == "hud.animate") {
        return {{"type", type}, {"widget", ""}, {"anim", "pulse"}};
    }
    if (type == "audio.cue") {
        return {{"type", type}, {"id", "door_open"}};
    }
    if (type == "audio.play") {
        return {{"type", type}, {"id", "click"}};
    }
    if (type == "var.set") {
        return {{"type", type}, {"scope", "scene"}, {"name", "flag"}, {"value", true}};
    }
    if (type == "var.add") {
        return {{"type", type}, {"scope", "scene"}, {"name", "score"}, {"delta", 1}};
    }
    if (type == "var.toggle") {
        return {{"type", type}, {"scope", "scene"}, {"name", "flag"}};
    }
    if (type == "timer.start") {
        return {{"type", type}, {"id", "timer_1"}, {"duration_s", 3.0}, {"repeat", false}};
    }
    if (type == "timer.stop") {
        return {{"type", type}, {"id", "timer_1"}};
    }
    if (type == "entity.set_visible") {
        return {{"type", type}, {"entity", "$target"}, {"visible", false}};
    }
    if (type == "entity.move") {
        return {{"type", type}, {"entity", "$target"}, {"delta", {0.0, 1.0, 0.0}}};
    }
    if (type == "entity.damage" || type == "entity.heal") {
        return {{"type", type}, {"entity", "$target"}, {"amount", 10.0}};
    }
    if (type == "resource.add") {
        return {{"type", type}, {"entity", "$target"}, {"resource", "energy"}, {"delta", -1.0}};
    }
    if (type == "resource.set") {
        return {{"type", type}, {"entity", "$target"}, {"resource", "energy"}, {"value", 0.0}};
    }
    if (type == "resource.transfer") {
        return {{"type", type}, {"entity", "$target"}, {"from", "energy"}, {"to", "ammo"}};
    }
    if (type == "entity.tag_add" || type == "entity.tag_remove") {
        return {{"type", type}, {"entity", "$target"}, {"tag", "active"}};
    }
    if (type == "entity.spawn") {
        return {{"type", type}, {"prefab", "crate"}};
    }
    if (type == "entity.despawn") {
        return {{"type", type}, {"entity", "$target"}};
    }
    if (type == "physics.impulse") {
        return {{"type", type}, {"entity", "$target"}, {"impulse", {0.0, 5.0, 0.0}}};
    }
    if (type == "physics.break") {
        return {{"type", type}, {"entity", "$target"}, {"position", "$position"}, {"speed", 6.0}};
    }
    if (type == "entity.activate") {
        return {{"type", type}, {"pool", ""}, {"position", "$position"}};
    }
    if (type == "entity.release") {
        return {{"type", type}, {"entity", "$target"}};
    }
    if (type == "physics.set_constraint_motor") {
        return {
            {"type", type},
            {"constraint", "door_hinge"},
            {"mode", "velocity"},
            {"target", 2.0}
        };
    }
    if (type == "scene.load") {
        return {{"type", type}, {"path", "next_scene.rtp"}};
    }
    if (type == "game.state") {
        return {{"type", type}, {"state", "playing"}};
    }
    if (type == "light.set") {
        return {{"type", type}, {"index", 0}, {"intensity", 1.0}};
    }
    if (type == "effect.play") {
        return {{"type", type}, {"preset", ""}};
    }
    if (type == "light.pulse") {
        return {{"type", type}, {"lights", ""}, {"intensity", 5.0}, {"duration_s", 0.3}};
    }
    if (type == "audio.signal") {
        return {{"type", type}, {"key", "signal"}, {"value", 1.0}};
    }
    if (type == "sim.set_force_field") {
        return {{"type", type}, {"field", "wind"}, {"enabled", true}};
    }
    if (type == "sim.emit_burst") {
        return {{"type", type}, {"position", {0.0, 1.0, 0.0}}, {"count", 16}};
    }
    if (type == "weather.set_climate") {
        return {{"type", type}, {"wind_speed_mps", 5.0}};
    }
    if (type == "msf.ignite") {
        return {{"type", type}, {"entity", "$target"}, {"delta_kelvin", 400.0}, {"duration_s", 2.0}};
    }
    if (type == "weather.trigger_lightning") {
        return {{"type", type}, {"intensity", 1.0}};
    }
    return {{"type", type}};
}

std::string formatConditionSummary(const Json& condition, int depth = 0) {
    if (!condition.is_object() || depth > 8) {
        return "invalid";
    }
    const std::string type = condition.value("type", std::string("condition"));
    if (type == "event") {
        std::string summary = condition.value("event", std::string("(no event)"));
        const std::string target = condition.value("target", std::string{});
        const std::string other = condition.value("other", std::string{});
        const std::string tag = condition.value("other_tag", std::string{});
        if (!target.empty()) {
            summary += " | target=" + target;
        }
        if (!other.empty()) {
            summary += " | other=" + other;
        }
        if (!tag.empty()) {
            summary += " | tag=" + tag;
        }
        return summary;
    }
    if (type == "var") {
        const std::string scope = condition.value("scope", std::string("scene"));
        const std::string name = condition.value("name", std::string("?"));
        const std::string op = condition.value("op", std::string("=="));
        const std::string val = condition.contains("value") ? condition["value"].dump() : "?";
        return scope + "." + name + " " + op + " " + val;
    }
    if (type == "all" || type == "any") {
        const std::size_t count = (condition.contains("conditions") && condition["conditions"].is_array())
            ? condition["conditions"].size()
            : 0;
        return type + " (" + std::to_string(count) + " conditions)";
    }
    if (type == "not") {
        if (condition.contains("condition") && condition["condition"].is_object()) {
            return "not (" + formatConditionSummary(condition["condition"], depth + 1) + ")";
        }
        return "not (...)";
    }
    if (type == "has_tag") {
        return condition.value("entity", std::string("?")) + " has tag '" +
               condition.value("tag", std::string("?")) + "'";
    }
    if (type == "in_zone") {
        return "in zone '" + condition.value("zone", std::string("?")) + "'";
    }
    if (type == "state") {
        return "state == '" + condition.value("state", std::string("?")) + "'";
    }
    return type;
}

std::string formatActionSummary(const Json& action) {
    if (!action.is_object()) {
        return "invalid";
    }
    const std::string type = action.value("type", std::string{});
    if (type == "hud.toast") {
        return "\"" + action.value("text", std::string{}) + "\"";
    }
    if (type == "audio.cue" || type == "audio.play") {
        return "cue: " + action.value("id", std::string{});
    }
    if (type == "var.set") {
        const std::string name = action.value("name", std::string{});
        const std::string val = action.contains("value") ? action["value"].dump() : "?";
        return name + " = " + val;
    }
    if (type == "var.add") {
        const std::string name = action.value("name", std::string{});
        const std::string delta = action.contains("delta") ? action["delta"].dump() : "0";
        return name + " += " + delta;
    }
    if (type == "var.toggle") {
        return "toggle " + action.value("name", std::string{});
    }
    if (type == "entity.set_visible") {
        const std::string ent = action.value("entity", std::string{});
        const bool vis = action.value("visible", true);
        return ent + (vis ? " -> show" : " -> hide");
    }
    if (type == "entity.move") {
        const std::string ent = action.value("entity", std::string{});
        return ent + (action.contains("position") ? " (position)" : " (delta)");
    }
    if (type == "entity.damage" || type == "entity.heal") {
        const std::string ent = action.value("entity", std::string{});
        const std::string amt = action.contains("amount") ? action["amount"].dump() : "0";
        return ent + " (" + amt + ")";
    }
    if (type == "resource.add") {
        const std::string delta = action.contains("delta") ? action["delta"].dump() : "0";
        return action.value("entity", std::string{}) + "." +
               action.value("resource", std::string{}) + " += " + delta;
    }
    if (type == "resource.set") {
        std::string rhs;
        if (action.contains("value")) {
            rhs += "= " + action["value"].dump();
        }
        if (action.contains("max")) {
            rhs += std::string(rhs.empty() ? "" : ", ") + "max " + action["max"].dump();
        }
        return action.value("entity", std::string{}) + "." +
               action.value("resource", std::string{}) + " " + rhs;
    }
    if (type == "resource.transfer") {
        return action.value("entity", std::string{}) + ": " +
               action.value("from", std::string{}) + " -> " + action.value("to", std::string{});
    }
    if (type == "entity.spawn") {
        return "prefab: " + action.value("prefab", std::string{});
    }
    if (type == "entity.despawn") {
        return action.value("entity", std::string{});
    }
    if (type == "physics.impulse") {
        return action.value("entity", std::string{});
    }
    if (type == "physics.break") {
        return action.contains("group") ? action.value("group", std::string{})
                                        : action.value("entity", std::string{});
    }
    if (type == "entity.activate") {
        return "pool: " + action.value("pool", std::string{});
    }
    if (type == "entity.release") {
        return action.contains("pool") ? "pool: " + action.value("pool", std::string{})
                                       : action.value("entity", std::string{});
    }
    if (type == "physics.set_constraint_motor") {
        return action.value("constraint", std::string{}) + " (" +
               action.value("mode", std::string("off")) + ")";
    }
    if (type == "scene.load") {
        return action.value("path", std::string{});
    }
    if (type == "timer.start" || type == "timer.stop") {
        return "timer: " + action.value("id", std::string{});
    }
    if (type == "game.state") {
        return "state -> " + action.value("state", std::string{});
    }
    if (type == "effect.play") {
        return "preset: " + action.value("preset", std::string{});
    }
    if (type == "hud.animate") {
        return action.value("anim", std::string{}) + ": " + action.value("widget", std::string{});
    }
    if (type == "light.pulse") {
        return "lights: " + (action.contains("lights") ? action["lights"].dump() : std::string{}) +
               " x" + (action.contains("intensity") ? action["intensity"].dump() : std::string("?"));
    }
    return std::string{};
}

std::string truncateTextToWidth(const std::string& text, float maxWidth, float fontSize) {
    if (text.empty() || maxWidth <= fontSize) {
        return {};
    }
    ImFont* font = ImGui::GetFont();
    const ImVec2 fullSize = font->CalcTextSizeA(fontSize, FLT_MAX, 0.0f, text.c_str());
    if (fullSize.x <= maxWidth) {
        return text;
    }
    const char* ellipsis = "...";
    const float ellW = font->CalcTextSizeA(fontSize, FLT_MAX, 0.0f, ellipsis).x;
    if (ellW >= maxWidth) {
        return {};
    }
    std::size_t len = text.size();
    while (len > 0) {
        --len;
        const std::string sub = text.substr(0, len);
        const float w = font->CalcTextSizeA(fontSize, FLT_MAX, 0.0f, sub.c_str()).x;
        if (w + ellW <= maxWidth) {
            return sub + ellipsis;
        }
    }
    return {};
}

bool drawEntityOrCustomRow(const char* id,
                           const char* label,
                           std::string& value,
                           const std::vector<std::string>& candidates,
                           const char* emptyLabel,
                           const char* tooltip,
                           bool& commitNow) {
    bool changed = false;
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    UI::Authoring::FieldMeta meta;
    meta.tooltip = tooltip;

    ImGui::PushID(id);
    if (UI::Authoring::referencePickerRow("##pick", label, value, candidates, emptyLabel, meta)) {
        changed = true;
        commitNow = true;
    }

    const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const bool stacked = UI::Authoring::isStackedLayout(avail);
    if (!stacked) {
        const float labelW = UI::Authoring::labelColumnWidth(avail);
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + labelW + gap);
    }

    ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(t.input_bg, 0.75f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(t.accent, 0.20f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(t.accent, 0.32f));
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
    const char* customLabel = value.empty() ? "Type custom..." : "Edit text...";
    if (ImGui::SmallButton(customLabel)) {
        ImGui::OpenPopup("##custom_text_popup");
    }
    ImGui::PopStyleColor(4);

    if (ImGui::BeginPopup("##custom_text_popup")) {
        static std::string popupBuffer;
        if (ImGui::IsWindowAppearing()) {
            popupBuffer = value;
            ImGui::SetKeyboardFocusHere();
        }
        ImGui::TextColored(t.text_muted, "%s", label ? label : "Custom value");
        ImGui::SetNextItemWidth(t.font_size * 15.0f);
        const bool submitted = ImGui::InputTextWithHint(
            "##custom_input",
            "Enter value (empty clears)",
            popupBuffer.data(),
            popupBuffer.capacity() + 1,
            ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue,
            resizeStringCallback,
            &popupBuffer
        );
        if (submitted || ImGui::Button("Apply")) {
            if (value != popupBuffer) {
                value = popupBuffer;
                changed = true;
                commitNow = true;
            }
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Clear")) {
            if (!value.empty()) {
                value.clear();
                changed = true;
                commitNow = true;
            }
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    ImGui::PopID();
    return changed;
}

void drawConditionTreeSummary(const Json& condition, const UI::Authoring::ThemeTokens& t, int depth) {
    if (!condition.is_object() || depth >= 12) {
        return;
    }
    const std::string type = condition.value("type", std::string("condition"));
    const std::string summary = formatConditionSummary(condition);
    ImGui::TextColored(t.accent, "%s", type.c_str());
    if (!summary.empty() && summary != type) {
        ImGui::SameLine();
        ImGui::TextColored(t.text_muted, "%s", summary.c_str());
    }

    const auto childrenIt = condition.find("conditions");
    const auto childIt = condition.find("condition");
    if (childrenIt != condition.end() && childrenIt->is_array()) {
        ImGui::Indent(t.font_size * 0.85f);
        for (const auto& child : *childrenIt) {
            drawConditionTreeSummary(child, t, depth + 1);
        }
        ImGui::Unindent(t.font_size * 0.85f);
    } else if (childIt != condition.end() && childIt->is_object()) {
        ImGui::Indent(t.font_size * 0.85f);
        drawConditionTreeSummary(*childIt, t, depth + 1);
        ImGui::Unindent(t.font_size * 0.85f);
    }
}

struct BlackboardVarEntry {
    std::string scope;
    std::string name;
    Json value;
};

rtapi::Result readBlackboardSnapshot(std::vector<BlackboardVarEntry>& outVars) {
    outVars.clear();
    Json bbStatus;
    const auto readBb = rtapi::gameBlackboardCommand("status", Json::object(), bbStatus);
    if (readBb.ok && bbStatus.contains("scopes") && bbStatus["scopes"].is_object()) {
        const auto& scopes = bbStatus["scopes"];
        for (const char* scopeName : {"scene", "persistent"}) {
            if (scopes.contains(scopeName) && scopes[scopeName].is_object()) {
                for (auto it = scopes[scopeName].begin(); it != scopes[scopeName].end(); ++it) {
                    outVars.push_back({scopeName, it.key(), it.value()});
                }
            }
        }
    }
    return readBb;
}

void drawBlackboardContents(EditorState& state,
                            const rtapi::Result& readBb,
                            const std::vector<BlackboardVarEntry>& vars) {
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();

    if (!readBb.ok) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, readBb.error.c_str());
        return;
    }

    if (!state.bb_error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, state.bb_error.c_str());
        ImGui::Spacing();
    }

    if (vars.empty()) {
        ImGui::TextColored(t.text_muted, "No scene or persistent variables currently set.");
    } else {
        const float maxTableH = t.row_height * 5.0f;
        const bool scrollTable = vars.size() > 4;
        if (scrollTable) {
            ImGui::BeginChild("##bb_vars_scroll", ImVec2(0.0f, maxTableH), false);
        }
        if (ImGui::BeginTable("##bb_vars_table", 4,
                              ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                              ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Scope", ImGuiTableColumnFlags_WidthFixed, t.font_size * 6.2f);
            ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch, 0.42f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 0.42f);
            ImGui::TableSetupColumn("##Ops", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.2f);
            ImGui::TableHeadersRow();

            for (std::size_t i = 0; i < vars.size(); ++i) {
                const auto& var = vars[i];
                ImGui::PushID(static_cast<int>(i));
                ImGui::TableNextRow();

                ImGui::TableNextColumn();
                const ImVec4 scopeTint = (var.scope == "persistent") ? t.warning : t.accent;
                UI::Authoring::chip(var.scope.c_str(), scopeTint);

                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(var.name.c_str());

                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                const std::string valStr = var.value.dump();
                ImGui::TextColored(t.text_muted, "%s", valStr.c_str());

                ImGui::TableNextColumn();
                if (ImGui::SmallButton("Edit")) {
                    state.bb_new_name = var.name;
                    state.bb_new_scope = (var.scope == "persistent") ? 1 : 0;
                    if (var.value.is_boolean()) {
                        state.bb_new_type = 2;
                        state.bb_val_bool = var.value.get<bool>();
                    } else if (var.value.is_number_integer()) {
                        state.bb_new_type = 0;
                        state.bb_val_int = static_cast<int>(var.value.get<std::int64_t>());
                    } else if (var.value.is_number_float()) {
                        state.bb_new_type = 1;
                        state.bb_val_float = static_cast<float>(var.value.get<double>());
                    } else if (var.value.is_string()) {
                        state.bb_new_type = 3;
                        state.bb_val_str = var.value.get<std::string>();
                    } else {
                        state.bb_new_type = 3;
                        state.bb_val_str = var.value.dump();
                    }
                    state.bb_error.clear();
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("x")) {
                    Json out;
                    const auto rm = rtapi::gameBlackboardCommand(
                        "remove", {{"scope", var.scope}, {"name", var.name}}, out
                    );
                    state.bb_error = rm.ok ? std::string{} : rm.error;
                }
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
        if (scrollTable) {
            ImGui::EndChild();
        }
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextColored(t.text_muted, "+ Add / Set Variable");

    static const char* const kScopeItems[] = {"scene", "persistent"};
    static const char* const kTypeItems[] = {"int", "float", "bool", "string"};

    const float avail = ImGui::GetContentRegionAvail().x;
    const bool wideRow = avail >= t.font_size * 38.0f;

    auto commitSetVar = [&state]() {
        const std::string scopeStr = (state.bb_new_scope == 1) ? "persistent" : "scene";
        Json val;
        switch (state.bb_new_type) {
        case 0:
            val = static_cast<std::int64_t>(state.bb_val_int);
            break;
        case 1:
            val = static_cast<double>(state.bb_val_float);
            break;
        case 2:
            val = state.bb_val_bool;
            break;
        default:
            val = state.bb_val_str;
            break;
        }
        Json out;
        const auto res = rtapi::gameBlackboardCommand(
            "set",
            {{"scope", scopeStr}, {"name", state.bb_new_name}, {"value", val}},
            out
        );
        state.bb_error = res.ok ? std::string{} : res.error;
    };

    if (wideRow) {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float scopeW = t.font_size * 7.2f;
        const float typeW = t.font_size * 5.8f;
        const float btnW = t.font_size * 4.5f;
        const float rem = (std::max)(t.font_size * 10.0f, avail - scopeW - typeW - btnW - gap * 4.0f);
        const float nameW = rem * 0.52f;
        const float valW = rem * 0.48f;

        ImGui::SetNextItemWidth(nameW);
        ImGui::InputTextWithHint(
            "##bb_add_name",
            "name (e.g. score)",
            state.bb_new_name.data(),
            state.bb_new_name.capacity() + 1,
            ImGuiInputTextFlags_CallbackResize,
            resizeStringCallback,
            &state.bb_new_name
        );
        ImGui::SameLine();

        ImGui::SetNextItemWidth(scopeW);
        ImGui::Combo("##bb_add_scope", &state.bb_new_scope, kScopeItems, 2);
        ImGui::SameLine();

        ImGui::SetNextItemWidth(typeW);
        ImGui::Combo("##bb_add_type", &state.bb_new_type, kTypeItems, 4);
        ImGui::SameLine();

        ImGui::SetNextItemWidth(valW);
        if (state.bb_new_type == 0) {
            ImGui::DragInt("##bb_add_val_i", &state.bb_val_int, 1.0f);
        } else if (state.bb_new_type == 1) {
            ImGui::DragFloat("##bb_add_val_f", &state.bb_val_float, 0.1f, 0.0f, 0.0f, "%.3f");
        } else if (state.bb_new_type == 2) {
            ImGui::Checkbox("true##bb_add_val_b", &state.bb_val_bool);
        } else {
            ImGui::InputTextWithHint(
                "##bb_add_val_s",
                "value",
                state.bb_val_str.data(),
                state.bb_val_str.capacity() + 1,
                ImGuiInputTextFlags_CallbackResize,
                resizeStringCallback,
                &state.bb_val_str
            );
        }
        ImGui::SameLine();

        if (ImGui::Button("Set##bb_set_btn", ImVec2(btnW, 0.0f))) {
            commitSetVar();
        }
    } else {
        UI::Authoring::textRow("bb_name", "Name", state.bb_new_name, "e.g. score");
        UI::Authoring::segmentedRow("bb_scope", "Scope", &state.bb_new_scope, kScopeItems, 2);
        UI::Authoring::comboRow("bb_type", "Type", &state.bb_new_type, kTypeItems, 4);
        if (state.bb_new_type == 0) {
            UI::Authoring::intRow("bb_val_i", "Value", &state.bb_val_int, -1000000, 1000000);
        } else if (state.bb_new_type == 1) {
            UI::Authoring::floatRow("bb_val_f", "Value", &state.bb_val_float, 0.1f, -1e6f, 1e6f, "%.3f");
        } else if (state.bb_new_type == 2) {
            UI::Authoring::checkboxRow("bb_val_b", "Value", &state.bb_val_bool);
        } else {
            UI::Authoring::textRow("bb_val_s", "Value", state.bb_val_str, "string value");
        }
        if (ImGui::Button("Set Variable##bb_set_btn")) {
            commitSetVar();
        }
    }
}

void drawBlackboardDrawer(EditorState& state,
                          const rtapi::Result& readBb,
                          const std::vector<BlackboardVarEntry>& vars) {
    if (!state.blackboard_open) {
        return;
    }
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    const float drawerH = std::clamp(
        ImGui::GetContentRegionAvail().y * 0.30f,
        t.row_height * 6.5f,
        t.row_height * 10.5f
    );
    if (ImGui::BeginChild("##blackboard_drawer", ImVec2(0.0f, drawerH), true)) {
        drawBlackboardContents(state, readBb, vars);
    }
    ImGui::EndChild();
    ImGui::Spacing();
}

bool drawActionPickerList(const char* popupId,
                          const std::vector<std::string>& actionNames,
                          const UI::Authoring::ThemeTokens& t,
                          std::string& outActionType) {
    if (!ImGui::BeginPopup(popupId)) {
        return false;
    }

    bool picked = false;
    static std::string actionFilter;
    if (ImGui::IsWindowAppearing()) {
        actionFilter.clear();
        ImGui::SetKeyboardFocusHere();
    }

    ImGui::SetNextItemWidth(t.font_size * 15.0f);
    ImGui::InputTextWithHint(
        "##act_filter",
        "Filter actions...",
        actionFilter.data(),
        actionFilter.capacity() + 1,
        ImGuiInputTextFlags_CallbackResize,
        resizeStringCallback,
        &actionFilter
    );
    ImGui::Separator();

    ImGui::BeginChild("##act_list", ImVec2(t.font_size * 15.0f, t.row_height * 10.0f));
    for (const auto& name : actionNames) {
        if (!actionFilter.empty()) {
            auto it = std::search(
                name.begin(), name.end(),
                actionFilter.begin(), actionFilter.end(),
                [](unsigned char a, unsigned char b) {
                    return std::tolower(a) == std::tolower(b);
                }
            );
            if (it == name.end()) {
                continue;
            }
        }
        if (ImGui::Selectable(name.c_str())) {
            outActionType = name;
            picked = true;
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::EndChild();
    ImGui::EndPopup();
    return picked;
}

bool drawPaneHeader(const char* title,
                    const char* btnLabel,
                    const char* btnTooltip,
                    const UI::Authoring::ThemeTokens& t) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float btnSide = ImGui::GetFrameHeight();
    const float availW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float titleMaxW = (std::max)(1.0f, availW - btnSide - style.ItemSpacing.x);
    const float startX = ImGui::GetCursorPosX();
    const ImVec2 titleScreenMin = ImGui::GetCursorScreenPos();
    const ImVec2 titleScreenMax(titleScreenMin.x + titleMaxW, titleScreenMin.y + btnSide);

    ImGui::PushClipRect(titleScreenMin, titleScreenMax, true);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_muted, "%s", title);
    ImGui::PopClipRect();

    ImGui::SameLine(startX + availW - btnSide);
    const bool clicked = ImGui::Button(btnLabel, ImVec2(btnSide, btnSide));
    if (btnTooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("%s", btnTooltip);
    }
    return clicked;
}

bool drawVerticalSplitter(const char* id,
                          ImVec2 pos,
                          float width,
                          float height,
                          const UI::Authoring::ThemeTokens& t,
                          float& deltaX) {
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

    const ImVec4 lineCol = active
        ? t.accent
        : (hovered ? withAlpha(t.accent, 0.75f) : withAlpha(t.card_border, 0.70f));
    const float lineX = std::floor(screenMin.x + width * 0.5f) + 0.5f;
    const float thickness = (hovered || active) ? 2.0f : 1.0f;
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(lineX, screenMin.y + 4.0f),
        ImVec2(lineX, screenMin.y + height - 4.0f),
        toU32(lineCol),
        thickness
    );
    return dragged;
}

void drawEmptyRecipes(EditorState& state, bool editing) {
    const std::vector<UI::Authoring::QuickRecipe> recipes = {
        {"Door -> Sound & Toast", "Create a rule: interaction.door plays audio.cue + hud.toast"},
        {"Pressure Plate -> Toast & Score", "Create a rule: zone.enter adds score + shows toast"},
        {"Blank Rule", "Create a starter rule: interaction.use -> hud.toast"}
    };

    ImGui::BeginDisabled(!editing);
    const int clicked = UI::Authoring::emptyStateRecipes(
        "No Gameplay Rules in This Scene",
        "Pick a starter recipe below to create your first Rules flow, or build from a blank rule.",
        recipes
    );
    ImGui::EndDisabled();

    if (clicked < 0 || !editing) {
        return;
    }

    Json starterRule;
    if (clicked == 0) {
        starterRule = {
            {"id", "door_open_feedback"},
            {"enabled", true},
            {"cooldown_s", 0.0},
            {"max_triggers", 0},
            {"when", {{"type", "event"}, {"event", "interaction.door"}}},
            {"actions", Json::array({
                {{"type", "audio.cue"}, {"id", "door_open"}},
                {{"type", "hud.toast"}, {"text", "Door activated"}, {"duration_s", 2.5}}
            })}
        };
    } else if (clicked == 1) {
        starterRule = {
            {"id", "plate_score"},
            {"enabled", true},
            {"cooldown_s", 0.0},
            {"max_triggers", 0},
            {"when", {{"type", "event"}, {"event", "zone.enter"}}},
            {"actions", Json::array({
                {{"type", "var.add"}, {"scope", "scene"}, {"name", "score"}, {"delta", 10}},
                {{"type", "hud.toast"}, {"text", "Score: {score}"}, {"duration_s", 2.5}}
            })}
        };
    } else {
        starterRule = {
            {"id", "rule_0"},
            {"enabled", true},
            {"cooldown_s", 0.0},
            {"max_triggers", 0},
            {"when", {{"type", "event"}, {"event", "interaction.use"}}},
            {"actions", Json::array({
                {{"type", "hud.toast"}, {"text", "Rule triggered"}, {"duration_s", 2.0}}
            })}
        };
    }

    state.draft_rules = Json::array({std::move(starterRule)});
    state.selected_rule_index = 0;
    state.selected_node_kind = SelectedNodeKind::When;
    state.selected_action_index = 0;
    state.last_fitted_rule_key.clear();
    commitRules(state);
}

void drawRuleNodeGraph(EditorState& state,
                       std::size_t ruleIndex,
                       float canvasHeight,
                       const std::vector<std::string>& actionNames,
                       bool editing) {
    if (ruleIndex >= state.draft_rules.size()) {
        return;
    }

    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    const Json& ruleConst = state.draft_rules[ruleIndex];
    const Json whenJson = ruleConst.contains("when") && ruleConst["when"].is_object()
        ? ruleConst["when"]
        : Json::object();
    const Json actionsJson = ruleConst.contains("actions") && ruleConst["actions"].is_array()
        ? ruleConst["actions"]
        : Json::array();
    const std::size_t actionCount = actionsJson.size();

    constexpr float kWhenW = 216.0f;
    constexpr float kWhenH = 84.0f;
    constexpr float kActionW = 248.0f;
    constexpr float kActionH = 68.0f;
    constexpr float kActionGap = 18.0f;
    constexpr float kActionPitch = kActionH + kActionGap;
    constexpr float kColumnGap = 92.0f;

    const std::string ruleId = ruleConst.value("id", "rule_" + std::to_string(ruleIndex));
    const std::string fitKey = ruleId + "#" + std::to_string(ruleIndex);
    if (state.last_fitted_rule_key != fitKey) {
        state.canvas_state.initialized = false;
        state.last_fitted_rule_key = fitKey;
    }

    if (state.wiring_active && state.wiring_rule_id != ruleId) {
        state.wiring_active = false;
    }
    const std::string rulePrefix = ruleId + ":";
    if (!state.dragging_node_key.empty() &&
        state.dragging_node_key.compare(0, rulePrefix.size(), rulePrefix) != 0) {
        state.dragging_node_key.clear();
        state.dragging_node_moved = false;
    }

    const std::string whenKey = rulePrefix + "when";
    auto whenPosIt = state.node_positions.find(whenKey);
    if (whenPosIt == state.node_positions.end()) {
        whenPosIt = state.node_positions.emplace(whenKey, ImVec2(0.0f, -kWhenH * 0.5f)).first;
    }

    std::vector<std::string> actionKeys(actionCount);
    for (std::size_t i = 0; i < actionCount; ++i) {
        actionKeys[i] = rulePrefix + "act_" + std::to_string(i);
        if (state.node_positions.find(actionKeys[i]) == state.node_positions.end()) {
            ImVec2 defPos;
            if (i > 0) {
                const auto prevIt = state.node_positions.find(actionKeys[i - 1]);
                if (prevIt != state.node_positions.end()) {
                    defPos = ImVec2(prevIt->second.x, prevIt->second.y + kActionPitch);
                } else {
                    const float centerY = (static_cast<float>(i) -
                                           static_cast<float>(actionCount - 1) * 0.5f) *
                                          kActionPitch;
                    defPos = ImVec2(kWhenW + kColumnGap, centerY - kActionH * 0.5f);
                }
            } else {
                const float centerY = (static_cast<float>(i) -
                                       static_cast<float>(actionCount - 1) * 0.5f) *
                                      kActionPitch;
                defPos = ImVec2(kWhenW + kColumnGap, centerY - kActionH * 0.5f);
            }
            state.node_positions.emplace(actionKeys[i], defPos);
        }
    }

    ImVec2 contentMin = whenPosIt->second;
    ImVec2 contentMax(contentMin.x + kWhenW, contentMin.y + kWhenH);
    for (std::size_t i = 0; i < actionCount; ++i) {
        const ImVec2& aPos = state.node_positions[actionKeys[i]];
        contentMin.x = (std::min)(contentMin.x, aPos.x);
        contentMin.y = (std::min)(contentMin.y, aPos.y);
        contentMax.x = (std::max)(contentMax.x, aPos.x + kActionW);
        contentMax.y = (std::max)(contentMax.y, aPos.y + kActionH);
    }

    const bool isDraggingNode = !state.dragging_node_key.empty();
    const bool isWiring = state.wiring_active;

    UI::Canvas2D::Options opts;
    opts.height = canvasHeight;
    opts.grid_step = 32.0f;
    opts.allow_pan = !isDraggingNode && !isWiring;
    opts.has_content_bounds = true;
    opts.content_min = ImVec2(contentMin.x - 16.0f, contentMin.y - 16.0f);
    opts.content_max = ImVec2(contentMax.x + 16.0f, contentMax.y + 16.0f);
    opts.fit_padding = 28.0f;

    UI::Canvas2D::View view;
    if (!UI::Canvas2D::begin("rules_v2_canvas", state.canvas_state, view, opts)) {
        return;
    }

    ImGuiIO& io = ImGui::GetIO();
    if (!state.dragging_node_key.empty()) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && !state.wiring_active &&
            !ImGui::IsKeyDown(ImGuiKey_Space) && !view.panning) {
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0f)) {
                state.dragging_node_moved = true;
            }
            if (state.dragging_node_moved && view.zoom > 1e-6f) {
                auto posIt = state.node_positions.find(state.dragging_node_key);
                if (posIt != state.node_positions.end()) {
                    posIt->second.x += io.MouseDelta.x / view.zoom;
                    posIt->second.y += io.MouseDelta.y / view.zoom;
                }
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
            }
        } else {
            state.dragging_node_key.clear();
            state.dragging_node_moved = false;
        }
    }

    ImDrawList* drawList = view.draw_list;
    const float zoom = view.zoom;
    const float fontSize = std::clamp(t.font_size * zoom, 5.5f, 32.0f);
    const float smallFontSize = std::clamp(t.font_size * 0.86f * zoom, 5.0f, 28.0f);
    const float rounding = t.rounding * std::clamp(zoom, 0.6f, 1.5f);
    const bool allowInteract = !ImGui::IsKeyDown(ImGuiKey_Space) && !view.panning;
    const float portR = std::clamp(4.5f * zoom, 2.5f, 7.5f);
    const float pinHitR = (std::max)(portR + 4.5f, 8.5f);

    const ImVec2 whenWMin = state.node_positions[whenKey];
    const ImVec2 whenWMax(whenWMin.x + kWhenW, whenWMin.y + kWhenH);
    const ImVec2 whenSMin = view.worldToScreen(whenWMin);
    const ImVec2 whenSMax = view.worldToScreen(whenWMax);
    const ImVec2 whenOutWorld(whenWMax.x, (whenWMin.y + whenWMax.y) * 0.5f);
    const ImVec2 whenOutPort = view.worldToScreen(whenOutWorld);

    std::vector<ImVec2> actionSMin(actionCount);
    std::vector<ImVec2> actionSMax(actionCount);
    std::vector<ImVec2> actionInPort(actionCount);
    std::vector<ImVec2> actionOutWorld(actionCount);
    std::vector<ImVec2> actionOutPort(actionCount);
    for (std::size_t i = 0; i < actionCount; ++i) {
        const ImVec2 aWMin = state.node_positions[actionKeys[i]];
        const ImVec2 aWMax(aWMin.x + kActionW, aWMin.y + kActionH);
        const float midY = (aWMin.y + aWMax.y) * 0.5f;
        actionSMin[i] = view.worldToScreen(aWMin);
        actionSMax[i] = view.worldToScreen(aWMax);
        actionInPort[i] = view.worldToScreen(ImVec2(aWMin.x, midY));
        actionOutWorld[i] = ImVec2(aWMax.x, midY);
        actionOutPort[i] = view.worldToScreen(actionOutWorld[i]);
    }

    auto pointInRect = [](const ImVec2& p, const ImVec2& rMin, const ImVec2& rMax) {
        return p.x >= rMin.x && p.x <= rMax.x && p.y >= rMin.y && p.y <= rMax.y;
    };
    auto nearPoint = [](const ImVec2& p, const ImVec2& c, float radius) {
        const float dx = p.x - c.x;
        const float dy = p.y - c.y;
        return (dx * dx + dy * dy) <= (radius * radius);
    };

    const ImVec2 mousePos = io.MousePos;
    const bool mouseValid = ImGui::IsMousePosValid(&mousePos);
    const bool mouseInCanvas = mouseValid && pointInRect(mousePos, view.rect_min, view.rect_max);

    int wireDropTargetAction = -1;
    bool wireOverAnyNodeOrPin = false;
    if (state.wiring_active && mouseInCanvas) {
        if (pointInRect(mousePos, whenSMin, whenSMax) ||
            nearPoint(mousePos, whenOutPort, pinHitR)) {
            wireOverAnyNodeOrPin = true;
        }
        for (std::size_t i = 0; i < actionCount; ++i) {
            if (nearPoint(mousePos, actionInPort[i], pinHitR) ||
                pointInRect(mousePos, actionSMin[i], actionSMax[i])) {
                wireDropTargetAction = static_cast<int>(i);
                wireOverAnyNodeOrPin = true;
                break;
            }
            if (nearPoint(mousePos, actionOutPort[i], pinHitR)) {
                wireOverAnyNodeOrPin = true;
            }
        }
    }

    // Draw existing WHEN -> DO links behind nodes
    for (std::size_t i = 0; i < actionCount; ++i) {
        const ImVec2& inPort = actionInPort[i];
        const float bend = (std::max)(32.0f * zoom, std::abs(inPort.x - whenOutPort.x) * 0.45f);
        const bool isLinkHighlighted = (state.selected_node_kind == SelectedNodeKind::When) ||
                                       (state.selected_node_kind == SelectedNodeKind::Action &&
                                        state.selected_action_index == i);
        const ImU32 linkCol = isLinkHighlighted
            ? toU32(withAlpha(t.accent, 0.90f))
            : toU32(withAlpha(t.text_muted, 0.55f));
        const float thickness = isLinkHighlighted ? 2.4f : 1.7f;
        drawList->AddBezierCubic(
            whenOutPort,
            ImVec2(whenOutPort.x + bend, whenOutPort.y),
            ImVec2(inPort.x - bend, inPort.y),
            inPort,
            linkCol,
            thickness
        );
    }

    auto drawInteractiveNode = [&](const char* nodeId,
                                   const ImVec2& sMin,
                                   const ImVec2& sMax,
                                   bool selected,
                                   bool dropHighlighted,
                                   const ImVec4& stripeTint,
                                   const char* headerText,
                                   const std::string& primaryText,
                                   const std::string& subText,
                                   const std::string& badgeText,
                                   const ImVec4& badgeTint,
                                   const char* tooltipText) -> bool {
        bool clicked = false;
        bool hovered = false;

        const ImVec2 clipMin(
            (std::max)(sMin.x, view.rect_min.x),
            (std::max)(sMin.y, view.rect_min.y)
        );
        const ImVec2 clipMax(
            (std::min)(sMax.x, view.rect_max.x),
            (std::min)(sMax.y, view.rect_max.y)
        );
        if (allowInteract && clipMax.x > clipMin.x + 2.0f && clipMax.y > clipMin.y + 2.0f) {
            ImGui::SetCursorScreenPos(clipMin);
            ImGui::SetNextItemAllowOverlap();
            ImGui::InvisibleButton(
                nodeId,
                ImVec2(clipMax.x - clipMin.x, clipMax.y - clipMin.y)
            );
            hovered = ImGui::IsItemHovered();
            clicked = !state.wiring_active && ImGui::IsItemClicked(ImGuiMouseButton_Left);
            if (hovered && !state.wiring_active && !state.dragging_node_moved &&
                tooltipText && tooltipText[0] != '\0') {
                ImGui::SetTooltip("%s", tooltipText);
            }
        }

        const bool activeHighlight = selected || dropHighlighted;
        const ImVec4 bodyBg = activeHighlight
            ? lerpColor(t.card_bg, t.accent, 0.14f)
            : (hovered ? lerpColor(t.card_bg, t.accent, 0.08f) : t.card_bg);
        const ImVec4 hdrBg = activeHighlight
            ? lerpColor(t.card_header_bg, t.accent, 0.28f)
            : t.card_header_bg;
        const float hdrH = (std::min)(sMax.y - sMin.y, 24.0f * zoom);
        const ImVec2 hdrMax(sMax.x, sMin.y + hdrH);

        drawList->AddRectFilled(sMin, sMax, toU32(bodyBg), rounding);
        drawList->AddRectFilled(
            sMin,
            hdrMax,
            toU32(hdrBg),
            rounding,
            ImDrawFlags_RoundCornersTop
        );

        const float barW = (std::max)(2.0f, 3.5f * zoom);
        drawList->AddRectFilled(
            sMin,
            ImVec2((std::min)(sMax.x, sMin.x + barW), sMax.y),
            toU32(stripeTint),
            rounding,
            ImDrawFlags_RoundCornersLeft
        );

        if (activeHighlight) {
            drawList->AddRect(
                ImVec2(sMin.x - 2.0f, sMin.y - 2.0f),
                ImVec2(sMax.x + 2.0f, sMax.y + 2.0f),
                toU32(withAlpha(t.accent, 0.35f)),
                rounding + 1.5f,
                ImDrawFlags_RoundCornersAll,
                2.0f
            );
            drawList->AddRect(sMin, sMax, t.accent_u32, rounding, ImDrawFlags_RoundCornersAll, 2.0f);
        } else if (hovered) {
            drawList->AddRect(
                sMin,
                sMax,
                toU32(withAlpha(t.accent, 0.75f)),
                rounding,
                ImDrawFlags_RoundCornersAll,
                1.5f
            );
        } else {
            drawList->AddRect(sMin, sMax, t.card_border_u32, rounding, ImDrawFlags_RoundCornersAll, 1.0f);
        }

        if (fontSize >= 6.5f) {
            ImFont* font = ImGui::GetFont();
            const float padX = 10.0f * zoom;
            const float innerW = (std::max)(1.0f, (sMax.x - sMin.x) - padX * 1.6f);

            drawList->PushClipRect(sMin, sMax, true);

            float badgeW = 0.0f;
            if (!badgeText.empty() && smallFontSize >= 6.0f) {
                const ImVec2 bTextSz = font->CalcTextSizeA(
                    smallFontSize, FLT_MAX, 0.0f, badgeText.c_str()
                );
                const float bPadX = 5.0f * zoom;
                const float bPadY = 2.0f * zoom;
                badgeW = bTextSz.x + bPadX * 2.0f;
                const float bH = (std::min)(hdrH - 4.0f * zoom, bTextSz.y + bPadY * 2.0f);
                const ImVec2 bMin(sMax.x - padX * 0.6f - badgeW, sMin.y + (hdrH - bH) * 0.5f);
                const ImVec2 bMax(bMin.x + badgeW, bMin.y + bH);
                drawList->AddRectFilled(bMin, bMax, toU32(withAlpha(badgeTint, 0.22f)), bH * 0.5f);
                drawList->AddRect(
                    bMin, bMax, toU32(withAlpha(badgeTint, 0.65f)),
                    bH * 0.5f, ImDrawFlags_RoundCornersAll, 1.0f
                );
                drawList->AddText(
                    font,
                    smallFontSize,
                    ImVec2(bMin.x + bPadX, bMin.y + (bH - bTextSz.y) * 0.5f),
                    toU32(lerpColor(badgeTint, t.text, 0.55f)),
                    badgeText.c_str()
                );
            }

            const ImVec2 hdrPos(sMin.x + padX, sMin.y + (hdrH - smallFontSize) * 0.5f);
            const std::string fitHeader = truncateTextToWidth(
                headerText ? headerText : "",
                (std::max)(1.0f, innerW - badgeW),
                smallFontSize
            );
            if (!fitHeader.empty()) {
                drawList->AddText(font, smallFontSize, hdrPos, t.text_u32, fitHeader.c_str());
            }

            const float bodyTop = sMin.y + hdrH + 5.0f * zoom;
            const std::string fitPrimary = truncateTextToWidth(primaryText, innerW, fontSize);
            if (!fitPrimary.empty()) {
                drawList->AddText(font, fontSize, ImVec2(sMin.x + padX, bodyTop), t.text_u32, fitPrimary.c_str());
            }

            if (!subText.empty()) {
                const float subY = bodyTop + fontSize + 3.0f * zoom;
                const std::string fitSub = truncateTextToWidth(subText, innerW, smallFontSize);
                if (!fitSub.empty() && subY + smallFontSize <= sMax.y) {
                    drawList->AddText(
                        font, smallFontSize, ImVec2(sMin.x + padX, subY), t.text_muted_u32, fitSub.c_str()
                    );
                }
            }

            drawList->PopClipRect();
        }

        return clicked;
    };

    auto drawPin = [&](const char* pinId,
                       const ImVec2& center,
                       const ImVec4& baseTint,
                       bool forceAccent,
                       const char* tooltipText) -> bool {
        bool pinHovered = false;
        bool pinClicked = false;

        if (center.x >= view.rect_min.x - pinHitR && center.x <= view.rect_max.x + pinHitR &&
            center.y >= view.rect_min.y - pinHitR && center.y <= view.rect_max.y + pinHitR) {
            const ImVec2 bMin(
                (std::max)(center.x - pinHitR, view.rect_min.x),
                (std::max)(center.y - pinHitR, view.rect_min.y)
            );
            const ImVec2 bMax(
                (std::min)(center.x + pinHitR, view.rect_max.x),
                (std::min)(center.y + pinHitR, view.rect_max.y)
            );
            if (allowInteract && bMax.x > bMin.x + 1.0f && bMax.y > bMin.y + 1.0f) {
                ImGui::SetCursorScreenPos(bMin);
                ImGui::InvisibleButton(pinId, ImVec2(bMax.x - bMin.x, bMax.y - bMin.y));
                pinHovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
                pinClicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);
                if (pinHovered && !state.wiring_active && tooltipText && tooltipText[0] != '\0') {
                    ImGui::SetTooltip("%s", tooltipText);
                }
            }
        }

        const bool accented = pinHovered || forceAccent;
        const ImVec4 ringTint = accented ? t.accent : baseTint;
        const ImVec4 fillTint = accented ? lerpColor(t.card_bg, t.accent, 0.35f) : t.card_bg;
        if (accented) {
            drawList->AddCircle(
                center, portR + 2.5f, toU32(withAlpha(t.accent, 0.40f)), 16, 1.5f
            );
        }
        drawList->AddCircleFilled(center, portR, toU32(fillTint), 16);
        drawList->AddCircle(center, portR, toU32(ringTint), 16, accented ? 2.0f : 1.5f);
        return pinClicked;
    };

    // Draw WHEN node
    const std::string whenType = whenJson.value("type", std::string("condition"));
    const std::string whenPrimary = (whenType == "event")
        ? whenJson.value("event", std::string("(select event)"))
        : whenType;
    std::string whenSub;
    if (whenType == "event") {
        const std::string target = whenJson.value("target", std::string{});
        const std::string other = whenJson.value("other", std::string{});
        const std::string tag = whenJson.value("other_tag", std::string{});
        if (!target.empty()) {
            whenSub += "target:" + target + " ";
        }
        if (!other.empty()) {
            whenSub += "other:" + other + " ";
        }
        if (!tag.empty()) {
            whenSub += "tag:" + tag;
        }
        if (whenSub.empty()) {
            whenSub = "any entity";
        }
    } else {
        whenSub = formatConditionSummary(whenJson);
    }

    const std::string whenTip = "WHEN: " + formatConditionSummary(whenJson);
    if (drawInteractiveNode(
            "##node_when",
            whenSMin,
            whenSMax,
            state.selected_node_kind == SelectedNodeKind::When,
            false,
            t.accent,
            "WHEN",
            whenPrimary,
            whenSub,
            whenType,
            t.accent,
            whenTip.c_str())) {
        state.selected_node_kind = SelectedNodeKind::When;
        if (!mouseValid || !nearPoint(mousePos, whenOutPort, pinHitR)) {
            state.dragging_node_key = whenKey;
            state.dragging_node_moved = false;
        }
    }

    const bool whenPinSource = state.wiring_active && state.wiring_from_when;
    if (drawPin(
            "##pin_when_out",
            whenOutPort,
            t.accent,
            whenPinSource,
            "Drag to reorder or drop on empty canvas to add action")) {
        state.wiring_active = true;
        state.wiring_rule_id = ruleId;
        state.wiring_from_when = true;
        state.wiring_from_action = 0;
        state.wiring_start_world = whenOutWorld;
        state.dragging_node_key.clear();
        state.dragging_node_moved = false;
    }

    // Draw DO #1 .. #N nodes and their input/output pins
    for (std::size_t i = 0; i < actionCount; ++i) {
        const Json& action = actionsJson[i];
        const ImVec2& aSMin = actionSMin[i];
        const ImVec2& aSMax = actionSMax[i];
        const ImVec2& inPort = actionInPort[i];
        const ImVec2& outPort = actionOutPort[i];

        const std::string actionType = action.value("type", std::string("action"));
        const std::string actionSub = formatActionSummary(action);
        const double delayMs = action.value("delay_ms", 0.0);

        char hdrBuf[32];
        std::snprintf(hdrBuf, sizeof(hdrBuf), "DO #%zu", i + 1);
        std::string badgeStr;
        if (delayMs > 0.0) {
            char delayBuf[32];
            std::snprintf(delayBuf, sizeof(delayBuf), "+%.0fms", delayMs);
            badgeStr = delayBuf;
        }

        const bool isSelected = (state.selected_node_kind == SelectedNodeKind::Action) &&
                                (state.selected_action_index == i);
        const bool isDropTarget = state.wiring_active && !state.wiring_from_when &&
                                  (wireDropTargetAction == static_cast<int>(i)) &&
                                  (state.wiring_from_action != i);
        char idBuf[32];
        std::snprintf(idBuf, sizeof(idBuf), "##node_do_%zu", i);

        const std::string tip = std::string(hdrBuf) + ": " + actionType +
                                (actionSub.empty() ? std::string{} : (" (" + actionSub + ")"));
        if (drawInteractiveNode(
                idBuf,
                aSMin,
                aSMax,
                isSelected,
                isDropTarget,
                isSelected ? t.accent : t.success,
                hdrBuf,
                actionType,
                actionSub,
                badgeStr,
                t.warning,
                tip.c_str())) {
            state.selected_node_kind = SelectedNodeKind::Action;
            state.selected_action_index = i;
            if (!mouseValid ||
                (!nearPoint(mousePos, inPort, pinHitR) &&
                 !nearPoint(mousePos, outPort, pinHitR))) {
                state.dragging_node_key = actionKeys[i];
                state.dragging_node_moved = false;
            }
        }

        char inPinId[32];
        std::snprintf(inPinId, sizeof(inPinId), "##pin_do_in_%zu", i);
        drawPin(
            inPinId,
            inPort,
            isSelected ? t.accent : t.success,
            isDropTarget,
            "Drop wire here to reorder action"
        );

        char outPinId[32];
        std::snprintf(outPinId, sizeof(outPinId), "##pin_do_out_%zu", i);
        const bool isOutSource = state.wiring_active && !state.wiring_from_when &&
                                 (state.wiring_from_action == i);
        if (drawPin(
                outPinId,
                outPort,
                isSelected ? t.accent : t.success,
                isOutSource,
                "Drag to reorder or drop on empty canvas to add action")) {
            state.wiring_active = true;
            state.wiring_rule_id = ruleId;
            state.wiring_from_when = false;
            state.wiring_from_action = i;
            state.wiring_start_world = actionOutWorld[i];
            state.dragging_node_key.clear();
            state.dragging_node_moved = false;
        }
    }

    // Live Bezier wire while dragging from an output pin
    constexpr std::size_t kInvalidIdx = static_cast<std::size_t>(-1);
    std::size_t reorderSrc = kInvalidIdx;
    std::size_t reorderDst = kInvalidIdx;

    if (state.wiring_active) {
        ImVec2 startPort = whenOutPort;
        if (!state.wiring_from_when && state.wiring_from_action < actionCount) {
            startPort = actionOutPort[state.wiring_from_action];
        } else {
            startPort = view.worldToScreen(state.wiring_start_world);
        }
        const ImVec2 targetPos = mouseValid ? mousePos : startPort;
        const float bend = (std::max)(36.0f * zoom, std::abs(targetPos.x - startPort.x) * 0.45f);
        drawList->AddBezierCubic(
            startPort,
            ImVec2(startPort.x + bend, startPort.y),
            ImVec2(targetPos.x - bend, targetPos.y),
            targetPos,
            t.accent_u32,
            2.5f
        );

        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            if (mouseInCanvas) {
                if (!state.wiring_from_when && wireDropTargetAction >= 0 &&
                    static_cast<std::size_t>(wireDropTargetAction) != state.wiring_from_action) {
                    reorderSrc = state.wiring_from_action;
                    reorderDst = static_cast<std::size_t>(wireDropTargetAction);
                } else if (!wireOverAnyNodeOrPin && editing) {
                    state.wire_drop_world = view.screenToWorld(mousePos);
                    state.wire_add_popup_pending = true;
                }
            }
            state.wiring_active = false;
        } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            state.wiring_active = false;
        }
    }

    UI::Canvas2D::end();

    bool needsCommit = false;
    if (reorderSrc != kInvalidIdx && reorderDst != kInvalidIdx && reorderSrc != reorderDst &&
        editing) {
        Json& actions = state.draft_rules[ruleIndex]["actions"];
        if (actions.is_array() && reorderSrc < actions.size() && reorderDst < actions.size()) {
            Json moved = std::move(actions[reorderSrc]);
            actions.erase(actions.begin() + static_cast<std::ptrdiff_t>(reorderSrc));
            actions.insert(actions.begin() + static_cast<std::ptrdiff_t>(reorderDst), std::move(moved));
            state.selected_node_kind = SelectedNodeKind::Action;
            state.selected_action_index = reorderDst;
            needsCommit = true;
        }
    }

    if (state.wire_add_popup_pending && editing) {
        state.wire_add_popup_pending = false;
        ImGui::OpenPopup("##wire_add_action_popup");
    }

    std::string pickedWireAction;
    if (drawActionPickerList("##wire_add_action_popup", actionNames, t, pickedWireAction) &&
        editing) {
        Json& actions = state.draft_rules[ruleIndex]["actions"];
        if (!actions.is_array()) {
            actions = Json::array();
        }
        actions.push_back(defaultActionJson(pickedWireAction));
        const std::size_t newIdx = actions.size() - 1;
        const std::string newKey = rulePrefix + "act_" + std::to_string(newIdx);
        state.node_positions[newKey] = ImVec2(
            state.wire_drop_world.x,
            state.wire_drop_world.y - kActionH * 0.5f
        );
        state.selected_node_kind = SelectedNodeKind::Action;
        state.selected_action_index = newIdx;
        needsCommit = true;
    }

    if (needsCommit && editing) {
        commitRules(state);
    }
}

void drawTypedActionFields(Json& action,
                           const std::string& type,
                           const std::vector<std::string>& entityCandidates,
                           bool& commitNow,
                           bool& pendingCommit) {
    auto editEntityKey = [&](const char* id, const char* label, const char* key, const char* tip) {
        std::string ent = action.value(key, std::string{});
        if (drawEntityOrCustomRow(id, label, ent, entityCandidates, "Select entity", tip, commitNow)) {
            if (ent.empty()) {
                action.erase(key);
            } else {
                action[key] = ent;
            }
        }
    };

    if (type == "hud.toast") {
        std::string text = action.value("text", std::string{});
        if (UI::Authoring::textRow("toast_text", "Text", text, "Message shown on HUD",
                                   UI::Authoring::FieldMeta{"Supports {var} placeholders"})) {
            action["text"] = text;
            pendingCommit = true;
        }
        float duration = action.value("duration_s", 3.0f);
        if (UI::Authoring::floatRow("toast_dur", "Duration", &duration, 0.1f, 0.1f, 60.0f, "%.1f",
                                    UI::Authoring::FieldMeta{"Toast lifetime in seconds", "s"})) {
            action["duration_s"] = static_cast<double>(duration);
            pendingCommit = true;
        }
        return;
    }

    if (type == "audio.cue" || type == "audio.play") {
        std::string cueId = action.value("id", std::string{});
        if (UI::Authoring::textRow("audio_id", "Cue ID", cueId, "e.g. door_open")) {
            action["id"] = cueId;
            pendingCommit = true;
        }
        if (type == "audio.cue") {
            float gain = action.value("gain", 1.0f);
            if (UI::Authoring::floatRow("audio_gain", "Gain", &gain, 0.05f, 0.0f, 4.0f, "%.2f")) {
                action["gain"] = static_cast<double>(gain);
                pendingCommit = true;
            }
            float pitch = action.value("pitch", 1.0f);
            if (UI::Authoring::floatRow("audio_pitch", "Pitch", &pitch, 0.05f, 0.25f, 4.0f, "%.2f")) {
                action["pitch"] = static_cast<double>(pitch);
                pendingCommit = true;
            }
        }
        return;
    }

    if (type == "var.set" || type == "var.add" || type == "var.toggle") {
        std::string name = action.value("name", std::string{});
        if (UI::Authoring::textRow("var_name", "Name", name, "e.g. score")) {
            action["name"] = name;
            pendingCommit = true;
        }

        const std::string scope = action.value("scope", std::string("scene"));
        static const char* const kScopeItems[] = {"scene", "persistent"};
        if (scope == "scene" || scope == "persistent") {
            int scopeIdx = (scope == "persistent") ? 1 : 0;
            if (UI::Authoring::segmentedRow("var_scope", "Scope", &scopeIdx, kScopeItems, 2)) {
                action["scope"] = (scopeIdx == 1) ? "persistent" : "scene";
                commitNow = true;
            }
        } else {
            std::string customScope = scope;
            if (UI::Authoring::textRow("var_scope_custom", "Scope", customScope, "scene / persistent / entity:X")) {
                action["scope"] = customScope;
                pendingCommit = true;
            }
        }

        if (type == "var.set") {
            const Json val = action.contains("value") ? action["value"] : Json(true);
            int valType = 2;
            if (val.is_boolean()) {
                valType = 2;
            } else if (val.is_number_integer()) {
                valType = 0;
            } else if (val.is_number_float()) {
                valType = 1;
            } else if (val.is_string()) {
                valType = 3;
            }
            static const char* const kValTypes[] = {"int", "float", "bool", "str"};
            if (UI::Authoring::segmentedRow("var_val_type", "Value type", &valType, kValTypes, 4)) {
                if (valType == 0) {
                    action["value"] = 0;
                } else if (valType == 1) {
                    action["value"] = 0.0;
                } else if (valType == 2) {
                    action["value"] = true;
                } else {
                    action["value"] = std::string{};
                }
                commitNow = true;
            }
            if (valType == 0) {
                int iv = val.is_number_integer() ? static_cast<int>(val.get<std::int64_t>()) : 0;
                if (UI::Authoring::intRow("var_val_i", "Value", &iv, -1000000, 1000000)) {
                    action["value"] = static_cast<std::int64_t>(iv);
                    pendingCommit = true;
                }
            } else if (valType == 1) {
                float fv = val.is_number() ? static_cast<float>(val.get<double>()) : 0.0f;
                if (UI::Authoring::floatRow("var_val_f", "Value", &fv, 0.1f, -1e6f, 1e6f, "%.3f")) {
                    action["value"] = static_cast<double>(fv);
                    pendingCommit = true;
                }
            } else if (valType == 2) {
                bool bv = val.is_boolean() ? val.get<bool>() : true;
                if (UI::Authoring::checkboxRow("var_val_b", "Value", &bv)) {
                    action["value"] = bv;
                    commitNow = true;
                }
            } else {
                std::string sv = val.is_string() ? val.get<std::string>() : val.dump();
                if (UI::Authoring::textRow("var_val_s", "Value", sv, "string value")) {
                    action["value"] = sv;
                    pendingCommit = true;
                }
            }
        } else if (type == "var.add") {
            float delta = action.value("delta", 1.0f);
            if (UI::Authoring::floatRow("var_delta", "Delta", &delta, 0.5f, -1e6f, 1e6f, "%.2f")) {
                action["delta"] = static_cast<double>(delta);
                pendingCommit = true;
            }
        }
        return;
    }

    if (type == "entity.set_visible") {
        editEntityKey("ent_vis_target", "Entity", "entity", "Mesh name or $target / $other");
        bool visible = action.value("visible", true);
        if (UI::Authoring::checkboxRow("ent_vis_flag", "Visible", &visible)) {
            action["visible"] = visible;
            commitNow = true;
        }
        return;
    }

    if (type == "entity.move") {
        editEntityKey("ent_move_target", "Entity", "entity", "Mesh name or $target / $other");
        const bool isPos = action.contains("position") && !action.contains("delta");
        int modeIdx = isPos ? 1 : 0;
        static const char* const kMoveModes[] = {"delta", "position"};
        if (UI::Authoring::segmentedRow("ent_move_mode", "Mode", &modeIdx, kMoveModes, 2)) {
            const char* oldKey = isPos ? "position" : "delta";
            const char* newKey = (modeIdx == 1) ? "position" : "delta";
            Json vec = action.contains(oldKey) ? action[oldKey] : Json::array({0.0, 0.0, 0.0});
            action.erase("position");
            action.erase("delta");
            action[newKey] = std::move(vec);
            commitNow = true;
        }
        const char* activeKey = (modeIdx == 1) ? "position" : "delta";
        float xyz[3] = {0.0f, 0.0f, 0.0f};
        if (action.contains(activeKey) && action[activeKey].is_array() &&
            action[activeKey].size() >= 3) {
            for (int k = 0; k < 3; ++k) {
                if (action[activeKey][k].is_number()) {
                    xyz[k] = action[activeKey][k].get<float>();
                }
            }
        }
        const char* vecLabel = (modeIdx == 1) ? "Position" : "Offset";
        if (UI::Authoring::vec3Row("ent_move_vec", vecLabel, xyz, 0.05f, "%.2f",
                                   UI::Authoring::FieldMeta{nullptr, "m"})) {
            action[activeKey] = Json::array({
                static_cast<double>(xyz[0]),
                static_cast<double>(xyz[1]),
                static_cast<double>(xyz[2])
            });
            pendingCommit = true;
        }
        return;
    }

    if (type == "entity.damage" || type == "entity.heal") {
        editEntityKey("ent_hp_target", "Entity", "entity", "Mesh name or $target / $other");
        float amount = action.value("amount", 10.0f);
        if (UI::Authoring::floatRow("ent_hp_amt", "Amount", &amount, 0.5f, 0.0f, 1e6f, "%.1f")) {
            action["amount"] = static_cast<double>(amount);
            pendingCommit = true;
        }
        return;
    }

    if (type == "resource.add" || type == "resource.set" || type == "resource.transfer") {
        editEntityKey("res_target", "Entity", "entity", "Mesh name or $target / $other");
        // Text field helper: empty string removes the key.
        auto editText = [&](const char* id, const char* label, const char* key, const char* hint) {
            std::string s = action.value(key, std::string{});
            if (UI::Authoring::textRow(id, label, s, hint)) {
                action[key] = s;
                pendingCommit = true;
            }
        };
        // Optional number helper: checkbox toggles presence, omitted from JSON when unset.
        auto editOptionalNumber = [&](const char* id, const char* label, const char* key,
                                      float defaultValue, float minV, float maxV) {
            bool has = action.contains(key) && action[key].is_number();
            std::string chkId = std::string(id) + "_use";
            if (UI::Authoring::checkboxRow(chkId.c_str(), label, &has)) {
                if (has) {
                    action[key] = static_cast<double>(defaultValue);
                } else {
                    action.erase(key);
                }
                commitNow = true;
            }
            if (has) {
                float v = action.value(key, defaultValue);
                if (UI::Authoring::floatRow(id, "  Value", &v, 0.5f, minV, maxV, "%.2f")) {
                    action[key] = static_cast<double>(v);
                    pendingCommit = true;
                }
            }
        };
        if (type == "resource.transfer") {
            editText("res_from", "From", "from", "Source resource (e.g. reserve)");
            editText("res_to", "To", "to", "Destination resource (e.g. ammo)");
            editOptionalNumber("res_amount", "Amount", "amount", 1.0f, 0.0f, 1e9f);
            editOptionalNumber("res_duration", "Duration (s)", "duration_s", 1.0f, 0.0f, 3600.0f);
            return;
        }
        editText("res_name", "Resource", "resource", "Resource name (e.g. ammo)");
        if (type == "resource.add") {
            float delta = action.value("delta", 0.0f);
            if (UI::Authoring::floatRow("res_delta", "Delta", &delta, 0.5f, -1e9f, 1e9f, "%.2f")) {
                action["delta"] = static_cast<double>(delta);
                pendingCommit = true;
            }
        } else {
            editOptionalNumber("res_value", "Value", "value", 0.0f, 0.0f, 1e9f);
            editOptionalNumber("res_max", "Max", "max", 100.0f, 0.0f, 1e9f);
            if (!action.contains("value") && !action.contains("max")) {
                ImGui::TextColored(UI::Authoring::tokens().error,
                                   "Set at least one of Value or Max.");
            }
        }
        return;
    }

    if (type == "entity.spawn") {
        std::string prefab = action.value("prefab", std::string{});
        if (UI::Authoring::textRow("spawn_prefab", "Prefab", prefab, "Prefab name")) {
            action["prefab"] = prefab;
            pendingCommit = true;
        }
        std::string name = action.value("name", std::string{});
        if (UI::Authoring::textRow("spawn_name", "Name", name, "Optional instance name")) {
            if (name.empty()) {
                action.erase("name");
            } else {
                action["name"] = name;
            }
            pendingCommit = true;
        }
        bool hasPos = action.contains("position") && action["position"].is_array() &&
                      action["position"].size() >= 3;
        if (UI::Authoring::checkboxRow("spawn_use_pos", "Override pos", &hasPos)) {
            if (hasPos) {
                action["position"] = Json::array({0.0, 0.0, 0.0});
            } else {
                action.erase("position");
            }
            commitNow = true;
        }
        if (hasPos) {
            float pos[3] = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < 3; ++k) {
                if (action["position"][k].is_number()) {
                    pos[k] = action["position"][k].get<float>();
                }
            }
            if (UI::Authoring::vec3Row("spawn_pos", "Position", pos, 0.05f, "%.2f",
                                       UI::Authoring::FieldMeta{nullptr, "m"})) {
                action["position"] = Json::array({
                    static_cast<double>(pos[0]),
                    static_cast<double>(pos[1]),
                    static_cast<double>(pos[2])
                });
                pendingCommit = true;
            }
        }
        return;
    }

    if (type == "entity.despawn") {
        editEntityKey("despawn_target", "Entity", "entity", "Mesh name or $target / $other");
        return;
    }

    if (type == "physics.impulse") {
        editEntityKey("imp_target", "Entity", "entity", "Rigid-body mesh or $target / $other");
        // Mode: a fixed vector, or a magnitude along a direction (event normal or fixed).
        constexpr const char* modes[] = {"Vector", "Along normal", "Into surface", "Along direction"};
        const auto dir = action.find("direction");
        int mode = !action.contains("magnitude") ? 0
                   : (dir != action.end() && dir->is_string())
                       ? (dir->get<std::string>() == "$normal" ? 1 : 2)
                       : 3;
        if (UI::Authoring::segmentedRow("imp_mode", "Impulse", &mode, modes, IM_ARRAYSIZE(modes))) {
            if (mode == 0) {
                action.erase("magnitude");
                action.erase("direction");
                if (!action.contains("impulse")) {
                    action["impulse"] = Json::array({0.0, 5.0, 0.0});
                }
            } else {
                action.erase("impulse");
                if (!action.contains("magnitude")) {
                    action["magnitude"] = 5.0;
                }
                action["direction"] = mode == 1 ? Json("$normal")
                                      : mode == 2 ? Json("-$normal")
                                                  : Json::array({0.0, 1.0, 0.0});
            }
            commitNow = true;
        }
        const auto vec3Key = [&](const char* id, const char* label, const char* key) {
            float v[3] = {0.0f, 0.0f, 0.0f};
            if (action.contains(key) && action[key].is_array() && action[key].size() >= 3) {
                for (int k = 0; k < 3; ++k) {
                    if (action[key][k].is_number()) {
                        v[k] = action[key][k].get<float>();
                    }
                }
            }
            if (UI::Authoring::vec3Row(id, label, v, 0.1f, "%.2f")) {
                action[key] = Json::array({static_cast<double>(v[0]), static_cast<double>(v[1]),
                                           static_cast<double>(v[2])});
                pendingCommit = true;
            }
        };
        if (mode == 0) {
            vec3Key("imp_vec", "Impulse (kg*m/s)", "impulse");
        } else {
            float magnitude = action.value("magnitude", 5.0f);
            if (UI::Authoring::floatRow("imp_mag", "Magnitude", &magnitude, 0.1f, -1e5f, 1e5f,
                                        "%.2f", {.unit = "kg*m/s"})) {
                action["magnitude"] = magnitude;
                pendingCommit = true;
            }
            if (mode == 3) {
                vec3Key("imp_dir", "Direction", "direction");
            }
        }
        bool atHit = action.contains("at");
        if (UI::Authoring::checkboxRow("imp_at", "At event position", &atHit,
                                       UI::Authoring::FieldMeta{"Apply at $position (adds spin)"})) {
            if (atHit) {
                action["at"] = "$position";
            } else {
                action.erase("at");
            }
            commitNow = true;
        }
        bool optional = !action.value("require_body", true);
        if (UI::Authoring::checkboxRow("imp_optional", "Skip non-bodies", &optional,
                                       UI::Authoring::FieldMeta{"Entities without a dynamic body are skipped instead of failing the rule"})) {
            if (optional) {
                action["require_body"] = false;
            } else {
                action.erase("require_body");
            }
            commitNow = true;
        }
        return;
    }

    if (type == "physics.set_constraint_motor") {
        std::string constraint = action.value("constraint", std::string{});
        if (UI::Authoring::textRow("motor_constraint", "Constraint", constraint, "Joint / constraint ID")) {
            action["constraint"] = constraint;
            pendingCommit = true;
        }
        static const char* const kMotorModes[] = {"off", "velocity", "position"};
        const std::string mode = action.value("mode", std::string("velocity"));
        int modeIdx = 1;
        if (mode == "off") {
            modeIdx = 0;
        } else if (mode == "position") {
            modeIdx = 2;
        }
        if (UI::Authoring::segmentedRow("motor_mode", "Mode", &modeIdx, kMotorModes, 3)) {
            action["mode"] = kMotorModes[modeIdx];
            if (modeIdx != 0 && !action.contains("target")) {
                action["target"] = 0.0;
            }
            commitNow = true;
        }
        if (modeIdx != 0) {
            float target = action.value("target", 0.0f);
            if (UI::Authoring::floatRow("motor_target", "Target", &target, 0.1f, -1e5f, 1e5f, "%.2f")) {
                action["target"] = static_cast<double>(target);
                pendingCommit = true;
            }
        }
        return;
    }

    // Optional position: "$position" toggle or a fixed [x,y,z]. Shared by effect.play and
    // light.pulse (both omit the key to mean "the triggering event's position / the light's own").
    auto editOptionalPosition = [&](const char* idPrefix, bool allowFixed) {
        const bool hasKey = action.contains("position");
        const bool isEvent = hasKey && action["position"].is_string() &&
                             action["position"].get<std::string>() == "$position";
        bool useEvent = isEvent;
        const std::string evId = std::string(idPrefix) + "_evpos";
        if (UI::Authoring::checkboxRow(evId.c_str(), "At event position", &useEvent,
                                       UI::Authoring::FieldMeta{"Use $position of the triggering event"})) {
            if (useEvent) {
                action["position"] = "$position";
            } else {
                action.erase("position");
            }
            commitNow = true;
        }
        if (allowFixed && !useEvent) {
            bool fixed = hasKey && action["position"].is_array();
            const std::string fxId = std::string(idPrefix) + "_fixpos";
            if (UI::Authoring::checkboxRow(fxId.c_str(), "Fixed position", &fixed)) {
                if (fixed) {
                    action["position"] = Json::array({0.0, 0.0, 0.0});
                } else {
                    action.erase("position");
                }
                commitNow = true;
            }
            if (fixed) {
                float pos[3] = {0.0f, 0.0f, 0.0f};
                if (action["position"].is_array() && action["position"].size() >= 3) {
                    for (int k = 0; k < 3; ++k) {
                        if (action["position"][k].is_number()) {
                            pos[k] = action["position"][k].get<float>();
                        }
                    }
                }
                const std::string vId = std::string(idPrefix) + "_pos";
                if (UI::Authoring::vec3Row(vId.c_str(), "Position", pos, 0.05f, "%.2f",
                                           UI::Authoring::FieldMeta{nullptr, "m"})) {
                    action["position"] = Json::array({static_cast<double>(pos[0]),
                                                      static_cast<double>(pos[1]),
                                                      static_cast<double>(pos[2])});
                    pendingCommit = true;
                }
            }
        }
    };

    if (type == "hud.animate") {
        std::string widget = action.value("widget", std::string{});
        std::vector<std::string> ids;
        for (const auto& item : Game::authoredHud()) {
            if (item.is_object() && item.value("id", std::string{}).size()) {
                ids.push_back(item["id"].get<std::string>());
            }
        }
        if (UI::Authoring::referencePickerRow("hud_anim_pick", "Widget", widget, ids, "Select widget",
                                              UI::Authoring::FieldMeta{"Widget from the HUD canvas"})) {
            action["widget"] = widget;
            commitNow = true;
        }
        std::string typed = widget;
        if (UI::Authoring::textRow("hud_anim_text", "Widget id", typed, "or type an id",
                                   UI::Authoring::FieldMeta{"Free text; the widget may be authored later"})) {
            action["widget"] = typed;
            pendingCommit = true;
        }
        if (!widget.empty() && std::find(ids.begin(), ids.end(), widget) == ids.end()) {
            ImGui::TextColored(UI::Authoring::tokens().error, "No HUD widget with this id is authored.");
        }
        static const char* kinds[] = {"pulse", "flash", "blink", "enter", "exit"};
        const std::string current = action.value("anim", std::string("pulse"));
        int kindIdx = 0;
        for (int i = 0; i < 5; ++i) {
            if (current == kinds[i]) {
                kindIdx = i;
            }
        }
        if (UI::Authoring::comboRow("hud_anim_kind", "Animation", &kindIdx, kinds, 5,
                                    UI::Authoring::FieldMeta{"Uses the widget's authored anim block; "
                                                             "an exit keeps it hidden until enter"})) {
            action["anim"] = kinds[kindIdx];
            commitNow = true;
        }
        float duration = action.value("duration_s", 0.0f);
        if (UI::Authoring::floatRow("hud_anim_dur", "Duration", &duration, 0.05f, 0.0f, 60.0f, "%.2f",
                                    UI::Authoring::FieldMeta{"0 = the authored / default duration", "s"})) {
            if (duration < 0.05f) {
                action.erase("duration_s");
            } else {
                action["duration_s"] = static_cast<double>(duration);
            }
            pendingCommit = true;
        }
        return;
    }

    if (type == "effect.play") {
        std::string preset = action.value("preset", std::string{});
        const Json& presets = Game::authoredEffects();
        std::vector<std::string> names;
        if (presets.is_object()) {
            for (auto it = presets.begin(); it != presets.end(); ++it) {
                names.push_back(it.key());
            }
        }
        if (UI::Authoring::referencePickerRow("fx_preset_pick", "Preset", preset, names, "Select preset",
                                              UI::Authoring::FieldMeta{"Preset from Game Design -> Effects"})) {
            action["preset"] = preset;
            commitNow = true;
        }
        std::string typed = preset;
        if (UI::Authoring::textRow("fx_preset_text", "Preset name", typed, "or type a name",
                                   UI::Authoring::FieldMeta{"Free text; the preset may be authored later"})) {
            action["preset"] = typed;
            pendingCommit = true;
        }
        if (!preset.empty() && std::find(names.begin(), names.end(), preset) == names.end()) {
            ImGui::TextColored(UI::Authoring::tokens().error, "No preset with this name is authored.");
        }
        editOptionalPosition("fx", true);
        return;
    }

    if (type == "physics.break") {
        editEntityKey("brk_target", "Entity", "entity",
                      "Any shard of a pre-cut fracture group (e.g. $target of a hit) or the group name");
        editOptionalPosition("brk", true);
        const bool useImpulse = action.contains("impulse");
        int force = useImpulse ? 1 : 0;
        constexpr const char* forceModes[] = {"Speed", "Impulse"};
        if (UI::Authoring::segmentedRow("brk_force", "Blast by", &force, forceModes,
                                        IM_ARRAYSIZE(forceModes))) {
            if (force == 1) {
                action.erase("speed");
                action["impulse"] = 60.0;
            } else {
                action.erase("impulse");
                action["speed"] = 6.0;
            }
            commitNow = true;
        }
        if (force == 1) {
            float impulse = action.value("impulse", 60.0f);
            if (UI::Authoring::floatRow("brk_impulse", "Impulse", &impulse, 1.0f, 0.0f, 1e6f, "%.1f",
                                        UI::Authoring::FieldMeta{"Shard launch speed = impulse / group mass",
                                                                 "N*s"})) {
                action["impulse"] = static_cast<double>(impulse);
                pendingCommit = true;
            }
        } else {
            float speed = action.value("speed", 6.0f);
            if (UI::Authoring::floatRow("brk_speed", "Speed", &speed, 0.1f, 0.0f, 1e4f, "%.2f",
                                        UI::Authoring::FieldMeta{"Outward launch speed of the shards", "m/s"})) {
                action["speed"] = static_cast<double>(speed);
                pendingCommit = true;
            }
        }
        bool optional = !action.value("require_group", true);
        if (UI::Authoring::checkboxRow("brk_optional", "Skip non-fractured", &optional,
                                       UI::Authoring::FieldMeta{"Entities that are not fracture members are skipped instead of failing the rule"})) {
            if (optional) {
                action["require_group"] = false;
            } else {
                action.erase("require_group");
            }
            commitNow = true;
        }
        return;
    }

    if (type == "entity.activate") {
        std::string pool = action.value("pool", std::string{});
        std::vector<std::string> poolNames;
        const Json poolState = Game::poolsStatus();
        if (poolState.contains("pools") && poolState["pools"].is_object()) {
            for (auto it = poolState["pools"].begin(); it != poolState["pools"].end(); ++it) {
                poolNames.push_back(it.key());
            }
        }
        if (UI::Authoring::referencePickerRow("act_pool_pick", "Pool", pool, poolNames, "Select pool",
                                              UI::Authoring::FieldMeta{"Objects tagged pool:<name>"})) {
            action["pool"] = pool;
            commitNow = true;
        }
        std::string typedPool = pool;
        if (UI::Authoring::textRow("act_pool_text", "Pool name", typedPool, "or type a name",
                                   UI::Authoring::FieldMeta{"Free text; tag objects pool:<name> in Components"})) {
            action["pool"] = typedPool;
            pendingCommit = true;
        }
        if (!pool.empty() && std::find(poolNames.begin(), poolNames.end(), pool) == poolNames.end()) {
            ImGui::TextColored(UI::Authoring::tokens().error, "No object is tagged pool:%s.", pool.c_str());
        }
        if (!action.contains("position")) {
            action["position"] = "$position";
            commitNow = true;
        }
        editOptionalPosition("act", true);
        if (!action.contains("position")) {
            action["position"] = Json::array({0.0, 0.0, 0.0});
            commitNow = true;
        }
        bool align = action.value("align", false);
        if (UI::Authoring::checkboxRow("act_align", "Align to surface", &align,
                                       UI::Authoring::FieldMeta{"Rotate the object so its +Y axis follows the event normal"})) {
            if (align) {
                action["align"] = true;
            } else {
                action.erase("align");
            }
            commitNow = true;
        }
        // Launch: none, a fixed impulse vector, or a magnitude along a direction.
        constexpr const char* launchModes[] = {"None", "Vector", "Along normal", "Into surface",
                                               "Along direction"};
        const auto dir = action.find("direction");
        int launch = action.contains("impulse") ? 1
                     : !action.contains("magnitude") ? 0
                     : (dir != action.end() && dir->is_string())
                         ? (dir->get<std::string>() == "$normal" ? 2 : 3)
                         : 4;
        if (UI::Authoring::segmentedRow("act_launch", "Launch", &launch, launchModes,
                                        IM_ARRAYSIZE(launchModes))) {
            action.erase("impulse");
            action.erase("magnitude");
            action.erase("direction");
            if (launch == 1) {
                action["impulse"] = Json::array({0.0, 5.0, 0.0});
            } else if (launch >= 2) {
                action["magnitude"] = 5.0;
                action["direction"] = launch == 2 ? Json("$normal")
                                      : launch == 3 ? Json("-$normal")
                                                    : Json::array({0.0, 1.0, 0.0});
            }
            commitNow = true;
        }
        const auto vec3Key = [&](const char* id, const char* label, const char* key) {
            float v[3] = {0.0f, 0.0f, 0.0f};
            if (action.contains(key) && action[key].is_array() && action[key].size() >= 3) {
                for (int k = 0; k < 3; ++k) {
                    if (action[key][k].is_number()) {
                        v[k] = action[key][k].get<float>();
                    }
                }
            }
            if (UI::Authoring::vec3Row(id, label, v, 0.1f, "%.2f")) {
                action[key] = Json::array({static_cast<double>(v[0]), static_cast<double>(v[1]),
                                           static_cast<double>(v[2])});
                pendingCommit = true;
            }
        };
        if (launch == 1) {
            vec3Key("act_imp", "Impulse (kg*m/s)", "impulse");
        } else if (launch >= 2) {
            float magnitude = action.value("magnitude", 5.0f);
            if (UI::Authoring::floatRow("act_mag", "Magnitude", &magnitude, 0.1f, -1e5f, 1e5f, "%.2f",
                                        {.unit = "kg*m/s"})) {
                action["magnitude"] = magnitude;
                pendingCommit = true;
            }
            if (launch == 4) {
                vec3Key("act_dir", "Direction", "direction");
            }
        }
        float lifetime = action.value("lifetime_s", 0.0f);
        if (UI::Authoring::floatRow("act_life", "Lifetime", &lifetime, 0.1f, 0.0f, 3600.0f, "%.2f",
                                    UI::Authoring::FieldMeta{"0 = stays until released; otherwise it "
                                                             "returns to the pool after this time",
                                                             "s"})) {
            if (lifetime < 0.01f) {
                action.erase("lifetime_s");
            } else {
                action["lifetime_s"] = static_cast<double>(lifetime);
            }
            pendingCommit = true;
        }
        return;
    }

    if (type == "entity.release") {
        const bool byPool = action.contains("pool");
        int target = byPool ? 1 : 0;
        constexpr const char* targetModes[] = {"Entity", "Pool"};
        if (UI::Authoring::segmentedRow("rel_mode", "Release", &target, targetModes,
                                        IM_ARRAYSIZE(targetModes))) {
            if (target == 1) {
                action.erase("entity");
                action["pool"] = "";
            } else {
                action.erase("pool");
                action["entity"] = "$target";
            }
            commitNow = true;
        }
        if (target == 1) {
            std::string pool = action.value("pool", std::string{});
            if (UI::Authoring::textRow("rel_pool", "Pool name", pool, "Releases every active member")) {
                action["pool"] = pool;
                pendingCommit = true;
            }
        } else {
            editEntityKey("rel_entity", "Entity", "entity",
                          "Pooled object or $target / $other (non-pool entities are ignored)");
        }
        return;
    }

    if (type == "light.pulse") {
        std::string lights;
        if (action.contains("lights")) {
            const Json& v = action["lights"];
            if (v.is_string()) {
                lights = v.get<std::string>();
            } else if (v.is_array()) {
                for (const auto& e : v) {
                    if (e.is_string()) {
                        lights += (lights.empty() ? "" : ", ") + e.get<std::string>();
                    }
                }
            }
        }
        if (UI::Authoring::textRow("lp_lights", "Lights", lights, "light name, or a, b, c",
                                   UI::Authoring::FieldMeta{"One light or a comma-separated pool; "
                                                            "a busy pool reuses the oldest pulse"})) {
            std::vector<std::string> parts;
            std::string cur;
            for (char c : lights + ",") {
                if (c == ',') {
                    const auto b = cur.find_first_not_of(" \t");
                    const auto e = cur.find_last_not_of(" \t");
                    if (b != std::string::npos) {
                        parts.push_back(cur.substr(b, e - b + 1));
                    }
                    cur.clear();
                } else {
                    cur += c;
                }
            }
            if (parts.size() == 1) {
                action["lights"] = parts[0];
            } else {
                action["lights"] = parts;
            }
            pendingCommit = true;
        }
        float intensity = action.value("intensity", 5.0f);
        if (UI::Authoring::floatRow("lp_intensity", "Intensity", &intensity, 0.1f, 0.0f, 1e6f, "%.2f")) {
            action["intensity"] = static_cast<double>(intensity);
            pendingCommit = true;
        }
        float duration = action.value("duration_s", 0.3f);
        if (UI::Authoring::floatRow("lp_duration", "Duration", &duration, 0.02f, 0.01f, 60.0f, "%.2f",
                                    UI::Authoring::FieldMeta{"Fade-out time back to resting intensity", "s"})) {
            action["duration_s"] = static_cast<double>(duration);
            pendingCommit = true;
        }
        float falloff = action.value("falloff", 1.0f);
        if (UI::Authoring::floatRow("lp_falloff", "Falloff", &falloff, 0.05f, 0.0f, 16.0f, "%.2f",
                                    UI::Authoring::FieldMeta{"Fade curve exponent"})) {
            action["falloff"] = static_cast<double>(falloff);
            pendingCommit = true;
        }
        bool hasColor = action.contains("color") && action["color"].is_array();
        if (UI::Authoring::checkboxRow("lp_color_use", "Override color", &hasColor)) {
            if (hasColor) {
                action["color"] = Json::array({1.0, 1.0, 1.0});
            } else {
                action.erase("color");
            }
            commitNow = true;
        }
        if (hasColor) {
            float col[3] = {1.0f, 1.0f, 1.0f};
            if (action["color"].size() >= 3) {
                for (int k = 0; k < 3; ++k) {
                    if (action["color"][k].is_number()) {
                        col[k] = action["color"][k].get<float>();
                    }
                }
            }
            if (ImGui::ColorEdit3("Color##lp_color", col)) {
                action["color"] = Json::array({static_cast<double>(col[0]),
                                               static_cast<double>(col[1]),
                                               static_cast<double>(col[2])});
                pendingCommit = true;
            }
        }
        editOptionalPosition("lp", true);
        float normalOffset = action.value("normal_offset", 0.0f);
        if (UI::Authoring::floatRow("lp_normal_offset", "Normal offset", &normalOffset, 0.01f, -10.0f, 10.0f,
                                    "%.2f",
                                    UI::Authoring::FieldMeta{"Push the light along the event normal", "m"})) {
            if (normalOffset == 0.0f) {
                action.erase("normal_offset");
            } else {
                action["normal_offset"] = static_cast<double>(normalOffset);
            }
            pendingCommit = true;
        }
        return;
    }

    if (type == "scene.load") {
        std::string path = action.value("path", std::string{});
        if (UI::Authoring::textRow("scene_path", "Scene path", path, "relative or project path")) {
            action["path"] = path;
            pendingCommit = true;
        }
        return;
    }

    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    ImGui::TextColored(t.text_muted, "Edit parameters via Advanced: Action JSON below.");
}

void drawInspector(EditorState& state,
                   Json& rule,
                   const std::vector<std::string>& eventNames,
                   const std::vector<std::string>& actionNames,
                   const std::vector<std::string>& sceneObjects,
                   bool editing) {
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    bool commitNow = false;

    // 1. Rule Settings card
    UI::Authoring::CardOptions settingsOpts;
    settingsOpts.default_open = true;
    if (UI::Authoring::beginCard("rule_settings", "Rule Settings", settingsOpts)) {
        ImGui::BeginDisabled(!editing);
        std::string ruleId = rule.value("id", std::string{});
        if (UI::Authoring::textRow("rule_id", "ID", ruleId, "rule_id")) {
            rule["id"] = ruleId;
            state.pending_commit = true;
        }
        bool enabled = rule.value("enabled", true);
        if (UI::Authoring::checkboxRow("rule_enabled", "Enabled", &enabled)) {
            rule["enabled"] = enabled;
            commitNow = true;
        }
        float cooldown = rule.value("cooldown_s", 0.0f);
        if (UI::Authoring::floatRow("rule_cooldown", "Cooldown", &cooldown, 0.1f, 0.0f, 3600.0f, "%.2f",
                                    UI::Authoring::FieldMeta{"Minimum seconds between triggers", "s"})) {
            rule["cooldown_s"] = static_cast<double>(cooldown);
            state.pending_commit = true;
        }
        int maxTriggers = rule.value("max_triggers", 0);
        if (UI::Authoring::intRow("rule_max_triggers", "Max triggers", &maxTriggers, 0, 10000,
                                  UI::Authoring::FieldMeta{"0 = unlimited triggers"})) {
            rule["max_triggers"] = maxTriggers;
            state.pending_commit = true;
        }
        ImGui::EndDisabled();
        UI::Authoring::endCard();
    }

    // 2. Selected Node: WHEN or DO #i
    if (state.selected_node_kind == SelectedNodeKind::When) {
        Json& when = rule["when"];
        if (!when.is_object()) {
            when = Json::object({{"type", "event"}, {"event", "interaction.use"}});
        }
        const std::string condType = when.value("type", std::string("event"));

        UI::Authoring::CardOptions whenOpts;
        whenOpts.badge = condType.c_str();
        whenOpts.badge_color = t.accent;
        whenOpts.default_open = true;

        if (UI::Authoring::beginCard("when_inspector", "WHEN (Condition)", whenOpts)) {
            ImGui::BeginDisabled(!editing);
            if (condType == "event") {
                std::string eventName = when.value("event", std::string{});
                if (UI::Authoring::referencePickerRow(
                        "when_event", "Event", eventName, eventNames, "Select event",
                        UI::Authoring::FieldMeta{"Registered gameplay event type"})) {
                    when["event"] = eventName;
                    commitNow = true;
                }

                const std::vector<std::string> condEntityCandidates =
                    buildEntityCandidates(sceneObjects, false);

                std::string target = when.value("target", std::string{});
                if (drawEntityOrCustomRow(
                        "when_target", "Target", target, condEntityCandidates, "Any target",
                        "Entity the event is about (empty = any)", commitNow)) {
                    if (target.empty()) {
                        when.erase("target");
                    } else {
                        when["target"] = target;
                    }
                }

                std::string other = when.value("other", std::string{});
                if (drawEntityOrCustomRow(
                        "when_other", "Other", other, condEntityCandidates, "Any other",
                        "Other body involved, e.g. crate on plate (empty = any)", commitNow)) {
                    if (other.empty()) {
                        when.erase("other");
                    } else {
                        when["other"] = other;
                    }
                }

                std::string otherTag = when.value("other_tag", std::string{});
                if (drawEntityOrCustomRow(
                        "when_other_tag", "Other tag", otherTag, condEntityCandidates, "Any tag",
                        "Other body must carry this tag (empty = any)", commitNow)) {
                    if (otherTag.empty()) {
                        when.erase("other_tag");
                    } else {
                        when["other_tag"] = otherTag;
                    }
                }
            } else {
                drawConditionTreeSummary(when, t, 0);
            }

            if (UI::Authoring::beginAdvanced("cond_raw_json", "Condition JSON")) {
                const std::string dump = when.dump(2);
                if (state.cond_json_source != dump) {
                    state.cond_json_source = dump;
                    state.cond_json_buf = dump;
                    state.cond_json_error.clear();
                }
                if (!state.cond_json_error.empty()) {
                    UI::Authoring::validationBanner(
                        UI::Authoring::Severity::Error, state.cond_json_error.c_str()
                    );
                }
                ImGui::InputTextMultiline(
                    "##cond_json_edit",
                    state.cond_json_buf.data(),
                    state.cond_json_buf.capacity() + 1,
                    ImVec2(-1.0f, t.row_height * 6.0f),
                    ImGuiInputTextFlags_CallbackResize,
                    resizeStringCallback,
                    &state.cond_json_buf
                );
                if (ImGui::Button("Apply Condition JSON")) {
                    Json parsed = Json::parse(state.cond_json_buf, nullptr, false);
                    if (!parsed.is_object()) {
                        state.cond_json_error = "Condition JSON must be a valid JSON object.";
                    } else {
                        state.cond_json_error.clear();
                        when = std::move(parsed);
                        commitNow = true;
                    }
                }
                UI::Authoring::endAdvanced();
            }
            ImGui::EndDisabled();
            UI::Authoring::endCard();
        }
    } else if (rule.contains("actions") && rule["actions"].is_array() &&
               state.selected_action_index < rule["actions"].size()) {
        Json& action = rule["actions"][state.selected_action_index];
        const std::string actionType = action.value("type", std::string("action"));

        char titleBuf[64];
        std::snprintf(titleBuf, sizeof(titleBuf), "DO #%zu (%s)",
                      state.selected_action_index + 1, actionType.c_str());

        UI::Authoring::CardOptions actOpts;
        actOpts.badge = actionType.c_str();
        actOpts.badge_color = t.success;
        actOpts.default_open = true;

        if (UI::Authoring::beginCard("action_inspector", titleBuf, actOpts)) {
            ImGui::BeginDisabled(!editing);
            int delayMs = static_cast<int>(std::lround(action.value("delay_ms", 0.0)));
            if (UI::Authoring::intRow("action_delay_ms", "Delay", &delayMs, 0, 600000,
                                      UI::Authoring::FieldMeta{"Delay before execution", "ms"})) {
                if (delayMs <= 0) {
                    action.erase("delay_ms");
                } else {
                    action["delay_ms"] = delayMs;
                }
                state.pending_commit = true;
            }

            const std::vector<std::string> entityCandidates =
                buildEntityCandidates(sceneObjects, true);
            drawTypedActionFields(action, actionType, entityCandidates, commitNow, state.pending_commit);

            if (UI::Authoring::beginAdvanced("action_raw_json", "Advanced: Action JSON")) {
                const std::string dump = action.dump(2);
                if (state.action_json_source != dump) {
                    state.action_json_source = dump;
                    state.action_json_buf = dump;
                    state.action_json_error.clear();
                }
                if (!state.action_json_error.empty()) {
                    UI::Authoring::validationBanner(
                        UI::Authoring::Severity::Error, state.action_json_error.c_str()
                    );
                }
                ImGui::TextColored(
                    t.text_muted,
                    "Placeholders: $target and $other resolve to the event's entities."
                );
                ImGui::InputTextMultiline(
                    "##action_json_edit",
                    state.action_json_buf.data(),
                    state.action_json_buf.capacity() + 1,
                    ImVec2(-1.0f, t.row_height * 6.0f),
                    ImGuiInputTextFlags_CallbackResize,
                    resizeStringCallback,
                    &state.action_json_buf
                );
                if (ImGui::Button("Apply Action JSON")) {
                    Json parsed = Json::parse(state.action_json_buf, nullptr, false);
                    if (!parsed.is_object() || !parsed.contains("type") ||
                        !parsed["type"].is_string()) {
                        state.action_json_error =
                            "Action JSON must be an object containing a string \"type\".";
                    } else {
                        state.action_json_error.clear();
                        action = std::move(parsed);
                        commitNow = true;
                    }
                }
                UI::Authoring::endAdvanced();
            }
            ImGui::EndDisabled();
            UI::Authoring::endCard();
        }
    }

    // 3. Action Chain card (reorder, remove, + Add Action)
    UI::Authoring::CardOptions chainOpts;
    chainOpts.default_open = true;
    if (UI::Authoring::beginCard("action_chain", "DO (Action Chain)", chainOpts)) {
        Json& actions = rule["actions"];
        if (!actions.is_array()) {
            actions = Json::array();
        }

        ImGui::BeginDisabled(!editing);
        for (std::size_t i = 0; i < actions.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            const bool selected = (state.selected_node_kind == SelectedNodeKind::Action) &&
                                  (state.selected_action_index == i);
            const std::string aType = actions[i].value("type", std::string("action"));
            const double delayMs = actions[i].value("delay_ms", 0.0);

            char rowLabel[96];
            if (delayMs > 0.0) {
                std::snprintf(rowLabel, sizeof(rowLabel), "#%zu  %s  (+%.0fms)",
                              i + 1, aType.c_str(), delayMs);
            } else {
                std::snprintf(rowLabel, sizeof(rowLabel), "#%zu  %s", i + 1, aType.c_str());
            }

            const float btnW = t.row_height;
            const float gap = ImGui::GetStyle().ItemSpacing.x * 0.5f;
            const float btnsTotalW = btnW * 3.0f + gap * 3.0f;
            const float avail = ImGui::GetContentRegionAvail().x;
            const float selW = (std::max)(t.font_size * 6.0f, avail - btnsTotalW);

            if (ImGui::Selectable(rowLabel, selected, ImGuiSelectableFlags_None, ImVec2(selW, 0.0f))) {
                state.selected_node_kind = SelectedNodeKind::Action;
                state.selected_action_index = i;
            }

            ImGui::SameLine(0.0f, gap);
            ImGui::BeginDisabled(i == 0);
            if (ImGui::Button("^##up", ImVec2(btnW, 0.0f))) {
                std::swap(actions[i], actions[i - 1]);
                if (state.selected_node_kind == SelectedNodeKind::Action) {
                    if (state.selected_action_index == i) {
                        state.selected_action_index = i - 1;
                    } else if (state.selected_action_index == i - 1) {
                        state.selected_action_index = i;
                    }
                }
                commitNow = true;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Move Up");
            }
            ImGui::EndDisabled();

            ImGui::SameLine(0.0f, gap);
            ImGui::BeginDisabled(i + 1 >= actions.size());
            if (ImGui::Button("v##down", ImVec2(btnW, 0.0f))) {
                std::swap(actions[i], actions[i + 1]);
                if (state.selected_node_kind == SelectedNodeKind::Action) {
                    if (state.selected_action_index == i) {
                        state.selected_action_index = i + 1;
                    } else if (state.selected_action_index == i + 1) {
                        state.selected_action_index = i;
                    }
                }
                commitNow = true;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Move Down");
            }
            ImGui::EndDisabled();

            ImGui::SameLine(0.0f, gap);
            ImGui::BeginDisabled(actions.size() <= 1);
            if (ImGui::Button("x##rm", ImVec2(btnW, 0.0f))) {
                actions.erase(actions.begin() + static_cast<std::ptrdiff_t>(i));
                if (state.selected_action_index >= actions.size()) {
                    state.selected_action_index = actions.empty() ? 0 : (actions.size() - 1);
                }
                commitNow = true;
                ImGui::EndDisabled();
                ImGui::PopID();
                break;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip(
                    actions.size() <= 1 ? "A rule must have at least one action" : "Remove action"
                );
            }
            ImGui::EndDisabled();

            ImGui::PopID();
        }

        ImGui::Spacing();
        if (ImGui::Button("+ Add Action##add_action_btn")) {
            ImGui::OpenPopup("##add_action_popup");
        }
        std::string pickedAction;
        if (drawActionPickerList("##add_action_popup", actionNames, t, pickedAction)) {
            actions.push_back(defaultActionJson(pickedAction));
            state.selected_node_kind = SelectedNodeKind::Action;
            state.selected_action_index = actions.size() - 1;
            commitNow = true;
        }
        ImGui::EndDisabled();

        UI::Authoring::endCard();
    }

    if (commitNow) {
        commitRules(state);
    }
}

int findTriggerCount(const Json& status, const std::string& ruleId) {
    if (!status.contains("rules") || !status["rules"].is_array()) {
        return 0;
    }
    for (const auto& runtime : status["rules"]) {
        if (runtime.is_object() && runtime.value("id", std::string{}) == ruleId) {
            return runtime.value("trigger_count", 0);
        }
    }
    return 0;
}

void drawLeftRulePane(EditorState& state,
                      const Json& status,
                      ImVec2 pos,
                      float width,
                      float height,
                      const UI::Authoring::ThemeTokens& t) {
    ImGui::SetCursorPos(pos);
    if (state.left_collapsed) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 6.0f));
        ImGui::BeginChild("##rules_list_pane", ImVec2(width, height), true,
                          ImGuiWindowFlags_NoScrollbar);
        const ImVec2 stripMin = ImGui::GetWindowPos();
        const ImVec2 stripSize = ImGui::GetWindowSize();
        const float btnSide = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        if (ImGui::Button(">##expand_rules_left", ImVec2(btnSide, ImGui::GetFrameHeight()))) {
            state.left_collapsed = false;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Expand rules list");
        }

        char countText[16];
        std::snprintf(countText, sizeof(countText), "%zu", state.draft_rules.size());
        const ImVec2 textSize = ImGui::CalcTextSize(countText);
        const float badgePadX = ImGui::GetFontSize() * 0.30f;
        const float badgePadY = ImGui::GetFontSize() * 0.18f;
        const float badgeW = (std::min)(stripSize.x - 4.0f, textSize.x + badgePadX * 2.0f);
        const float badgeH = textSize.y + badgePadY * 2.0f;
        const float headerBottom = ImGui::GetItemRectMax().y;
        const float centerY = (std::max)(
            headerBottom + badgeH * 0.5f + 6.0f,
            stripMin.y + stripSize.y * 0.5f
        );
        const ImVec2 badgeMin(stripMin.x + (stripSize.x - badgeW) * 0.5f,
                              centerY - badgeH * 0.5f);
        const ImVec2 badgeMax(badgeMin.x + badgeW, badgeMin.y + badgeH);
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        drawList->AddRectFilled(badgeMin, badgeMax, t.card_header_bg_u32, t.rounding);
        drawList->AddRect(badgeMin, badgeMax, t.card_border_u32, t.rounding);
        drawList->AddText(
            ImVec2(stripMin.x + (stripSize.x - textSize.x) * 0.5f,
                   centerY - textSize.y * 0.5f),
            t.text_u32,
            countText
        );
        if (ImGui::IsMouseHoveringRect(badgeMin, badgeMax)) {
            ImGui::SetTooltip("Rules: %zu", state.draft_rules.size());
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        return;
    }

    ImGui::BeginChild("##rules_list_pane", ImVec2(width, height), true,
                      ImGuiWindowFlags_NoScrollbar);
    char titleBuf[48];
    std::snprintf(titleBuf, sizeof(titleBuf), "Rules (%zu)", state.draft_rules.size());
    if (drawPaneHeader(titleBuf, "<##collapse_rules_left", "Collapse rules list", t)) {
        state.left_collapsed = true;
    }
    ImGui::Separator();
    ImGui::BeginChild("##rules_list_scroll", ImVec2(0.0f, 0.0f), false);
    for (std::size_t i = 0; i < state.draft_rules.size(); ++i) {
        const auto& r = state.draft_rules[i];
        const std::string id = r.value("id", "rule_" + std::to_string(i));
        const bool en = r.value("enabled", true);
        const int cnt = findTriggerCount(status, id);
        const bool isSel = (i == state.selected_rule_index);

        ImGui::PushID(static_cast<int>(i));
        if (!en) {
            ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
        }
        char rowBuf[160];
        std::snprintf(rowBuf, sizeof(rowBuf), "%s%s (%d)",
                      en ? "" : "[off] ", id.c_str(), cnt);
        if (ImGui::Selectable(rowBuf, isSel)) {
            state.selected_rule_index = i;
            state.selected_node_kind = SelectedNodeKind::When;
            state.selected_action_index = 0;
        }
        if (!en) {
            ImGui::PopStyleColor();
        }
        ImGui::PopID();
    }
    ImGui::EndChild();
    ImGui::EndChild();
}

void drawRightInspectorPane(EditorState& state,
                            const std::vector<std::string>& eventNames,
                            const std::vector<std::string>& actionNames,
                            const std::vector<std::string>& sceneObjects,
                            bool editing,
                            ImVec2 pos,
                            float width,
                            float height,
                            const UI::Authoring::ThemeTokens& t) {
    ImGui::SetCursorPos(pos);
    if (state.right_collapsed) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f, 6.0f));
        ImGui::BeginChild("##rules_inspector_pane", ImVec2(width, height), true,
                          ImGuiWindowFlags_NoScrollbar);
        const ImVec2 stripMin = ImGui::GetWindowPos();
        const ImVec2 stripSize = ImGui::GetWindowSize();
        const float btnSide = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        if (ImGui::Button("<##expand_rules_right", ImVec2(btnSide, ImGui::GetFrameHeight()))) {
            state.right_collapsed = false;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Expand inspector");
        }

        char badgeBuf[16];
        if (state.selected_node_kind == SelectedNodeKind::When) {
            std::snprintf(badgeBuf, sizeof(badgeBuf), "W");
        } else {
            std::snprintf(badgeBuf, sizeof(badgeBuf), "D%zu", state.selected_action_index + 1);
        }
        const ImVec2 textSize = ImGui::CalcTextSize(badgeBuf);
        const float badgePadX = ImGui::GetFontSize() * 0.25f;
        const float badgePadY = ImGui::GetFontSize() * 0.18f;
        const float badgeW = (std::min)(stripSize.x - 4.0f, textSize.x + badgePadX * 2.0f);
        const float badgeH = textSize.y + badgePadY * 2.0f;
        const float headerBottom = ImGui::GetItemRectMax().y;
        const float centerY = (std::max)(
            headerBottom + badgeH * 0.5f + 6.0f,
            stripMin.y + stripSize.y * 0.5f
        );
        const ImVec2 badgeMin(stripMin.x + (stripSize.x - badgeW) * 0.5f,
                              centerY - badgeH * 0.5f);
        const ImVec2 badgeMax(badgeMin.x + badgeW, badgeMin.y + badgeH);
        const ImVec4 tint = (state.selected_node_kind == SelectedNodeKind::When)
            ? t.accent
            : t.success;
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        drawList->AddRectFilled(badgeMin, badgeMax, toU32(withAlpha(tint, 0.20f)), t.rounding);
        drawList->AddRect(badgeMin, badgeMax, toU32(withAlpha(tint, 0.70f)), t.rounding);
        drawList->AddText(
            ImVec2(stripMin.x + (stripSize.x - textSize.x) * 0.5f,
                   centerY - textSize.y * 0.5f),
            t.text_u32,
            badgeBuf
        );
        if (ImGui::IsMouseHoveringRect(badgeMin, badgeMax)) {
            if (state.selected_node_kind == SelectedNodeKind::When) {
                ImGui::SetTooltip("Inspector: WHEN");
            } else {
                ImGui::SetTooltip("Inspector: DO #%zu", state.selected_action_index + 1);
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        return;
    }

    ImGui::BeginChild("##rules_inspector_pane", ImVec2(width, height), true,
                      ImGuiWindowFlags_NoScrollbar);
    if (drawPaneHeader("Inspector", ">##collapse_rules_right", "Collapse inspector", t)) {
        state.right_collapsed = true;
    }
    ImGui::Separator();
    ImGui::BeginChild("##rules_inspector_scroll", ImVec2(0.0f, 0.0f), false);
    if (!state.draft_rules.empty()) {
        state.selected_rule_index = (std::min)(
            state.selected_rule_index, state.draft_rules.size() - 1
        );
        drawInspector(
            state,
            state.draft_rules[state.selected_rule_index],
            eventNames,
            actionNames,
            sceneObjects,
            editing
        );
    }
    ImGui::EndChild();
    ImGui::EndChild();
}

} // namespace

void draw() {
    EditorState& state = editorState();
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    const ImGuiStyle& style = ImGui::GetStyle();

    Json status;
    const auto read = rtapi::gameRulesV2Command("status", Json::object(), status);
    if (!read.ok) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, read.error.c_str());
        return;
    }

    const Json authored = (status.contains("authored") && status["authored"].is_array())
        ? status["authored"]
        : Json::array();

    if (!state.has_draft || authored != state.last_authored) {
        state.last_authored = authored;
        state.draft_rules = authored;
        state.has_draft = true;
        state.pending_commit = false;
        state.error_message.clear();
    }

    const bool playtest = Game::playtestActive();
    const bool editing = !playtest;

    if (playtest) {
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Info,
            "Playtest active — stop Playtest to edit rules."
        );
        ImGui::Spacing();
    }

    if (!state.error_message.empty()) {
        if (UI::Authoring::validationBanner(
                UI::Authoring::Severity::Error,
                state.error_message.c_str(),
                "Revert")) {
            state.draft_rules = authored;
            state.pending_commit = false;
            state.error_message.clear();
        }
        ImGui::Spacing();
    }

    std::vector<BlackboardVarEntry> bbVars;
    const auto readBb = readBlackboardSnapshot(bbVars);

    auto drawBlackboardButton = [&](bool allowRightAlign, float rowScreenMaxX) {
        char bbLabel[48];
        std::snprintf(bbLabel, sizeof(bbLabel), "Blackboard (%zu) %s",
                      bbVars.size(), state.blackboard_open ? "^" : "v");
        const float bbW = ImGui::CalcTextSize(bbLabel).x + style.FramePadding.x * 2.0f;
        if (allowRightAlign) {
            const float availRight = rowScreenMaxX - ImGui::GetItemRectMax().x - style.ItemSpacing.x;
            if (availRight >= bbW) {
                ImGui::SameLine();
                const float extraSpace = availRight - bbW;
                if (extraSpace > 0.0f) {
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + extraSpace);
                }
            }
        }
        if (state.blackboard_open) {
            ImGui::PushStyleColor(ImGuiCol_Button, lerpColor(t.input_bg, t.accent, 0.30f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, lerpColor(t.input_bg, t.accent, 0.45f));
        }
        if (ImGui::Button(bbLabel)) {
            state.blackboard_open = !state.blackboard_open;
        }
        if (state.blackboard_open) {
            ImGui::PopStyleColor(2);
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Toggle Blackboard variables drawer");
        }
    };

    if (!state.draft_rules.is_array() || state.draft_rules.empty()) {
        drawBlackboardButton(false, 0.0f);
        drawBlackboardDrawer(state, readBb, bbVars);
        drawEmptyRecipes(state, editing);
        return;
    }

    state.selected_rule_index = (std::min)(state.selected_rule_index, state.draft_rules.size() - 1);

    const Json registry = Game::registry().describe();
    const std::vector<std::string> eventNames =
        collectRegistryNames(registry.value("events", Json::array()));
    const std::vector<std::string> actionNames =
        collectRegistryNames(registry.value("actions", Json::array()));
    const std::vector<std::string> sceneObjects = rtapi::listObjects();

    // Compact single-row top toolbar
    const float rowScreenMaxX = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float frameH = ImGui::GetFrameHeight();
    bool hasRowItems = false;
    auto sameLineIfFits = [&](float nextItemW) -> bool {
        if (!hasRowItems) {
            hasRowItems = true;
            return false;
        }
        const float nextLeft = ImGui::GetItemRectMax().x + style.ItemSpacing.x;
        if (nextLeft + nextItemW <= rowScreenMaxX) {
            ImGui::SameLine();
            return true;
        }
        return false;
    };
    auto drawToolbarDivider = [&](float nextGroupW) {
        const float dividerW = 1.0f + style.ItemSpacing.x;
        if (sameLineIfFits(dividerW + nextGroupW)) {
            const ImVec2 divPos = ImGui::GetCursorScreenPos();
            const float divX = std::floor(divPos.x) + 0.5f;
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2(divX, divPos.y + 2.0f),
                ImVec2(divX, divPos.y + frameH - 2.0f),
                toU32(withAlpha(t.card_border, 0.85f)),
                1.0f
            );
            ImGui::Dummy(ImVec2(1.0f, frameH));
            ImGui::SameLine();
        }
    };

    bool toolbarCommit = false;
    ImGui::BeginDisabled(!editing);

    const float addBtnW = ImGui::CalcTextSize("+ Add Rule").x + style.FramePadding.x * 2.0f;
    sameLineIfFits(addBtnW);
    if (ImGui::Button("+ Add Rule")) {
        Json newRule = {
            {"id", makeUniqueRuleId(state.draft_rules, "rule")},
            {"enabled", true},
            {"cooldown_s", 0.0},
            {"max_triggers", 0},
            {"when", {{"type", "event"}, {"event", "interaction.use"}}},
            {"actions", Json::array({
                {{"type", "hud.toast"}, {"text", "Rule triggered"}, {"duration_s", 2.0}}
            })}
        };
        state.draft_rules.push_back(std::move(newRule));
        state.selected_rule_index = state.draft_rules.size() - 1;
        state.selected_node_kind = SelectedNodeKind::When;
        state.selected_action_index = 0;
        toolbarCommit = true;
    }

    const float dupBtnW = ImGui::CalcTextSize("Duplicate").x + style.FramePadding.x * 2.0f;
    sameLineIfFits(dupBtnW);
    if (ImGui::Button("Duplicate")) {
        state.selected_rule_index = (std::min)(state.selected_rule_index, state.draft_rules.size() - 1);
        Json copy = state.draft_rules[state.selected_rule_index];
        const std::string baseId = copy.value("id", std::string("rule")) + "_copy";
        copy["id"] = makeUniqueRuleId(state.draft_rules, baseId);
        const auto insertPos = state.draft_rules.begin() +
                               static_cast<std::ptrdiff_t>(state.selected_rule_index + 1);
        state.draft_rules.insert(insertPos, std::move(copy));
        state.selected_rule_index += 1;
        toolbarCommit = true;
    }

    const float delBtnW = ImGui::CalcTextSize("Delete").x + style.FramePadding.x * 2.0f;
    sameLineIfFits(delBtnW);
    if (ImGui::Button("Delete")) {
        state.selected_rule_index = (std::min)(state.selected_rule_index, state.draft_rules.size() - 1);
        state.draft_rules.erase(
            state.draft_rules.begin() + static_cast<std::ptrdiff_t>(state.selected_rule_index)
        );
        if (!state.draft_rules.empty() && state.selected_rule_index >= state.draft_rules.size()) {
            state.selected_rule_index = state.draft_rules.size() - 1;
        }
        state.selected_node_kind = SelectedNodeKind::When;
        state.selected_action_index = 0;
        toolbarCommit = true;
    }

    if (!state.draft_rules.empty()) {
        state.selected_rule_index = (std::min)(state.selected_rule_index, state.draft_rules.size() - 1);
        const float enabledW = frameH + style.ItemInnerSpacing.x + ImGui::CalcTextSize("Enabled").x;
        drawToolbarDivider(enabledW);
        bool ruleEnabled = state.draft_rules[state.selected_rule_index].value("enabled", true);
        if (ImGui::Checkbox("Enabled##toolbar_enabled", &ruleEnabled)) {
            state.draft_rules[state.selected_rule_index]["enabled"] = ruleEnabled;
            toolbarCommit = true;
        }
    }
    ImGui::EndDisabled();

    if (toolbarCommit) {
        commitRules(state);
    }
    if (state.draft_rules.empty()) {
        return;
    }

    state.selected_rule_index = (std::min)(state.selected_rule_index, state.draft_rules.size() - 1);
    if (state.selected_node_kind == SelectedNodeKind::Action) {
        const Json& selRule = state.draft_rules[state.selected_rule_index];
        const std::size_t actCount =
            (selRule.contains("actions") && selRule["actions"].is_array())
            ? selRule["actions"].size()
            : 0;
        if (actCount == 0) {
            state.selected_node_kind = SelectedNodeKind::When;
            state.selected_action_index = 0;
        } else {
            state.selected_action_index = (std::min)(state.selected_action_index, actCount - 1);
        }
    }

    const std::string activeRuleId = state.draft_rules[state.selected_rule_index].value(
        "id", "rule_" + std::to_string(state.selected_rule_index)
    );
    const int triggers = findTriggerCount(status, activeRuleId);
    char triggerChip[48];
    std::snprintf(triggerChip, sizeof(triggerChip), "Triggers: %d", triggers);
    const float chipW = ImGui::CalcTextSize(triggerChip).x + style.FramePadding.x * 2.0f;
    sameLineIfFits(chipW);
    UI::Authoring::chip(triggerChip, triggers > 0 ? t.success : t.text_muted);

    const float autoLayoutW = ImGui::CalcTextSize("Auto Layout").x + style.FramePadding.x * 2.0f;
    drawToolbarDivider(autoLayoutW);
    if (ImGui::Button("Auto Layout")) {
        const std::string prefix = activeRuleId + ":";
        for (auto it = state.node_positions.begin(); it != state.node_positions.end();) {
            if (it->first.compare(0, prefix.size(), prefix) == 0) {
                it = state.node_positions.erase(it);
            } else {
                ++it;
            }
        }
        state.canvas_state.initialized = false;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Reset node positions for current rule");
    }

    drawBlackboardButton(true, rowScreenMaxX);

    ImGui::Separator();
    drawBlackboardDrawer(state, readBb, bbVars);

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const bool wideLayout = avail.x >= t.font_size * 50.0f;

    if (wideLayout) {
        const float workspaceH = (std::max)(t.font_size * 14.0f, avail.y);
        const float availW = (std::max)(1.0f, avail.x);
        const float dpiScale = (std::max)(0.85f, t.font_size / 14.0f);
        const float minLeftW = 130.0f * dpiScale;
        const float maxLeftW = 340.0f * dpiScale;
        const float minRightW = 240.0f * dpiScale;
        const float maxRightW = 520.0f * dpiScale;
        state.left_width = std::clamp(state.left_width, minLeftW, maxLeftW);
        state.right_width = std::clamp(state.right_width, minRightW, maxRightW);

        const float collapsedStripW = (std::max)(30.0f, ImGui::GetFrameHeight() + 8.0f);
        const float splitterW = 6.0f;
        const float leftGapW = state.left_collapsed ? style.ItemSpacing.x : splitterW;
        const float rightGapW = state.right_collapsed ? style.ItemSpacing.x : splitterW;
        const float minCenterW = t.font_size * 14.0f;

        float leftPaneW = state.left_collapsed ? collapsedStripW : state.left_width;
        float rightPaneW = state.right_collapsed ? collapsedStripW : state.right_width;
        const float maxSidesW = (std::max)(0.0f, availW - leftGapW - rightGapW - minCenterW);
        if (leftPaneW + rightPaneW > maxSidesW) {
            const float fixedW =
                (state.left_collapsed ? leftPaneW : 0.0f) +
                (state.right_collapsed ? rightPaneW : 0.0f);
            const float expandedBudget = (std::max)(0.0f, maxSidesW - fixedW);
            const float expandedSum =
                (state.left_collapsed ? 0.0f : leftPaneW) +
                (state.right_collapsed ? 0.0f : rightPaneW);
            if (expandedSum > 1.0f) {
                const float ratio = expandedBudget / expandedSum;
                if (!state.left_collapsed) {
                    leftPaneW *= ratio;
                }
                if (!state.right_collapsed) {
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

        // Left: Collapsible/resizable rule list
        drawLeftRulePane(state, status, ImVec2(leftX, rowY), leftPaneW, workspaceH, t);

        if (!state.left_collapsed) {
            float deltaX = 0.0f;
            if (drawVerticalSplitter("##rules_left_splitter", ImVec2(leftSplitX, rowY),
                                     splitterW, workspaceH, t, deltaX)) {
                state.left_width = std::clamp(state.left_width + deltaX, minLeftW, maxLeftW);
            }
        }

        // Center: Interactive Canvas2D Node Graph
        ImGui::SetCursorPos(ImVec2(centerX, rowY));
        ImGui::BeginChild("##rules_canvas_pane", ImVec2(centerW, workspaceH), false,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        drawRuleNodeGraph(state, state.selected_rule_index, workspaceH, actionNames, editing);
        ImGui::EndChild();

        if (!state.right_collapsed) {
            float deltaX = 0.0f;
            if (drawVerticalSplitter("##rules_right_splitter", ImVec2(rightSplitX, rowY),
                                     splitterW, workspaceH, t, deltaX)) {
                state.right_width = std::clamp(state.right_width - deltaX, minRightW, maxRightW);
            }
        }

        // Right: Collapsible/resizable Typed Condition & Action Inspector
        drawRightInspectorPane(
            state,
            eventNames,
            actionNames,
            sceneObjects,
            editing,
            ImVec2(rightX, rowY),
            rightPaneW,
            workspaceH,
            t
        );
    } else {
        // Narrow layout: rule combo + canvas + stacked inspector
        std::vector<std::string> ruleLabels;
        ruleLabels.reserve(state.draft_rules.size());
        for (std::size_t i = 0; i < state.draft_rules.size(); ++i) {
            const std::string id = state.draft_rules[i].value("id", "rule_" + std::to_string(i));
            const bool en = state.draft_rules[i].value("enabled", true);
            ruleLabels.push_back(en ? id : (id + " [off]"));
        }
        if (ImGui::BeginCombo("Rule##narrow_rule", ruleLabels[state.selected_rule_index].c_str())) {
            for (std::size_t i = 0; i < ruleLabels.size(); ++i) {
                const bool isSel = (i == state.selected_rule_index);
                if (ImGui::Selectable(ruleLabels[i].c_str(), isSel)) {
                    state.selected_rule_index = i;
                    state.selected_node_kind = SelectedNodeKind::When;
                    state.selected_action_index = 0;
                }
                if (isSel) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        const float canvasH = std::clamp(avail.y * 0.40f, t.font_size * 10.0f, t.font_size * 18.0f);
        drawRuleNodeGraph(state, state.selected_rule_index, canvasH, actionNames, editing);
        ImGui::Spacing();
        if (!state.draft_rules.empty()) {
            state.selected_rule_index = (std::min)(
                state.selected_rule_index, state.draft_rules.size() - 1
            );
            drawInspector(
                state,
                state.draft_rules[state.selected_rule_index],
                eventNames,
                actionNames,
                sceneObjects,
                editing
            );
        }
    }

    if (state.pending_commit && !ImGui::IsAnyItemActive() && editing) {
        commitRules(state);
    }
}

} // namespace LogicNodeGraphUI
