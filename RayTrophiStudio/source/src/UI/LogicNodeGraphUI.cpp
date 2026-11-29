#include "UI/LogicNodeGraphUI.h"

#include "Api/RtApi.h"
#include "Api/RtApiGame.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "imgui.h"

#include <algorithm>
#include <string>
#include <vector>

namespace LogicNodeGraphUI {
namespace {
using Json = nlohmann::json;

void drawCondition(const Json& condition, int depth = 0) {
    if (!condition.is_object() || depth >= 16) {
        return;
    }
    const std::string type = condition.value("type", std::string{});
    const std::string event = condition.value("event", std::string{});
    if (!event.empty()) {
        ImGui::TextWrapped("%s", event.c_str());
    } else {
        ImGui::TextUnformatted(type.c_str());
    }
    const auto children = condition.find("conditions");
    const auto child = condition.find("condition");
    if (children != condition.end() && children->is_array()) {
        ImGui::Indent();
        for (const auto& value : *children) {
            drawCondition(value, depth + 1);
        }
        ImGui::Unindent();
    } else if (child != condition.end()) {
        ImGui::Indent();
        drawCondition(*child, depth + 1);
        ImGui::Unindent();
    } else if (event.empty()) {
        ImGui::TextWrapped("%s", condition.dump().c_str());
    }
}

bool drawRegistryCombo(const char* label, std::string& value, const Json& entries,
                       const char* empty_label) {
    bool changed = false;
    const char* preview = value.empty() ? empty_label : value.c_str();
    if (ImGui::BeginCombo(label, preview)) {
        for (const auto& entry : entries) {
            if (!entry.is_object() || !entry.contains("type")) {
                continue;
            }
            const std::string type = entry.value("type", std::string{});
            if (type.empty()) {
                continue;
            }
            const bool selected = type == value;
            if (ImGui::Selectable(type.c_str(), selected)) {
                value = type;
                changed = true;
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

void drawGraphCondition(Json& condition, const Json& events, bool editing, bool& changed) {
    if (!condition.is_object()) {
        ImGui::TextDisabled("Invalid condition node");
        return;
    }
    const std::string type = condition.value("type", std::string{});
    ImGui::BeginGroup();
    ImGui::Text("WHEN  %s", type.empty() ? "condition" : type.c_str());
    if (type == "event") {
        std::string event = condition.value("event", std::string{});
        ImGui::BeginDisabled(!editing);
        if (drawRegistryCombo("Event", event, events, "Select registered event")) {
            condition["event"] = event;
            changed = true;
        }
        ImGui::EndDisabled();
    } else {
        drawCondition(condition);
    }
    ImGui::EndGroup();
}

void drawRuleConnections(const Json& rule, int rule_index) {
    const auto action_list = rule.find("actions");
    const std::size_t action_count = action_list != rule.end() && action_list->is_array()
                                         ? action_list->size()
                                         : 0;
    const float row_height = 46.0f;
    const float graph_height = std::max(116.0f, 28.0f + row_height *
                                                     static_cast<float>(action_count));
    ImGui::PushID(rule_index);
    ImGui::TextDisabled("Rule connections");
    ImGui::BeginChild("##rule_graph", ImVec2(0.0f, graph_height), true,
                      ImGuiWindowFlags_NoScrollbar);
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 condition_min(origin.x + 12.0f, origin.y + 24.0f);
    const ImVec2 condition_max(condition_min.x + 190.0f, condition_min.y + 58.0f);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImU32 node_fill = ImGui::GetColorU32(ImVec4(0.12f, 0.17f, 0.24f, 1.0f));
    const ImU32 action_fill = ImGui::GetColorU32(ImVec4(0.16f, 0.22f, 0.16f, 1.0f));
    const ImU32 border = ImGui::GetColorU32(ImVec4(0.38f, 0.57f, 0.78f, 1.0f));
    const ImU32 link = ImGui::GetColorU32(ImVec4(0.78f, 0.66f, 0.26f, 1.0f));
    draw_list->AddRectFilled(condition_min, condition_max, node_fill, 5.0f);
    draw_list->AddRect(condition_min, condition_max, border, 5.0f);
    const std::string condition_type = rule.value("when", Json::object())
                                           .value("type", std::string("condition"));
    draw_list->AddText(ImVec2(condition_min.x + 9.0f, condition_min.y + 8.0f),
                       IM_COL32_WHITE, "WHEN");
    draw_list->AddText(ImVec2(condition_min.x + 9.0f, condition_min.y + 29.0f),
                       IM_COL32_WHITE, condition_type.c_str());

    const float action_x = condition_max.x + 86.0f;
    for (std::size_t action_index = 0; action_index < action_count; ++action_index) {
        const Json& action = (*action_list)[action_index];
        const float y = origin.y + 12.0f + row_height * static_cast<float>(action_index);
        const ImVec2 action_min(action_x, y);
        const ImVec2 action_max(action_x + 240.0f, y + 34.0f);
        draw_list->AddRectFilled(action_min, action_max, action_fill, 5.0f);
        draw_list->AddRect(action_min, action_max, border, 5.0f);
        const std::string action_type = action.value("type", std::string("action"));
        draw_list->AddText(ImVec2(action_min.x + 9.0f, action_min.y + 9.0f),
                           IM_COL32_WHITE, action_type.c_str());
        const ImVec2 start(condition_max.x, (condition_min.y + condition_max.y) * 0.5f);
        const ImVec2 end(action_min.x, (action_min.y + action_max.y) * 0.5f);
        const float bend = (end.x - start.x) * 0.45f;
        draw_list->AddBezierCubic(start, ImVec2(start.x + bend, start.y),
                                  ImVec2(end.x - bend, end.y), end, link, 2.0f);
    }
    ImGui::EndChild();
    ImGui::PopID();
}
}

void draw() {
    static std::string error;
    Json status;
    const auto read = rtapi::gameRulesV2Command("status", Json::object(), status);
    if (!read.ok) {
        ImGui::TextWrapped("%s", read.error.c_str());
        return;
    }
    const auto authored = status["authored"];
    if (!authored.is_array() || authored.empty()) {
        ImGui::TextDisabled("No gameplay rules in this scene.");
        return;
    }
    Json rules = authored;
    if (!error.empty()) {
        ImGui::TextWrapped("%s", error.c_str());
    }
    bool changed = false;
    const Json registry = Game::registry().describe();
    const Json events = registry.value("events", Json::array());
    const Json actions = registry.value("actions", Json::array());
    ImGui::TextDisabled("Registered nodes: %zu events, %zu actions", events.size(), actions.size());
    if (ImGui::BeginTable("gameplay_rules", 3, ImGuiTableFlags_BordersInnerV |
                                                    ImGuiTableFlags_RowBg |
                                                    ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Rule");
        ImGui::TableSetupColumn("When");
        ImGui::TableSetupColumn("Actions");
        ImGui::TableHeadersRow();
        for (std::size_t index = 0; index < rules.size(); ++index) {
            auto& rule = rules[index];
            const std::string id = rule.value("id", "rule_" + std::to_string(index));
            ImGui::PushID(static_cast<int>(index));
            ImGui::TableNextColumn();
            bool enabled = rule.value("enabled", true);
            ImGui::BeginDisabled(Game::playtestActive());
            if (ImGui::Checkbox("##enabled", &enabled)) {
                rule["enabled"] = enabled;
                changed = true;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::TextUnformatted(id.c_str());
            for (const auto& runtime : status["rules"]) {
                if (runtime.value("id", std::string{}) == id) {
                    ImGui::TextDisabled("Triggers: %s",
                                        runtime.value("trigger_count", Json(0)).dump().c_str());
                    break;
                }
            }
            ImGui::TableNextColumn();
            drawGraphCondition(rule["when"], events, !Game::playtestActive(), changed);
            ImGui::TableNextColumn();
            ImGui::BeginGroup();
            auto action_list = rule.find("actions");
            if (action_list != rule.end() && action_list->is_array()) {
                for (std::size_t action_index = 0; action_index < action_list->size();
                     ++action_index) {
                    const auto& step = (*action_list)[action_index];
                    const auto type = step.value("type", std::string{});
                    ImGui::PushID(static_cast<int>(action_index));
                    ImGui::TextDisabled("  |");
                    ImGui::SameLine();
                    ImGui::TextWrapped("ACTION  %s", type.c_str());
                    ImGui::BeginDisabled(Game::playtestActive() || action_index == 0);
                    if (ImGui::SmallButton("Move earlier")) {
                        std::swap((*action_list)[action_index], (*action_list)[action_index - 1]);
                        changed = true;
                    }
                    ImGui::EndDisabled();
                    ImGui::SameLine();
                    ImGui::BeginDisabled(Game::playtestActive() ||
                                         action_index + 1 >= action_list->size());
                    if (ImGui::SmallButton("Move later")) {
                        std::swap((*action_list)[action_index], (*action_list)[action_index + 1]);
                        changed = true;
                    }
                    ImGui::EndDisabled();
                    ImGui::PopID();
                }
            }
            ImGui::EndGroup();
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (changed) {
        Json output;
        const auto result = rtapi::gameRulesV2Command("configure", {{"rules", rules}}, output);
        error = result.ok ? std::string{} : result.error;
        if (!result.ok) {
            rules = authored;
        }
    }
    ImGui::Separator();
    for (std::size_t index = 0; index < rules.size(); ++index) {
        drawRuleConnections(rules[index], static_cast<int>(index));
    }
}
}
