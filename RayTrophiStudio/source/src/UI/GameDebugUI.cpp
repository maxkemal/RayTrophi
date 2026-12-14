#include "UI/GameDebugUI.h"

#include "Api/RtApiGame.h"
#include "Api/RtApiGameFlow.h"
#include "Api/RtApiGameHazards.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

namespace GameDebugUI {
namespace {

using json = nlohmann::json;

constexpr std::size_t kMaxLines = 200;
constexpr const char *kLayerLabels[][2] = {{"hazards", "Hazard zones"},
                                           {"interactions", "Interaction targets / doors"},
                                           {"npcs", "NPC markers and view cones"},
                                           {"checkpoints", "Checkpoint label"},
                                           {"triggers", "Trigger volumes"},
                                           {"nav", "Nav / paths"}};

// View cache of trace records already read (the trace itself lives in the core).
struct ViewCache {
    std::uint64_t cursor = 0;
    std::deque<std::string> events;
    std::deque<std::string> fired;
    std::deque<std::string> rejected;
    std::string error;
};

ViewCache &cache() {
    static ViewCache value;
    return value;
}

void push(std::deque<std::string> &lines, std::string text) {
    lines.push_back(std::move(text));
    while (lines.size() > kMaxLines) lines.pop_front();
}

void pollTrace(const json &status) {
    ViewCache &view = cache();
    if (status.value("next_cursor", std::uint64_t{0}) < view.cursor) {
        view = ViewCache{}; // the trace was restarted
    }
    json out;
    const auto result = rtapi::gameTrace(
        {{"op", "read"}, {"since", static_cast<double>(view.cursor)}, {"limit", 500}}, out);
    if (!result.ok) {
        view.error = result.error;
        return;
    }
    view.error.clear();
    view.cursor = out.value("cursor", view.cursor);
    for (const auto &record : out.value("records", json::array())) {
        char head[48];
        std::snprintf(head, sizeof(head), "#%llu t=%.2f ",
                      static_cast<unsigned long long>(record.value("frame", std::uint64_t{0})),
                      record.value("t", 0.0));
        for (const auto &event : record.value("events", json::array())) {
            push(view.events, head + event.value("type", std::string()) + " target=" +
                                  event.value("target", std::string()) + " other=" +
                                  event.value("other", std::string()));
        }
        for (const auto &rule : record.value("rules", json::array())) {
            if (rule.is_string()) push(view.fired, head + rule.get<std::string>());
        }
        for (const auto &item : record.value("rejected", json::array())) {
            const std::string rule = item.value("rule", std::string());
            push(view.rejected, head + (rule.empty() ? std::string("(action)") : rule) + "  " +
                                    item.value("reason", std::string()));
        }
    }
}

void drawLines(const char *id, const std::deque<std::string> &lines, float height) {
    if (ImGui::BeginChild(id, ImVec2(0, height), true)) {
        for (const auto &line : lines) ImGui::TextUnformatted(line.c_str());
        if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 4.0f) ImGui::SetScrollHereY(1.0f);
    }
    ImGui::EndChild();
}

void drawTrace() {
    json status;
    rtapi::gameTrace(json::object(), status);
    const bool active = status.value("active", false);
    if (ImGui::Button(active ? "Stop trace" : "Start trace")) {
        json out;
        rtapi::gameTrace({{"op", active ? "stop" : "start"}, {"max_frames", 1200}}, out);
        if (!active) cache() = ViewCache{};
    }
    ImGui::SameLine();
    if (ImGui::Button("Clear")) {
        const auto cursor = cache().cursor;
        cache() = ViewCache{};
        cache().cursor = cursor;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%s  buffered %llu", active ? "recording" : "stopped",
                        static_cast<unsigned long long>(status.value("buffered", std::uint64_t{0})));
    if (active) pollTrace(status);
    if (!cache().error.empty()) ImGui::TextColored(UI::Authoring::tokens().error, "%s", cache().error.c_str());
    if (ImGui::BeginTabBar("trace_tabs")) {
        if (ImGui::BeginTabItem("Events")) {
            drawLines("events", cache().events, 160.0f);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Fired rules")) {
            drawLines("fired", cache().fired, 160.0f);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Rejected")) {
            drawLines("rejected", cache().rejected, 160.0f);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

void drawRules() {
    json status;
    if (!rtapi::gameRulesV2Command("status", json::object(), status).ok) return;
    const auto &rules = status["rules"];
    if (rules.empty()) {
        ImGui::TextDisabled("No Rules v2 configured.");
        return;
    }
    if (ImGui::BeginTable("rules_table", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Rule");
        ImGui::TableSetupColumn("Fired");
        ImGui::TableSetupColumn("Rejected");
        ImGui::TableSetupColumn("Last rejection");
        ImGui::TableHeadersRow();
        for (const auto &rule : rules) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(rule.value("id", std::string()).c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%d", rule.value("trigger_count", 0));
            ImGui::TableNextColumn();
            ImGui::Text("%d", rule.value("rejected_count", 0));
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(rule.value("last_rejected_reason", std::string()).c_str());
        }
        ImGui::EndTable();
    }
}

void drawNpcs() {
    json status;
    if (!rtapi::gameNpcCommand("status", json::object(), status).ok || !status.contains("agents")) return;
    if (status["agents"].empty()) {
        ImGui::TextDisabled("No NPC agents.");
        return;
    }
    for (auto it = status["agents"].begin(); it != status["agents"].end(); ++it) {
        ImGui::Text("%s: %s%s", it.key().c_str(), it.value().value("state", std::string("?")).c_str(),
                    it.value().value("has_target_sight", false) ? "  (sees target)" : "");
    }
}

void drawHazards() {
    json status;
    if (!rtapi::gameHazardsCommand("status", json::object(), status).ok) return;
    if (status["zones"].empty()) {
        ImGui::TextDisabled("No hazard zones.");
        return;
    }
    for (const auto &zone : status["zones"]) {
        ImGui::Text("%s: %s, %zu inside, %.1f damage dealt", zone.value("id", std::string()).c_str(),
                    zone.value("enabled", true) ? "enabled" : "disabled",
                    zone.value("occupant_count", std::size_t{0}), zone.value("damage_dealt", 0.0));
    }
}

void drawOverlayAndWatch() {
    json overlay;
    if (!rtapi::gameDebugOverlay(json::object(), overlay).ok) return;
    bool enabled = overlay.value("enabled", false);
    if (ImGui::Checkbox("Viewport overlay", &enabled)) {
        json out;
        rtapi::gameDebugOverlay({{"enabled", enabled}}, out);
    }
    const json layers = overlay.value("layers", json::object());
    for (const auto &entry : kLayerLabels) {
        bool on = layers.value(entry[0], false);
        if (ImGui::Checkbox(entry[1], &on)) {
            json out;
            rtapi::gameDebugOverlay({{"layers", {{entry[0], on}}}}, out);
        }
    }
    ImGui::SeparatorText("Blackboard watch");
    json watch = overlay.value("watch", json::array());
    int remove = -1;
    for (std::size_t i = 0; i < watch.size(); ++i) {
        const std::string key = watch[i].get<std::string>();
        const auto colon = key.find(':');
        json value;
        std::string text = "(unset)";
        if (rtapi::gameBlackboardCommand("get", {{"scope", key.substr(0, colon)},
                                                  {"name", key.substr(colon + 1)}}, value).ok &&
            value.value("exists", false)) {
            text = value["value"].dump();
        }
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::SmallButton("x")) remove = static_cast<int>(i);
        ImGui::PopID();
        ImGui::SameLine();
        ImGui::Text("%s = %s", key.c_str(), text.c_str());
    }
    static char entry[160] = "";
    ImGui::SetNextItemWidth(-90.0f);
    const bool submit = ImGui::InputTextWithHint("##watch_entry", "scope:name", entry, sizeof(entry),
                                                 ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    const bool add = ImGui::Button("Add watch") || submit;
    bool changed = false;
    if (add && entry[0]) {
        watch.push_back(std::string(entry));
        entry[0] = 0;
        changed = true;
    }
    if (ImGui::SmallButton("Add game state / objective keys")) {
        for (const char *key : {"scene:game_state.current", "scene:objective.current.text",
                                "scene:objective.completed_count", "scene:checkpoint.current"}) {
            if (std::find(watch.begin(), watch.end(), json(key)) == watch.end()) watch.push_back(key);
        }
        changed = true;
    }
    if (remove >= 0) {
        watch.erase(watch.begin() + remove);
        changed = true;
    }
    if (changed) {
        json out;
        const auto result = rtapi::gameDebugOverlay({{"watch", watch}}, out);
        cache().error = result.ok ? std::string() : result.error;
    }
}

} // namespace

void draw() {
    const auto tokens = UI::Authoring::tokens();
    ImGui::TextColored(tokens.text_muted, "Same data as game.trace, game.rules_v2, game.npc, "
                                          "game.hazards and game.debug_overlay.");
    if (ImGui::CollapsingHeader("Trace", ImGuiTreeNodeFlags_DefaultOpen)) drawTrace();
    if (ImGui::CollapsingHeader("Rules", ImGuiTreeNodeFlags_DefaultOpen)) drawRules();
    if (ImGui::CollapsingHeader("NPC states")) drawNpcs();
    if (ImGui::CollapsingHeader("Hazard zones")) drawHazards();
    if (ImGui::CollapsingHeader("Overlay and Blackboard watch", ImGuiTreeNodeFlags_DefaultOpen)) {
        drawOverlayAndWatch();
    }
}

} // namespace GameDebugUI
