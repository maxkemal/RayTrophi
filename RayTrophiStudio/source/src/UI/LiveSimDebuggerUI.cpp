#include "UI/LiveSimDebuggerUI.h"

#include "Api/RtApiPerf.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiGame.h"
#include "Game/GameModule.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace LiveSimDebuggerUI {
namespace {

using json = nlohmann::json;

struct EventLogEntry {
    double session_time_s = 0.0;
    std::string type;
    std::uint64_t delta = 0;
    std::uint64_t total = 0;
};

struct Telemetry {
    json blackboard = json::object();
    json session = json::object();
    std::string error;
    double refreshed_at = -1.0;
    std::unordered_map<std::string, std::uint64_t> prev_event_counts;
    std::deque<EventLogEntry> event_log;
};

Telemetry telemetry;
bool auto_refresh = true;
bool show_inactive_lanes = false;

constexpr std::size_t historySize = 120;
constexpr std::size_t maxEventLog = 128;
constexpr float noSample = -1.0f;

struct BudgetLane {
    const char* name;
    const char* section;
    rtapi::PerfSection previous;
    std::array<float, historySize> history{};
    float reference_ms = 2.0f;
    bool measured = false;
    bool fresh = false;
};

BudgetLane budget_lanes[] = {
    {"Jolt Solver", "sim.jolt.solve"},
    {"Fluid / Matter Grid", "sim.fluid.grid"},
    {"MPM CPU Lane", "sim.mpm.cpu"},
    {"Gas Grid", "sim.gas.grid"},
    {"Legacy Gas Solver", "sim.gas.legacy"},
    {"Hair Dynamics", "sim.hair.step"},
    {"AS Queued Refresh", "rayfusion.tlas.recorded_refresh"},
    {"AS Sync Rebuild", "rayfusion.tlas.sync_rebuild"},
};
std::size_t historyHead = 0;
std::size_t historyCount = 0;

bool containsCaseInsensitive(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) {
        return true;
    }
    auto it = std::search(
        haystack.begin(), haystack.end(),
        needle.begin(), needle.end(),
        [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
        }
    );
    return it != haystack.end();
}

std::string displayValue(const json& value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

std::vector<std::string> collectEventTypes() {
    std::vector<std::string> out;
    const json reg = Game::registry().describe();
    const auto it = reg.find("events");
    if (it != reg.end() && it->is_array()) {
        for (const auto& entry : *it) {
            if (entry.is_object()) {
                const std::string t = entry.value("type", std::string{});
                if (!t.empty()) {
                    out.push_back(t);
                }
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void sampleBudget() {
    const auto sections = rtapi::perfSections();
    for (auto& lane : budget_lanes) {
        const auto current = std::find_if(
            sections.begin(), sections.end(),
            [&lane](const auto& s) { return s.name == lane.section; }
        );
        lane.measured = current != sections.end() && current->count > 0;
        lane.fresh = lane.measured && current->seq != lane.previous.seq;
        float sample = noSample;
        if (lane.fresh) {
            const auto& previous = lane.previous;
            const bool continuous = previous.count > 0 &&
                                    current->count > previous.count &&
                                    current->total_ms >= previous.total_ms;
            const double mean = continuous
                ? (current->total_ms - previous.total_ms) / (current->count - previous.count)
                : current->last_ms;
            sample = static_cast<float>(mean);
            lane.previous = *current;
        } else if (!lane.measured) {
            lane.previous = {};
        }
        lane.history[historyHead] = sample;
    }
    historyHead = (historyHead + 1) % historySize;
    historyCount = (std::min)(historyCount + 1, historySize);
}

void recordEventDeltas(const json& session) {
    const double sessionTime = session.value("time_s", 0.0);
    const auto eventsIt = session.find("events");
    if (eventsIt == session.end() || !eventsIt->is_object()) {
        telemetry.prev_event_counts.clear();
        return;
    }

    std::unordered_map<std::string, std::uint64_t> nextCounts;
    for (auto it = eventsIt->begin(); it != eventsIt->end(); ++it) {
        if (!it.value().is_number_unsigned() && !it.value().is_number_integer()) {
            continue;
        }
        const std::uint64_t count = it.value().get<std::uint64_t>();
        nextCounts[it.key()] = count;
        const auto prevIt = telemetry.prev_event_counts.find(it.key());
        const std::uint64_t prev = (prevIt != telemetry.prev_event_counts.end()) ? prevIt->second : 0;
        if (count > prev && telemetry.refreshed_at >= 0.0) {
            telemetry.event_log.push_front({sessionTime, it.key(), count - prev, count});
            while (telemetry.event_log.size() > maxEventLog) {
                telemetry.event_log.pop_back();
            }
        }
    }
    telemetry.prev_event_counts = std::move(nextCounts);
}

void refresh() {
    sampleBudget();
    json blackboard;
    json session;
    const auto bbResult = rtapi::gameBlackboardCommand("status", json::object(), blackboard);
    const auto sessionResult = rtapi::gameSessionCommand("status", json::object(), session);
    telemetry.error.clear();
    if (!bbResult.ok) {
        telemetry.error = bbResult.error;
    } else if (!sessionResult.ok) {
        telemetry.error = sessionResult.error;
    } else {
        recordEventDeltas(session);
        telemetry.blackboard = std::move(blackboard);
        telemetry.session = std::move(session);
    }
    telemetry.refreshed_at = ImGui::GetTime();
}

void drawBudgetSparkline(const BudgetLane& lane, const UI::Authoring::ThemeTokens& t) {
    const ImVec2 start = ImGui::GetCursorScreenPos();
    const ImVec2 size(
        (std::max)(1.0f, ImGui::GetContentRegionAvail().x),
        t.font_size * 2.6f
    );
    const ImVec2 end(start.x + size.x, start.y + size.y);

    float top = (std::max)(lane.reference_ms * 1.25f, 0.1f);
    for (std::size_t i = 0; i < historyCount; ++i) {
        const std::size_t idx = (historyHead + historySize - historyCount + i) % historySize;
        top = (std::max)(top, lane.history[idx]);
    }
    const auto heightAt = [&](float ms) {
        return end.y - size.y * (ms / top);
    };

    ImGui::InvisibleButton("##samples", size);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(start, end, t.input_bg_u32, t.rounding * 0.75f);
    dl->AddRect(start, end, t.card_border_u32, t.rounding * 0.75f);

    if (historyCount > 0) {
        const float barW = size.x / static_cast<float>(historySize);
        ImVec4 okCol = t.accent;
        okCol.w = 0.78f;
        ImVec4 warnCol = t.warning;
        warnCol.w = 0.90f;
        ImVec4 errCol = t.error;
        errCol.w = 0.92f;
        const ImU32 okU32 = ImGui::ColorConvertFloat4ToU32(okCol);
        const ImU32 warnU32 = ImGui::ColorConvertFloat4ToU32(warnCol);
        const ImU32 errU32 = ImGui::ColorConvertFloat4ToU32(errCol);

        for (std::size_t i = 0; i < historyCount; ++i) {
            const std::size_t idx = (historyHead + historySize - historyCount + i) % historySize;
            const float sample = lane.history[idx];
            if (sample < 0.0f) {
                continue;
            }
            const float x = end.x - static_cast<float>(historyCount - i) * barW;
            ImU32 barCol = okU32;
            if (sample > lane.reference_ms * 1.5f) {
                barCol = errU32;
            } else if (sample > lane.reference_ms) {
                barCol = warnU32;
            }
            dl->AddRectFilled(
                ImVec2(x, (std::min)(heightAt(sample), end.y - 1.5f)),
                ImVec2(x + (std::max)(1.0f, barW - 0.5f), end.y - 1.0f),
                barCol
            );
        }
    }

    ImVec4 refLine = t.warning;
    refLine.w = 0.75f;
    const float refY = std::clamp(heightAt(lane.reference_ms), start.y + 1.0f, end.y - 1.0f);
    dl->AddLine(ImVec2(start.x + 1.0f, refY), ImVec2(end.x - 1.0f, refY),
                ImGui::ColorConvertFloat4ToU32(refLine), 1.0f);

    if (ImGui::IsItemHovered() && historyCount > 0) {
        const float barW = size.x / static_cast<float>(historySize);
        const auto offset = static_cast<std::size_t>(std::clamp(
            (end.x - ImGui::GetIO().MousePos.x) / (std::max)(0.001f, barW),
            0.0f, static_cast<float>(historySize - 1)
        ));
        if (offset < historyCount) {
            const float sample =
                lane.history[(historyHead + historySize - offset - 1) % historySize];
            if (sample >= 0.0f) {
                ImGui::SetTooltip("%.3f ms / call (target %.2f ms)", sample, lane.reference_ms);
            } else {
                ImGui::SetTooltip("No call recorded in this sample");
            }
        }
    }
}

void drawBudgetsTab(const UI::Authoring::ThemeTokens& t) {
    ImGui::Checkbox("Show inactive lanes", &show_inactive_lanes);
    ImGui::SameLine();
    if (ImGui::Button("Clear History")) {
        historyCount = 0;
        historyHead = 0;
    }
    ImGui::SameLine();
    ImGui::TextColored(t.text_muted, "Wall time per call; dashed bar = target budget");
    ImGui::Spacing();

    int visibleCount = 0;
    for (const auto& lane : budget_lanes) {
        if (lane.measured || show_inactive_lanes) {
            ++visibleCount;
        }
    }
    if (visibleCount == 0) {
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Info,
            "No simulation lanes measured yet. Start Playtest or enable 'Show inactive lanes'."
        );
        return;
    }

    const int columns = ImGui::GetContentRegionAvail().x >= t.font_size * 42.0f ? 2 : 1;
    if (ImGui::BeginTable("##budget_grid", columns,
                          ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_PadOuterX)) {
        for (auto& lane : budget_lanes) {
            if (!lane.measured && !show_inactive_lanes) {
                continue;
            }
            ImGui::TableNextColumn();
            ImGui::PushID(lane.section);

            char badge[48] = "Idle";
            ImVec4 badgeCol = t.text_muted;
            if (lane.measured) {
                std::snprintf(badge, sizeof(badge), "%.2f ms", lane.previous.last_ms);
                if (lane.previous.last_ms > lane.reference_ms * 1.5f) {
                    badgeCol = t.error;
                } else if (lane.previous.last_ms > lane.reference_ms) {
                    badgeCol = t.warning;
                } else {
                    badgeCol = t.success;
                }
            }

            UI::Authoring::CardOptions opts;
            opts.badge = badge;
            opts.badge_color = badgeCol;
            opts.default_open = true;
            if (UI::Authoring::beginCard(lane.section, lane.name, opts)) {
                if (lane.measured) {
                    ImGui::TextColored(
                        t.text_muted,
                        "Peak %.2f ms  •  %llu calls%s",
                        lane.previous.max_ms,
                        static_cast<unsigned long long>(lane.previous.count),
                        lane.fresh ? "" : "  •  idle"
                    );
                } else {
                    ImGui::TextColored(t.text_muted, "Waiting for first sample...");
                }

                drawBudgetSparkline(lane, t);

                float refMs = lane.reference_ms;
                UI::Authoring::FieldMeta refMeta;
                refMeta.unit = "ms";
                refMeta.tooltip = "Warning threshold line on the sparkline";
                if (UI::Authoring::floatRow("##ref", "Target Budget", &refMs,
                                            0.05f, 0.05f, 500.0f, "%.2f", refMeta)) {
                    lane.reference_ms = refMs;
                }
                UI::Authoring::endCard();
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
}

void drawBlackboardTab(const UI::Authoring::ThemeTokens& t) {
    static std::string filter;
    static int scopeFilter = 0;
    static const char* kScopeItems[] = {"All", "scene", "persistent", "entity"};

    static int pokeScope = 0;
    static int pokeType = 0;
    static std::string pokeName;
    static std::string pokeValue;
    static std::string pokeError;

    const float availW = ImGui::GetContentRegionAvail().x;
    ImGui::SetNextItemWidth((std::min)(availW * 0.45f, t.font_size * 18.0f));
    char filterBuf[128] = {};
    std::snprintf(filterBuf, sizeof(filterBuf), "%s", filter.c_str());
    if (ImGui::InputTextWithHint("##bb_filter", "Filter variables...", filterBuf, sizeof(filterBuf))) {
        filter = filterBuf;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(t.font_size * 8.5f);
    ImGui::Combo("##bb_scope", &scopeFilter, kScopeItems, 4);

    ImGui::Spacing();

    const auto scopes = telemetry.blackboard.value("scopes", json::object());
    int shownRows = 0;
    if (scopes.is_object() && !scopes.empty()) {
        if (ImGui::BeginTable("##live_bb_table", 4,
                              ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                  ImGuiTableFlags_Resizable | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Scope", ImGuiTableColumnFlags_WidthFixed, t.font_size * 6.5f);
            ImGui::TableSetupColumn("Variable", ImGuiTableColumnFlags_WidthStretch, 0.45f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 0.45f);
            ImGui::TableSetupColumn("Edit", ImGuiTableColumnFlags_WidthFixed, t.font_size * 4.0f);
            ImGui::TableHeadersRow();

            for (auto sc = scopes.begin(); sc != scopes.end(); ++sc) {
                const std::string& scopeName = sc.key();
                if (scopeFilter == 1 && scopeName != "scene") {
                    continue;
                }
                if (scopeFilter == 2 && scopeName != "persistent") {
                    continue;
                }
                if (scopeFilter == 3 && scopeName.rfind("entity", 0) != 0) {
                    continue;
                }
                if (!sc.value().is_object()) {
                    continue;
                }
                for (auto var = sc.value().begin(); var != sc.value().end(); ++var) {
                    const std::string valStr = displayValue(var.value());
                    if (!containsCaseInsensitive(var.key(), filter) &&
                        !containsCaseInsensitive(valStr, filter)) {
                        continue;
                    }
                    ++shownRows;
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    const ImVec4 scColor =
                        scopeName == "persistent" ? t.warning
                        : (scopeName == "scene" ? t.accent : t.text_muted);
                    UI::Authoring::chip(scopeName.c_str(), scColor);

                    ImGui::TableSetColumnIndex(1);
                    ImGui::TextUnformatted(var.key().c_str());

                    ImGui::TableSetColumnIndex(2);
                    ImGui::TextWrapped("%s", valStr.c_str());

                    ImGui::TableSetColumnIndex(3);
                    ImGui::PushID((scopeName + ":" + var.key()).c_str());
                    if (ImGui::SmallButton("Pick")) {
                        pokeName = var.key();
                        pokeValue = valStr;
                        pokeScope = (scopeName == "persistent") ? 1 : 0;
                        if (var.value().is_boolean()) {
                            pokeType = 2;
                        } else if (var.value().is_number_integer()) {
                            pokeType = 0;
                        } else if (var.value().is_number_float()) {
                            pokeType = 1;
                        } else {
                            pokeType = 3;
                        }
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndTable();
        }
    }
    if (shownRows == 0) {
        ImGui::TextColored(t.text_muted, "No matching live Blackboard variables.");
    }

    ImGui::Spacing();
    UI::Authoring::CardOptions pokeOpts;
    pokeOpts.badge = "Live";
    pokeOpts.badge_color = t.accent;
    pokeOpts.default_open = false;
    if (UI::Authoring::beginCard("bb_poke", "Set / Poke Live Variable", pokeOpts)) {
        if (!pokeError.empty()) {
            UI::Authoring::validationBanner(UI::Authoring::Severity::Error, pokeError.c_str());
        }
        static const char* kPokeScopes[] = {"scene", "persistent"};
        static const char* kPokeTypes[] = {"int", "float", "bool", "string"};
        UI::Authoring::segmentedRow("poke_scope", "Scope", &pokeScope, kPokeScopes, 2);
        UI::Authoring::segmentedRow("poke_type", "Type", &pokeType, kPokeTypes, 4);
        UI::Authoring::textRow("poke_name", "Name", pokeName, "e.g. score");
        UI::Authoring::textRow("poke_val", "Value", pokeValue, "e.g. 100");
        if (ImGui::Button("Apply Variable") && !pokeName.empty()) {
            json parsedVal = pokeValue;
            pokeError.clear();
            if (pokeType == 0) {
                std::int64_t iv = 0;
                const char* begin = pokeValue.data();
                const char* end = begin + pokeValue.size();
                const auto [ptr, ec] = std::from_chars(begin, end, iv);
                if (ec != std::errc() || ptr != end || pokeValue.empty()) {
                    pokeError = "Could not parse integer value.";
                } else {
                    parsedVal = iv;
                }
            } else if (pokeType == 1) {
                char* endptr = nullptr;
                const double dv = std::strtod(pokeValue.c_str(), &endptr);
                if (pokeValue.empty() || endptr != pokeValue.c_str() + pokeValue.size() || !std::isfinite(dv)) {
                    pokeError = "Could not parse float value.";
                } else {
                    parsedVal = dv;
                }
            } else if (pokeType == 2) {
                parsedVal = (pokeValue == "1" || pokeValue == "true" || pokeValue == "True");
            }
            if (pokeError.empty()) {
                json out;
                const auto res = rtapi::gameBlackboardCommand(
                    "set",
                    {{"scope", kPokeScopes[pokeScope]}, {"name", pokeName}, {"value", parsedVal}},
                    out
                );
                if (!res.ok) {
                    pokeError = res.error;
                } else {
                    refresh();
                }
            }
        }
        UI::Authoring::endCard();
    }

    const auto timers = telemetry.blackboard.value("timers", json::array());
    if (timers.is_array() && !timers.empty()) {
        ImGui::Spacing();
        char tBadge[32];
        std::snprintf(tBadge, sizeof(tBadge), "%zu active", timers.size());
        UI::Authoring::CardOptions tOpts;
        tOpts.badge = tBadge;
        tOpts.badge_color = t.success;
        tOpts.default_open = true;
        if (UI::Authoring::beginCard("bb_timers", "Active Timers", tOpts)) {
            for (const auto& timer : timers) {
                const std::string id = timer.value("id", std::string("?"));
                const double rem = timer.value("remaining_s", 0.0);
                const bool rep = timer.value("repeat", false);
                ImGui::BulletText("%s  —  %.2f s remaining", id.c_str(), rem);
                if (rep) {
                    ImGui::SameLine();
                    UI::Authoring::chip("repeat", t.accent);
                }
            }
            UI::Authoring::endCard();
        }
    }
}

void drawEventsTab(const UI::Authoring::ThemeTokens& t) {
    static std::string postType;
    static std::string postTarget;

    const bool wide = ImGui::GetContentRegionAvail().x >= t.font_size * 44.0f;
    const int cols = wide ? 2 : 1;

    if (ImGui::BeginTable("##events_layout", cols, ImGuiTableFlags_SizingStretchProp)) {
        if (wide) {
            ImGui::TableSetupColumn("Left", ImGuiTableColumnFlags_WidthStretch, 0.58f);
            ImGui::TableSetupColumn("Right", ImGuiTableColumnFlags_WidthStretch, 0.42f);
        }

        // Left: Chronological Event Stream + Counters
        ImGui::TableNextColumn();
        UI::Authoring::CardOptions logOpts;
        char logBadge[32];
        std::snprintf(logBadge, sizeof(logBadge), "%zu recent", telemetry.event_log.size());
        logOpts.badge = logBadge;
        logOpts.badge_color = telemetry.event_log.empty() ? t.text_muted : t.success;
        logOpts.default_open = true;
        if (UI::Authoring::beginCard("ev_stream", "Chronological Event Stream", logOpts)) {
            if (ImGui::SmallButton("Clear Log")) {
                telemetry.event_log.clear();
            }
            ImGui::SameLine();
            ImGui::TextColored(
                t.text_muted,
                "Posted: %llu   Dropped: %llu",
                telemetry.session.value("posted_events", 0ull),
                telemetry.session.value("dropped_events", 0ull)
            );
            ImGui::Spacing();
            if (telemetry.event_log.empty()) {
                ImGui::TextColored(t.text_muted, "No new events captured yet.");
            } else if (ImGui::BeginTable("##ev_log_tbl", 3,
                                         ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                             ImGuiTableFlags_ScrollY,
                                         ImVec2(0.0f, t.font_size * 9.0f))) {
                ImGui::TableSetupColumn("Time", ImGuiTableColumnFlags_WidthFixed, t.font_size * 4.8f);
                ImGui::TableSetupColumn("Event", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("Delta", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.2f);
                ImGui::TableHeadersRow();
                for (const auto& entry : telemetry.event_log) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::TextColored(t.text_muted, "%.2fs", entry.session_time_s);
                    ImGui::TableSetColumnIndex(1);
                    ImGui::TextUnformatted(entry.type.c_str());
                    ImGui::TableSetColumnIndex(2);
                    ImGui::TextColored(t.success, "+%llu (%llu)",
                                       static_cast<unsigned long long>(entry.delta),
                                       static_cast<unsigned long long>(entry.total));
                }
                ImGui::EndTable();
            }
            UI::Authoring::endCard();
        }

        ImGui::Spacing();
        const auto events = telemetry.session.value("events", json::object());
        UI::Authoring::CardOptions cntOpts;
        cntOpts.default_open = false;
        if (UI::Authoring::beginCard("ev_counts", "Cumulative Event Counters", cntOpts)) {
            if (!events.is_object() || events.empty()) {
                ImGui::TextColored(t.text_muted, "No events fired in this session.");
            } else if (ImGui::BeginTable("##ev_cnt_tbl", 2,
                                         ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
                ImGui::TableSetupColumn("Event Type", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("Total", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.0f);
                ImGui::TableHeadersRow();
                for (auto it = events.begin(); it != events.end(); ++it) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::TextUnformatted(it.key().c_str());
                    ImGui::TableSetColumnIndex(1);
                    std::uint64_t count = 0;
                    if (it.value().is_number_unsigned()) {
                        count = it.value().get<std::uint64_t>();
                    } else if (it.value().is_number_integer()) {
                        const auto iv = it.value().get<std::int64_t>();
                        count = iv > 0 ? static_cast<std::uint64_t>(iv) : 0ULL;
                    }
                    ImGui::Text("%llu", static_cast<unsigned long long>(count));
                }
                ImGui::EndTable();
            }
            UI::Authoring::endCard();
        }

        // Right: Post Event Test Injector
        ImGui::TableNextColumn();
        UI::Authoring::CardOptions postOpts;
        postOpts.badge = "Injector";
        postOpts.badge_color = t.accent;
        postOpts.default_open = true;
        if (UI::Authoring::beginCard("ev_post", "Post Test Event", postOpts)) {
            const auto eventTypes = collectEventTypes();
            const auto objects = rtapi::listObjects();
            UI::Authoring::referencePickerRow(
                "post_type", "Event Type", postType, eventTypes, "Pick registered event..."
            );
            UI::Authoring::referencePickerRow(
                "post_target", "Target Entity", postTarget, objects, "Optional target..."
            );
            ImGui::Spacing();
            ImGui::BeginDisabled(postType.empty());
            if (ImGui::Button("Send Event")) {
                const auto res = rtapi::postGameEvent({{"type", postType}, {"target", postTarget}});
                if (!res.ok) {
                    telemetry.error = res.error;
                } else {
                    refresh();
                }
            }
            ImGui::EndDisabled();
            UI::Authoring::endCard();
        }

        ImGui::EndTable();
    }
}

void drawMetricRow(const char* label, const char* value, const UI::Authoring::ThemeTokens& t) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::TextColored(t.text_muted, "%s", label);
    ImGui::TableSetColumnIndex(1);
    ImGui::TextUnformatted(value);
}

void drawRenderTab(const UI::Authoring::ThemeTokens& t) {
    const auto budget = rtapi::renderBudget();
    const auto frame = rtapi::viewportFrameTelemetry();
    const bool wide = ImGui::GetContentRegionAvail().x >= t.font_size * 42.0f;

    if (ImGui::BeginTable("##render_top", wide ? 2 : 1, ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        UI::Authoring::CardOptions fOpts;
        char fBadge[32] = "No frame";
        ImVec4 fCol = t.text_muted;
        if (frame.available || frame.display_available) {
            std::snprintf(fBadge, sizeof(fBadge), "%.2f ms", frame.frame_ms);
            fCol = frame.frame_ms <= 16.7f ? t.success
                   : (frame.frame_ms <= 33.3f ? t.warning : t.error);
        }
        fOpts.badge = fBadge;
        fOpts.badge_color = fCol;
        fOpts.default_open = true;
        if (UI::Authoring::beginCard("vp_frame", "Viewport Frame Telemetry", fOpts)) {
            if (!frame.available && !frame.display_available) {
                ImGui::TextColored(t.text_muted, "No viewport frame measured yet.");
            } else if (ImGui::BeginTable("##vp_tbl", 2, ImGuiTableFlags_RowBg)) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%.3f ms (record %.2f / submit %.2f)",
                              frame.frame_ms, frame.cpu_record_ms, frame.submit_ms);
                drawMetricRow("Frame", buf, t);
                std::snprintf(buf, sizeof(buf), "present %.2f ms  •  host read %.2f ms",
                              frame.present_ms, frame.host_read_ms);
                drawMetricRow("Present", buf, t);
                std::snprintf(buf, sizeof(buf), "%llu instances  •  %llu draws",
                              static_cast<unsigned long long>(frame.total_instances),
                              static_cast<unsigned long long>(frame.draw_calls));
                drawMetricRow("Geometry", buf, t);
                std::snprintf(buf, sizeof(buf), "%llu / %llu visible tris",
                              static_cast<unsigned long long>(frame.visible_triangles),
                              static_cast<unsigned long long>(frame.full_triangles));
                drawMetricRow("Triangles", buf, t);
                ImGui::EndTable();
            }
            UI::Authoring::endCard();
        }

        ImGui::TableNextColumn();
        UI::Authoring::CardOptions rOpts;
        rOpts.badge = budget.debug_view_name.c_str();
        rOpts.badge_color = budget.motion_profile_active ? t.accent : t.text_muted;
        rOpts.default_open = true;
        if (UI::Authoring::beginCard("rt_budget", "Ray / Bounce Budget", rOpts)) {
            if (ImGui::BeginTable("##rt_tbl", 2, ImGuiTableFlags_RowBg)) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%d (effective %d)",
                              budget.max_bounces, budget.effective_max_bounces);
                drawMetricRow("Max Bounces", buf, t);
                std::snprintf(buf, sizeof(buf), "Diffuse %d  •  Trans %d  •  RR %d",
                              budget.diffuse_bounces, budget.transmission_bounces,
                              budget.rr_start_bounce);
                drawMetricRow("Channels", buf, t);
                drawMetricRow("Motion Profile", budget.motion_profile_active ? "Active" : "Off", t);
                ImGui::EndTable();
            }
            UI::Authoring::endCard();
        }
        ImGui::EndTable();
    }

    ImGui::Spacing();
    UI::Authoring::CardOptions asOpts;
    asOpts.default_open = false;
    if (UI::Authoring::beginCard("as_prep", "Acceleration Structure Preparation", asOpts)) {
        const auto instances = rtapi::instancePreparationStats();
        if (!instances.available || instances.backends.empty()) {
            ImGui::TextColored(t.text_muted, "No Vulkan instance preparation measured.");
        } else if (ImGui::BeginTable("##as_tbl", 5,
                                     ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
            ImGui::TableSetupColumn("Role");
            ImGui::TableSetupColumn("Instances");
            ImGui::TableSetupColumn("Dirty");
            ImGui::TableSetupColumn("CPU ms");
            ImGui::TableSetupColumn("GPU / Path");
            ImGui::TableHeadersRow();
            for (const auto& row : instances.backends) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted(row.role.c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%u", row.instance_count);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%u", row.dirty_group_count);
                ImGui::TableSetColumnIndex(3);
                ImGui::Text("%.3f", row.cpu_prepare_ms);
                ImGui::TableSetColumnIndex(4);
                ImGui::Text("%llu (%s)", static_cast<unsigned long long>(row.gpu_dispatches),
                            row.last_path.c_str());
            }
            ImGui::EndTable();
        }
        UI::Authoring::endCard();
    }

    ImGui::Spacing();
    UI::Authoring::CardOptions cpuOpts;
    cpuOpts.default_open = false;
    if (UI::Authoring::beginCard("cpu_sections", "Measured CPU Sections (Top by Last ms)", cpuOpts)) {
        auto sections = rtapi::perfSections();
        sections.erase(
            std::remove_if(sections.begin(), sections.end(),
                           [](const auto& s) { return s.count == 0; }),
            sections.end()
        );
        std::sort(sections.begin(), sections.end(),
                  [](const auto& a, const auto& b) { return a.last_ms > b.last_ms; });
        if (sections.empty()) {
            ImGui::TextColored(t.text_muted, "No measured sections yet.");
        } else if (ImGui::BeginTable("##cpu_tbl", 4,
                                     ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                                         ImGuiTableFlags_ScrollY,
                                     ImVec2(0.0f, t.font_size * 10.0f))) {
            ImGui::TableSetupColumn("Section", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Last (ms)", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.5f);
            ImGui::TableSetupColumn("Max (ms)", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.5f);
            ImGui::TableSetupColumn("Calls", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.0f);
            ImGui::TableHeadersRow();
            for (const auto& s : sections) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted(s.name.c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%.3f", s.last_ms);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%.3f", s.max_ms);
                ImGui::TableSetColumnIndex(3);
                ImGui::Text("%llu", static_cast<unsigned long long>(s.count));
            }
            ImGui::EndTable();
        }
        UI::Authoring::endCard();
    }

    ImGui::Spacing();
    UI::Authoring::CardOptions gpuOpts;
    gpuOpts.default_open = false;
    if (UI::Authoring::beginCard("gpu_kernels", "Measured GPU Kernels", gpuOpts)) {
        const auto gpu = rtapi::gpuKernelTimings(false);
        if (!gpu.supported || !gpu.enabled) {
            ImGui::TextColored(t.text_muted, "GPU timestamps are not enabled or supported.");
        } else if (ImGui::BeginTable("##gpu_tbl", 3,
                                     ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
            ImGui::TableSetupColumn("Kernel", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Time (ms)", ImGuiTableColumnFlags_WidthFixed, t.font_size * 5.5f);
            ImGui::TableSetupColumn("Calls", ImGuiTableColumnFlags_WidthFixed, t.font_size * 4.5f);
            ImGui::TableHeadersRow();
            for (const auto& k : gpu.kernels) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted(k.kernel.c_str());
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("%.3f", k.ms);
                ImGui::TableSetColumnIndex(2);
                ImGui::Text("%u", k.calls);
            }
            ImGui::EndTable();
        }
        UI::Authoring::endCard();
    }
}

} // namespace

void draw() {
    const double now = ImGui::GetTime();
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();

    const bool refreshPressed = ImGui::Button("Refresh");
    if (telemetry.refreshed_at < 0.0 || refreshPressed ||
        (auto_refresh && now - telemetry.refreshed_at > 0.25)) {
        refresh();
    }
    ImGui::SameLine();
    ImGui::Checkbox("Auto (4 Hz)", &auto_refresh);

    const std::string stateStr = telemetry.session.value("state", std::string("idle"));
    const double sessionTime = telemetry.session.value("time_s", 0.0);
    const auto frame = rtapi::viewportFrameTelemetry();
    const std::uint64_t dropped = telemetry.session.value("dropped_events", 0ull);

    ImGui::SameLine();
    ImGui::TextColored(t.text_muted, "|");
    ImGui::SameLine();
    UI::Authoring::chip(
        stateStr.c_str(),
        stateStr == "playing" ? t.success : t.text_muted
    );

    char timeBuf[32];
    std::snprintf(timeBuf, sizeof(timeBuf), "%.2fs", sessionTime);
    ImGui::SameLine();
    UI::Authoring::chip(timeBuf, t.text_muted);

    if (frame.available || frame.display_available) {
        char frameBuf[32];
        std::snprintf(frameBuf, sizeof(frameBuf), "%.1f ms", frame.frame_ms);
        const ImVec4 frameCol =
            frame.frame_ms <= 16.7f ? t.success
            : (frame.frame_ms <= 33.3f ? t.warning : t.error);
        ImGui::SameLine();
        UI::Authoring::chip(frameBuf, frameCol);
    }

    if (dropped > 0) {
        char dropBuf[40];
        std::snprintf(dropBuf, sizeof(dropBuf), "Dropped: %llu",
                      static_cast<unsigned long long>(dropped));
        ImGui::SameLine();
        UI::Authoring::chip(dropBuf, t.error);
    }

    if (!telemetry.error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, telemetry.error.c_str());
    }

    ImGui::Spacing();

    if (ImGui::BeginTabBar("LiveDebuggerSubTabs")) {
        if (ImGui::BeginTabItem("Budgets")) {
            drawBudgetsTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Blackboard")) {
            drawBlackboardTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Events")) {
            drawEventsTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Render & GPU")) {
            drawRenderTab(t);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

} // namespace LiveSimDebuggerUI
