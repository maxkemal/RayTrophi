#include "UI/LiveSimDebuggerUI.h"

#include "Api/RtApi.h"
#include "Api/RtApiGame.h"
#include "imgui.h"
#include "json.hpp"

#include <cstdint>
#include <string>

namespace LiveSimDebuggerUI {
namespace {
using json = nlohmann::json;

struct Telemetry {
    json blackboard = json::object();
    json session = json::object();
    std::string error;
    double refreshed_at = -1.0;
};

Telemetry telemetry;
bool auto_refresh = true;

std::string displayValue(const json &value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

void refresh() {
    json blackboard;
    json session;
    const auto bb_result = rtapi::gameBlackboardCommand("status", json::object(), blackboard);
    const auto session_result = rtapi::gameSessionCommand("status", json::object(), session);
    telemetry.error.clear();
    if (!bb_result.ok) {
        telemetry.error = bb_result.error;
    } else if (!session_result.ok) {
        telemetry.error = session_result.error;
    } else {
        telemetry.blackboard = std::move(blackboard);
        telemetry.session = std::move(session);
    }
    telemetry.refreshed_at = ImGui::GetTime();
}

void drawBlackboard() {
    if (!ImGui::CollapsingHeader("Blackboard", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    const auto scopes = telemetry.blackboard.value("scopes", json::object());
    if (!scopes.is_object() || scopes.empty()) {
        ImGui::TextDisabled("No live variables.");
    }
    for (auto it = scopes.begin(); it != scopes.end(); ++it) {
        if (!ImGui::TreeNode(it.key().c_str())) {
            continue;
        }
        const auto &variables = it.value();
        if (variables.is_object() && ImGui::BeginTable(
                "LiveBlackboardValues", 2,
                ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                    ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Name");
            ImGui::TableSetupColumn("Value");
            ImGui::TableHeadersRow();
            for (auto variable = variables.begin(); variable != variables.end(); ++variable) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextUnformatted(variable.key().c_str());
                ImGui::TableSetColumnIndex(1);
                const auto text = displayValue(variable.value());
                ImGui::TextWrapped("%s", text.c_str());
            }
            ImGui::EndTable();
        }
        ImGui::TreePop();
    }
    const auto timers = telemetry.blackboard.value("timers", json::array());
    if (ImGui::TreeNode("Timers")) {
        for (const auto &timer : timers) {
            const auto id = timer.value("id", std::string("?"));
            ImGui::BulletText("%s  %.2fs remaining%s", id.c_str(),
                              timer.value("remaining_s", 0.0),
                              timer.value("repeat", false) ? " (repeat)" : "");
        }
        ImGui::TreePop();
    }
}

void drawEvents() {
    if (!ImGui::CollapsingHeader("Game events", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    const auto events = telemetry.session.value("events", json::object());
    if (events.is_object() && ImGui::BeginTable(
            "LiveGameEvents", 2,
            ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Event type");
        ImGui::TableSetupColumn("Count");
        ImGui::TableHeadersRow();
        for (auto it = events.begin(); it != events.end(); ++it) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(it.key().c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%llu", static_cast<unsigned long long>(it.value().get<std::uint64_t>()));
        }
        ImGui::EndTable();
    }
    ImGui::Text("Posted: %llu   Dropped: %llu",
                telemetry.session.value("posted_events", 0ull),
                telemetry.session.value("dropped_events", 0ull));
    static char event_type[96] = "";
    static char event_target[96] = "";
    ImGui::InputText("Type", event_type, sizeof(event_type));
    ImGui::InputText("Target", event_target, sizeof(event_target));
    if (ImGui::Button("Post event")) {
        const auto result = rtapi::postGameEvent({{"type", event_type}, {"target", event_target}});
        if (!result.ok) {
            telemetry.error = result.error;
        } else {
            refresh();
        }
    }
}

void drawBudget() {
    if (!ImGui::CollapsingHeader("Render budget")) {
        return;
    }
    const auto budget = rtapi::renderBudget();
    ImGui::Text("Bounces %d (effective %d)", budget.max_bounces, budget.effective_max_bounces);
    ImGui::Text("Diffuse %d   Transmission %d   RR start %d", budget.diffuse_bounces,
                budget.transmission_bounces, budget.rr_start_bounce);
    ImGui::Text("Debug view: %s%s", budget.debug_view_name.c_str(),
                budget.motion_profile_active ? "  [motion profile]" : "");

    if (ImGui::TreeNode("Viewport frame telemetry")) {
        const auto frame = rtapi::viewportFrameTelemetry();
        if (!frame.available && !frame.display_available) {
            ImGui::TextDisabled("No viewport frame has been measured yet.");
        } else {
            ImGui::Text("Frame %.3f ms  record %.3f ms  submit %.3f ms", frame.frame_ms,
                        frame.cpu_record_ms, frame.submit_ms);
            ImGui::Text("Host read %.3f ms  present %.3f ms  stale presents %llu",
                        frame.host_read_ms, frame.present_ms,
                        static_cast<unsigned long long>(frame.stale_presents));
            ImGui::Text("Instances %llu  draws %llu  triangles %llu / %llu",
                        static_cast<unsigned long long>(frame.total_instances),
                        static_cast<unsigned long long>(frame.draw_calls),
                        static_cast<unsigned long long>(frame.visible_triangles),
                        static_cast<unsigned long long>(frame.full_triangles));
        }
        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Acceleration structure preparation")) {
        const auto instances = rtapi::instancePreparationStats();
        if (!instances.available || instances.backends.empty()) {
            ImGui::TextDisabled("No Vulkan instance preparation measured.");
        }
        for (const auto& row : instances.backends) {
            ImGui::Text("%s: %u instances, %u dirty, %.3f ms CPU, %llu GPU dispatches",
                        row.role.c_str(), row.instance_count, row.dirty_group_count,
                        row.cpu_prepare_ms,
                        static_cast<unsigned long long>(row.gpu_dispatches));
            ImGui::TextDisabled("Path %s  upload %llu bytes  fallbacks %llu",
                                row.last_path.c_str(),
                                static_cast<unsigned long long>(row.upload_bytes),
                                static_cast<unsigned long long>(row.cpu_fallbacks));
        }
        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Measured CPU sections")) {
        const auto sections = rtapi::perfSections();
        if (sections.empty()) {
            ImGui::TextDisabled("No measured sections yet.");
        }
        for (const auto& section : sections) {
            if (section.count == 0) {
                continue;
            }
            ImGui::Text("%s  %.3f ms (last), %.3f ms total x%llu",
                        section.name.c_str(), section.last_ms, section.total_ms,
                        static_cast<unsigned long long>(section.count));
        }
        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Measured GPU kernels")) {
        const auto gpu = rtapi::gpuKernelTimings(false);
        if (!gpu.supported || !gpu.enabled) {
            ImGui::TextDisabled("GPU timestamps are not enabled or supported.");
        }
        for (const auto& kernel : gpu.kernels) {
            ImGui::Text("%s  %.3f ms x%u", kernel.kernel.c_str(), kernel.ms, kernel.calls);
        }
        ImGui::TreePop();
    }

}
} // namespace

void draw() {
    const double now = ImGui::GetTime();
    const bool refreshPressed = ImGui::Button("Refresh telemetry");
    if (telemetry.refreshed_at < 0.0 || refreshPressed ||
        (auto_refresh && now - telemetry.refreshed_at > 0.25)) {
        refresh();
    }
    ImGui::SameLine();
    ImGui::Checkbox("Auto refresh", &auto_refresh);
    if (!telemetry.error.empty()) {
        ImGui::TextColored(ImVec4(1.f, .35f, .25f, 1.f), "%s", telemetry.error.c_str());
    }
    const auto state = telemetry.session.value("state", std::string("unavailable"));
    const auto time = telemetry.session.value("time_s", 0.0);
    ImGui::Text("State: %s   Time: %.2fs", state.c_str(), time);
    drawBlackboard();
    drawEvents();
    drawBudget();
}
} // namespace LiveSimDebuggerUI
