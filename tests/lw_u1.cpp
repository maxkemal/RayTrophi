#include "UI/WorldMemoryUI.h"
#include "Api/RtApiWorldEntities.h"
#include "imgui.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int g_spawned_calls = 0;
int g_changes_calls = 0;
int g_despawn_calls = 0;
int g_record_calls = 0;
bool g_force_error = false;
nlohmann::json g_spawned_data;
nlohmann::json g_changes_data;

int g_checks = 0;

void require(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

} // namespace

namespace rtapi {

Result worldTimeGet(nlohmann::json& out) {
    out = {{"day_of_year", 1}, {"hour", 12.0}, {"latitude", 0.0},
           {"rate", 1.0}, {"drive_sun", false}};
    return Result::success();
}

Result worldSpawn(const nlohmann::json&, nlohmann::json&) {
    return Result::fail("unused");
}

Result worldDespawn(const nlohmann::json&, nlohmann::json& out) {
    ++g_despawn_calls;
    if (g_force_error) {
        return Result::fail("boom: despawn refused");
    }
    out = {{"removed", 1}, {"skipped", 0}};
    return Result::success();
}

Result worldSpawned(nlohmann::json& out) {
    ++g_spawned_calls;
    if (g_force_error) {
        return Result::fail("boom: spawned unavailable");
    }
    out = g_spawned_data;
    return Result::success();
}

Result worldRecordChange(const nlohmann::json&, nlohmann::json& out) {
    ++g_record_calls;
    if (g_force_error) {
        return Result::fail("boom: bad key");
    }
    out = {{"revision", 1}};
    return Result::success();
}

Result worldChanges(const nlohmann::json&, nlohmann::json& out) {
    ++g_changes_calls;
    if (g_force_error) {
        return Result::fail("boom: changes unavailable");
    }
    out = g_changes_data;
    return Result::success();
}

} // namespace rtapi

int main() {
    nlohmann::json spawned_items = nlohmann::json::array();
    nlohmann::json change_items = nlohmann::json::array();
    for (int i = 0; i < 10000; ++i) {
        spawned_items.push_back({{"handle", std::to_string(i) + ".1"},
                                 {"name", "obj_" + std::to_string(i)}});
        change_items.push_back({{"key", {{"source", "00000000deadbeef"}, {"cell", {0, 0}},
                                         {"candidate", i}}},
                                {"kind", "removed"},
                                {"holds", true}});
    }
    g_spawned_data = {{"count", 10000}, {"items", std::move(spawned_items)}};
    g_changes_data = {{"seconds", 1.0}, {"revision", 1}, {"items", std::move(change_items)}};

    nlohmann::json replies = nlohmann::json::object();
    AppRuntime::WorldMemoryInputs inputs;

    // 1. Closed panel makes zero calls.
    AppRuntime::drawWorldMemoryUI(false, 0.0, replies, inputs);
    AppRuntime::drawWorldMemoryUI(false, 10.0, replies, inputs);
    require(g_spawned_calls == 0 && g_changes_calls == 0, "U1#1 closed panel makes 0 calls");
    std::cout << "  PASS U1#1 closed panel makes 0 calls\n";

    // 2. Open panel makes at most 4 queries in 1 second.
    for (int i = 0; i < 60; ++i) {
        AppRuntime::drawWorldMemoryUI(true, i * (1.0 / 60.0), replies, inputs);
    }
    const int total_calls = g_spawned_calls + g_changes_calls;
    require(total_calls <= 4, "U1#1 open panel max 4 calls/sec (got " +
                                  std::to_string(total_calls) + ")");
    std::cout << "  PASS U1#1 open panel rate limit (calls/s=" << total_calls << ")\n";

    // 3. 10,000 rows only draws visible rows via ImGuiListClipper.
    ImGui::g_drawn_rows = 0;
    AppRuntime::drawWorldMemoryUI(true, 1.0, replies, inputs);
    require(ImGui::g_drawn_rows < 100,
            "U1#2 clipper drew only visible rows (got " + std::to_string(ImGui::g_drawn_rows) +
                ")");
    std::cout << "  PASS U1#2 10000 rows clipped (drawn=" << ImGui::g_drawn_rows << ")\n";

    // 4. API error is shown verbatim in the panel.
    g_force_error = true;
    ImGui::g_texts.clear();
    AppRuntime::drawWorldMemoryUI(true, 2.0, replies, inputs);
    bool saw_verbatim = false;
    for (const std::string& t : ImGui::g_texts) {
        if (t.find("boom: spawned unavailable") != std::string::npos ||
            t.find("boom: changes unavailable") != std::string::npos) {
            saw_verbatim = true;
            break;
        }
    }
    require(saw_verbatim, "U1#2 API error shown verbatim");
    std::cout << "  PASS U1#2 API error shown verbatim\n";

    // 5. Button click triggers worldDespawn.
    g_force_error = false;
    ImGui::g_click_button = "Hepsini sil";
    AppRuntime::drawWorldMemoryUI(true, 3.0, replies, inputs);
    require(g_despawn_calls == 1, "U1 Hepsini sil calls worldDespawn");
    std::cout << "  PASS U1 actions wired\n";

    std::cout << "PASS lw_u1 (" << g_checks << " checks)\n";
    return 0;
}
