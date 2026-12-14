#include "UI/GameObjectivesUI.h"

#include "Api/RtApiCore.h"
#include "Api/RtApiGameObjectives.h"
#include "Camera.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameObjectives.h"
#include "Game/GameRuntime.h"
#include "UI/AuthoringKit.h"
#include "UIContext.h"
#include "imgui.h"
#include "json.hpp"
#include "scene_data.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace GameObjectivesUI {
namespace {

using json = nlohmann::json;

struct ItemDraft {
    std::string id;
    std::string text;
    std::string after; // comma separated item ids
    int count = 1;
    bool auto_start = false;
    bool hidden = false;
    bool optional = false;
};

struct CheckpointDraft {
    std::string id;
    float position[3] = {0.0f, 0.0f, 0.0f};
    float yaw_deg = 0.0f;
    std::string object;
    float radius_m = 0.0f;
};

struct Draft {
    std::vector<ItemDraft> items;
    std::vector<CheckpointDraft> checkpoints;
    int complete_when = 0; // 0 all_required, 1 any_required
};

struct State {
    Draft draft;
    json seen_authored; // the authored document the draft was built from
    bool loaded = false;
    bool dirty = false;
    std::string error;
    std::string message;
};

State &state() {
    static State value;
    return value;
}

constexpr const char *kCompleteWhen[] = {"all_required", "any_required"};
constexpr const char *kCompleteWhenLabels[] = {"All required", "Any required"};

std::string trim(const std::string &text) {
    const auto begin = text.find_first_not_of(" \t");
    if (begin == std::string::npos) {
        return std::string();
    }
    const auto end = text.find_last_not_of(" \t");
    return text.substr(begin, end - begin + 1);
}

Draft draftFromJson(const json &doc) {
    Draft draft;
    if (!doc.is_object()) {
        return draft;
    }
    if (const auto it = doc.find("complete_when"); it != doc.end() && it->is_string()) {
        draft.complete_when = it->get<std::string>() == "any_required" ? 1 : 0;
    }
    if (const auto items = doc.find("items"); items != doc.end() && items->is_array()) {
        for (const auto &entry : *items) {
            if (!entry.is_object()) {
                continue;
            }
            ItemDraft item;
            item.id = entry.value("id", std::string());
            item.text = entry.value("text", std::string());
            item.count = entry.value("count", 1);
            item.auto_start = entry.value("auto_start", false);
            item.hidden = entry.value("hidden", false);
            item.optional = entry.value("optional", false);
            if (const auto after = entry.find("after"); after != entry.end() && after->is_array()) {
                for (const auto &dep : *after) {
                    if (dep.is_string()) {
                        item.after += (item.after.empty() ? "" : ", ") + dep.get<std::string>();
                    }
                }
            }
            draft.items.push_back(std::move(item));
        }
    }
    if (const auto cps = doc.find("checkpoints"); cps != doc.end() && cps->is_array()) {
        for (const auto &entry : *cps) {
            if (!entry.is_object()) {
                continue;
            }
            CheckpointDraft cp;
            cp.id = entry.value("id", std::string());
            if (const auto pos = entry.find("position");
                pos != entry.end() && pos->is_array() && pos->size() == 3) {
                for (int i = 0; i < 3; ++i) {
                    if ((*pos)[static_cast<std::size_t>(i)].is_number()) {
                        cp.position[i] = (*pos)[static_cast<std::size_t>(i)].get<float>();
                    }
                }
            }
            cp.yaw_deg = entry.value("yaw_deg", 0.0f);
            if (const auto obj = entry.find("object"); obj != entry.end() && obj->is_string()) {
                cp.object = obj->get<std::string>();
            }
            cp.radius_m = entry.value("radius_m", 0.0f);
            draft.checkpoints.push_back(std::move(cp));
        }
    }
    return draft;
}

json draftToJson(const Draft &draft) {
    json items = json::array();
    for (const auto &item : draft.items) {
        json after = json::array();
        std::stringstream stream(item.after);
        std::string token;
        while (std::getline(stream, token, ',')) {
            token = trim(token);
            if (!token.empty()) {
                after.push_back(token);
            }
        }
        items.push_back({{"id", item.id},
                         {"text", item.text},
                         {"count", item.count},
                         {"auto_start", item.auto_start},
                         {"after", std::move(after)},
                         {"hidden", item.hidden},
                         {"optional", item.optional}});
    }
    json checkpoints = json::array();
    for (const auto &cp : draft.checkpoints) {
        json entry{{"id", cp.id},
                   {"position", json::array({cp.position[0], cp.position[1], cp.position[2]})},
                   {"yaw_deg", cp.yaw_deg}};
        if (!cp.object.empty()) {
            entry["object"] = cp.object;
        }
        if (cp.radius_m > 0.0f) {
            entry["radius_m"] = cp.radius_m;
        }
        checkpoints.push_back(std::move(entry));
    }
    return json{{"items", std::move(items)},
                {"checkpoints", std::move(checkpoints)},
                {"complete_when", kCompleteWhen[draft.complete_when == 1 ? 1 : 0]}};
}

// Rebuilds the draft from the authored document unless the user has unapplied edits.
void syncFromAuthored(State &s) {
    const json authored = Game::objectivesAuthored();
    if (s.loaded && (s.dirty || authored == s.seen_authored)) {
        return;
    }
    s.draft = draftFromJson(authored);
    s.seen_authored = authored;
    s.loaded = true;
    s.dirty = false;
}

bool playerFeet(float out[3]) {
    const auto &controller = AppRuntime::characterController();
    if (!controller.ready()) {
        return false;
    }
    const Vec3 feet = controller.position();
    out[0] = feet.x;
    out[1] = feet.y;
    out[2] = feet.z;
    return true;
}

bool cameraPosition(float out[3]) {
    auto *context = rtapi::boundContext();
    if (!context || !context->scene.camera) {
        return false;
    }
    const Vec3 eye = context->scene.camera->lookfrom;
    out[0] = eye.x;
    out[1] = eye.y;
    out[2] = eye.z;
    return true;
}

void drawItem(State &s, std::size_t index, bool &remove) {
    ItemDraft &item = s.draft.items[index];
    ImGui::PushID(static_cast<int>(index));
    char label[160];
    std::snprintf(label, sizeof(label), "%s%s###objective_item",
                  item.id.empty() ? "(no id)" : item.id.c_str(), item.optional ? " (optional)" : "");
    if (ImGui::TreeNode(label)) {
        if (UI::Authoring::textRow("item_id", "ID", item.id, "e.g. find_key")) {
            s.dirty = true;
        }
        if (UI::Authoring::textRow("item_text", "Text", item.text, "shown in the HUD")) {
            s.dirty = true;
        }
        if (UI::Authoring::intRow("item_count", "Count", &item.count, 1, 1000000)) {
            s.dirty = true;
        }
        if (UI::Authoring::textRow("item_after", "After", item.after,
                                   "comma separated objective ids")) {
            s.dirty = true;
        }
        if (UI::Authoring::checkboxRow("item_auto", "Auto start", &item.auto_start)) {
            s.dirty = true;
        }
        if (UI::Authoring::checkboxRow("item_hidden", "Hidden", &item.hidden)) {
            s.dirty = true;
        }
        if (UI::Authoring::checkboxRow("item_optional", "Optional", &item.optional)) {
            s.dirty = true;
        }
        if (ImGui::SmallButton("Remove objective")) {
            remove = true;
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

void drawCheckpoint(State &s, std::size_t index, bool &remove) {
    CheckpointDraft &cp = s.draft.checkpoints[index];
    ImGui::PushID(static_cast<int>(index));
    char label[160];
    std::snprintf(label, sizeof(label), "%s###objective_checkpoint",
                  cp.id.empty() ? "(no id)" : cp.id.c_str());
    if (ImGui::TreeNode(label)) {
        if (UI::Authoring::textRow("cp_id", "ID", cp.id, "e.g. cp_tunnel")) {
            s.dirty = true;
        }
        if (UI::Authoring::vec3Row("cp_pos", "Position", cp.position, 0.05f, "%.2f",
                                   {.unit = "m"})) {
            s.dirty = true;
        }
        if (ImGui::SmallButton("Set from player")) {
            s.dirty = playerFeet(cp.position) || s.dirty;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Set from camera")) {
            s.dirty = cameraPosition(cp.position) || s.dirty;
        }
        if (UI::Authoring::floatRow("cp_yaw", "Yaw", &cp.yaw_deg, 1.0f, -3600.0f, 3600.0f,
                                    "%.0f", {.unit = "deg"})) {
            s.dirty = true;
        }
        if (UI::Authoring::floatRow("cp_radius", "Trigger radius", &cp.radius_m, 0.05f, 0.0f,
                                    1000.0f, "%.2f", {.unit = "m"})) {
            s.dirty = true;
        }
        if (UI::Authoring::textRow("cp_object", "Object", cp.object,
                                   "optional: position is relative to this object")) {
            s.dirty = true;
        }
        if (ImGui::SmallButton("Remove checkpoint")) {
            remove = true;
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

void drawLiveStatus() {
    const json status = Game::objectivesStatus();
    ImGui::SeparatorText("Live status");
    ImGui::Text("Required %d / %d%s", status.value("completed_count", 0),
                status.value("required_count", 0),
                status.value("completed", false) ? "  (goal reached)" : "");
    const std::string active_cp = status.value("active_checkpoint", std::string());
    ImGui::Text("Checkpoint: %s", active_cp.empty() ? "(none)" : active_cp.c_str());
    if (const auto items = status.find("items"); items != status.end() && items->is_array()) {
        for (const auto &item : *items) {
            ImGui::BulletText("%s: %s  %d/%d", item.value("id", std::string()).c_str(),
                              item.value("state", std::string()).c_str(),
                              item.value("progress", 0), item.value("count", 1));
        }
    }
    ImGui::BeginDisabled(active_cp.empty());
    if (ImGui::SmallButton("Respawn at checkpoint")) {
        json output;
        const auto result = rtapi::gameObjectivesCommand("respawn", json::object(), output);
        state().error = result.ok ? std::string() : result.error;
    }
    ImGui::EndDisabled();
}

} // namespace

void draw() {
    State &s = state();
    syncFromAuthored(s);
    const bool playtest = Game::playtestActive();

    UI::Authoring::CardOptions options;
    char badge[24] = {};
    if (!s.draft.items.empty()) {
        std::snprintf(badge, sizeof(badge), "%zu", s.draft.items.size());
        options.badge = badge;
    }
    options.default_open = !s.draft.items.empty() || !s.draft.checkpoints.empty();
    options.tooltip = "Objectives with progress and dependencies, and checkpoints that become "
                      "the player's respawn point. Saved with the project.";
    if (!UI::Authoring::beginCard("game_objectives", "Objectives", options)) {
        return;
    }

    if (playtest) {
        ImGui::TextDisabled("Stop Playtest to edit objectives.");
    }
    ImGui::BeginDisabled(playtest);

    if (UI::Authoring::comboRow("objectives_complete_when", "Goal reached when",
                                &s.draft.complete_when, kCompleteWhenLabels, 2)) {
        s.dirty = true;
    }

    ImGui::SeparatorText("Objectives");
    for (std::size_t i = 0; i < s.draft.items.size();) {
        bool remove = false;
        drawItem(s, i, remove);
        if (remove) {
            s.draft.items.erase(s.draft.items.begin() + static_cast<std::ptrdiff_t>(i));
            s.dirty = true;
        } else {
            ++i;
        }
    }
    if (ImGui::Button("Add objective")) {
        ItemDraft item;
        item.id = "objective_" + std::to_string(s.draft.items.size() + 1);
        item.text = "New objective";
        item.auto_start = s.draft.items.empty();
        s.draft.items.push_back(std::move(item));
        s.dirty = true;
    }

    ImGui::SeparatorText("Checkpoints");
    for (std::size_t i = 0; i < s.draft.checkpoints.size();) {
        bool remove = false;
        drawCheckpoint(s, i, remove);
        if (remove) {
            s.draft.checkpoints.erase(s.draft.checkpoints.begin() + static_cast<std::ptrdiff_t>(i));
            s.dirty = true;
        } else {
            ++i;
        }
    }
    if (ImGui::Button("Add checkpoint")) {
        CheckpointDraft cp;
        cp.id = "checkpoint_" + std::to_string(s.draft.checkpoints.size() + 1);
        if (!playerFeet(cp.position)) {
            cameraPosition(cp.position);
        }
        s.draft.checkpoints.push_back(std::move(cp));
        s.dirty = true;
    }

    if (s.dirty) {
        ImGui::Spacing();
        if (ImGui::Button("Apply objectives")) {
            json output;
            const auto result =
                rtapi::gameObjectivesCommand("configure", draftToJson(s.draft), output);
            s.error = result.ok ? std::string() : result.error;
            s.message = result.ok ? "Objectives applied." : std::string();
            if (result.ok) {
                s.dirty = false;
                s.loaded = false; // rebuild from the authored document next frame
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Revert")) {
            s.dirty = false;
            s.loaded = false;
            s.error.clear();
            s.message.clear();
        }
    }
    ImGui::EndDisabled();

    if (!s.error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, s.error.c_str());
    } else if (!s.message.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Success, s.message.c_str());
    }

    if (playtest) {
        drawLiveStatus();
    }
    UI::Authoring::endCard();
}

} // namespace GameObjectivesUI
