#include "UI/LinkedPrefabPanel.h"

#include "Api/RtApiMaterial.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiLinkedPrefab.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace LinkedPrefabPanel {
namespace {

using json = nlohmann::json;

struct State {
    std::string source_id = "linked_source";
    std::string names = "";
    std::string instantiate_source;
    std::string instance_id = "instance_1";
    float offset[3] = {0.0f, 0.0f, 0.0f};
    std::string selected_instance;
    int override_kind = 0;
    json status;
    std::string message;
    bool error = false;
    bool loaded = false;
    double next_refresh = 0.0;
};

State g_state;

std::vector<std::string> splitNames(const std::string& value) {
    std::vector<std::string> names;
    std::string current;
    for (const char c : value) {
        if (c == ',') {
            if (!current.empty()) names.push_back(current);
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty()) names.push_back(current);
    for (auto& name : names) {
        const auto first = name.find_first_not_of(" \t\r\n");
        const auto last = name.find_last_not_of(" \t\r\n");
        name = first == std::string::npos ? std::string() : name.substr(first, last - first + 1);
    }
    names.erase(std::remove(names.begin(), names.end(), std::string()), names.end());
    return names;
}

void setMessage(const rtapi::Result& result, const std::string& success) {
    g_state.error = !result.ok;
    g_state.message = result.ok ? success : result.error;
}

void refresh() {
    g_state.next_refresh = ImGui::GetTime() + 0.25;
    json output;
    const auto result = rtapi::linkedPrefabCommand("status", json::object(), output);
    if (result.ok) {
        g_state.status = std::move(output);
        g_state.loaded = true;
    } else {
        g_state.error = true;
        g_state.message = result.error;
    }
}

void command(const std::string& operation, const json& config, const std::string& success) {
    json output;
    const auto result = rtapi::linkedPrefabCommand(operation, config, output);
    setMessage(result, success);
    if (result.ok) {
        g_state.status = std::move(output);
        g_state.loaded = true;
        g_state.next_refresh = ImGui::GetTime() + 0.25;
    }
}

void useSelection() {
    std::vector<std::string> selected;
    for (const auto& item : rtapi::listSelection()) {
        if (item.type == "object" && !item.name.empty()) selected.push_back(item.name);
    }
    if (selected.empty()) {
        g_state.error = true;
        g_state.message = "Select one or more flat mesh objects in the viewport first.";
        return;
    }
    g_state.names.clear();
    for (std::size_t i = 0; i < selected.size(); ++i) {
        if (i != 0) g_state.names += ", ";
        g_state.names += selected[i];
    }
    g_state.error = false;
    g_state.message = "Loaded " + std::to_string(selected.size()) + " selected object(s).";
}

const json& arrayOrEmpty(const json& value, const char* key) {
    static const json empty = json::array();
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_array()) return empty;
    return value.at(key);
}

void drawMemberMaterials(const std::string& instance, const json& member,
                         const std::vector<rtapi::MaterialInfo>& materials) {
    const auto name = member.value("member", std::string());
    const auto& slots = arrayOrEmpty(member, "material_slots");
    ImGui::PushID(name.c_str());
    if (ImGui::TreeNode("materials", "%s materials", name.c_str())) {
        if (slots.empty()) {
            ImGui::TextWrapped("Material slots are unavailable for this member.");
        }
        for (const auto& slot : slots) {
            const int index = slot.value("slot", 0);
            const auto current = slot.value("material", std::string());
            const auto source = slot.value("source_material", std::string());
            ImGui::PushID(index);
            ImGui::Text("Slot %d%s", index, slot.value("overridden", false) ? " [override]" : "");
            ImGui::TextWrapped("Source  %s", source.empty() ? "(unavailable)" : source.c_str());
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::BeginCombo("##material", current.empty() ? "(mixed or unavailable)" :
                                                                 current.c_str())) {
                for (const auto& material : materials) {
                    ImGui::PushID(static_cast<int>(material.id));
                    const bool selected = material.name == current;
                    if (ImGui::Selectable(material.name.c_str(), selected)) {
                        command("set_material",
                                {{"instance", instance}, {"member", name}, {"slot", index},
                                 {"material", material.name}}, "Material override set.");
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            ImGui::PopID();
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}

} // namespace

void draw() {
    const auto theme = UI::Authoring::tokens();
    if (ImGui::GetTime() >= g_state.next_refresh) {
        refresh();
    }

    const auto sources = arrayOrEmpty(g_state.status, "sources");
    const auto instances = arrayOrEmpty(g_state.status, "instances");
    char badge[48];
    std::snprintf(badge, sizeof(badge), "%zu source%s / %zu instance%s",
                  sources.size(), sources.size() == 1 ? "" : "s",
                  instances.size(), instances.size() == 1 ? "" : "s");

    UI::Authoring::CardOptions options;
    options.badge = badge;
    options.badge_color = instances.empty() ? theme.text_muted : theme.accent;
    options.default_open = true;
    if (!UI::Authoring::beginCard("linked_prefabs", "Linked Prefabs", options)) return;

    if (!g_state.message.empty()) {
        UI::Authoring::validationBanner(
            g_state.error ? UI::Authoring::Severity::Error : UI::Authoring::Severity::Success,
            g_state.message.c_str());
    }

    if (ImGui::Button("Refresh")) refresh();
    ImGui::SameLine();
    if (ImGui::Button("Use Selected Flat Object(s)")) useSelection();

    ImGui::Spacing();
    ImGui::TextUnformatted("Create source");
    UI::Authoring::textRow("linked_source_id", "Source ID", g_state.source_id, "chair_set");
    UI::Authoring::textRow("linked_names", "Object names", g_state.names, "chair, table");
    ImGui::BeginDisabled(g_state.source_id.empty() || splitNames(g_state.names).empty());
    if (ImGui::Button("Create Source")) {
        command("source_create", json{{"id", g_state.source_id}, {"names", splitNames(g_state.names)}},
                "Linked prefab source saved.");
    }
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::SeparatorText("Sources");
    if (sources.empty()) {
        ImGui::TextDisabled("No linked prefab sources yet.");
    } else {
        for (const auto& source : sources) {
            if (!source.is_object()) continue;
            const std::string id = source.value("id", std::string());
            const auto& members = arrayOrEmpty(source, "members");
            ImGui::PushID(id.c_str());
            if (ImGui::Selectable((id + "  (" + std::to_string(members.size()) + " members)").c_str(),
                                  g_state.instantiate_source == id)) {
                g_state.instantiate_source = id;
            }
            ImGui::PopID();
        }
    }

    UI::Authoring::textRow("linked_instance_id", "Instance ID", g_state.instance_id, "chair_01");
    UI::Authoring::vec3Row("linked_offset", "Translation offset", g_state.offset, 0.05f, "%.3f");
    ImGui::BeginDisabled(g_state.instantiate_source.empty() || g_state.instance_id.empty());
    if (ImGui::Button("Spawn Linked Instance")) {
        command("instantiate", json{{"source", g_state.instantiate_source},
                                     {"instance", g_state.instance_id},
                                     {"offset", {g_state.offset[0], g_state.offset[1], g_state.offset[2]}}},
                "Linked prefab instance spawned.");
    }
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::SeparatorText("Instances / overrides");
    bool selected_instance_exists = false;
    bool selected_source_exists = false;
    if (instances.empty()) {
        ImGui::TextDisabled("No linked instances yet.");
    } else {
        for (const auto& instance : instances) {
            if (!instance.is_object()) continue;
            const std::string id = instance.value("id", std::string());
            const std::string source = instance.value("source", std::string());
            ImGui::PushID(id.c_str());
            if (ImGui::Selectable((id + "  ← " + source).c_str(), g_state.selected_instance == id)) {
                g_state.selected_instance = id;
            }
            const bool selected = g_state.selected_instance == id;
            if (selected) {
                selected_instance_exists = true;
                selected_source_exists = !instance.value("source_missing", true);
            }
            const auto materials = selected ? rtapi::listMaterials() :
                                              std::vector<rtapi::MaterialInfo>{};
            const auto& members = arrayOrEmpty(instance, "members");
            for (const auto& member : members) {
                if (!member.is_object()) continue;
                ImGui::TextWrapped("%s  →  %s%s", member.value("member", std::string()).c_str(),
                                   member.value("object", std::string()).c_str(),
                                   member.value("overridden", false) ? " [transform override]" : "");
                if (selected && selected_source_exists) {
                    drawMemberMaterials(id, member, materials);
                }
            }
            ImGui::PopID();
        }
    }

    constexpr const char* kinds[] = {"All overrides", "Transforms", "Materials"};
    constexpr const char* ids[] = {"all", "transform", "material"};
    ImGui::BeginDisabled(!selected_instance_exists || !selected_source_exists);
    ImGui::TextUnformatted("Apply / revert scope");
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::Combo("##override_kind", &g_state.override_kind, kinds, IM_ARRAYSIZE(kinds));
    const json edit_config{{"instance", g_state.selected_instance},
                           {"kind", ids[g_state.override_kind]}};
    if (ImGui::Button("Apply to Source")) {
        command("apply", edit_config, "Overrides applied.");
    }
    if (ImGui::Button("Revert Overrides")) {
        command("revert", edit_config, "Overrides reverted.");
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!selected_instance_exists);
    if (ImGui::Button("Unlink Instance")) {
        command("unlink", json{{"instance", g_state.selected_instance}}, "Instance unlinked.");
        g_state.selected_instance.clear();
    }
    ImGui::EndDisabled();

    UI::Authoring::endCard();
}

} // namespace LinkedPrefabPanel
