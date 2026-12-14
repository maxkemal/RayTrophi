#include "UI/GameHazardsUI.h"

#include "Api/RtApiGameHazards.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

namespace GameHazardsUI {
namespace {

using json = nlohmann::json;

constexpr const char *kShapes[] = {"box", "sphere", "object"};
constexpr const char *kAffects[] = {"player", "npc", "all"};

// Last failed call, shown until the next one succeeds (a message, not state).
std::string last_error;

// Text editing needs a buffer that survives frames while the field is active; the committed
// value stays in the core and is written back on deactivation.
bool textField(const char *label, std::string &committed) {
    static ImGuiID active_id = 0;
    static std::string draft;
    const ImGuiID id = ImGui::GetID(label);
    char buffer[256];
    const std::string &source = (active_id == id) ? draft : committed;
    std::snprintf(buffer, sizeof(buffer), "%s", source.c_str());
    ImGui::InputText(label, buffer, sizeof(buffer));
    bool changed = false;
    if (ImGui::IsItemActive()) {
        active_id = id;
        draft = buffer;
    }
    if (ImGui::IsItemDeactivated()) {
        if (ImGui::IsItemDeactivatedAfterEdit() && committed != buffer) {
            committed = buffer;
            changed = true;
        }
        if (active_id == id) active_id = 0;
    }
    return changed;
}

bool vec3Field(const char *label, json &value, float speed, float minimum) {
    float v[3] = {0, 0, 0};
    if (value.is_array() && value.size() == 3) {
        for (int i = 0; i < 3; ++i) v[i] = value[i].is_number() ? value[i].get<float>() : 0.0f;
    }
    if (!ImGui::DragFloat3(label, v, speed, minimum, 1.0e6f, "%.2f")) return false;
    for (float &c : v) c = std::max(c, minimum);
    value = json::array({v[0], v[1], v[2]});
    return true;
}

bool floatField(const char *label, json &value, float speed, float minimum, float maximum) {
    float v = value.is_number() ? value.get<float>() : 0.0f;
    if (!ImGui::DragFloat(label, &v, speed, minimum, maximum, "%.2f")) return false;
    value = std::clamp(v, minimum, maximum);
    return true;
}

int indexOf(const char *const *items, int count, const std::string &value) {
    for (int i = 0; i < count; ++i)
        if (value == items[i]) return i;
    return 0;
}

// Fills defaults a shape needs so the core's validation accepts the zone.
void normalizeForShape(json &zone, const std::string &selected_object) {
    const std::string shape = zone.value("shape", std::string("box"));
    if (shape == "box") {
        if (!zone.contains("center")) zone["center"] = {0.0f, 0.0f, 0.0f};
        if (!zone.contains("half_extents")) zone["half_extents"] = {1.0f, 1.0f, 1.0f};
        zone.erase("radius");
    } else if (shape == "sphere") {
        if (!zone.contains("center")) zone["center"] = {0.0f, 0.0f, 0.0f};
        if (!zone.contains("radius")) zone["radius"] = 1.0f;
        zone.erase("half_extents");
    } else {
        if (zone.value("object", std::string()).empty()) zone["object"] = selected_object;
        zone.erase("radius");
        if (!zone.contains("center")) zone["center"] = {0.0f, 0.0f, 0.0f};
        if (!zone.contains("half_extents")) zone["half_extents"] = {0.0f, 0.0f, 0.0f};
    }
}

void apply(const json &zones) {
    json out;
    const auto result = rtapi::gameHazardsCommand("configure", {{"zones", zones}}, out);
    last_error = result.ok ? std::string() : result.error;
}

} // namespace

void draw(const std::string &selected_object) {
    json authored;
    if (!rtapi::gameHazardsCommand("get_authored", json::object(), authored).ok ||
        !authored.contains("zones") || !authored["zones"].is_array()) {
        return;
    }
    json zones = authored["zones"];
    char badge[24] = {};
    if (!zones.empty()) std::snprintf(badge, sizeof(badge), "%zu", zones.size());
    UI::Authoring::CardOptions options;
    options.badge = zones.empty() ? nullptr : badge;
    options.default_open = !zones.empty();
    options.tooltip = "Authored hazard zones: boxes, spheres or object bounds that emit "
                      "hazard.enter/tick/exit and apply damage.";
    if (!UI::Authoring::beginCard("hazard_zones", "Hazards", options)) return;

    bool changed = false;
    int remove_index = -1;
    for (std::size_t i = 0; i < zones.size(); ++i) {
        json &zone = zones[i];
        ImGui::PushID(static_cast<int>(i));
        std::string id = zone.value("id", std::string());
        const bool open = ImGui::TreeNodeEx("zone", ImGuiTreeNodeFlags_DefaultOpen |
                                                        ImGuiTreeNodeFlags_SpanAvailWidth,
                                            "%s", id.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Remove")) remove_index = static_cast<int>(i);
        if (open) {
            if (textField("Id", id)) {
                zone["id"] = id;
                changed = true;
            }
            std::string shape = zone.value("shape", std::string("box"));
            int shape_index = indexOf(kShapes, 3, shape);
            if (ImGui::Combo("Shape", &shape_index, kShapes, 3)) {
                zone["shape"] = kShapes[shape_index];
                normalizeForShape(zone, selected_object);
                changed = true;
            }
            std::string object = zone.value("object", std::string());
            if (textField(shape == "object" ? "Object" : "Anchor object", object)) {
                if (object.empty()) {
                    zone.erase("object");
                } else {
                    zone["object"] = object;
                }
                changed = true;
            }
            if (shape == "object") {
                if (!selected_object.empty() && selected_object != object) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Use selected")) {
                        zone["object"] = selected_object;
                        changed = true;
                    }
                }
                changed |= vec3Field("Offset", zone["center"], 0.05f, -1.0e6f);
                changed |= vec3Field("Grow", zone["half_extents"], 0.05f, 0.0f);
            } else {
                changed |= vec3Field(object.empty() ? "Center" : "Local center", zone["center"],
                                     0.05f, -1.0e6f);
                if (shape == "sphere") {
                    changed |= floatField("Radius", zone["radius"], 0.05f, 0.0001f, 1.0e6f);
                } else {
                    changed |= vec3Field("Half extents", zone["half_extents"], 0.05f, 0.0001f);
                }
            }
            json &dps = zone["damage_per_second"];
            changed |= floatField("Damage / second", dps, 0.5f, 0.0f, 1.0e6f);
            changed |= floatField("Tick interval (s)", zone["tick_interval_s"], 0.01f, 0.05f, 60.0f);
            bool enabled = zone.value("enabled", true);
            if (ImGui::Checkbox("Enabled", &enabled)) {
                zone["enabled"] = enabled;
                changed = true;
            }
            int affects = indexOf(kAffects, 3, zone.value("affects", std::string("player")));
            if (ImGui::Combo("Affects", &affects, kAffects, 3)) {
                zone["affects"] = kAffects[affects];
                changed = true;
            }
            std::string tag = zone.value("tag_filter", std::string());
            if (textField("Tag filter", tag)) {
                if (tag.empty()) {
                    zone.erase("tag_filter");
                } else {
                    zone["tag_filter"] = tag;
                }
                changed = true;
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }

    if (remove_index >= 0) {
        zones.erase(zones.begin() + remove_index);
        changed = true;
    }
    if (ImGui::Button("Add zone")) {
        std::set<std::string> used;
        for (const auto &zone : zones) used.insert(zone.value("id", std::string()));
        std::string id;
        for (int n = static_cast<int>(zones.size()) + 1; id.empty(); ++n) {
            const std::string candidate = "hazard_" + std::to_string(n);
            if (!used.count(candidate)) id = candidate;
        }
        json zone = {{"id", id}, {"shape", "box"}, {"damage_per_second", 10.0f},
                     {"tick_interval_s", 0.5f}, {"enabled", true}, {"affects", "player"}};
        normalizeForShape(zone, selected_object);
        zones.push_back(std::move(zone));
        changed = true;
    }
    if (changed) apply(zones);
    if (!last_error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, last_error.c_str());
    }
    UI::Authoring::endCard();
}

} // namespace GameHazardsUI
