#pragma once
#include <fstream>

namespace VegetationUI {
inline void drawPopulation() {
    using Json = nlohmann::json;
    if (!ImGui::CollapsingHeader("Populate terrain")) {
        return;
    }
    static std::string terrain, message;
    static int seed = 42, limit = 5000, variants = 3, grid = 128;
    static float air = 18, rain = 0.55f, line = 1700, sea = 0;
    static Json preview, profiles;
    static std::vector<int> enabled;
    bool changed = false;
    ImGui::PushID("population");
    ImGui::PushItemWidth(-1);
    ImGui::TextUnformatted("Terrain");
    if (ImGui::BeginCombo("##land", terrain.empty() ? "Choose..." : terrain.c_str())) {
        std::vector<rtapi::TerrainInfo> options;
        rtapi::listTerrains(options);
        for (const auto& item : options) {
            if (ImGui::Selectable(item.name.c_str(), terrain == item.name)) {
                terrain = item.name;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    if (profiles.is_null() || ImGui::Button("Reload author profiles")) {
        std::ifstream file("assets/vegetation/biome_profiles.json");
        profiles = file ? Json::parse(file, nullptr, false) : Json::array();
        if (!profiles.is_array() || profiles.empty() || profiles.size() > 32) {
            message = "Check assets/vegetation/biome_profiles.json (1-32 profiles).";
            profiles = Json::array();
        }
        enabled.assign(profiles.size(), 1);
        changed = true;
    }
    for (size_t i = 0; i < profiles.size(); ++i) {
        auto& p = profiles[i];
        if (p.is_object() && p.contains("species") && p["species"].is_string()) {
            bool on = enabled[i] != 0;
            changed |= ImGui::Checkbox(p["species"].get_ref<const std::string&>().c_str(), &on);
            enabled[i] = on;
        }
    }
    ImGui::TextUnformatted("Seed");
    changed |= ImGui::InputInt("##seed", &seed);
    ImGui::TextUnformatted("Grid side");
    changed |= ImGui::InputInt("##grid", &grid);
    ImGui::TextUnformatted("Instance limit");
    changed |= ImGui::InputInt("##limit", &limit);
    ImGui::TextUnformatted("Variants");
    changed |= ImGui::SliderInt("##variants", &variants, 2, 4);
    ImGui::TextUnformatted("Temperature (C)");
    changed |= ImGui::DragFloat("##air", &air, 0.1f);
    ImGui::TextUnformatted("Moisture");
    changed |= ImGui::SliderFloat("##rain", &rain, 0, 1);
    ImGui::TextUnformatted("Treeline (m)");
    changed |= ImGui::DragFloat("##line", &line);
    ImGui::TextUnformatted("Sea level (m)");
    changed |= ImGui::DragFloat("##sea", &sea, 0.1f);
    ImGui::PopItemWidth();
    if (changed) {
        preview = nullptr;
    }
    ImGui::TextWrapped("Check road, path and water masks before applying. Existing groups stay.");
    bool plan = ImGui::Button("Plan");
    ImGui::SameLine();
    ImGui::BeginDisabled(preview.is_null());
    bool apply = ImGui::Button("Apply");
    ImGui::EndDisabled();
    if (plan || apply) {
        Json rules = {{"seed", seed}, {"limit", limit}, {"variants", variants}, {"grid", grid},
                      {"temperature", air}, {"moisture", rain}, {"treeline", line},
                      {"sea_y", sea}, {"profiles", Json::array()}};
        for (size_t i = 0; i < enabled.size(); ++i) {
            if (enabled[i]) {
                rules["profiles"].push_back(profiles[i]);
            }
        }
        Json request = {{"action", apply ? "populate_apply" : "populate_plan"},
                        {"group", terrain}, {"rules", rules}};
        if (apply) {
            request["expected"] = preview;
        }
        Json out;
        auto result = rtapi::vegetationScatter(request, out);
        preview = result.ok && plan ? out : Json(nullptr);
        message = result.ok ? std::to_string(out.at("new_instances").get<int>()) +
                              (apply ? " added" : " planned") : result.error;
    }
    ImGui::TextWrapped("%s", message.c_str());
    if (!preview.is_null()) {
        for (const auto& p : preview.at("species")) {
            ImGui::TextWrapped("%s: %d (%.0f m2)%s", p.at("species").get<std::string>().c_str(),
                               p.at("count").get<int>(), p.at("suitable_m2").get<float>(),
                               p.at("existing").get<bool>() ? " - skipped" : "");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", p.dump(2).c_str());
            }
        }
    }
    ImGui::PopID();
}
}
