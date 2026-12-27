#include "AnimalsUI.h"
#include "Api/RtApiFauna.h"
#include "imgui.h"
#include <cmath>

namespace AppRuntime {
namespace {
template<class T>
bool field(const char* name,ImGuiDataType type,T& value) {
    ImGui::TextWrapped("%s",name);
    ImGui::SetNextItemWidth(-1);
    ImGui::PushID(name);
    T next=value;
    bool edit=ImGui::InputScalar("##value",type,&next);
    ImGui::PopID();
    if (!edit) return false;
    if (type==ImGuiDataType_Float && (!(next>=0) || !std::isfinite(double(next)))) {
        ImGui::TextWrapped("Enter a nonnegative number.");
        return false;
    }
    value=next;
    return true;
}
}
void drawAnimalSection(int page, std::string& error) {
    using Json = nlohmann::json;
    Json now;
    if (auto r = rtapi::faunaAnimalsGet(now); !r) {
        ImGui::TextWrapped("%s", r.error.c_str());
        return;
    }
    ImGui::PushID("animals");
    Json patch = Json::object();
    auto toggle = [&](const char* key, const char* label) {
        bool value = now.value(key, false);
        if (ImGui::Checkbox(label, &value)) {
            patch[key] = value;
        }
        return value;
    };
    toggle("enabled", "Enable wildlife");
    toggle("attack_player", "Allow predators to attack player");
    if (page == 7 || page == 0) {
        ImGui::SeparatorText("Sounds & tracks");
        toggle("sounds", "Wildlife sounds");
        int surface = now.at("tracks") == "auto" ? 4 : now.value("tracks", 0);
        const char* surfaces[] = {"Off", "Snow", "Mud", "Sand", "Auto"};
        ImGui::TextWrapped("Track surface");
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##surface", &surface, surfaces, 5)) {
            patch["tracks"] = surface == 4 ? Json("auto") : Json(surface);
        }
    }
    if (page == 6 || page == 0) {
        ImGui::SeparatorText("Population");
        if (toggle("population", "Regional forage")) {
            drawPopulationUI();
        } else {
            ImGui::TextWrapped("Enable regional forage to account for local food and water.");
        }
    }
    if (page == 2 || page == 0) {
        toggle("adaptive_budget", "Adaptive budget");
        ImGui::TextWrapped("Seed or density changes reset the population.");
        auto seed = now.at("seed").get<uint64_t>();
        if (field("Seed", ImGuiDataType_U64, seed)) {
            patch["seed"] = seed;
        }
        auto number = [&](const char* key, const char* label) {
            float value = now.at(key).get<float>();
            if (field(label, ImGuiDataType_Float, value)) {
                patch[key] = value;
            }
        };
        auto limit = [&](const char* key, const char* label) {
            int value = now.at(key).get<int>();
            if (field(label, ImGuiDataType_S32, value)) {
                patch[key] = value;
            }
        };
        number("density", "Density (0 to 4)");
        number("light_m", "Light range (1 to 2000 m)");
        number("full_m", "Full range (up to light range)");
        limit("max_light", "Light limit (0 to 5000)");
        limit("max_full", "Full limit (0 to 500)");
    }
    if (!patch.empty()) {
        Json reply;
        error = rtapi::faunaAnimalsSet(patch, reply).error;
    }
    if (!error.empty()) {
        ImGui::TextWrapped("%s", error.c_str());
    }
    ImGui::PopID();
}

void drawAnimalsUI() {
    static std::string error;
    drawAnimalSection(0, error);
}

void drawPopulationUI() {
    nlohmann::json status;
    if (!rtapi::faunaAnimalsStatus(status)) return;
    const auto& report = status.at("population");
    ImGui::TextWrapped("Density multiplier %.2f", report.at("factor").get<float>());
    for (const auto& row : report.at("regions")) {
        ImGui::TextWrapped("%.1f kg grass, %.1f animals, water %s",
            row.at("grass_kg").get<float>(), row.at("count").get<float>(),
            row.at("water").get<bool>() ? "yes" : "no");
    }
}
} // namespace AppRuntime
