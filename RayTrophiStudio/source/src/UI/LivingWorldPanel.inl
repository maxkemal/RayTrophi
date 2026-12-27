// Compiled once by scene_ui_world.cpp. Keep the frame state local to the Studio dock.
#include "LivingWorldPanel.h"
#include "CharacterStudioPanel.h"
#include "Api/RtApiRigBody.h"
#include "InstanceManager.h"
#include <iterator>
#include <map>
#include "Api/RtApiFauna.h"
#include "../Fauna/BirdSceneFeed.h"
#include "../Fauna/FishSceneFeed.h"

namespace AppRuntime {
void drawFaunaUI(int page, double now, const std::array<float, 3>& at, nlohmann::json& replies);
void drawWorldEcosystemUI(int group, const std::array<float, 3>& at, int& profile,
                          nlohmann::json& displayed);
void drawAnimalSection(int page, std::string& error);
}

namespace LivingWorldUI {
void drawIcon(ImVec2 origin, float size, ImU32 tint) {
    auto* dl = ImGui::GetWindowDrawList();
    auto point = [&](float x, float y) {
        return ImVec2(origin.x + x * size, origin.y + y * size);
    };
    dl->AddCircleFilled(point(.5f, .65f), size * .23f, tint);
    dl->AddCircleFilled(point(.34f, .76f), size * .15f, tint);
    dl->AddCircleFilled(point(.66f, .76f), size * .15f, tint);
    for (int i = 0; i < 4; ++i) {
        dl->AddCircleFilled(point(.14f + i * .24f, i == 0 || i == 3 ? .38f : .2f),
                            size * .105f, tint);
    }
}

namespace {
using Json = nlohmann::json;
using Point = std::array<float, 3>;
constexpr const char* pages[] = {
    "Overview", "Insects", "Wildlife", "Birds", "Fish", "Habitats",
    "Population", "Sounds & tracks", "Calendar & seasons", "Night sky",
    "Models & fur", "Performance", "World memory", "Inventory"
};

struct Group {
    const char* key;
    rtapi::Result (*get)(Json&);
    rtapi::Result (*set)(const Json&, Json&);
    rtapi::Result (*status)(Json&);
};
constexpr Group groups[] = {
    {"insects", rtapi::faunaGet, rtapi::faunaSet, rtapi::faunaStatus},
    {"animals", rtapi::faunaAnimalsGet, rtapi::faunaAnimalsSet, rtapi::faunaAnimalsStatus},
    {"birds", Fauna::birdGet, Fauna::birdSet, Fauna::birdStatus},
    {"fish", Fauna::fishGet, Fauna::fishSet, Fauna::fishStatus}
};

struct Dock {
    unsigned generation = 0;
    int page = 0;
    int profile = 0;
    int preset = -1;
    int undoGroup = -1;
    double nextUpdate = 0;
    Json fauna, memory, ecosystem, catalog, before, after, nearby, habitatRegions;
    Json settings[4], stats[4];
    std::string absent;
    std::string error, notice, readError, habitatNotice;
    int habitatSpecies = 0;
    int habitatKind = 1; // 0=everywhere, 1=scatter_group, 2=terrain_mask, 3=polygon
    char habitatScatter[96]{};
    float habitatRadius = 12.f;
    char habitatMask[96]{};
    std::vector<std::array<float, 2>> habitatPoly{{-40.f, -40.f}, {40.f, -40.f}, {0.f, 40.f}};
    AppRuntime::WorldMemoryInputs inputs;
};

// What the selected scatter layer is to the animals. Imported plants carry no flowers of their own.
void drawHabitatTag(int scatterGroup, std::string& error) {
    const auto* group = InstanceManager::getInstance().getGroup(scatterGroup);
    Json reply;
    if (!group || !rtapi::faunaHabitatTag(Json::object(), reply)) {
        return;
    }
    static constexpr const char* labels[] = {"Automatic", "Flowers", "Light", "Shore",
                                             "Shrubs", "Tree canopy", "Carrion"};
    static constexpr const char* kinds[] = {"", "flower", "light", "shore", "shrub", "canopy", "carrion"};
    const std::string current = reply["tags"].value(group->name, std::string());
    int index = 0;
    for (int i = 0; i < int(std::size(kinds)); ++i) {
        if (current == kinds[i]) index = i;
    }
    if (ImGui::Combo("This layer is", &index, labels, int(std::size(labels)))) {
        const auto result = rtapi::faunaHabitatTag({{"group", group->name}, {"kind", kinds[index]}}, reply);
        error = result ? std::string() : result.error;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Automatic finds flowers only on plants made in Vegetation Studio.");
    }
}

// Species habitat region rules (F7: fauna.habitat_regions.get/set via rtapi).
void drawHabitatRegions(Dock& d, const Point& at) {
    ImGui::SeparatorText("Species habitat regions");
    if (!d.catalog.contains("groups")) {
        rtapi::faunaSpecies(d.catalog);
    }
    if (!d.habitatRegions.is_object()) {
        Json out;
        if (auto r = rtapi::faunaHabitatRegionsGet(out); r) {
            d.habitatRegions = std::move(out);
        } else {
            ImGui::TextWrapped("%s", r.error.c_str());
            return;
        }
    }
    if (!d.habitatNotice.empty()) {
        ImGui::TextWrapped("%s", d.habitatNotice.c_str());
    }
    const std::string lastErr = d.habitatRegions.value("last_error", std::string());
    if (!lastErr.empty()) {
        ImGui::TextWrapped("Runtime warning: %s", lastErr.c_str());
    }
    Json regions = d.habitatRegions.value("regions", Json::object());
    if (regions.empty()) {
        ImGui::TextDisabled("No species region rules active (all species spawn everywhere).");
    } else {
        std::string removeId;
        for (const auto& [speciesId, rule] : regions.items()) {
            ImGui::PushID(speciesId.c_str());
            const std::string kind = rule.value("kind", "everywhere");
            std::string detail = kind;
            if (kind == "scatter_group") {
                detail += ": " + rule.value("scatter_group", "") + " (" +
                          std::to_string(int(rule.value("scatter_radius_m", 12.0))) + " m)";
            } else if (kind == "terrain_mask") {
                detail += ": " + rule.value("terrain_mask", "");
            } else if (kind == "polygon" && rule.contains("polygon")) {
                detail += " (" + std::to_string(rule["polygon"].size()) + " pts)";
            }
            ImGui::TextWrapped("%s -> %s", speciesId.c_str(), detail.c_str());
            if (ImGui::SmallButton("Remove")) {
                removeId = speciesId;
            }
            ImGui::PopID();
        }
        if (!removeId.empty()) {
            regions.erase(removeId);
            Json out;
            if (auto r = rtapi::faunaHabitatRegionsSet({{"regions", regions}}, out); r) {
                d.habitatRegions = std::move(out);
                d.habitatNotice = "Rule removed.";
            } else {
                d.habitatNotice = r.error;
            }
        }
    }

    std::vector<std::string> allSpecies;
    if (d.catalog.contains("groups") && d.catalog["groups"].is_object()) {
        for (const char* grp : {"animals", "birds", "fish", "insects"}) {
            if (!d.catalog["groups"].contains(grp)) {
                continue;
            }
            for (const auto& row : d.catalog["groups"][grp]) {
                if (row.contains("id") && row["id"].is_string()) {
                    allSpecies.push_back(row["id"].get<std::string>());
                }
            }
        }
    }
    if (allSpecies.empty()) {
        return;
    }
    if (d.habitatSpecies < 0 || d.habitatSpecies >= int(allSpecies.size())) {
        d.habitatSpecies = 0;
    }
    ImGui::SeparatorText("Add or update rule");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##HabSpecies", allSpecies[d.habitatSpecies].c_str())) {
        for (int i = 0; i < int(allSpecies.size()); ++i) {
            if (ImGui::Selectable(allSpecies[i].c_str(), i == d.habitatSpecies)) {
                d.habitatSpecies = i;
            }
        }
        ImGui::EndCombo();
    }
    static constexpr const char* kindLabels[] = {
        "Everywhere", "Scatter group", "Terrain mask", "Polygon (XZ)"
    };
    static constexpr const char* kindIds[] = {
        "everywhere", "scatter_group", "terrain_mask", "polygon"
    };
    ImGui::SetNextItemWidth(-1);
    ImGui::Combo("##HabKind", &d.habitatKind, kindLabels, int(std::size(kindLabels)));

    if (d.habitatKind == 1) {
        ImGui::TextUnformatted("Scatter group name");
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##HabScatter", d.habitatScatter, sizeof(d.habitatScatter));
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##HabRadius", &d.habitatRadius, 1.f, 200.f, "Radius %.0f m");
    } else if (d.habitatKind == 2) {
        ImGui::TextUnformatted("Terrain mask name");
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##HabMask", d.habitatMask, sizeof(d.habitatMask));
    } else if (d.habitatKind == 3) {
        if (ImGui::SmallButton("Box 80m around camera")) {
            d.habitatPoly = {
                {at[0] - 40.f, at[2] - 40.f},
                {at[0] + 40.f, at[2] - 40.f},
                {at[0] + 40.f, at[2] + 40.f},
                {at[0] - 40.f, at[2] + 40.f}
            };
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("+ Point")) {
            d.habitatPoly.push_back({at[0], at[2]});
        }
        for (size_t i = 0; i < d.habitatPoly.size(); ++i) {
            ImGui::PushID(int(i));
            ImGui::SetNextItemWidth(-1);
            ImGui::InputFloat2("##Pt", d.habitatPoly[i].data(), "%.1f");
            if (d.habitatPoly.size() > 3 && ImGui::SmallButton("Delete point")) {
                d.habitatPoly.erase(d.habitatPoly.begin() + ptrdiff_t(i));
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }
    }

    if (ImGui::Button("Save region rule", ImVec2(-1, 0))) {
        Json rule = {{"kind", kindIds[d.habitatKind]}};
        if (d.habitatKind == 1) {
            rule["scatter_group"] = std::string(d.habitatScatter);
            rule["scatter_radius_m"] = d.habitatRadius;
        } else if (d.habitatKind == 2) {
            rule["terrain_mask"] = std::string(d.habitatMask);
        } else if (d.habitatKind == 3) {
            Json pts = Json::array();
            for (const auto& pt : d.habitatPoly) {
                pts.push_back({pt[0], pt[1]});
            }
            rule["polygon"] = std::move(pts);
        }
        regions[allSpecies[d.habitatSpecies]] = std::move(rule);
        Json out;
        if (auto r = rtapi::faunaHabitatRegionsSet({{"regions", regions}}, out); r) {
            d.habitatRegions = std::move(out);
            d.habitatNotice = "Region rule saved.";
        } else {
            d.habitatNotice = r.error;
        }
    }
    if (!regions.empty() && ImGui::Button("Clear all region rules", ImVec2(-1, 0))) {
        Json out;
        if (auto r = rtapi::faunaHabitatRegionsSet({{"regions", Json::object()}}, out); r) {
            d.habitatRegions = std::move(out);
            d.habitatNotice = "All region rules cleared.";
        } else {
            d.habitatNotice = r.error;
        }
    }
}

void refresh(Dock& d, const Point& at) {
    const double now = ImGui::GetTime();
    if (now < d.nextUpdate) {
        return;
    }
    d.nextUpdate = now + .5;
    d.readError.clear();
    auto check = [&](rtapi::Result result) {
        if (!result && d.readError.empty()) {
            d.readError = result.error;
        }
    };
    if (d.page == 2) {
        check(rtapi::faunaAnimalsAround({{"at", at}, {"radius", 120}, {"limit", 8}}, d.nearby));
        return;
    }
    for (int i = 0; i < 4; ++i) {
        check(groups[i].get(d.settings[i]));
        check(groups[i].status(d.stats[i]));
    }
    if (d.page == 0 && d.settings[0].value("enabled", false) &&
        d.stats[0].value("individuals", 0) == 0) {
        Json sample;
        d.absent.clear();
        if (rtapi::faunaSample({{"at", at}}, sample)) {
            std::map<std::string, int> reasons;
            int most = 0;
            for (const auto& row : sample.at("species")) {
                const auto reason = row.value("reason", "");
                if (reason != "present" && ++reasons[reason] > most) {
                    most = reasons[reason];
                    d.absent = reason;
                }
            }
        }
    }
    if (d.page == 0 && !d.catalog.contains("presets")) {
        check(rtapi::faunaSpecies(d.catalog));
    }
}

// Procedural landscape thumbnails scale with the font and require no texture uploads.
bool landscape(int kind, float height) {
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float width = ImGui::GetContentRegionAvail().x;
    const ImVec2 end(p.x + width, p.y + height);
    const bool clicked = ImGui::Selectable("##art", false, 0, ImVec2(width, height));
    auto* dl = ImGui::GetWindowDrawList();
    const ImU32 sky[] = {IM_COL32(49, 115, 137, 255), IM_COL32(42, 37, 83, 255),
                         IM_COL32(35, 86, 83, 255), IM_COL32(46, 105, 164, 255),
                         IM_COL32(30, 83, 119, 255)};
    const ImU32 horizon = kind == 1 ? IM_COL32(185, 101, 103, 255)
                                      : IM_COL32(186, 211, 176, 255);
    dl->PushClipRect(p, end, true);
    dl->AddRectFilledMultiColor(p, end, sky[kind], sky[kind], horizon, horizon);
    auto point = [&](float x, float y) {
        return ImVec2(p.x + width * x, p.y + height * y);
    };
    dl->AddCircleFilled(point(.72f, .38f), height * .18f, IM_COL32(255, 232, 177, 255));
    for (int layer = 0; layer < 3; ++layer) {
        const ImU32 ink = layer == 0 ? IM_COL32(61, 103, 104, 255)
            : layer == 1 ? IM_COL32(33, 74, 73, 255) : IM_COL32(17, 48, 52, 255);
        auto ridge = [&](float x) {
            return point(x, .53f + layer * .15f + .11f * std::sin(x * 7 + layer * 2.f));
        };
        for (int i = 0; i < 48; ++i) {
            const float x = i / 48.f;
            const float next = (i + 1) / 48.f;
            dl->AddQuadFilled(ridge(x), ridge(next), point(next, 1), point(x, 1), ink);
            if (layer == 1 && (i < 10 || i > 38)) {
                const auto base = ridge(x);
                const float h = height * (.12f + .06f * ((i * 7) % 5));
                dl->AddTriangleFilled(ImVec2(base.x - h * .3f, base.y + 2),
                                      ImVec2(base.x, base.y - h),
                                      ImVec2(base.x + h * .3f, base.y + 2), ink);
            }
        }
    }
    if (kind == 4) {
        dl->AddTriangleFilled(point(.52f, .63f), point(.22f, 1), point(.72f, 1),
                              IM_COL32(89, 165, 189, 255));
    }
    for (int i = 0; i < 12; ++i) {
        const auto a = point(.18f + i * .051f, .26f + .12f * std::sin(i * 2.f));
        if (kind == 3 && i % 2 == 0) {
            dl->AddLine(ImVec2(a.x - 4, a.y - 2), a, IM_COL32_WHITE, 1.5f);
            dl->AddLine(a, ImVec2(a.x + 4, a.y - 2), IM_COL32_WHITE, 1.5f);
        } else if (kind < 2) {
            dl->AddCircleFilled(ImVec2(a.x, a.y + height * .54f), height * .025f,
                                IM_COL32(255, 225, 121, 245));
        }
    }
    dl->PopClipRect();
    if (ImGui::IsItemHovered() || ImGui::IsItemFocused()) {
        dl->AddRect(p, end, ImGui::GetColorU32(ImGuiCol_Text), 0, 0, 2);
    }
    return clicked;
}

Json affected(const Json& settings, const Json& patch) {
    Json subset = Json::object();
    for (const auto& [key, value] : patch.items()) {
        if (value.is_object()) {
            subset[key] = affected(settings.value(key, Json::object()), value);
        } else {
            subset[key] = settings.value(key, Json(false));
        }
    }
    return subset;
}

void apply(Dock& d, int index, const Json& patch, bool undo) {
    const auto& group = groups[index];
    Json current, updated;
    if (auto r = group.get(current); !r) {
        d.notice = r.error;
        return;
    }
    const Json before = affected(current, patch);
    if (undo && before != d.after) {
        d.notice = "Settings changed since the preset. Restore cancelled.";
        return;
    }
    if (auto r = group.set(patch, updated); !r) {
        d.notice = r.error;
        return;
    }
    d.undoGroup = undo ? -1 : index;
    d.after = affected(updated, patch);
    d.before = before;
    d.preset = -1;
    d.notice = undo ? "Previous settings restored." : "Preset applied.";
    d.fauna = nullptr;
    d.nextUpdate = 0;
}

void presets(Dock& d) {
    if (!d.catalog.contains("presets")) {
        return;
    }
    const auto& list = d.catalog.at("presets");
    if (!d.notice.empty()) {
        ImGui::TextWrapped("%s", d.notice.c_str());
    }
    if (d.preset < 0 && d.undoGroup >= 0 &&
        ImGui::Button("Restore previous settings", ImVec2(-1, 0))) {
        apply(d, d.undoGroup, d.before, true);
    }
    ImGui::SeparatorText("Quick presets");
    const float em = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const int columns = width > 34 * em ? 3 : width > 22 * em ? 2 : 1;
    if (d.preset < 0 && ImGui::BeginTable("Recipes", columns)) {
        for (int i = 0; i < int(list.size()); ++i) {
            ImGui::TableNextColumn();
            ImGui::PushID(i);
            const bool picked = landscape(i % 5, 3.3f * em);
            const auto title = list[i].at("name").get<std::string>();
            if (ImGui::Selectable(title.c_str(), d.preset == i) || picked) {
                d.preset = i;
                d.notice.clear();
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
        if (d.preset >= 0) {
            ImGui::SetScrollY(0);
        }
        return;
    }
    if (d.preset >= 0 && d.preset < int(list.size())) {
        const auto& recipe = list[d.preset];
        ImGui::TextWrapped("%s", recipe.at("name").get_ref<const std::string&>().c_str());
        for (int i = 0; i < 4; ++i) {
            if (recipe.at("group") != groups[i].key) {
                continue;
            }
            ImGui::SeparatorText(pages[i + 1]);
            const auto& patch = recipe.at("patch");
            for (const auto& [key, value] : patch.items()) {
                if (key == "species") {
                    for (const auto& [id, flag] : value.items()) {
                        ImGui::TextWrapped("%s  %s", id.c_str(), flag.get<bool>() ? "On" : "Off");
                    }
                } else {
                    std::string label = key;
                    std::replace(label.begin(), label.end(), '_', ' ');
                    const auto shown = value.is_boolean() ? std::string(value.get<bool>() ? "On" : "Off")
                        : value.is_string() ? value.get<std::string>() : value.dump();
                    ImGui::TextWrapped("%s   %s", label.c_str(), shown.c_str());
                }
            }
            if (i == 1) {
                ImGui::TextWrapped("Changing density resets the wildlife population.");
            }
            if (ImGui::Button("Apply preset")) {
                apply(d, i, patch, false);
            }
            if (width > 15 * em) {
                ImGui::SameLine();
            }
            if (ImGui::Button("Cancel")) {
                d.preset = -1;
            }
        }
    }
}

void overview(Dock& d) {
    if (!d.readError.empty()) {
        ImGui::TextWrapped("%s", d.readError.c_str());
        return;
    }
    const int counts[] = {
        d.stats[0].value("individuals", 0),
        d.stats[1].value("light", 0) + d.stats[1].value("full", 0),
        d.stats[2].value("total", 0), d.stats[3].value("total", 0)
    };
    if (ImGui::BeginTable("Activity", 2, ImGuiTableFlags_RowBg)) {
        for (int i = 0; i < 4; ++i) {
            ImGui::TableNextColumn();
            if (ImGui::Selectable(pages[i + 1], false, ImGuiSelectableFlags_SpanAllColumns)) {
                d.page = i + 1;
                d.nextUpdate = 0;
            }
            ImGui::TableNextColumn();
            if (d.settings[i].value("enabled", false)) {
                ImGui::Text("%d active", counts[i]);
                if (counts[i] == 0) {
                    if (d.settings[i].value("density", 1.) == 0) {
                        ImGui::TextWrapped("Density is zero");
                    } else if (i == 0 && !d.absent.empty()) {
                        ImGui::TextWrapped("Main limit: %s", d.absent.c_str());
                    } else if (i == 3 && d.stats[i].value("volumes", 0) == 0) {
                        ImGui::TextWrapped("No water nearby");
                    } else if (i == 1 && d.stats[i].value("records", 0) > 0) {
                        ImGui::TextWrapped("Records outside the active range");
                    } else {
                        ImGui::TextWrapped("Check species and population limits");
                    }
                }
            } else {
                ImGui::TextDisabled("Off");
            }
        }
        ImGui::EndTable();
    }
    presets(d);
    for (int i = 5; i < int(std::size(pages)); ++i) {
        if (i == 5) {
            ImGui::SeparatorText("Ecology");
        } else if (i == 8) {
            ImGui::SeparatorText("Environment");
        } else if (i == 10) {
            ImGui::SeparatorText("Assets & diagnostics");
        } else if (i == 12) {
            ImGui::SeparatorText("Persistence");
        }
        if (ImGui::Selectable(pages[i])) {
            d.page = i;
            d.nextUpdate = 0;
        }
    }
}

void performance(const Dock& d) {
    if (!d.readError.empty()) {
        ImGui::TextWrapped("%s", d.readError.c_str());
        return;
    }
    const auto& insects = d.stats[0];
    const auto& animals = d.stats[1];
    const auto& raster = insects.at("drawing");
    const auto& rt = insects.at("rt_scene");
    ImGui::SeparatorText("Simulation");
    ImGui::TextWrapped("Insects   %.2f ms", insects.value("step_us_last", 0.) / 1000.);
    ImGui::TextWrapped("Wildlife   %.2f ms", animals.value("last_us", 0.) / 1000.);
    for (int i : {2, 3}) {
        ImGui::TextWrapped("%s   %.2f ms   %d active", pages[i + 1],
                           d.stats[i].value("step_us_last", 0.) / 1000.,
                           d.stats[i].value("total", 0));
    }
    ImGui::TextWrapped("Full %d   Light %d   Records %d", animals.value("full", 0),
                       animals.value("light", 0), animals.value("records", 0));
    ImGui::TextWrapped("Budget stage %d", animals.value("budget_stage", 0));
    ImGui::SeparatorText("Raster");
    ImGui::TextWrapped("CPU %.2f ms   Drawn %d   Dropped %d", raster.value("cpu_us", 0.) / 1000.,
                       raster.value("drawn", 0), raster.value("dropped", 0));
    ImGui::SeparatorText("Ray tracing");
    ImGui::TextWrapped("GPU %.2f ms   Creatures %d   Dropped %d", rt.value("gpu_us", 0.) / 1000.,
                       rt.value("creatures", 0), rt.value("dropped", 0));
    ImGui::TextWrapped("%s", rt.value("issue", "").c_str());
    ImGui::TextWrapped("Last reported samples. Inactive paths may show zero or older values.");
}
} // namespace

void draw(const Camera* camera, int scatterGroup) {
    static Dock d;
    if (d.generation != Fauna::faunaSceneGeneration()) {
        d = Dock{};
        d.generation = Fauna::faunaSceneGeneration();
    }
    Point at{};
    if (camera) {
        at = {camera->lookfrom.x, camera->lookfrom.y, camera->lookfrom.z};
    }
    ImGui::PushID("LivingWorld");
    const float em = ImGui::GetFontSize();
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(.5f * em, .45f * em));
    ImGui::SeparatorText("Living World");
    const int previous = d.page;
    if (d.page != 0) {
        if (ImGui::Button("Home")) {
            d.page = 0;
        }
        if (ImGui::GetContentRegionAvail().x > 15 * em) {
            ImGui::SameLine();
        }
    }
    ImGui::SetNextItemWidth(-1);
    ImGui::Combo("##Section", &d.page, pages, int(std::size(pages)), 14);
    if (previous != d.page) {
        d.preset = -1;
        d.error.clear();
        d.nextUpdate = 0;
    }
    if (ImGui::Button("Open Character Studio", ImVec2(-1, 0))) {
        CharacterStudio::request({});
    }
    // Keep navigation visible when a long species list or ledger is scrolled.
    if (ImGui::BeginChild(pages[d.page], ImVec2(0, 0))) {
        if (previous != d.page && d.page == 0) {
            ImGui::SetScrollY(0);
        }
        if (d.page == 0 || d.page == 2 || d.page == 11) {
            refresh(d, at);
        }
        if ((d.page == 2 || d.page == 3) && ImGui::CollapsingHeader("Character Studio species")) {
            Json bodies;
            if (d.catalog.empty()) rtapi::faunaSpecies(d.catalog);
            const auto key = groups[d.page - 1].key;
            if (rtapi::listRigBodies(bodies) && d.catalog.contains("groups") &&
                d.catalog["groups"].contains(key)) {
                for (const auto& row : d.catalog["groups"][key]) {
                    const auto species = row.value("id", "");
                    const auto id = species.substr(species.find_last_of('.') + 1);
                    for (const auto& body : bodies) {
                        if (!body.value("rig_found", false) || body.value("body", "") != id) continue;
                        const auto label = body.value("label", id) + "##open_" + species;
                        if (ImGui::Selectable(label.c_str())) CharacterStudio::request(species);
                    }
                }
            }
        }
        switch (d.page) {
            case 0:
                overview(d);
                break;
            case 1:
            case 3:
            case 4:
            case 10:
                AppRuntime::drawFaunaUI(d.page, ImGui::GetTime(), at, d.fauna);
                if (d.fauna.contains("open_group")) {
                    for (int i = 0; i < 4; ++i) {
                        if (d.fauna.at("open_group") == groups[i].key) {
                            d.page = i + 1;
                            d.nextUpdate = 0;
                        }
                    }
                    d.fauna.erase("open_group");
                }
                break;
            case 2:
            case 6:
            case 7:
                AppRuntime::drawAnimalSection(d.page, d.error);
                if (d.page == 2) {
                    ImGui::SeparatorText("Within 120 m");
                    if (!d.readError.empty()) {
                        ImGui::TextWrapped("%s", d.readError.c_str());
                    } else if (d.nearby.contains("animals")) {
                        ImGui::Text("%d nearby", d.nearby.value("total", 0));
                        for (const auto& row : d.nearby.at("animals")) {
                            ImGui::TextWrapped("%s   %s", row.value("species", "").c_str(),
                                               row.value("act", "").c_str());
                        }
                    }
                }
                break;
            case 5:
                if (scatterGroup >= 0) {
                    drawHabitatTag(scatterGroup, d.error);
                    AppRuntime::drawWorldEcosystemUI(scatterGroup, at, d.profile, d.ecosystem);
                } else {
                    ImGui::TextWrapped("Select a layer in Scatter to inspect its habitat tag.");
                }
                drawHabitatRegions(d, at);
                break;
            case 8:
                AppRuntime::drawWorldTimeUI();
                break;
            case 9:
                AppRuntime::drawWorldNightUI();
                break;
            case 11:
                performance(d);
                break;
            case 12:
                AppRuntime::drawWorldMemoryUI(true, ImGui::GetTime(), d.memory, d.inputs);
                break;
            case 13:
                AppRuntime::drawInventoryUI();
                break;
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopID();
}
} // namespace LivingWorldUI
