#pragma once
#include "PlantCatalogCards.h"

bool supportsBranches() {
    return !Vegetation::nativeForm(state.species);
}

bool supportsVariants(const ScatterSource& source) {
    if (source.flat_meshes.empty()) {
        return false;
    }
    const auto plant = Vegetation::readBinding(source.flat_meshes.front());
    return plant.is_object() && plant.value("generator", "") == Vegetation::kUpstreamRevision;
}

const char* plantFieldHelp(const std::string& name) {
    if (name == "variation") {
        return "Blends each leaf toward Tips by a different amount. Choose contrasting Leaf "
               "and Tips colors to see the effect. For variation between trees sharing one "
               "material, use Object Info > Random in Material Nodes.";
    }
    return nullptr;
}

void qualityHint() {
    if (supportsBranches()) {
        ImGui::TextWrapped("Game and Scatter reduce wood detail and use fewer, larger leaves. "
                           "Reference restores full detail.");
    } else {
        ImGui::TextWrapped("Scatter uses simpler geometry. Reference restores full detail.");
    }
}

// Scene adds a new plant. Mesh keeps species changes inside the comparison draft.
void drawGrowthIcon(ImVec2 origin, float size, const std::string& form, ImU32 color) {
    auto* draw = ImGui::GetWindowDrawList();
    const auto point = [=](float x, float y) {
        return ImVec2(origin.x + x * size, origin.y + y * size);
    };
    const float stroke = std::max(1.0f, size * 0.065f);
    if (form == "grass" || form == "fern" || form == "flower") {
        for (int i = -2; i <= 2; ++i) {
            const float x = 0.5f + i * 0.19f;
            const float y = 0.14f + std::abs(i) * 0.16f;
            draw->AddLine(point(0.5f, 0.94f), point(x, y), color, stroke);
            if (form == "flower" && std::abs(i) < 2) {
                draw->AddCircleFilled(point(x, y), size * 0.105f, color);
            }
            if (form == "fern") {
                draw->AddLine(point(0.5f + i * 0.13f, 0.45f + std::abs(i) * 0.1f),
                              point(x + 0.09f, y + 0.03f), color, stroke);
            }
        }
        return;
    }
    draw->AddLine(point(0.5f, 0.4f), point(0.5f, 0.95f), color, stroke);
    if (form == "conifer") {
        for (float y : {0.05f, 0.26f, 0.47f}) {
            const float half = 0.15f + 0.5f * y;
            draw->AddTriangleFilled(point(0.5f, y), point(0.5f - half, y + 0.32f),
                                    point(0.5f + half, y + 0.32f), color);
        }
    } else if (form == "weeping") {
        for (float x : {0.1f, 0.26f, 0.74f, 0.9f}) {
            draw->AddBezierCubic(point(0.5f, 0.5f), point(0.5f, 0), point(x, 0),
                                 point(x, 0.78f), color, stroke);
        }
    } else {
        draw->AddCircleFilled(point(0.29f, 0.47f), size * 0.23f, color);
        draw->AddCircleFilled(point(0.71f, 0.47f), size * 0.23f, color);
        draw->AddCircleFilled(point(0.5f, 0.31f), size * 0.28f, color);
    }
}

#include "PlantLibraryTools.h"

void drawSpeciesLibrary() {
    json prefs;
    const auto loaded = rtapi::vegetationCatalogPreferences(json::object(), prefs);
    if (!loaded.ok) {
        report(loaded, {});
        return;
    }
    state.grid = prefs.at("grid").get<bool>();
    const auto& favorites = prefs.at("favorites");
    bool only = prefs.at("favorites_only").get<bool>();
    ImGui::Text("Asset library  (%zu)", state.species_names.size());
    ImGui::SameLine();
    if (ImGui::SmallButton(state.grid ? "List" : "Grid")) {
        state.grid = !state.grid;
        saveLibrary({{"grid", state.grid}});
    }
    if (!state.draft.meshView) {
        Form::vec3Row("plantOrigin", "Position", state.position);
    }
    Form::textRow("speciesFilter", "Search", state.catalogSearch, "Name, region, habitat");
    static const char* labels[] = {
        "All plants", "Trees", "Shrubs", "Grass", "Flowers", "Ferns", "Landscape"};
    static const char* forms[] = {"all", "tree", "shrub", "grass", "flower", "fern", "landscape"};
    static const char* orders[] = {"Catalog order", "Name A-Z", "Shortest trees", "Tallest trees"};
    static const char* keys[] = {"catalog", "name", "height_asc", "height_desc"};
    int category = 0;
    int order = 0;
    for (int i = 0; i < IM_ARRAYSIZE(forms); ++i) {
        if (prefs.at("category") == forms[i]) {
            category = i;
        }
    }
    for (int i = 0; i < IM_ARRAYSIZE(keys); ++i) {
        if (prefs.at("sort") == keys[i]) {
            order = i;
        }
    }
    if (ImGui::Checkbox("Favorites only", &only)) {
        saveLibrary({{"favorites_only", only}});
    }
    ImGui::SetNextItemWidth(-1);
    bool edited = ImGui::Combo("##Plant type", &category, labels, IM_ARRAYSIZE(labels));
    ImGui::SetNextItemWidth(-1);
    edited |= ImGui::Combo("##Sort plants", &order, orders, IM_ARRAYSIZE(orders));
    if (edited) {
        saveLibrary({{"category", forms[category]}, {"sort", keys[order]}});
    }
    const float em = ImGui::GetFontSize();
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    static std::string previousFilter;
    static std::vector<std::string> matches;
    static json details;
    const auto filter = std::to_string(category) + keys[order] +
                        (state.grid ? "G" : "L") + (only ? favorites.dump() : "*") +
                        state.catalogSearch;
    const bool changed = previousFilter != filter;
    if (changed) {
        state.pendingSpecies.clear();
        json result;
        const auto status = rtapi::vegetationSpecies(result, state.catalogSearch,
                                                     forms[category], keys[order]);
        if (!status.ok) {
            ImGui::TextWrapped("%s", status.error.c_str());
            return;
        }
        matches = result.at("species").get<std::vector<std::string>>();
        if (only) {
            std::erase_if(matches, [&](const auto& name) {
                return std::find(favorites.begin(), favorites.end(), name) == favorites.end();
            });
        }
        details = std::move(result.at("details"));
        previousFilter = filter;
    }
    ImGui::TextDisabled("%zu of %zu plants", matches.size(), state.species_names.size());
    if (only || category || order || !state.catalogSearch.empty()) {
        if (ImGui::GetContentRegionAvail().x > 14 * em) {
            ImGui::SameLine();
        }
        if (ImGui::SmallButton("Clear filters")) {
            state.catalogSearch.clear();
            category = order = 0;
            saveLibrary({{"category", "all"}, {"sort", "catalog"}, {"favorites_only", false}});
            state.pendingSpecies.clear();
        }
    }
    static float previewHeight = 0;
    const float height = prefs.at("height_em").get<float>();
    const float limit = (previewHeight > 0 ? previewHeight : height) * em;
    ImGui::BeginChild("##SpeciesResults", {0, limit}, false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    if (changed) {
        ImGui::SetScrollY(0);
    }
    const float width = ImGui::GetContentRegionAvail().x;
    const float star = 1.25f * em;
    const int columns = std::clamp(int((width + gap) / (9.5f * em + gap)), 1, 4);
    const float side = std::max(1.0f, (width - gap * (columns - 1)) / columns - star);
    int index = 0;
    ImGui::BeginDisabled(running.valid());
    for (const auto& species : matches) {
        const auto& info = details.at(species);
        char heightText[32] = {};
        if (info.at("height_m").is_number()) {
            std::snprintf(heightText, sizeof(heightText), "%.3g m", info.at("height_m").get<double>());
        }
        const bool selected = state.species == species;
        const bool cards = state.grid && width >= 8.5f * em && limit >= 7.5f * em;
        if (cards && index % columns) {
            ImGui::SameLine();
        }
        ImGui::BeginGroup();
        favoriteStar(species, favorites, star);
        ImGui::SameLine(0, 0);
        if (cards) {
            const float height = 7.2f * em;
            const auto pos = ImGui::GetCursorScreenPos();
            const auto end = ImVec2(pos.x + side, pos.y + height);
            ImGui::PushID(species.c_str());
            if (ImGui::Selectable("##card", selected, ImGuiSelectableFlags_None, {side, height})) {
                selectSpecies(species);
            }
            if (ImGui::IsItemVisible()) {
                auto* draw = ImGui::GetWindowDrawList();
                const auto form = state.growthForms.value(species, "tree");
                const auto accent = ImGui::GetColorU32(ImGuiCol_CheckMark);
                const auto dim = ImGui::GetColorU32(ImGuiCol_TextDisabled);
                draw->AddRect(pos, end, selected ? accent : ImGui::GetColorU32(ImGuiCol_Border),
                              4, 0, selected ? 2.0f : 1.0f);
                const float size = 4.45f * em;
                const ImVec2 origin(pos.x + (side - size) * 0.5f, pos.y + 0.2f * em);
                if (auto* image = catalogCards.find(species)) {
                    draw->AddImage((ImTextureID)(intptr_t)image, origin,
                                   {origin.x + size, origin.y + size});
                } else {
                    drawGrowthIcon(origin, size, form, selected ? accent : dim);
                }
                const float inset = 0.25f * em;
                const ImVec2 label(pos.x + inset, pos.y + 4.85f * em);
                const ImVec2 right(end.x - inset, label.y + em);
                const float natural = ImGui::CalcTextSize(species.c_str()).x;
                const ImVec2 start(label.x + std::max(0.f, (right.x - label.x - natural) / 2),
                                   label.y);
                ImGui::RenderTextEllipsis(draw, start, right, right.x,
                                          species.c_str(), nullptr, nullptr);
                const auto caption = info.contains("mapping") ? form + " ~" : form;
                const char* subtitle = heightText[0] && order >= 2 ? heightText : caption.c_str();
                const float formWidth = ImGui::CalcTextSize(subtitle).x;
                draw->AddText({pos.x + (side - formWidth) * 0.5f, pos.y + 6.f * em},
                              selected ? accent : dim, subtitle);
            }
            ImGui::PopID();
        } else {
            const auto label = order >= 2 && heightText[0] ? species + "   " + heightText : species;
            if (ImGui::Selectable(label.c_str(), selected)) {
                selectSpecies(species);
            }
        }
        if ((ImGui::IsItemHovered() || ImGui::IsItemFocused()) && ImGui::BeginTooltip()) {
            ImGui::PushTextWrapPos(26 * em);
            ImGui::TextUnformatted(species.c_str());
            if (info.contains("mapping")) {
                ImGui::TextWrapped("%s", info.at("botanical_name").get<std::string>().c_str());
                ImGui::TextWrapped("Based on %s", info.at("base_species").get<std::string>().c_str());
                for (const auto& note : info.at("limitations")) {
                    ImGui::TextWrapped("%s", note.get<std::string>().c_str());
                }
            }
            if (heightText[0]) {
                ImGui::TextWrapped("%s  /  %s", info.at("botanical_name").get<std::string>().c_str(),
                                   heightText);
                std::string tags;
                for (const auto& tag : info.at("tags")) {
                    if (!tags.empty()) {
                        tags += ", ";
                    }
                    tags += tag.get<std::string>();
                }
                ImGui::TextWrapped("%s", tags.c_str());
            }
            ImGui::Separator();
            ImGui::TextWrapped("%s", state.draft.meshView ? "Preview defaults. Undo restores your draft."
                                                         : "Add at Position. Scene Undo removes it.");
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        ImGui::EndGroup();
        ++index;
    }
    ImGui::EndDisabled();
    if (!index) {
        ImGui::TextWrapped("No matching species.");
    }
    ImGui::EndChild();
    libraryGrip(em, height, previewHeight);
    if (state.draft.meshView || running.valid()) {
        state.pendingSpecies.clear();
    }
    if (!state.pendingSpecies.empty()) {
        ImGui::TextWrapped("Adding %s starts a new draft and clears draft history.",
                           state.pendingSpecies.c_str());
        if (ImGui::Button("Add new plant")) {
            start(false, true, state.pendingSpecies);
            state.pendingSpecies.clear();
        }
        if (ImGui::Button("Keep editing")) {
            state.pendingSpecies.clear();
        }
    }
    ImGui::Separator();
}
