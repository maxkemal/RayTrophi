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

void drawSpeciesLibrary() {
    ImGui::Text("Asset library  (%zu)", state.species_names.size());
    ImGui::SameLine();
    if (ImGui::SmallButton(state.grid ? "List" : "Grid")) {
        state.grid = !state.grid;
    }
    if (!state.draft.meshView) {
        Form::vec3Row("plantOrigin", "Position", state.position);
    }
    Form::textRow("speciesFilter", "Search", state.catalogSearch, "Species name");
    static int category = 0;
    static const char* labels[] = {"All plants", "Trees", "Shrubs", "Grass", "Flowers", "Ferns"};
    static const char* forms[] = {"", "", "shrub", "grass", "flower", "fern"};
    ImGui::SetNextItemWidth(-1);
    if (ImGui::Combo("##Plant type", &category, labels, IM_ARRAYSIZE(labels))) {
        state.pendingSpecies.clear();
    }
    const auto search = searchKey(state.catalogSearch);
    const float em = ImGui::GetFontSize();
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    static std::string previousFilter;
    const auto filter = std::to_string(category) + (state.grid ? "G" : "L") + search;
    const bool changed = previousFilter != filter;
    if (changed) {
        state.pendingSpecies.clear();
        previousFilter = filter;
    }
    const float available = ImGui::GetContentRegionAvail().y;
    const float limit = std::clamp(available * 0.45f, 5.0f * em, 17.0f * em);
    ImGui::BeginChild("##SpeciesResults", {0, limit}, false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    if (changed) {
        ImGui::SetScrollY(0);
    }
    const float width = ImGui::GetContentRegionAvail().x;
    const int columns = std::clamp(int((width + gap) / (8.2f * em + gap)), 1, 4);
    const float side = std::max(1.0f, (width - gap * (columns - 1)) / columns);
    int index = 0;
    ImGui::BeginDisabled(running.valid());
    for (const auto& species : state.species_names) {
        const auto* native = Vegetation::nativeForm(species);
        if ((category == 1 && native) ||
            (category > 1 && (!native || std::string_view(native) != forms[category]))) {
            continue;
        }
        if (!search.empty() && searchKey(species).find(search) == std::string::npos) {
            continue;
        }
        const bool selected = state.species == species;
        if (state.grid && width >= 7 * em && limit >= 7.5f * em) {
            if (index % columns) {
                ImGui::SameLine();
            }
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
                const float formWidth = ImGui::CalcTextSize(form.c_str()).x;
                draw->AddText({pos.x + (side - formWidth) * 0.5f, pos.y + 6.f * em},
                              selected ? accent : dim, form.c_str());
            }
            ImGui::PopID();
        } else if (ImGui::Selectable(species.c_str(), selected)) {
            selectSpecies(species);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(state.draft.meshView ? "Preview %s defaults. Undo restores your draft."
                                                   : "Add %s at Position. Scene Undo removes it.",
                              species.c_str());
        }
        ++index;
    }
    ImGui::EndDisabled();
    if (!index) {
        ImGui::TextWrapped("No matching species.");
        if (ImGui::SmallButton("Clear filters")) {
            state.catalogSearch.clear();
            category = 0;
        }
    }
    ImGui::EndChild();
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
