#include "UI/OutlinerPanel.h"
#include "VfxActorUI.h"

#include "Api/RtApiCore.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiGame.h"
#include "Core/SceneOutlinerState.h"
#include "Game/GameComponents.h"
#include "Game/GameRuntime.h"
#include "Light.h"
#include "MeshEdit/SplineObject.h"
#include "Prefab/PrefabSource.h"
#include "SceneSelection.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "UI/AuthoringKit.h"
#include "UI/ObjectRenamePopup.h"
#include "UI/OutlinerSmartView.h"
#include "UIContext.h"
#include "imgui.h"
#include "json.hpp"
#include "scene_data.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace OutlinerPanel {
namespace {

enum class FilterMode : int {
    All = 0,
    Meshes = 1,
    Lights = 2
};

struct MeshEntry {
    std::string parent;
    std::string prefabSourceId;
    std::vector<std::string> children;
    enum class Visit { New, Visiting, Done } visit = Visit::New;
    bool matchesSelf = false;
    bool visibleInFilter = false;
    bool hasMatchingDescendant = false;
    bool visible = true;
    bool isRuntime = false;
    UI::OutlinerSmart::ObjectKind kind = UI::OutlinerSmart::ObjectKind::Mesh;
    int enabledComponents = 0;
    std::string componentTooltip;
};

using MeshEntries = std::map<std::string, MeshEntry>;

struct ChipBadge {
    std::string text;
    ImVec4 tint;
};

ImVec4 lerpColor(const ImVec4& a, const ImVec4& b, float t) {
    const float k = std::clamp(t, 0.0f, 1.0f);
    return ImVec4(
        a.x + (b.x - a.x) * k,
        a.y + (b.y - a.y) * k,
        a.z + (b.z - a.z) * k,
        a.w + (b.w - a.w) * k
    );
}

ImVec4 withAlpha(const ImVec4& c, float alpha) {
    return ImVec4(c.x, c.y, c.z, std::clamp(alpha, 0.0f, 1.0f));
}

int resizeStringCallback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        str->resize(static_cast<size_t>(data->BufTextLen));
        data->Buf = str->data();
    }
    return 0;
}

bool containsCaseInsensitive(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) {
        return true;
    }
    const auto it = std::search(
        haystack.begin(),
        haystack.end(),
        needle.begin(),
        needle.end(),
        [](unsigned char a, unsigned char b) {
            return std::tolower(a) == std::tolower(b);
        }
    );
    return it != haystack.end();
}

void showTooltip(const char* text, float fontSize) {
    if (!text || text[0] == '\0') {
        return;
    }
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(fontSize * 24.0f);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

float calcChipWidth(const char* text, const UI::Authoring::ThemeTokens& t) {
    const char* safeText = text ? text : "";
    const float padX = t.font_size * 0.48f;
    return ImGui::CalcTextSize(safeText).x + padX * 2.0f;
}

float calcChipsTotalWidth(const std::vector<ChipBadge>& chips,
                          const UI::Authoring::ThemeTokens& t) {
    if (chips.empty()) {
        return 0.0f;
    }
    const float chipGap = t.font_size * 0.25f;
    float totalW = 0.0f;
    for (size_t i = 0; i < chips.size(); ++i) {
        if (i > 0) {
            totalW += chipGap;
        }
        totalW += calcChipWidth(chips[i].text.c_str(), t);
    }
    return totalW;
}

std::string truncateLabel(const std::string& text, float maxWidth) {
    if (maxWidth <= 0.0f) {
        return "...";
    }
    if (ImGui::CalcTextSize(text.c_str()).x <= maxWidth) {
        return text;
    }
    static constexpr const char* kEllipsis = "...";
    const float ellipsisW = ImGui::CalcTextSize(kEllipsis).x;
    if (maxWidth <= ellipsisW) {
        return kEllipsis;
    }
    size_t len = text.size();
    while (len > 0) {
        --len;
        while (len > 0 && (static_cast<unsigned char>(text[len]) & 0xC0) == 0x80) {
            --len;
        }
        if (len == 0) {
            break;
        }
        const std::string candidate = text.substr(0, len) + kEllipsis;
        if (ImGui::CalcTextSize(candidate.c_str()).x <= maxWidth) {
            return candidate;
        }
    }
    return kEllipsis;
}

void drawTrailingChips(const std::vector<ChipBadge>& chips,
                       float rowStartLocalX,
                       float rowAvailW,
                       const UI::Authoring::ThemeTokens& t) {
    if (chips.empty()) {
        return;
    }
    const float chipGap = t.font_size * 0.25f;
    const float totalW = calcChipsTotalWidth(chips, t);

    const float rightPad = t.font_size * 0.25f;
    const float startLocalX = (std::max)(
        1.0f,
        rowStartLocalX + (std::max)(0.0f, rowAvailW - totalW - rightPad)
    );
    ImGui::SameLine(startLocalX);
    for (size_t i = 0; i < chips.size(); ++i) {
        if (i > 0) {
            ImGui::SameLine(0.0f, chipGap);
        }
        UI::Authoring::chip(chips[i].text.c_str(), chips[i].tint);
    }
}

void drawFilterPills(const UI::Authoring::ThemeTokens& t, float totalWidth, int& filterMode) {
    static constexpr const char* kItems[3] = {"All", "Meshes", "Lights"};
    const int itemCount = 3;
    const float width = (std::max)(1.0f, totalWidth);
    const float height = t.row_height;
    const float segW = width / static_cast<float>(itemCount);
    const ImVec2 basePos = ImGui::GetCursorScreenPos();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    drawList->AddRectFilled(
        basePos,
        ImVec2(basePos.x + width, basePos.y + height),
        t.input_bg_u32,
        t.rounding
    );

    ImGui::PushID("##outliner_filter_pills");
    for (int i = 0; i < itemCount; ++i) {
        ImGui::PushID(i);
        const ImVec2 segMin(basePos.x + segW * static_cast<float>(i), basePos.y);
        const ImVec2 segMax(
            (i == itemCount - 1) ? (basePos.x + width) : (segMin.x + segW),
            basePos.y + height
        );

        if (i > 0) {
            ImGui::SameLine(0.0f, 0.0f);
        }
        if (ImGui::InvisibleButton("##pill", ImVec2((std::max)(1.0f, segMax.x - segMin.x), height))) {
            filterMode = i;
        }
        const bool hovered = ImGui::IsItemHovered();
        const bool selected = (filterMode == i);

        ImDrawFlags cornerFlags = ImDrawFlags_RoundCornersNone;
        if (i == 0) {
            cornerFlags = ImDrawFlags_RoundCornersLeft;
        } else if (i == itemCount - 1) {
            cornerFlags = ImDrawFlags_RoundCornersRight;
        }

        if (selected) {
            const ImVec4 activeBg = lerpColor(t.input_bg, t.accent, 0.28f);
            drawList->AddRectFilled(
                segMin,
                segMax,
                ImGui::ColorConvertFloat4ToU32(activeBg),
                t.rounding,
                cornerFlags
            );
            drawList->AddRect(
                segMin,
                segMax,
                ImGui::ColorConvertFloat4ToU32(withAlpha(t.accent, 0.85f)),
                t.rounding,
                cornerFlags,
                1.0f
            );
        } else if (hovered) {
            const ImVec4 hoverBg = ImGui::GetStyleColorVec4(ImGuiCol_FrameBgHovered);
            drawList->AddRectFilled(
                segMin,
                segMax,
                ImGui::ColorConvertFloat4ToU32(hoverBg),
                t.rounding,
                cornerFlags
            );
        }

        if (i > 0 && !selected && (filterMode != i - 1)) {
            drawList->AddLine(
                ImVec2(segMin.x, segMin.y + 3.0f),
                ImVec2(segMin.x, segMax.y - 3.0f),
                t.card_border_u32,
                1.0f
            );
        }

        const ImVec2 textSize = ImGui::CalcTextSize(kItems[i]);
        const ImVec2 textPos(
            segMin.x + ((segMax.x - segMin.x) - textSize.x) * 0.5f,
            segMin.y + (height - textSize.y) * 0.5f
        );
        drawList->PushClipRect(segMin, segMax, true);
        drawList->AddText(textPos, selected ? t.text_u32 : t.text_muted_u32, kItems[i]);
        drawList->PopClipRect();

        ImGui::PopID();
    }
    ImGui::PopID();
}

void drawSearchInput(const UI::Authoring::ThemeTokens& t,
                     float width,
                     std::string& searchFilter) {
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const bool hasText = !searchFilter.empty();
    const float clearBtnW = hasText ? t.row_height : 0.0f;
    const float inputW = (std::max)(1.0f, width - (hasText ? (clearBtnW + gap) : 0.0f));

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, t.rounding);
    ImGui::SetNextItemWidth(inputW);
    ImGui::InputTextWithHint(
        "##outliner_search",
        "Filter entities...",
        searchFilter.data(),
        searchFilter.capacity() + 1,
        ImGuiInputTextFlags_CallbackResize,
        resizeStringCallback,
        &searchFilter
    );
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        showTooltip("Filter meshes and lights by name, prefab id, or light type", t.font_size);
    }
    if (hasText) {
        ImGui::SameLine(0.0f, gap);
        if (ImGui::Button("x##clear_outliner_search", ImVec2(clearBtnW, t.row_height))) {
            searchFilter.clear();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            showTooltip("Clear search filter", t.font_size);
        }
    }
    ImGui::PopStyleVar();
}

void drawSearchAndFilterStrip(const UI::Authoring::ThemeTokens& t,
                              std::string& searchFilter,
                              int& filterMode) {
    const float availW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const bool stacked = availW < t.font_size * 24.0f;

    if (stacked) {
        drawSearchInput(t, availW, searchFilter);
        drawFilterPills(t, availW, filterMode);
    } else {
        const float pillsW = (std::min)(availW * 0.44f, t.font_size * 13.5f);
        const float searchW = (std::max)(t.font_size * 6.0f, availW - pillsW - gap);
        drawSearchInput(t, searchW, searchFilter);
        ImGui::SameLine(0.0f, gap);
        drawFilterPills(t, pillsW, filterMode);
    }
}

void inspectEntityComponents(const std::string& name, MeshEntry& entry) {
    const Game::EntityRecord* record = Game::components().find(name);
    if (!record) {
        entry.enabledComponents = 0;
        entry.componentTooltip.clear();
        return;
    }

    int count = 0;
    std::string names;
    auto appendName = [&](const char* label) {
        if (!names.empty()) {
            names += ", ";
        }
        names += label;
        ++count;
    };

    if (record->interactable.enabled) {
        appendName("Interactable");
    }
    if (record->trigger_volume.enabled) {
        appendName("TriggerVolume");
    }
    if (record->mover.enabled) {
        appendName("Mover");
    }
    if (record->health.enabled) {
        appendName("Health");
    }

    entry.enabledComponents = count;
    entry.componentTooltip = names;
}

void resolveParents(MeshEntries& entries) {
    // Walk each parent chain once. Cut one edge in a malformed cycle so all
    // meshes remain reachable from the root and collapsed children stay hidden.
    for (auto& [name, entry] : entries) {
        auto current = entries.find(name);
        std::vector<MeshEntry*> chain;
        while (current != entries.end() && current->second.visit == MeshEntry::Visit::New) {
            auto& node = current->second;
            node.visit = MeshEntry::Visit::Visiting;
            chain.push_back(&node);
            current = entries.find(node.parent);
        }
        if (current != entries.end() && current->second.visit == MeshEntry::Visit::Visiting) {
            chain.back()->parent.clear();
        }
        for (auto* node : chain) {
            node->visit = MeshEntry::Visit::Done;
        }
    }
    for (const auto& [name, entry] : entries) {
        if (!entry.parent.empty()) {
            entries.find(entry.parent)->second.children.push_back(name);
        }
    }
}

bool computeFilterVisibility(const std::string& name,
                             MeshEntries& entries,
                             const std::string& searchFilter) {
    auto it = entries.find(name);
    if (it == entries.end()) {
        return false;
    }
    MeshEntry& entry = it->second;
    entry.matchesSelf = containsCaseInsensitive(name, searchFilter) ||
                        (!entry.prefabSourceId.empty() &&
                         containsCaseInsensitive(entry.prefabSourceId, searchFilter));

    bool anyChildVisible = false;
    for (const auto& childName : entry.children) {
        if (computeFilterVisibility(childName, entries, searchFilter)) {
            anyChildVisible = true;
        }
    }
    entry.hasMatchingDescendant = anyChildVisible;
    entry.visibleInFilter = entry.matchesSelf || anyChildVisible;
    return entry.visibleInFilter;
}

bool isMeshSelected(const SceneSelection& selection, const std::string& name) {
    if (selection.selected.type == SelectableType::Object && selection.selected.name == name) {
        return true;
    }
    for (const auto& item : selection.multi_selection) {
        if (item.type == SelectableType::Object && item.name == name) {
            return true;
        }
    }
    return false;
}

bool isLightSelected(const SceneSelection& selection,
                     const std::shared_ptr<Light>& light,
                     int index) {
    if (selection.selected.type == SelectableType::Light &&
        (selection.selected.light == light || selection.selected.light_index == index)) {
        return true;
    }
    for (const auto& item : selection.multi_selection) {
        if (item.type == SelectableType::Light &&
            (item.light == light || item.light_index == index)) {
            return true;
        }
    }
    return false;
}

const char* lightTypeLabel(LightType type) {
    switch (type) {
        case LightType::Point:       return "Point";
        case LightType::Directional: return "Directional";
        case LightType::Spot:        return "Spot";
        case LightType::Area:        return "Area";
        default:                     return "Light";
    }
}

void drawGameModeNode(const UI::Authoring::ThemeTokens& t, std::string& error) {
    const bool playtest = Game::playtestActive();
    std::vector<ChipBadge> chips;
    if (playtest) {
        chips.push_back({"Playtest", t.success});
    }

    const float rowStartLocalX = ImGui::GetCursorPosX();
    const float rowAvailW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float totalChipsW = calcChipsTotalWidth(chips, t);
    const bool showChips = !chips.empty() &&
        (rowAvailW > totalChipsW + ImGui::GetTreeNodeToLabelSpacing() + t.font_size * 3.5f);

    std::string displayLabel = "GameMode";
    if (showChips) {
        const float maxLabelW = rowAvailW - ImGui::GetTreeNodeToLabelSpacing() -
                                totalChipsW - t.font_size * 0.65f;
        displayLabel = truncateLabel(displayLabel, maxLabelW);
    }
    const std::string treeLabel = displayLabel + "###gamemode_node";

    ImGui::PushStyleVar(
        ImGuiStyleVar_FramePadding,
        ImVec2(ImGui::GetStyle().FramePadding.x, t.font_size * 0.16f)
    );
    ImGui::TreeNodeEx(
        treeLabel.c_str(),
        ImGuiTreeNodeFlags_Leaf |
        ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth |
        ImGuiTreeNodeFlags_AllowOverlap |
        ImGuiTreeNodeFlags_FramePadding
    );
    ImGui::PopStyleVar();

    const bool itemVisible = ImGui::IsItemVisible();
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !ImGui::IsItemToggledOpen()) {
        nlohmann::json status;
        const rtapi::Result result = rtapi::gameInspectorWorkspace("gameplay_ui", status);
        error = result.ok ? std::string{} : result.error;
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        showTooltip(
            playtest
                ? "GameMode (Playtest active) - Click to open Gameplay & UI workspace"
                : "GameMode - Click to open Gameplay & UI workspace",
            t.font_size
        );
    }

    if (showChips && itemVisible) {
        drawTrailingChips(chips, rowStartLocalX, rowAvailW, t);
    }
}

void drawMeshNode(const std::string& name,
                  const MeshEntry& node,
                  const MeshEntries& entries,
                  const SceneData& scene,
                  const SceneSelection& selection,
                  const UI::Authoring::ThemeTokens& t,
                  bool searchActive,
                  bool revealRequested,
                  std::string& error) {
    if (!node.visibleInFilter) {
        return;
    }

    int visibleChildCount = 0;
    for (const auto& child : node.children) {
        const auto childIt = entries.find(child);
        if (childIt != entries.end() && childIt->second.visibleInFilter) {
            ++visibleChildCount;
        }
    }

    const bool selected = isMeshSelected(selection, name);
    const bool hasChildren = visibleChildCount > 0;
    const bool locked = Core::isObjectLocked(scene, name);
    const bool solo = Core::isSoloActive(scene) && Core::soloTarget(scene) == name;

    std::vector<ChipBadge> chips;
    if (solo) {
        chips.push_back({"Solo", t.warning});
    }
    if (locked) {
        chips.push_back({"Locked", t.warning});
    }
    if (!node.visible) {
        chips.push_back({"Hidden", t.text_muted});
    }
    if (node.enabledComponents > 0) {
        char countBuf[24] = {};
        std::snprintf(countBuf, sizeof(countBuf), "%d cmp", node.enabledComponents);
        chips.push_back({countBuf, lerpColor(t.text_muted, t.accent, 0.30f)});
    }
    if (!node.prefabSourceId.empty()) {
        chips.push_back({"Prefab", t.accent});
    }

    const float totalChipsW = calcChipsTotalWidth(chips, t);

    ImGui::PushID(name.c_str());

    UI::OutlinerSmart::drawObjectKindIcon(node.kind, 13.0f);
    ImGui::SameLine(0.0f, 3.0f);

    const float rowStartLocalX = ImGui::GetCursorPosX();
    const float rowAvailW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const bool showChips = !chips.empty() &&
        (rowAvailW > totalChipsW + ImGui::GetTreeNodeToLabelSpacing() + t.font_size * 3.5f);

    const float reservedRight = showChips ? (totalChipsW + t.font_size * 0.65f) : (t.font_size * 0.30f);
    const float maxLabelW = (std::max)(1.0f, rowAvailW - ImGui::GetTreeNodeToLabelSpacing() - reservedRight);
    const std::string displayName = truncateLabel(name, maxLabelW);
    const std::string treeLabel = displayName + "###mesh_node";

    if (searchActive && hasChildren && node.hasMatchingDescendant) {
        ImGui::SetNextItemOpen(true, ImGuiCond_Always);
    }

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth |
                               ImGuiTreeNodeFlags_OpenOnArrow |
                               ImGuiTreeNodeFlags_AllowOverlap |
                               ImGuiTreeNodeFlags_FramePadding;
    if (!hasChildren) {
        flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    }
    if (selected) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }

    if (!node.visible) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
    }
    ImGui::PushStyleVar(
        ImGuiStyleVar_FramePadding,
        ImVec2(ImGui::GetStyle().FramePadding.x, t.font_size * 0.16f)
    );
    const bool open = ImGui::TreeNodeEx(treeLabel.c_str(), flags);
    ImGui::PopStyleVar();
    if (!node.visible) {
        ImGui::PopStyleColor();
    }

    if (revealRequested && selected) {
        ImGui::SetScrollHereY(0.5f);
    }

    const bool itemVisible = ImGui::IsItemVisible();

    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && !ImGui::IsItemToggledOpen()) {
        const rtapi::Result result = rtapi::selectObject(name, ImGui::GetIO().KeyCtrl);
        error = result.ok ? std::string{} : result.error;
    }

    if (ImGui::BeginPopupContextItem()) {
        if (ImGui::MenuItem("Select")) {
            const rtapi::Result result = rtapi::selectObject(name, false);
            error = result.ok ? std::string{} : result.error;
        }
        if (ImGui::MenuItem("Rename...", "F2")) {
            const rtapi::Result result = rtapi::selectObject(name, false);
            error = result.ok ? std::string{} : result.error;
            UI::ObjectRenamePopup::open(name);
        }
        std::vector<std::string> multiNames;
        for (const auto& item : selection.multi_selection) {
            if (item.type == SelectableType::Object && !item.name.empty()) {
                multiNames.push_back(item.name);
            }
        }
        if (multiNames.size() > 1 && ImGui::MenuItem("Batch Rename Selected...")) {
            UI::ObjectRenamePopup::openBatch(multiNames);
        }
        if (ImGui::MenuItem("Duplicate")) {
            std::string newName;
            const rtapi::Result result = rtapi::duplicateObject(name, newName);
            error = result.ok ? std::string{} : result.error;
        }
        ImGui::Separator();
        if (ImGui::MenuItem(locked ? "Unlock Selection" : "Lock Selection", nullptr, locked)) {
            const rtapi::Result result = rtapi::setObjectLocked(name, !locked);
            error = result.ok ? std::string{} : result.error;
        }
        if (ImGui::MenuItem(solo ? "Exit Solo" : "Solo / Isolate", nullptr, solo)) {
            const rtapi::Result result = solo ? rtapi::clearSolo() : rtapi::setSoloObject(name);
            error = result.ok ? std::string{} : result.error;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Delete")) {
            const rtapi::Result result = rtapi::deleteObject(name);
            error = result.ok ? std::string{} : result.error;
        }
        ImGui::EndPopup();
    }

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        std::string tip = name;
        if (!node.prefabSourceId.empty()) {
            tip += "\nPrefab: " + node.prefabSourceId;
        }
        if (node.enabledComponents > 0) {
            tip += "\nComponents: " + node.componentTooltip;
        }
        showTooltip(tip.c_str(), t.font_size);
    }

    if (showChips && itemVisible) {
        drawTrailingChips(chips, rowStartLocalX, rowAvailW, t);
    }

    if (open && hasChildren) {
        for (const auto& child : node.children) {
            drawMeshNode(
                child,
                entries.find(child)->second,
                entries,
                scene,
                selection,
                t,
                searchActive,
                revealRequested,
                error
            );
        }
        ImGui::TreePop();
    }

    ImGui::PopID();
}

void drawLightsGroup(const UIContext& context,
                     const UI::Authoring::ThemeTokens& t,
                     const std::string& searchFilter,
                     std::string& error) {
    struct LightRow {
        int index = -1;
        std::shared_ptr<Light> light;
        std::string displayName;
        std::string typeLabel;
    };

    std::vector<LightRow> matchingLights;
    matchingLights.reserve(context.scene.lights.size());

    for (size_t i = 0; i < context.scene.lights.size(); ++i) {
        const auto& light = context.scene.lights[i];
        if (!light) {
            continue;
        }
        const std::string typeStr = lightTypeLabel(light->type());
        const std::string name = !light->nodeName.empty()
            ? light->nodeName
            : (typeStr + " " + std::to_string(i + 1));

        if (!containsCaseInsensitive(name, searchFilter) &&
            !containsCaseInsensitive(typeStr, searchFilter)) {
            continue;
        }
        matchingLights.push_back({static_cast<int>(i), light, name, typeStr});
    }

    if (!searchFilter.empty() && !matchingLights.empty()) {
        ImGui::SetNextItemOpen(true, ImGuiCond_Always);
    }

    char groupLabel[64] = {};
    std::snprintf(
        groupLabel,
        sizeof(groupLabel),
        "Lights (%zu)###lights_group",
        matchingLights.size()
    );

    ImGui::PushStyleVar(
        ImGuiStyleVar_FramePadding,
        ImVec2(ImGui::GetStyle().FramePadding.x, t.font_size * 0.16f)
    );
    const bool groupOpen = ImGui::TreeNodeEx(
        groupLabel,
        ImGuiTreeNodeFlags_DefaultOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth |
        ImGuiTreeNodeFlags_OpenOnArrow |
        ImGuiTreeNodeFlags_FramePadding
    );
    ImGui::PopStyleVar();

    if (!groupOpen) {
        return;
    }

    if (context.scene.lights.empty()) {
        ImGui::TextColored(t.text_muted, "No lights in scene.");
        ImGui::TreePop();
        return;
    }

    if (matchingLights.empty()) {
        ImGui::TextColored(t.text_muted, "No lights match \"%s\".", searchFilter.c_str());
        ImGui::TreePop();
        return;
    }

    for (const auto& row : matchingLights) {
        ImGui::PushID(row.index);

        const bool selected = isLightSelected(context.selection, row.light, row.index);
        std::vector<ChipBadge> chips;
        chips.push_back({row.typeLabel, row.light->visible ? t.warning : t.text_muted});
        if (!row.light->visible) {
            chips.push_back({"Hidden", t.text_muted});
        }

        const float totalChipsW = calcChipsTotalWidth(chips, t);

        const float rowStartLocalX = ImGui::GetCursorPosX();
        const float rowAvailW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
        const bool showChips = rowAvailW > totalChipsW + ImGui::GetTreeNodeToLabelSpacing() + t.font_size * 3.5f;
        const float reservedRight = showChips ? (totalChipsW + t.font_size * 0.65f) : (t.font_size * 0.30f);
        const float maxLabelW = (std::max)(1.0f, rowAvailW - ImGui::GetTreeNodeToLabelSpacing() - reservedRight);
        const std::string displayName = truncateLabel(row.displayName, maxLabelW);
        const std::string treeLabel = displayName + "###light_node";

        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf |
                                   ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                   ImGuiTreeNodeFlags_SpanAvailWidth |
                                   ImGuiTreeNodeFlags_AllowOverlap |
                                   ImGuiTreeNodeFlags_FramePadding;
        if (selected) {
            flags |= ImGuiTreeNodeFlags_Selected;
        }

        if (!row.light->visible) {
            ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
        }
        ImGui::PushStyleVar(
            ImGuiStyleVar_FramePadding,
            ImVec2(ImGui::GetStyle().FramePadding.x, t.font_size * 0.16f)
        );
        ImGui::TreeNodeEx(treeLabel.c_str(), flags);
        ImGui::PopStyleVar();
        if (!row.light->visible) {
            ImGui::PopStyleColor();
        }

        const bool itemVisible = ImGui::IsItemVisible();

        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            const rtapi::Result result = rtapi::selectLight(row.index, ImGui::GetIO().KeyCtrl);
            error = result.ok ? std::string{} : result.error;
        }

        if (ImGui::BeginPopupContextItem()) {
            if (ImGui::MenuItem("Select")) {
                const rtapi::Result result = rtapi::selectLight(row.index, false);
                error = result.ok ? std::string{} : result.error;
            }
            if (ImGui::MenuItem(row.light->visible ? "Hide" : "Show")) {
                const rtapi::Result result = rtapi::setLightVisible(row.index, !row.light->visible);
                error = result.ok ? std::string{} : result.error;
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Delete")) {
                const rtapi::Result result = rtapi::deleteLight(row.index);
                error = result.ok ? std::string{} : result.error;
            }
            ImGui::EndPopup();
        }

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            std::string tip = row.displayName + " (" + row.typeLabel + ")";
            if (!row.light->visible) {
                tip += " [Hidden]";
            }
            showTooltip(tip.c_str(), t.font_size);
        }

        if (showChips && itemVisible) {
            drawTrailingChips(chips, rowStartLocalX, rowAvailW, t);
        }

        ImGui::PopID();
    }

    ImGui::TreePop();
}

} // namespace

void draw() {
    static std::string error;
    static std::string searchFilter;
    static int filterMode = static_cast<int>(FilterMode::All);

    const auto* context = rtapi::boundContext();
    if (!context) {
        return;
    }

    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();

    drawSearchAndFilterStrip(t, searchFilter, filterMode);
    auto& smartState = UI::OutlinerSmart::sharedState();
    UI::OutlinerSmart::drawSmartToolbar(*context, smartState);
    ImGui::Spacing();

    if (!error.empty()) {
        if (UI::Authoring::validationBanner(UI::Authoring::Severity::Error, error.c_str(), "Dismiss")) {
            error.clear();
        }
        ImGui::Spacing();
    }

    const bool showMeshes = (filterMode == static_cast<int>(FilterMode::All)) ||
                            (filterMode == static_cast<int>(FilterMode::Meshes));
    const bool showLights = (filterMode == static_cast<int>(FilterMode::All)) ||
                            (filterMode == static_cast<int>(FilterMode::Lights));
    const bool searchActive = !searchFilter.empty();

    MeshEntries entries;
    if (showMeshes) {
        std::unordered_set<std::string> linkedSplineHosts;
        for (const auto& object : context->scene.world.objects) {
            if (const auto spline = std::dynamic_pointer_cast<MeshEdit::SplineObject>(object)) {
                if (spline->skin_display.enabled && !spline->skin_display.host_name.empty()) {
                    linkedSplineHosts.insert(spline->skin_display.host_name);
                }
            }
        }

        for (const auto& object : context->scene.world.objects) {
            if (const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object)) {
                if (!mesh->nodeName.empty() &&
                    !linkedSplineHosts.count(mesh->nodeName) &&
                    !context->scene.isEditorPendingDeleteObjectName(mesh->nodeName)) {
                    const auto [entry, inserted] = entries.try_emplace(mesh->nodeName);
                    PrefabSource::mergeId(entry->second.prefabSourceId, *mesh, inserted);
                    if (inserted) {
                        entry->second.visible = mesh->visible;
                        entry->second.kind = UI::OutlinerSmart::classifyObject(
                            context->scene, mesh->nodeName, false);
                        entry->second.isRuntime =
                            (entry->second.kind == UI::OutlinerSmart::ObjectKind::RuntimeGenerated);
                        inspectEntityComponents(mesh->nodeName, entry->second);
                    }
                }
            } else if (const auto tri = std::dynamic_pointer_cast<Triangle>(object)) {
                const std::string& tname = tri->getNodeName();
                if (!tname.empty() &&
                    !linkedSplineHosts.count(tname) &&
                    !context->scene.isEditorPendingDeleteObjectName(tname)) {
                    const auto [entry, inserted] = entries.try_emplace(tname);
                    if (inserted) {
                        entry->second.visible = tri->visible;
                        entry->second.kind = UI::OutlinerSmart::classifyObject(
                            context->scene, tname, tri->hasSkinData());
                        entry->second.isRuntime =
                            (entry->second.kind == UI::OutlinerSmart::ObjectKind::RuntimeGenerated);
                        inspectEntityComponents(tname, entry->second);
                    } else if (tri->hasSkinData() &&
                               entry->second.kind == UI::OutlinerSmart::ObjectKind::Mesh) {
                        entry->second.kind = UI::OutlinerSmart::ObjectKind::Skinned;
                    }
                }
            } else if (const auto spline = std::dynamic_pointer_cast<MeshEdit::SplineObject>(object)) {
                if (!spline->nodeName.empty() &&
                    !context->scene.isEditorPendingDeleteObjectName(spline->nodeName)) {
                    const auto [entry, inserted] = entries.try_emplace(spline->nodeName);
                    if (inserted) {
                        entry->second.visible = spline->visible;
                        entry->second.kind = UI::OutlinerSmart::ObjectKind::Spline;
                        entry->second.isRuntime = false;
                        inspectEntityComponents(spline->nodeName, entry->second);
                    }
                }
            }
        }

        for (const auto& model : context->scene.importedModelContexts) {
            const auto& nodes = model.nodeHierarchy.nodes;
            for (const auto& node : nodes) {
                const auto entry = entries.find(node.uniqueName);
                if (entry == entries.end() || node.parent < 0 ||
                    static_cast<std::size_t>(node.parent) >= nodes.size()) {
                    continue;
                }
                const auto& parent = nodes[static_cast<std::size_t>(node.parent)].uniqueName;
                if (parent != node.uniqueName && entries.contains(parent)) {
                    entry->second.parent = parent;
                }
            }
        }

        resolveParents(entries);
        for (const auto& [name, entry] : entries) {
            if (entry.parent.empty()) {
                computeFilterVisibility(name, entries, searchFilter);
            }
        }
        for (auto& [name, entry] : entries) {
            if (entry.visibleInFilter &&
                !UI::OutlinerSmart::passesSmartFilter(
                    context->scene, name, entry.visible, entry.kind, smartState.filter_kind)) {
                entry.visibleInFilter = false;
            }
        }
    }

    if (ImGui::BeginChild("##outliner_tree_scroll", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None)) {
        ImGui::PushStyleVar(
            ImGuiStyleVar_FramePadding,
            ImVec2(ImGui::GetStyle().FramePadding.x, t.font_size * 0.16f)
        );
        const bool worldOpen = ImGui::TreeNodeEx(
            "World###world_root",
            ImGuiTreeNodeFlags_DefaultOpen |
            ImGuiTreeNodeFlags_SpanAvailWidth |
            ImGuiTreeNodeFlags_OpenOnArrow |
            ImGuiTreeNodeFlags_FramePadding
        );
        ImGui::PopStyleVar();

        if (worldOpen) {
            drawGameModeNode(t, error);
            if (filterMode == static_cast<int>(FilterMode::All)) {
                VfxActorUI::outliner(searchFilter);
            }

            if (showMeshes) {
                int visibleRootMeshes = 0;
                std::vector<std::string> runtimeRoots;
                for (const auto& [name, entry] : entries) {
                    if (entry.parent.empty() && entry.visibleInFilter) {
                        if (entry.isRuntime) {
                            runtimeRoots.push_back(name);
                            continue;
                        }
                        ++visibleRootMeshes;
                        drawMeshNode(
                            name,
                            entry,
                            entries,
                            context->scene,
                            context->selection,
                            t,
                            searchActive,
                            smartState.reveal_requested,
                            error
                        );
                    }
                }
                if (!runtimeRoots.empty()) {
                    if (smartState.filter_kind == UI::OutlinerSmart::FilterKind::Runtime) {
                        ImGui::SetNextItemOpen(true, ImGuiCond_Always);
                    }
                    UI::OutlinerSmart::drawObjectKindIcon(
                        UI::OutlinerSmart::ObjectKind::RuntimeGenerated, 13.0f);
                    ImGui::SameLine(0.0f, 3.0f);
                    const std::string rtLabel = "Runtime / Generated (" +
                        std::to_string(runtimeRoots.size()) + ")###outliner_runtime_bucket";
                    if (ImGui::TreeNodeEx(rtLabel.c_str(),
                                          ImGuiTreeNodeFlags_SpanAvailWidth |
                                          ImGuiTreeNodeFlags_OpenOnArrow)) {
                        for (const auto& rtName : runtimeRoots) {
                            drawMeshNode(
                                rtName,
                                entries.find(rtName)->second,
                                entries,
                                context->scene,
                                context->selection,
                                t,
                                searchActive,
                                smartState.reveal_requested,
                                error
                            );
                        }
                        ImGui::TreePop();
                    }
                }
                if (entries.empty()) {
                    ImGui::TextColored(t.text_muted, "No mesh entities.");
                } else if (visibleRootMeshes == 0 && runtimeRoots.empty()) {
                    ImGui::TextColored(
                        t.text_muted,
                        "No meshes match \"%s\".",
                        searchFilter.c_str()
                    );
                }
            }

            if (showLights) {
                drawLightsGroup(*context, t, searchFilter, error);
            }

            ImGui::TreePop();
        }
    }
    ImGui::EndChild();
    smartState.reveal_requested = false;
    if (context) {
        UI::ObjectRenamePopup::handleHotkey(*context);
        UI::ObjectRenamePopup::draw(*context);
    }
}

} // namespace OutlinerPanel
