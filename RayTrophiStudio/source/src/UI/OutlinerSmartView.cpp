#include "UI/OutlinerSmartView.h"

#include "Api/RtApiResult.h"
#include "Core/SceneOutlinerState.h"
#include "RiverSpline.h"
#include "TerrainManager.h"
#include "TriangleMesh.h"
#include "UIContext.h"
#include "WaterSystem.h"
#include "scene_data.h"
#include "ui_modern.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace UI {
namespace OutlinerSmart {

ViewState &sharedState() {
    static ViewState state;
    return state;
}

bool isRuntimeGeneratedObject(const SceneData &scene, const std::string &name) {
    if (name.rfind("__", 0) == 0) {
        return true;
    }
    for (const auto &obj : scene.world.objects) {
        if (const auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName == name && tm->transient) {
                return true;
            }
        }
    }
    return false;
}

ObjectKind classifyObject(const SceneData &scene, const std::string &name, bool has_skin) {
    if (isRuntimeGeneratedObject(scene, name)) {
        return ObjectKind::RuntimeGenerated;
    }
    for (const auto &t : TerrainManager::getInstance().getTerrains()) {
        if (t.name == name) {
            return ObjectKind::Terrain;
        }
    }
    for (const auto &w : WaterManager::getInstance().getWaterSurfaces()) {
        if (w.name == name) {
            return ObjectKind::Water;
        }
    }
    for (const auto &r : RiverManager::getInstance().getRivers()) {
        if (r.name == name) {
            return ObjectKind::River;
        }
    }
    if (has_skin) {
        return ObjectKind::Skinned;
    }
    return ObjectKind::Mesh;
}

std::string importGroupPrefixFor(const SceneData &scene, const std::string &name) {
    for (const auto &mctx : scene.importedModelContexts) {
        if (!mctx.importName.empty()) {
            const std::string pfx = mctx.importName + "_";
            if (name.rfind(pfx, 0) == 0) {
                return mctx.importName;
            }
        }
    }
    return {};
}

void drawMiniIcon(ImDrawList *dl, MiniIcon icon, ImVec2 pos, float size, ImU32 color) {
    if (!dl) {
        return;
    }
    const float cx = pos.x + size * 0.5f;
    const float cy = pos.y + size * 0.5f;
    const float r = size * 0.36f;
    const float thick = std::max(1.25f, size * 0.11f);

    switch (icon) {
    case MiniIcon::EyeOpen: {
        // Almond eye contour + pupil
        const ImVec2 left(cx - r * 1.15f, cy);
        const ImVec2 right(cx + r * 1.15f, cy);
        const ImVec2 top_c(cx, cy - r * 0.95f);
        const ImVec2 bot_c(cx, cy + r * 0.95f);
        dl->AddBezierQuadratic(left, top_c, right, color, thick, 8);
        dl->AddBezierQuadratic(left, bot_c, right, color, thick, 8);
        dl->AddCircleFilled(ImVec2(cx, cy), r * 0.38f, color, 10);
        break;
    }
    case MiniIcon::EyeClosed: {
        const ImVec2 left(cx - r * 1.10f, cy);
        const ImVec2 right(cx + r * 1.10f, cy);
        const ImVec2 bot_c(cx, cy + r * 0.70f);
        dl->AddBezierQuadratic(left, bot_c, right, color, thick, 8);
        dl->AddLine(ImVec2(cx - r * 0.85f, cy + r * 0.75f),
                    ImVec2(cx + r * 0.85f, cy - r * 0.75f), color, thick);
        break;
    }
    case MiniIcon::LockClosed: {
        const ImVec2 body_min(cx - r * 0.78f, cy - r * 0.05f);
        const ImVec2 body_max(cx + r * 0.78f, cy + r * 0.95f);
        dl->AddRectFilled(body_min, body_max, color, 2.0f);
        dl->PathArcTo(ImVec2(cx, cy - r * 0.10f), r * 0.48f, 3.14159f, 6.28318f, 10);
        dl->PathStroke(color, 0, thick);
        break;
    }
    case MiniIcon::LockOpen: {
        const ImVec2 body_min(cx - r * 0.78f, cy - r * 0.05f);
        const ImVec2 body_max(cx + r * 0.78f, cy + r * 0.95f);
        dl->AddRect(body_min, body_max, color, 2.0f, 0, thick);
        dl->PathArcTo(ImVec2(cx - r * 0.15f, cy - r * 0.25f), r * 0.45f, 3.30f, 5.65f, 10);
        dl->PathStroke(color, 0, thick);
        break;
    }
    case MiniIcon::Solo: {
        // Target ring + bright center dot
        dl->AddCircle(ImVec2(cx, cy), r * 0.90f, color, 12, thick);
        dl->AddCircleFilled(ImVec2(cx, cy), r * 0.38f, color, 10);
        break;
    }
    case MiniIcon::Spline: {
        dl->AddBezierCubic(ImVec2(cx - r, cy + r * 0.8f), ImVec2(cx - r * 0.2f, cy - r * 1.1f),
                           ImVec2(cx + r * 0.2f, cy + r * 1.1f), ImVec2(cx + r, cy - r * 0.8f),
                           color, thick, 12);
        dl->AddCircleFilled(ImVec2(cx - r, cy + r * 0.8f), r * 0.26f, color, 6);
        dl->AddCircleFilled(ImVec2(cx + r, cy - r * 0.8f), r * 0.26f, color, 6);
        break;
    }
    case MiniIcon::Runtime: {
        // 4-point spark
        dl->AddLine(ImVec2(cx, cy - r), ImVec2(cx, cy + r), color, thick);
        dl->AddLine(ImVec2(cx - r, cy), ImVec2(cx + r, cy), color, thick);
        dl->AddLine(ImVec2(cx - r * 0.6f, cy - r * 0.6f), ImVec2(cx + r * 0.6f, cy + r * 0.6f),
                    color, thick * 0.85f);
        dl->AddLine(ImVec2(cx + r * 0.6f, cy - r * 0.6f), ImVec2(cx - r * 0.6f, cy + r * 0.6f),
                    color, thick * 0.85f);
        break;
    }
    case MiniIcon::ImportFolder: {
        UIWidgets::DrawIcon(UIWidgets::IconType::Assets, pos, size, color, thick);
        break;
    }
    }
}

bool miniIconButton(const char *id, MiniIcon icon, bool active, ImVec4 active_color,
                    ImVec4 idle_color, const char *tooltip) {
    const float btn_size = 18.0f;
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(1.0f, 1.0f, 1.0f, 0.12f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(1.0f, 1.0f, 1.0f, 0.20f));
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(btn_size, btn_size));
    const ImVec2 pmin = ImGui::GetItemRectMin();
    const ImVec2 pmax = ImGui::GetItemRectMax();
    const bool hovered = ImGui::IsItemHovered();
    ImGui::PopStyleColor(3);

    ImDrawList *dl = ImGui::GetWindowDrawList();
    if (hovered) {
        dl->AddRectFilled(pmin, pmax, IM_COL32(255, 255, 255, 26), 3.0f);
    }
    const ImVec4 col = active ? active_color : (hovered ? ImVec4(0.92f, 0.94f, 0.98f, 0.95f) : idle_color);
    drawMiniIcon(dl, icon, ImVec2(pmin.x + 2.0f, pmin.y + 2.0f), btn_size - 4.0f,
                 ImGui::ColorConvertFloat4ToU32(col));
    if (hovered && tooltip && tooltip[0]) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

void drawObjectKindIcon(ObjectKind kind, float size) {
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    ImDrawList *dl = ImGui::GetWindowDrawList();
    switch (kind) {
    case ObjectKind::Terrain:
        UIWidgets::DrawIcon(UIWidgets::IconType::Terrain, pos, size, IM_COL32(130, 215, 130, 255));
        break;
    case ObjectKind::Water:
    case ObjectKind::River:
        UIWidgets::DrawIcon(UIWidgets::IconType::Water, pos, size, IM_COL32(95, 200, 245, 255));
        break;
    case ObjectKind::Skinned:
        UIWidgets::DrawIcon(UIWidgets::IconType::Bone, pos, size, IM_COL32(220, 150, 245, 255));
        break;
    case ObjectKind::Spline:
        drawMiniIcon(dl, MiniIcon::Spline, pos, size, IM_COL32(245, 195, 95, 255));
        break;
    case ObjectKind::RuntimeGenerated:
        drawMiniIcon(dl, MiniIcon::Runtime, pos, size, IM_COL32(145, 170, 205, 215));
        break;
    case ObjectKind::Mesh:
    default:
        UIWidgets::DrawIcon(UIWidgets::IconType::Mesh, pos, size, IM_COL32(175, 205, 235, 255));
        break;
    }
    ImGui::Dummy(ImVec2(size + 3.0f, size));
}

void drawSmartToolbar(const UIContext &ctx, ViewState &state) {
    const auto chipButton = [&](const char *label, FilterKind kind) {
        const bool active = (state.filter_kind == kind);
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.48f, 0.72f, 0.90f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.56f, 0.82f, 0.95f));
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.20f, 0.24f, 0.70f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.28f, 0.33f, 0.85f));
        }
        if (ImGui::SmallButton(label)) {
            state.filter_kind = kind;
        }
        ImGui::PopStyleColor(2);
    };

    chipButton("All##flt", FilterKind::All);
    ImGui::SameLine(0.0f, 3.0f);
    chipButton("Mesh##flt", FilterKind::Mesh);
    ImGui::SameLine(0.0f, 3.0f);
    chipButton("Hidden##flt", FilterKind::Hidden);
    ImGui::SameLine(0.0f, 3.0f);
    chipButton("Locked##flt", FilterKind::Locked);
    ImGui::SameLine(0.0f, 3.0f);
    chipButton("Runtime##flt", FilterKind::Runtime);

    ImGui::Checkbox("Group Imports", &state.group_by_import);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Group imported model parts under collapsible model folders.");
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Reveal##OutlinerReveal")) {
        state.reveal_requested = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Scroll to the currently selected object in the hierarchy.");
    }

    if (Core::isSoloActive(ctx.scene)) {
        const std::string target = Core::soloTarget(ctx.scene);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.45f, 0.12f, 0.90f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.88f, 0.54f, 0.16f, 1.0f));
        const std::string label = "Solo: " + target + "  [Exit Solo]##ExitSoloBar";
        if (ImGui::Button(label.c_str(), ImVec2(-1.0f, 0.0f))) {
            rtapi::clearSolo();
        }
        ImGui::PopStyleColor(2);
    }
}

bool passesSmartFilter(const SceneData &scene, const std::string &name, bool visible,
                       ObjectKind kind, FilterKind filter) {
    switch (filter) {
    case FilterKind::Mesh:
        return kind != ObjectKind::RuntimeGenerated;
    case FilterKind::Hidden:
        return !visible;
    case FilterKind::Locked:
        return Core::isObjectLocked(scene, name);
    case FilterKind::Runtime:
        return kind == ObjectKind::RuntimeGenerated;
    case FilterKind::All:
    default:
        return true;
    }
}

void partitionObjects(const SceneData &scene, const std::vector<std::size_t> &visible_indices,
                      const std::vector<std::string> &names_by_index, bool group_by_import,
                      std::vector<ImportCluster> &out_clusters,
                      std::vector<std::size_t> &out_standalone,
                      std::vector<std::size_t> &out_runtime) {
    out_clusters.clear();
    out_standalone.clear();
    out_runtime.clear();

    std::map<std::string, std::vector<std::size_t>> grouped;
    std::vector<std::size_t> non_runtime;
    for (std::size_t idx : visible_indices) {
        if (idx >= names_by_index.size()) {
            continue;
        }
        const std::string &name = names_by_index[idx];
        if (isRuntimeGeneratedObject(scene, name)) {
            out_runtime.push_back(idx);
            continue;
        }
        if (group_by_import) {
            const std::string prefix = importGroupPrefixFor(scene, name);
            if (!prefix.empty()) {
                grouped[prefix].push_back(idx);
                continue;
            }
        }
        non_runtime.push_back(idx);
    }

    for (auto &kv : grouped) {
        if (kv.second.size() >= 2) {
            out_clusters.push_back({kv.first, std::move(kv.second)});
        } else {
            for (std::size_t idx : kv.second) {
                non_runtime.push_back(idx);
            }
        }
    }
    out_standalone = std::move(non_runtime);
}

} // namespace OutlinerSmart
} // namespace UI
