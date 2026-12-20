#include "UI/GameToolsUI.h"
#include "VfxLibraryUI.h"
#include "VfxActorUI.h"
#include "../Game/VfxActors.h"
#include "../Game/VfxActorPlayback.h"
#include "SceneSelection.h"
#include "ImGuizmo.h"
#include "Matrix4x4.h"
#include <string_view>
#include <map>
#include "Api/RtApiCore.h"
#include "Api/RtApiGameEffects.h"
#include "Game/GameEffects.h"
#include "Game/TransientVfx.h"
#include "UIContext.h"
#include "scene_data.h"
#include "Camera.h"
#include "Game/GameRuntime.h"
#include "Game/HudCanvas.h"

#include "Api/RtApiResult.h"
#include "Api/RtApiGame.h"
#include "UI/AiActionCardUI.h"
#include "UI/EntityInspectorPanel.h"
#include "UI/GameDebugOverlay.h"
#include "UI/GameDebugUI.h"
#include "UI/HudCanvasEditorUI.h"
#include "UI/InputMapPanel.h"
#include "UI/IntentPaletteUI.h"
#include "UI/LiveSimDebuggerUI.h"
#include "UI/LinkedPrefabPanel.h"
#include "UI/LogicNodeGraphUI.h"
#include "UI/MapNpcAuthoringPanel.h"
#include "UI/OutlinerPanel.h"
#include "UI/PlaytestDebugOverlay.h"
#include "UI/PrefabBlueprintPanel.h"
#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>

#include "VfxCardAtlas.inl"
#include "VfxLibraryCards.inl"
#include "QuickPanel.h"
#include "VfxTimeline.h"
#include "VfxTimeline.inl"
#include "VfxActorUI.inl"

namespace GameToolsUI {
namespace {
bool showLibrary = false;
bool showVfxEditor = false;
bool showHud = false;
bool showDebugger = false;
bool showGameDebug = false;
bool showRules = false;
bool showOutliner = false;
bool showInspector = false;
bool showAiTurn = false;
bool showPrefabs = false;
bool showLinkedPrefabs = false;
bool showMapAi = false;
bool showInputMap = false;
bool workspace_active = false;
bool context_action_card = false;
bool reset_workspace_layout = false;
enum class EditorTab {
    None, Hud, Rules, Debugger, GameDebug, Prefabs, LinkedPrefabs, MapAi, InputMap,
    Library, Composer, Inspector
};
EditorTab requested_tab = EditorTab::None;

void drawContextTools() {
    if (ImGui::BeginTabBar("GameInspectorTabs")) {
        const ImGuiTabItemFlags compFlags =
            !context_action_card && requested_tab == EditorTab::Inspector
                ? ImGuiTabItemFlags_SetSelected
                : ImGuiTabItemFlags_None;
        const ImGuiTabItemFlags aiFlags =
            context_action_card && requested_tab == EditorTab::Inspector
                ? ImGuiTabItemFlags_SetSelected
                : ImGuiTabItemFlags_None;
        if (ImGui::BeginTabItem("Components", nullptr, compFlags)) {
            context_action_card = false;
            EntityInspectorPanel::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("AI Action Card", nullptr, aiFlags)) {
            context_action_card = true;
            AiActionCardUI::draw();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

const ImGuiDockNode *findBottomLeaf(const ImGuiDockNode *node, float central_bottom) {
    if (!node) {
        return nullptr;
    }
    if (node->IsLeafNode()) {
        return !node->IsCentralNode() && node->Pos.y >= central_bottom - 4.0f &&
            node->Size.x > 0.0f && node->Size.y > 0.0f ? node : nullptr;
    }
    const auto *left = findBottomLeaf(node->ChildNodes[0], central_bottom);
    const auto *right = findBottomLeaf(node->ChildNodes[1], central_bottom);
    return left && (!right || left->Size.x >= right->Size.x) ? left : right;
}

void keepFloatingPanelVisible(const ImGuiViewport &viewport) {
    if (ImGui::IsWindowDocked()) {
        return;
    }
    const ImVec2 size = ImGui::GetWindowSize();
    const ImVec2 fitted((std::min)(size.x, viewport.WorkSize.x),
                        (std::min)(size.y, viewport.WorkSize.y));
    if (size.x != fitted.x || size.y != fitted.y) {
        ImGui::SetWindowSize(fitted);
    }
    const ImVec2 pos = ImGui::GetWindowPos();
    const ImVec2 max(viewport.WorkPos.x + viewport.WorkSize.x - fitted.x,
                     viewport.WorkPos.y + viewport.WorkSize.y - fitted.y);
    const ImVec2 visible(std::clamp(pos.x, viewport.WorkPos.x, max.x),
                         std::clamp(pos.y, viewport.WorkPos.y, max.y));
    if (pos.x != visible.x || pos.y != visible.y) {
        ImGui::SetWindowPos(visible);
    }
}

void drawGameWorkspace(ImGuiID bottomDockId, ImGuiID rightDockId, ImGuiID dockspaceId) {
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const auto *central = dockspaceId ? ImGui::DockBuilderGetCentralNode(dockspaceId) : nullptr;
    const float unit = ImGui::GetFontSize();
    const ImVec2 central_pos = central ? central->Pos : viewport->WorkPos;
    const ImVec2 central_size = central ? central->Size : viewport->WorkSize;
    const float central_bottom = central_pos.y + central_size.y;
    const auto *bottom = central ? findBottomLeaf(ImGui::DockBuilderGetNode(bottomDockId),
                                                   central_bottom) : nullptr;
    if (central && !bottom) {
        bottom = findBottomLeaf(ImGui::DockBuilderGetNode(dockspaceId), central_bottom);
    }
    const ImGuiID editor_dock_id = bottom ? bottom->ID : bottomDockId;
    const ImGuiID inspector_dock_id =
        (rightDockId && ImGui::DockBuilderGetNode(rightDockId)) ? rightDockId : 0;
    const bool wide = central_size.x >= 52.0f * unit && central_size.y >= 14.0f * unit;
    const ImGuiCond placement = reset_workspace_layout ? ImGuiCond_Always
                                                      : ImGuiCond_FirstUseEver;
    if (editor_dock_id) {
        ImGui::SetNextWindowDockID(editor_dock_id, placement);
    } else {
        ImGui::SetNextWindowPos(
            {viewport->WorkPos.x + viewport->WorkSize.x * 0.2f,
             viewport->WorkPos.y + viewport->WorkSize.y * 0.61f}, placement);
        ImGui::SetNextWindowSize({viewport->WorkSize.x * 0.7f, viewport->WorkSize.y * 0.33f},
                                 placement);
    }
    if (VfxLibraryUI::requestComposer || !VfxLibraryUI::pending.name.empty()) {
        requested_tab = EditorTab::Composer;
        ImGui::SetNextWindowCollapsed(false);
    }
    if (!workspace_active || requested_tab != EditorTab::None) {
        ImGui::SetNextWindowFocus();
    }
    const bool editor_visible = ImGui::Begin("Game Editors");
    keepFloatingPanelVisible(*viewport);
    if (editor_visible && ImGui::BeginTabBar("GameEditorTabs",
            ImGuiTabBarFlags_FittingPolicyScroll | ImGuiTabBarFlags_TabListPopupButton)) {
        const auto request = [](EditorTab tab) -> ImGuiTabItemFlags {
            return requested_tab == tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
        };
        if (ImGui::BeginTabItem("HUD Canvas", nullptr, request(EditorTab::Hud))) {
            HudCanvasEditorUI::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Gameplay Rules", nullptr, request(EditorTab::Rules))) {
            LogicNodeGraphUI::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("VFX Library", nullptr, request(EditorTab::Library))) {
            VfxLibraryUI::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("VFX Composer", nullptr, request(EditorTab::Composer))) {
            GameDesignUI::drawVfxInspector();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Input Map", nullptr, request(EditorTab::InputMap))) {
            InputMapPanel::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Live Debugger", nullptr, request(EditorTab::Debugger))) {
            LiveSimDebuggerUI::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Game Debug", nullptr, request(EditorTab::GameDebug))) {
            GameDebugUI::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Prefabs & Blueprints", nullptr, request(EditorTab::Prefabs))) {
            PrefabBlueprintPanel::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Linked Prefabs", nullptr, request(EditorTab::LinkedPrefabs))) {
            LinkedPrefabPanel::draw();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Map & NPC AI", nullptr, request(EditorTab::MapAi))) {
            MapNpcAuthoringPanel::draw();
            ImGui::EndTabItem();
        }
        const auto inspector = request(EditorTab::Inspector);
        if (!wide && ImGui::BeginTabItem("Inspector", nullptr, inspector)) {
            drawContextTools();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
    if (wide) {
        if (inspector_dock_id) {
            ImGui::SetNextWindowDockID(inspector_dock_id, placement);
        } else {
            const float width = std::clamp(central_size.x * 0.23f, 16.0f * unit, 24.0f * unit);
            if (reset_workspace_layout) {
                ImGui::SetNextWindowDockID(0, ImGuiCond_Always);
            }
            ImGui::SetNextWindowPos({central_pos.x + central_size.x - width, central_pos.y},
                                     placement);
            const float height = editor_dock_id ? central_size.y : central_size.y * 0.58f;
            ImGui::SetNextWindowSize({width, height}, placement);
        }
        if (requested_tab == EditorTab::Inspector) {
            ImGui::SetNextWindowFocus();
        }
        const bool inspector_visible = ImGui::Begin("Game Inspector");
        keepFloatingPanelVisible(*viewport);
        if (inspector_visible) {
            drawContextTools();
        }
        ImGui::End();
    }
    reset_workspace_layout = false;
    requested_tab = EditorTab::None;
}

void drawPanel(const char* title, bool& open, ImGuiID bottomDockId, void (*contents)()) {
    if (!open) {
        return;
    }
    if (bottomDockId != 0) {
        ImGui::SetNextWindowDockID(bottomDockId, ImGuiCond_FirstUseEver);
    }
    ImGui::SetNextWindowSize(ImVec2(640, 360), ImGuiCond_FirstUseEver);
    if (ImGui::Begin(title, &open)) {
        contents();
    }
    ImGui::End();
}
}

void drawViewMenu() {
    if (ImGui::BeginMenu("Game Tools")) {
        if (ImGui::MenuItem("VFX Composer")) {
            if (workspace_active) {
                requested_tab = EditorTab::Composer;
            } else {
                showVfxEditor = !showVfxEditor;
            }
        }
        if (workspace_active) {
            if (ImGui::MenuItem("VFX Library")) {
                requested_tab = EditorTab::Library;
            }
            if (ImGui::MenuItem("HUD Canvas")) requested_tab = EditorTab::Hud;
            if (ImGui::MenuItem("Live Game Debugger")) requested_tab = EditorTab::Debugger;
            if (ImGui::MenuItem("Game Debug")) requested_tab = EditorTab::GameDebug;
            if (ImGui::MenuItem("Gameplay Rules")) requested_tab = EditorTab::Rules;
            if (ImGui::MenuItem("Input Map")) requested_tab = EditorTab::InputMap;
            if (ImGui::MenuItem("Prefabs & Blueprints")) requested_tab = EditorTab::Prefabs;
            if (ImGui::MenuItem("Linked Prefabs")) requested_tab = EditorTab::LinkedPrefabs;
            if (ImGui::MenuItem("Map & NPC AI")) requested_tab = EditorTab::MapAi;
            if (ImGui::MenuItem("Entity Components")) {
                context_action_card = false;
                requested_tab = EditorTab::Inspector;
            }
            if (ImGui::MenuItem("AI Action Card")) {
                context_action_card = true;
                requested_tab = EditorTab::Inspector;
            }
            if (ImGui::MenuItem("Reset Game Layout")) {
                reset_workspace_layout = true;
            }
        } else {
            ImGui::MenuItem("VFX Library", nullptr, &showLibrary);
            ImGui::MenuItem("HUD Canvas", nullptr, &showHud);
            ImGui::MenuItem("Live Game Debugger", nullptr, &showDebugger);
            ImGui::MenuItem("Game Debug", nullptr, &showGameDebug);
            ImGui::MenuItem("Gameplay Rules", nullptr, &showRules);
            ImGui::MenuItem("Input Map", nullptr, &showInputMap);
            ImGui::MenuItem("Prefabs & Blueprints", nullptr, &showPrefabs);
            ImGui::MenuItem("Linked Prefabs", nullptr, &showLinkedPrefabs);
            ImGui::MenuItem("Map & NPC AI", nullptr, &showMapAi);
            ImGui::MenuItem("Entity Components", nullptr, &showInspector);
            ImGui::MenuItem("AI Action Card", nullptr, &showAiTurn);
        }
        ImGui::MenuItem("Game Outliner", nullptr, &showOutliner);
        if (ImGui::BeginMenu("Viewport Debug")) {
            nlohmann::json settings;
            if (rtapi::gameDebugOverlay(nlohmann::json::object(), settings).ok) {
                const auto item = [&](const char* label, const char* key) {
                    bool enabled = settings.at(key).get<bool>();
                    if (ImGui::MenuItem(label, nullptr, &enabled)) {
                        nlohmann::json updated;
                        rtapi::gameDebugOverlay({{key, enabled}}, updated);
                    }
                };
                item("Jolt collision shapes", "colliders");
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip(
                        "Live collider wireframes. Faint boxes show pending bodies.\n"
                        "Dense shapes may show only part of the wireframe.");
                }
                item("Trigger volumes", "triggers");
                item("Nav / Paths", "paths");
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Mover waypoints and the current direction of travel.");
                }
                item("Simulation grid domains", "domains");
            }
            ImGui::EndMenu();
        }
        ImGui::EndMenu();
    }
}

void drawGameplayAuthoringLinks() {
    ImGui::SeparatorText("Gameplay Authoring");

    const auto launch = [](const char *label, EditorTab tab, bool &panel) {
        if (!ImGui::Button(label, ImVec2(-1.0f, 0.0f))) {
            return;
        }
        if (workspace_active) {
            if (tab == EditorTab::Inspector) {
                context_action_card = false;
            }
            requested_tab = tab;
        } else {
            panel = true;
        }
    };

    launch("HUD Canvas", EditorTab::Hud, showHud);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Author HUD widgets, bindings, safe-area layout, and crosshair.");
    }
    launch("Gameplay Rules", EditorTab::Rules, showRules);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Author event-driven gameplay rules and actions.");
    }
    launch("VFX Library", EditorTab::Library, showLibrary);
    launch("Entity Components", EditorTab::Inspector, showInspector);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Author health, interaction, trigger, mover, and NPC components.");
    }
}

void drawViewportDebug(const UIContext& context) {
    const auto settings = rtapi::gameDebugOverlaySettings();
    PlaytestDebugOverlay::draw(context, settings.colliders, settings.triggers, settings.domains,
                               settings.paths);
    GameDebugOverlay::draw(context);
}

void drawPlaytestHud(unsigned int dockspaceId, float left, float top, float bottom) {
    if (!Game::playtestActive()) {
        return;
    }
    const auto *central = dockspaceId ? ImGui::DockBuilderGetCentralNode(dockspaceId) : nullptr;
    if (central) {
        Game::hudCanvas().draw(central->Pos, central->Size);
        return;
    }
    const ImVec2 display = ImGui::GetIO().DisplaySize;
    Game::hudCanvas().draw({left, top}, {display.x - left, bottom - top});
}

void draw(unsigned int bottomDockId, unsigned int rightDockId,
          unsigned int dockspaceId, bool gameWorkspace) {
    IntentPaletteUI::draw();
    if (auto* context = rtapi::boundContext()) {
        VfxActorUI::sync(*context);
    }
    if (gameWorkspace) {
        drawGameWorkspace(bottomDockId, rightDockId, dockspaceId);
    } else {
        if (requested_tab == EditorTab::Library) {
            showLibrary = true;
            ImGui::SetNextWindowFocus();
            requested_tab = EditorTab::None;
        }
        drawPanel("VFX Library", showLibrary, bottomDockId, VfxLibraryUI::draw);
        if (VfxLibraryUI::requestComposer || !VfxLibraryUI::pending.name.empty()) {
            showVfxEditor = true;
            ImGui::SetNextWindowCollapsed(false);
            ImGui::SetNextWindowFocus();
        }
        drawPanel("VFX Composer", showVfxEditor, bottomDockId, GameDesignUI::drawVfxInspector);
        drawPanel("HUD Canvas", showHud, bottomDockId, HudCanvasEditorUI::draw);
        drawPanel("Live Game Debugger", showDebugger, bottomDockId, LiveSimDebuggerUI::draw);
        drawPanel("Game Debug", showGameDebug, bottomDockId, GameDebugUI::draw);
        drawPanel("Gameplay Rules", showRules, bottomDockId, LogicNodeGraphUI::draw);
        drawPanel("Input Map", showInputMap, bottomDockId, InputMapPanel::draw);
        drawPanel("Prefabs & Blueprints", showPrefabs, bottomDockId, PrefabBlueprintPanel::draw);
        drawPanel("Linked Prefabs", showLinkedPrefabs, bottomDockId, LinkedPrefabPanel::draw);
        drawPanel("Map & NPC AI", showMapAi, bottomDockId, MapNpcAuthoringPanel::draw);
        drawPanel("Entity Components", showInspector, rightDockId ? rightDockId : bottomDockId,
                  EntityInspectorPanel::draw);
        drawPanel("AI Action Card", showAiTurn, rightDockId ? rightDockId : bottomDockId,
                  AiActionCardUI::draw);
    }
    drawPanel("Game Outliner", showOutliner, bottomDockId, OutlinerPanel::draw);
    VfxActorUI::drawQuickPanel(dockspaceId, rightDockId);
    VfxTimeline::endFrame();
    workspace_active = gameWorkspace;
}
}


void VfxLibraryUI::browse() {
    GameToolsUI::requested_tab = GameToolsUI::EditorTab::Library;
}
