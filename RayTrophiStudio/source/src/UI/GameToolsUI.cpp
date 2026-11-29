#include "UI/GameToolsUI.h"

#include "Api/RtApi.h"
#include "Api/RtApiGame.h"
#include "UI/AiActionCardUI.h"
#include "UI/EntityInspectorPanel.h"
#include "UI/HudCanvasEditorUI.h"
#include "UI/IntentPaletteUI.h"
#include "UI/LiveSimDebuggerUI.h"
#include "UI/LogicNodeGraphUI.h"
#include "UI/OutlinerPanel.h"
#include "UI/PlaytestDebugOverlay.h"
#include "imgui.h"

namespace GameToolsUI {
namespace {
bool showHud = false;
bool showDebugger = false;
bool showRules = false;
bool showOutliner = false;
bool showInspector = false;
bool showAiTurn = false;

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
        ImGui::MenuItem("HUD Canvas", nullptr, &showHud);
        ImGui::MenuItem("Live Game Debugger", nullptr, &showDebugger);
        ImGui::MenuItem("Gameplay Rules", nullptr, &showRules);
        ImGui::MenuItem("Game Outliner", nullptr, &showOutliner);
        ImGui::MenuItem("Entity Components", nullptr, &showInspector);
        ImGui::MenuItem("AI Action Card", nullptr, &showAiTurn);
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
                item("Rigid-body bounds", "colliders");
                item("Trigger volumes", "triggers");
                item("Simulation grid domains", "domains");
            }
            ImGui::EndMenu();
        }
        ImGui::EndMenu();
    }
}

void drawViewportDebug(const UIContext& context) {
    const auto settings = rtapi::gameDebugOverlaySettings();
    PlaytestDebugOverlay::draw(context, settings.colliders, settings.triggers, settings.domains);
}

void draw(unsigned int bottomDockId) {
    IntentPaletteUI::draw();
    drawPanel("HUD Canvas", showHud, bottomDockId, HudCanvasEditorUI::draw);
    drawPanel("Live Game Debugger", showDebugger, bottomDockId, LiveSimDebuggerUI::draw);
    drawPanel("Gameplay Rules", showRules, bottomDockId, LogicNodeGraphUI::draw);
    drawPanel("Game Outliner", showOutliner, bottomDockId, OutlinerPanel::draw);
    drawPanel("Entity Components", showInspector, bottomDockId, EntityInspectorPanel::draw);
    drawPanel("AI Action Card", showAiTurn, bottomDockId, AiActionCardUI::draw);
}
}
