#include <sstream>
#include "UI/LensWeatherUI.h"
// ═══════════════════════════════════════════════════════════════════════════════
// SCENE UI - HIERARCHY PANEL
// ═══════════════════════════════════════════════════════════════════════════════
// This file handles the Scene Hierarchy tree view (Outliner).
// ═══════════════════════════════════════════════════════════════════════════════

#include "scene_ui.h"
#include "UI/AudioUI.h"
#include "UI/RigViewUI.h"
#include "UI/CharacterLifecycleUI.h"
#include "UI/ObjectRenamePopup.h"
#include "UI/OutlinerSmartView.h"
#include "Core/SceneOutlinerState.h"
#include "Api/RtApiRayVisibility.h"
#include "renderer.h"
#include "OptixWrapper.h"
#include "ColorProcessingParams.h"
#include "PostProcess/PostService.h"   // pozlama MODUNUN sahibi (rtpost)
#include "SceneSelection.h"
#include "CameraPresets.h"
#include "imgui.h"
#include "scene_data.h"
#include "Triangle.h"
#include "PointLight.h"
#include "UI/LightInfluenceUI.h"
#include "DirectionalLight.h"
#include "SpotLight.h"
#include "AreaLight.h"
#include "Volumetric.h"
#include "VDBVolume.h"

#include <unordered_set>
#include "TerrainManager.h"
#include "ProjectManager.h"
#include "Camera.h"
#include "Api/RtApiCamera.h"
#include "Api/RtApiScene.h"
#include "scene_ui_animgraph.hpp"
#include "Backend/IViewportBackend.h"
#include "UI/HierarchyLiveObjectView.h"
#include "MeshEdit/SplineObject.h"

extern bool g_hasOptix;
extern bool g_hasCUDA;
extern std::unique_ptr<Backend::IBackend> g_backend;
extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;

namespace {
// The eye toggle is a thin caller: rtapi::setObjectVisible owns the semantics
// (every entry + parentMesh, both backends, pending-delete stays hidden, mark
// modified, reset accumulation), so a script and the panel cannot diverge.
// A refusal here is a stale group member or a pending-delete object; the eye
// simply does not change, as before.
void setHierarchyObjectVisibility(const std::string& nodeName, bool visible) {
    if (nodeName.empty()) return;
    (void)rtapi::setObjectVisible(nodeName, visible);
}
}

void SceneUI::syncMeshCacheVisibility(const std::string& objectName, bool visible) {
    auto it = mesh_cache.find(objectName);
    if (it == mesh_cache.end()) return;
    for (auto& pair : it->second) {
        if (!pair.second) continue;
        pair.second->visible = visible;
        if (pair.second->parentMesh) pair.second->parentMesh->visible = visible;
    }
}



// ═══════════════════════════════════════════════════════════════════════════════
// SCENE HIERARCHY PANEL (Outliner)
// ═══════════════════════════════════════════════════════════════════════════════
void SceneUI::drawSceneHierarchy(UIContext& ctx) {
    UIWidgets::PushControlSurfaceStyle(ImVec4(0.62f, 0.82f, 1.0f, 1.0f));
    
    float child_round = 14.0f;
    float frame_round = 14.0f;
    float grab_round = 14.0f;
    float popup_round = 14.0f;
    
    ImVec4 child_bg = ImVec4(0.10f, 0.115f, 0.14f, 0.94f);
    ImVec4 frame_bg = ImVec4(0.13f, 0.145f, 0.17f, 0.98f);
    ImVec4 frame_bg_hovered = ImVec4(0.16f, 0.18f, 0.215f, 0.99f);
    ImVec4 frame_bg_active = ImVec4(0.19f, 0.215f, 0.25f, 1.0f);
    
    ImVec4 header = ImVec4(0.14f, 0.17f, 0.21f, 0.96f);
    ImVec4 header_hovered = ImVec4(0.18f, 0.21f, 0.26f, 0.98f);
    ImVec4 header_active = ImVec4(0.22f, 0.25f, 0.30f, 1.0f);
    
    ImVec4 button = ImVec4(0.14f, 0.155f, 0.18f, 0.94f);
    ImVec4 button_hovered = ImVec4(0.18f, 0.20f, 0.24f, 0.98f);
    ImVec4 button_active = ImVec4(0.22f, 0.24f, 0.28f, 1.0f);
    
    ImVec4 border = ImVec4(0.62f, 0.82f, 1.0f, 0.18f);

    if (ThemeManager::instance().getIconSettings().overridePanelAccentsWithTheme) {
        const auto& curTheme = ThemeManager::instance().current();
        child_round = curTheme.style.windowRounding;
        frame_round = curTheme.style.frameRounding;
        grab_round = curTheme.style.grabRounding;
        popup_round = curTheme.style.popupRounding;
        
        child_bg = ImVec4(curTheme.colors.surface.x, curTheme.colors.surface.y, curTheme.colors.surface.z, 0.94f);
        frame_bg = curTheme.colors.surface;
        frame_bg_hovered = UIWidgets::ScaleColor(curTheme.colors.surface, 1.3f);
        frame_bg_active = UIWidgets::ScaleColor(curTheme.colors.surface, 1.5f);
        
        header = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.22f);
        header_hovered = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.48f);
        header_active = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.70f);
        
        button = ImVec4(curTheme.colors.surface.x, curTheme.colors.surface.y, curTheme.colors.surface.z, 0.75f);
        button_hovered = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.65f);
        button_active = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.85f);
        
        border = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.20f);
    }

    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, child_round);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, frame_round);
    ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, grab_round);
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, popup_round);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_IndentSpacing, 16.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemInnerSpacing, ImVec2(8.0f, 6.0f));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, child_bg);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, frame_bg);
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, frame_bg_hovered);
    ImGui::PushStyleColor(ImGuiCol_FrameBgActive, frame_bg_active);
    ImGui::PushStyleColor(ImGuiCol_Header, header);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, header_hovered);
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, header_active);
    ImGui::PushStyleColor(ImGuiCol_Button, button);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, button_hovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, button_active);
    ImGui::PushStyleColor(ImGuiCol_Border, border);
    // Window creation logic removed - now embedded in tabs

    // Check if embedded in another window, if not create child
    // Since we are moving to tab, we don't need window creation here


    SceneSelection& sel = ctx.selection;

    // ─────────────────────────────────────────────────────────────────────────
    // DELETE LOGIC (Keyboard Shortcut)
    // ─────────────────────────────────────────────────────────────────────────
    // Engage whenever the app is focused; only block while typing in a text field
    // (WantTextInput) rather than whenever any UI panel has focus.
    // EXCEPTION: the Geometry Graph node editor claims Delete for its own node/link deletion
    // (see the matching guard in handleEditorShortcuts and Main.cpp's SDL key handler).
    if ((ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_X)) &&
        sel.hasSelection() && !ImGui::GetIO().WantTextInput &&
        !terrain_graph_focused && !geometry_graph_focused && !material_graph_focused &&
        !anim_graph_focused && !node_editor_focused && !timeline.panel_focused) {
        triggerDelete(ctx);
    }


    // ─────────────────────────────────────────────────────────────────────────
    // Scene Tree
    // ─────────────────────────────────────────────────────────────────────────
    float available_h = ImGui::GetContentRegionAvail().y;
    
    // Safety clamp for hierarchy height
    if (hierarchy_panel_height > available_h - 100.0f) 
        hierarchy_panel_height = std::max(100.0f, available_h - 100.0f);

    ImGui::BeginChild("HierarchyTree", ImVec2(0, hierarchy_panel_height), true);

    // WORLD (Environment) - Selectable like any other object
    {
        ImGui::PushID("WorldItem");
        bool world_selected = (sel.selected.type == SelectableType::World);
        
        // Visibility toggle for world (background)
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        // We can use a property in render_settings if it exists, otherwise just a visual toggle
        if (ImGui::Button(ctx.render_settings.show_background ? "(o)" : "( )")) {
            ctx.render_settings.show_background = !ctx.render_settings.show_background;
            ctx.renderer.resetCPUAccumulation();
            if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
        }
        ImGui::PopStyleColor();
        ImGui::SameLine();

        ImGuiTreeNodeFlags world_flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
        if (world_selected) world_flags |= ImGuiTreeNodeFlags_Selected;

        ImVec4 worldColor = ctx.render_settings.show_background ? ImVec4(1.0f, 0.7f, 1.0f, 1.0f) : ImVec4(0.5f, 0.35f, 0.5f, 1.0f);
        
        ImVec2 pos = ImGui::GetCursorScreenPos();
        UIWidgets::DrawIcon(UIWidgets::IconType::System, pos, 16, ImGui::ColorConvertFloat4ToU32(worldColor));
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 20);

        ImGui::PushStyleColor(ImGuiCol_Text, worldColor);
        ImGui::TreeNodeEx("World / Environment", world_flags);
        ImGui::PopStyleColor();

        if (ImGui::IsItemClicked()) {
            sel.selectWorld();
        }

        if (ImGui::BeginPopupContextItem()) {
            if (ImGui::MenuItem("Toggle Background", nullptr, ctx.render_settings.show_background)) {
                ctx.render_settings.show_background = !ctx.render_settings.show_background;
                ctx.renderer.resetCPUAccumulation();
            }
            ImGui::EndPopup();
        }
        ImGui::PopID();
    }


    ImGui::Separator();

    // PARTICLE SYSTEMS
    {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.45f, 0.95f, 1.0f, 1.0f));
        bool particles_expanded = ImGui::TreeNode("Particle Systems");
        ImGui::PopStyleColor();

        if (particles_expanded) {
            if (ImGui::Button("+ Particle System", ImVec2(-1, 0))) {
                auto& system = ctx.scene.addParticleSystemObject();
                const int index = static_cast<int>(ctx.scene.particle_systems.size()) - 1;
                ctx.selection.selectParticleSystem(index, system.name);
                ProjectManager::getInstance().markModified();
            }

            int particle_system_delete_index = -1;
            int simulation_domain_delete_system_index = -1;
            int simulation_domain_delete_index = -1;
            std::string simulation_domain_delete_name;
            for (int i = 0; i < static_cast<int>(ctx.scene.particle_systems.size()); ++i) {
                auto& system = ctx.scene.particle_systems[static_cast<std::size_t>(i)];
                ImGui::PushID(70000 + i);

                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                if (ImGui::Button(system.visible ? "(o)" : "( )")) {
                    system.visible = !system.visible;
                    SceneData::applyParticleSystemEnabledState(system);
                    ProjectManager::getInstance().markModified();
                    ctx.renderer.resetCPUAccumulation();
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();

                SelectableItem particle_item;
                particle_item.type = SelectableType::ParticleSystem;
                particle_item.particle_system_index = i;
                particle_item.name = system.name;
                const bool is_selected = sel.isSelected(particle_item);
                const bool is_active = ctx.scene.active_particle_system_index == i;

                ImGuiTreeNodeFlags flags =
                    ImGuiTreeNodeFlags_Leaf |
                    ImGuiTreeNodeFlags_NoTreePushOnOpen |
                    ImGuiTreeNodeFlags_SpanAvailWidth;
                if (is_selected || is_active) flags |= ImGuiTreeNodeFlags_Selected;

                ImVec4 color = system.visible ? ImVec4(0.45f, 0.95f, 1.0f, 1.0f)
                                              : ImVec4(0.35f, 0.55f, 0.58f, 0.65f);
                ImVec2 pos = ImGui::GetCursorScreenPos();
                UIWidgets::DrawIcon(UIWidgets::IconType::Physics, pos, 16, ImGui::ColorConvertFloat4ToU32(color));
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 20);

                std::string label = system.name;
                if (is_active) label += " (Active)";
                ImGui::PushStyleColor(ImGuiCol_Text, color);
                ImGui::TreeNodeEx(label.c_str(), flags);
                ImGui::PopStyleColor();

                if (ImGui::IsItemClicked()) {
                    ctx.scene.setActiveParticleSystemObject(static_cast<std::size_t>(i));
                    sel.selectParticleSystem(i, system.name);
                    show_forcefield_tab = true;
                    tab_to_focus = "Simulation";
                }

                if (ImGui::BeginPopupContextItem()) {
                    if (ImGui::MenuItem("Set Active", nullptr, is_active)) {
                        ctx.scene.setActiveParticleSystemObject(static_cast<std::size_t>(i));
                        sel.selectParticleSystem(i, system.name);
                    }
                    if (ImGui::MenuItem("Toggle Visibility", nullptr, system.visible)) {
                        system.visible = !system.visible;
                        SceneData::applyParticleSystemEnabledState(system);
                        ProjectManager::getInstance().markModified();
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Delete", "Del")) {
                        particle_system_delete_index = i;
                    }
                    ImGui::EndPopup();
                }

                if (system.runtime &&
                    (!system.runtime->emitters().empty() ||
                     !system.runtime->gridDomains().empty())) {
                    ImGui::Indent(20.0f);
                    const auto& emitters = system.runtime->emitters();
                    for (int emitter_i = 0;
                         emitter_i < static_cast<int>(emitters.size());
                         ++emitter_i) {
                        const auto& emitter =
                            emitters[static_cast<std::size_t>(emitter_i)];
                        SelectableItem emitter_item;
                        emitter_item.type = SelectableType::ParticleEmitter;
                        emitter_item.particle_system_index = i;
                        emitter_item.particle_emitter_index = emitter_i;
                        emitter_item.name = emitter.name;

                        ImGui::PushID(70500 + i * 1000 + emitter_i);
                        ImGuiTreeNodeFlags emitter_flags =
                            ImGuiTreeNodeFlags_Leaf |
                            ImGuiTreeNodeFlags_NoTreePushOnOpen |
                            ImGuiTreeNodeFlags_SpanAvailWidth;
                        if (sel.isSelected(emitter_item)) {
                            emitter_flags |= ImGuiTreeNodeFlags_Selected;
                        }
                        const ImVec4 emitter_color = emitter.enabled
                            ? ImVec4(1.0f, 0.62f, 0.22f, 1.0f)
                            : ImVec4(0.55f, 0.42f, 0.30f, 0.65f);
                        ImGui::PushStyleColor(ImGuiCol_Text, emitter_color);
                        ImGui::TreeNodeEx(emitter.name.c_str(), emitter_flags);
                        ImGui::PopStyleColor();
                        if (ImGui::IsItemClicked()) {
                            ctx.scene.setActiveParticleSystemObject(
                                static_cast<std::size_t>(i));
                            sel.selectParticleEmitter(
                                i, emitter_i, emitter.name);
                            sel.selected.position = emitter.point;
                            show_forcefield_tab = true;
                            tab_to_focus = "Simulation";
                        }
                        ImGui::PopID();
                    }
                    const auto& domains = system.runtime->gridDomains();
                    for (int domain_i = 0; domain_i < static_cast<int>(domains.size()); ++domain_i) {
                        const auto& domain = domains[static_cast<std::size_t>(domain_i)];
                        SelectableItem domain_item;
                        domain_item.type = SelectableType::SimulationDomain;
                        domain_item.particle_system_index = i;
                        domain_item.simulation_domain_index = domain_i;
                        domain_item.name = domain.name;

                        ImGui::PushID(71000 + i * 1000 + domain_i);
                        ImGuiTreeNodeFlags domain_flags =
                            ImGuiTreeNodeFlags_Leaf |
                            ImGuiTreeNodeFlags_NoTreePushOnOpen |
                            ImGuiTreeNodeFlags_SpanAvailWidth;
                        if (sel.isSelected(domain_item)) {
                            domain_flags |= ImGuiTreeNodeFlags_Selected;
                        }

                        const ImVec4 domain_color = domain.enabled
                            ? ImVec4(0.50f, 0.78f, 1.0f, 1.0f)
                            : ImVec4(0.35f, 0.45f, 0.55f, 0.65f);
                        ImVec2 domain_pos = ImGui::GetCursorScreenPos();
                        UIWidgets::DrawIcon(UIWidgets::IconType::Physics, domain_pos, 14, ImGui::ColorConvertFloat4ToU32(domain_color));
                        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 18);
                        ImGui::PushStyleColor(ImGuiCol_Text, domain_color);
                        ImGui::TreeNodeEx(domain.name.c_str(), domain_flags);
                        ImGui::PopStyleColor();

                        if (ImGui::IsItemClicked()) {
                            ctx.scene.setActiveParticleSystemObject(static_cast<std::size_t>(i));
                            sel.selectSimulationDomain(i, domain_i, domain.name);
                            const Vec3 mn = Vec3::min(domain.bounds_min, domain.bounds_max);
                            const Vec3 mx = Vec3::max(domain.bounds_min, domain.bounds_max);
                            sel.selected.position = (mn + mx) * 0.5f;
                            sel.selected.scale = mx - mn;
                            show_forcefield_tab = true;
                            tab_to_focus = "Simulation";
                        }

                        if (ImGui::BeginPopupContextItem()) {
                            if (ImGui::MenuItem("Set Active")) {
                                ctx.scene.setActiveParticleSystemObject(static_cast<std::size_t>(i));
                                sel.selectSimulationDomain(i, domain_i, domain.name);
                                const Vec3 mn = Vec3::min(domain.bounds_min, domain.bounds_max);
                                const Vec3 mx = Vec3::max(domain.bounds_min, domain.bounds_max);
                                sel.selected.position = (mn + mx) * 0.5f;
                                sel.selected.scale = mx - mn;
                            }
                            if (ImGui::MenuItem("Delete", "Del")) {
                                // Do not erase the domain (and destroy its Vulkan
                                // resources) while this loop still owns references
                                // into gridDomains(). Apart from invalidating
                                // `domain`/`domains`, later ImGui work in this same
                                // iteration could observe freed state and surface as
                                // a driver TDR. Resolve the request after every
                                // particle/domain traversal has finished.
                                simulation_domain_delete_system_index = i;
                                simulation_domain_delete_index = domain_i;
                                simulation_domain_delete_name = domain.name;
                            }
                            ImGui::EndPopup();
                        }
                        ImGui::PopID();
                    }
                    ImGui::Unindent(20.0f);
                }

                ImGui::PopID();
            }
            if (simulation_domain_delete_system_index >= 0 &&
                simulation_domain_delete_index >= 0) {
                ctx.selection.selectSimulationDomain(
                    simulation_domain_delete_system_index,
                    simulation_domain_delete_index,
                    simulation_domain_delete_name);
                triggerDelete(ctx);
            }
            if (particle_system_delete_index >= 0) {
                ctx.selection.selectParticleSystem(
                    particle_system_delete_index,
                    ctx.scene.particle_systems[static_cast<std::size_t>(particle_system_delete_index)].name);
                triggerDelete(ctx);
            }
            ImGui::TreePop();
        }
        ImGui::Separator();
    }

    // ─────────────────────────────────────────────────────────────────────────
    // CHARACTERS / MODELS (Multi-Model Management)
    // ─────────────────────────────────────────────────────────────────────────
    if (!ctx.scene.importedModelContexts.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.1f, 0.9f, 0.8f, 1.0f));
        bool models_expanded = ImGui::TreeNode("Characters / Models");
        ImGui::PopStyleColor();

        if (models_expanded) {
            for (size_t i = 0; i < ctx.scene.importedModelContexts.size(); i++) {
                auto& mctx = ctx.scene.importedModelContexts[i];
                ImGui::PushID((int)(5000 + i));

                // 1. Visibility Pill Toggle
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                if (ImGui::Button(mctx.visible ? "(o)" : "( )")) {
                    mctx.visible = !mctx.visible;
                    // Route every member object through the core setter. Flipping
                    // member->visible alone never reached the backends' instance
                    // masks, so the model stayed drawn until the next rebuild.
                    std::unordered_set<std::string> memberNames;
                    for (auto& member : mctx.members) {
                        if (!member) continue;
                        std::string memberName;
                        if (auto tri = std::dynamic_pointer_cast<Triangle>(member)) memberName = tri->getNodeName();
                        else if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(member)) memberName = tm->nodeName;
                        if (memberName.empty()) {
                            member->visible = mctx.visible;
                            continue;
                        }
                        if (memberNames.insert(memberName).second)
                            setHierarchyObjectVisibility(memberName, mctx.visible);
                    }
                    ctx.renderer.resetCPUAccumulation();
                    if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();

                // 2. Icon & Label
                ImVec2 pos = ImGui::GetCursorScreenPos();
                UIWidgets::DrawIcon(UIWidgets::IconType::Timeline, pos, 16, mctx.visible ? 0xFFFFFFFF : 0x88FFFFFF);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 20);

                bool is_selected = (g_animGraphUI.activeCharacter == mctx.importName);
                ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
                if (is_selected) flags |= ImGuiTreeNodeFlags_Selected;

                if (ImGui::TreeNodeEx(mctx.importName.c_str(), flags)) {
                    // Quick Settings
                    ImGui::Checkbox("Use Root Motion", &mctx.useRootMotion);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Object pivot follows the character's root animation (walking, etc.)");

                    if (mctx.hasSkeletonRepresentation) {
                        RigUI::drawModelControls(ctx, mctx);
                        ImGui::TextDisabled("Skeleton: %zu nodes, %zu weighted bones%s",
                            mctx.skeletonNodes.size(),
                            mctx.weightedBoneCount,
                            mctx.animationOnlyImport ? ", animation-only import" : "");

                        if (ImGui::TreeNodeEx("Skeleton", ImGuiTreeNodeFlags_SpanAvailWidth)) {
                            for (int rootIndex : mctx.skeletonRootNodes) {
                                RigUI::drawBoneTree(ctx, mctx, rootIndex);
                            }
                            ImGui::TreePop();
                        }
                    }
                    
                    if (ImGui::Button("Select for AnimGraph")) {
                        g_animGraphUI.activeCharacter = mctx.importName;
                        show_anim_graph = true;
                    }
                    
                    ImGui::TreePop();
                }

                if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
                    g_animGraphUI.activeCharacter = mctx.importName;
                }

                if (CharacterUI::deleteButton(mctx.importName)) {
                    ImGui::PopID();
                    break;
                }
                ImGui::PopID();
            }
            CharacterUI::showError();
            ImGui::TreePop();
        }
        ImGui::Separator();
    }

    // CAMERAS (Multi-camera support)
    if (!ctx.scene.cameras.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.4f, 0.8f, 1.0f, 1.0f));
        bool cameras_expanded = ImGui::TreeNode("Cameras");
        ImGui::PopStyleColor();

        if (cameras_expanded) {
            for (size_t i = 0; i < ctx.scene.cameras.size(); i++) {
                ImGui::PushID((int)(1000 + i));  // Unique ID for each camera

                auto& cam = ctx.scene.cameras[i];
                if (!cam) { ImGui::PopID(); continue; }

                // Visibility Toggle
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                if (ImGui::Button(cam->visible ? "(o)" : "( )")) {
                    cam->visible = !cam->visible;
                    ProjectManager::getInstance().markModified();
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();

                SelectableItem cam_item;
                cam_item.type = SelectableType::Camera;
                cam_item.camera = cam;
                bool is_selected = sel.isSelected(cam_item);
                bool is_active = (i == ctx.scene.active_camera_index);

                ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
                if (is_selected) flags |= ImGuiTreeNodeFlags_Selected;

                // Active camera indicator
                std::string label = is_active ? "Camera #" + std::to_string(i) + " (Active)"
                    : "Camera #" + std::to_string(i);

                ImVec4 color = is_active ? ImVec4(0.3f, 1.0f, 0.5f, 1.0f) : ImVec4(0.5f, 0.7f, 1.0f, 1.0f);
                if (!cam->visible) color.w = 0.5f; // Dim if hidden

                ImVec2 pos = ImGui::GetCursorScreenPos();
                UIWidgets::DrawIcon(UIWidgets::IconType::Camera, pos, 16, ImGui::ColorConvertFloat4ToU32(color));
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 20);

                ImGui::PushStyleColor(ImGuiCol_Text, color);
                ImGui::TreeNodeEx(label.c_str(), flags);
                ImGui::PopStyleColor();

                if (ImGui::IsItemClicked()) {
                    sel.selectCamera(cam);
                }

                // Context Menu
                if (ImGui::BeginPopupContextItem()) {
                    if (ImGui::MenuItem("Set As Active", nullptr, is_active)) {
                        ctx.scene.setActiveCamera(i);
                        if (ctx.backend_ptr && ctx.scene.camera) {
                            ctx.renderer.syncCameraToBackend(*ctx.scene.camera);
                            ctx.backend_ptr->resetAccumulation();
                        }
                        ctx.renderer.resetCPUAccumulation();
                    }
                    if (ImGui::MenuItem("Toggle Visibility", nullptr, cam->visible)) {
                        cam->visible = !cam->visible;
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Delete", "Del")) {
                        // Deletion logic (copied from properties for now)
                        if (ctx.scene.cameras.size() > 1 && cam != ctx.scene.camera) {
                            ctx.scene.removeCamera(cam);
                            sel.clearSelection();
                        } else {
                            SCENE_LOG_WARN("Cannot delete active or last camera");
                        }
                    }
                    ImGui::EndPopup();
                }

                // Double-click to set as active
                if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0)) {
                    ctx.scene.setActiveCamera(i);
                    if (ctx.backend_ptr && ctx.scene.camera) {
                        ctx.renderer.syncCameraToBackend(*ctx.scene.camera);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                    SCENE_LOG_INFO("Set Camera #" + std::to_string(i) + " as active");
                }

                ImGui::PopID();
            }
            ImGui::TreePop();
        }
    }


    // LIGHTS
    if (!ctx.scene.lights.empty()) {
        if (ImGui::TreeNode("Lights")) {
            // SELECT ALL / SELECT NONE buttons
            if (ImGui::Button("Select All##lights")) {
                ctx.selection.clearSelection();
                for (size_t i = 0; i < ctx.scene.lights.size(); ++i) {
                    auto& light = ctx.scene.lights[i];
                    SelectableItem item;
                    item.type = SelectableType::Light;
                    item.light = light;
                    item.light_index = (int)i;
                    item.name = "Light_" + std::to_string(i);
                    ctx.selection.addToSelection(item);
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Select None##lights")) {
                ctx.selection.clearSelection();
            }
            ImGui::SameLine();
            ImGui::Text("(%d lights)", (int)ctx.scene.lights.size());

            for (size_t i = 0; i < ctx.scene.lights.size(); i++) {
                ImGui::PushID((int)i);  // Unique ID for each light

                auto light = ctx.scene.lights[i]; // Local copy to avoid invalidation on resize

                // Visibility Toggle
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                if (ImGui::Button(light->visible ? "(o)" : "( )")) {
                    light->visible = !light->visible;
                    if (ctx.backend_ptr) {
                        ctx.backend_ptr->setLights(ctx.scene.lights);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                    ProjectManager::getInstance().markModified();
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();

                SelectableItem light_item;
                light_item.type = SelectableType::Light;
                light_item.light = light;
                light_item.light_index = (int)i;
                bool is_selected = sel.isSelected(light_item);

                ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
                if (is_selected) flags |= ImGuiTreeNodeFlags_Selected;

                ImVec4 color = ImVec4(1.0f, 0.9f, 0.4f, 1.0f); // Default light color
                if (!light->visible) color.w = 0.5f;

                std::string light_type = "Light";
                UIWidgets::IconType icon_type = UIWidgets::IconType::Light;

                switch (light->type()) {
                    case LightType::Point:       light_type = "Point"; icon_type = UIWidgets::IconType::LightPoint; break;
                    case LightType::Directional: light_type = "Directional"; color = ImVec4(1.0f, 0.7f, 0.3f, 1.0f); icon_type = UIWidgets::IconType::LightDir; break;
                    case LightType::Spot:        light_type = "Spot"; icon_type = UIWidgets::IconType::LightSpot; break;
                    case LightType::Area:        light_type = "Area"; icon_type = UIWidgets::IconType::LightArea; break;
                }

                ImVec2 pos = ImGui::GetCursorScreenPos();
                UIWidgets::DrawIcon(icon_type, pos, 16.0f, ImGui::ColorConvertFloat4ToU32(color));
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 20);

                std::string label = light_type + " " + std::to_string(i + 1);

                ImGui::PushStyleColor(ImGuiCol_Text, color);
                ImGui::TreeNodeEx(label.c_str(), flags);
                ImGui::PopStyleColor();

                if (ImGui::IsItemClicked()) {
                    bool ctrl_held = ImGui::GetIO().KeyCtrl;
                    if (ctrl_held) {
                        SelectableItem item;
                        item.type = SelectableType::Light;
                        item.light = light;
                        item.light_index = (int)i;
                        item.name = label;
                        
                        if (sel.isSelected(item)) {
                            sel.removeFromSelection(item);
                        } else {
                            sel.addToSelection(item);
                        }
                    } else {
                        sel.selectLight(light, (int)i, label);
                    }
                }

                // Context Menu
                if (ImGui::BeginPopupContextItem()) {
                    if (ImGui::MenuItem("Duplicate", "Shift+D")) {
                        if (!is_selected) sel.selectLight(light, (int)i, label);
                        triggerDuplicate(ctx);
                    }
                    if (ImGui::MenuItem("Delete", "Del")) {
                        if (!is_selected) sel.selectLight(light, (int)i, label);
                        triggerDelete(ctx);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Toggle Visibility", nullptr, light->visible)) {
                        light->visible = !light->visible;
                        if (ctx.backend_ptr) ctx.backend_ptr->setLights(ctx.scene.lights);
                        ctx.renderer.resetCPUAccumulation();
                    }
                    ImGui::EndPopup();
                }

                ImGui::PopID();  // End unique ID
            }
            ImGui::TreePop();
        }
    }

    
    // Check for scene changes to invalidate cache
    // Sync logic moved to SceneUI::draw() for centralized consistency

    // ─────────────────────────────────────────────────────────────────────────
    // VDB VOLUMES
    // ─────────────────────────────────────────────────────────────────────────
    if (ImGui::TreeNode("VDB Volumes")) {
        
        for (size_t i = 0; i < ctx.scene.vdb_volumes.size(); ++i) {
            auto vdb = ctx.scene.vdb_volumes[i]; // Local copy to avoid invalidation on resize
            if (!vdb) continue;
            if (vdb->transient) continue; // simulation-owned live volumes are not user objects

            ImGui::PushID((int)i);

            // Visibility Toggle
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            if (ImGui::Button(vdb->visible ? "(o)" : "( )")) {
                vdb->visible = !vdb->visible;
                if (ctx.backend_ptr) {
                    syncVDBVolumesToGPU(ctx);
                    ctx.backend_ptr->resetAccumulation();
                }
                ctx.renderer.resetCPUAccumulation();
                ProjectManager::getInstance().markModified();
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();

            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
            
            SelectableItem vdb_item;
            vdb_item.type = SelectableType::VDBVolume;
            vdb_item.vdb_volume = vdb;
            vdb_item.vdb_index = (int)i;
            vdb_item.name = vdb->name;
            bool is_selected = sel.isSelected(vdb_item);
            
            if (is_selected) {
                flags |= ImGuiTreeNodeFlags_Selected;
            }
            
            std::string label = "[VOL] " + vdb->name;
            ImGui::PushStyleColor(ImGuiCol_Text, vdb->visible ? ImVec4(1.0f, 0.5f, 0.0f, 1.0f) : ImVec4(0.5f, 0.25f, 0.0f, 1.0f));
            ImGui::TreeNodeEx((void*)(intptr_t)vdb.get(), flags, label.c_str());
            ImGui::PopStyleColor();
            
            if (ImGui::IsItemClicked()) {
                bool multi_select = ImGui::GetIO().KeyCtrl;
                if (multi_select) {
                    SelectableItem item;
                    item.type = SelectableType::VDBVolume;
                    item.vdb_volume = vdb;
                    item.vdb_index = (int)i;
                    item.name = vdb->name;
                    
                    if (ctx.selection.isSelected(item))
                        ctx.selection.removeFromSelection(item);
                    else
                        ctx.selection.addToSelection(item);
                } else {
                    ctx.selection.selectVDBVolume(vdb, (int)i, vdb->name);
                    
                    // Auto-open VDB tab removed per user request
                }
            }

            // Context Menu
            if (ImGui::BeginPopupContextItem()) {
                if (ImGui::MenuItem("Duplicate", "Shift+D")) {
                    if (!is_selected) ctx.selection.selectVDBVolume(vdb, (int)i, vdb->name);
                    triggerDuplicate(ctx);
                }
                if (ImGui::MenuItem("Delete", "Del")) {
                    if (!is_selected) ctx.selection.selectVDBVolume(vdb, (int)i, vdb->name);
                    triggerDelete(ctx);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Toggle Visibility", nullptr, vdb->visible)) {
                    vdb->visible = !vdb->visible;
                    if (ctx.backend_ptr) {
                        syncVDBVolumesToGPU(ctx);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                }
                ImGui::EndPopup();
            }

            ImGui::PopID();
        }
        
        ImGui::TreePop();
    }


    // ─────────────────────────────────────────────────────────────────────────
    // GAS VOLUMES
    // ─────────────────────────────────────────────────────────────────────────
    if (ImGui::TreeNode("Gas Volumes")) {
        
        for (size_t i = 0; i < ctx.scene.gas_volumes.size(); ++i) {
            auto& gas = ctx.scene.gas_volumes[i];
            if (!gas) continue;
            
            ImGui::PushID((int)i);

            // Visibility Toggle
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            if (ImGui::Button(gas->visible ? "(o)" : "( )")) {
                gas->visible = !gas->visible;
                if (ctx.backend_ptr) {
                    ctx.renderer.updateBackendGasVolumes(ctx.scene);
                    ctx.backend_ptr->resetAccumulation();
                }
                ctx.renderer.resetCPUAccumulation();
                ProjectManager::getInstance().markModified();
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();

            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
            
            SelectableItem gas_item;
            gas_item.type = SelectableType::GasVolume;
            gas_item.gas_volume = gas;
            gas_item.name = gas->name;
            bool is_selected = sel.isSelected(gas_item);
            
            if (is_selected) {
                flags |= ImGuiTreeNodeFlags_Selected;
            }
            
            std::string label = "[GAS] " + gas->name;
            ImGui::PushStyleColor(ImGuiCol_Text, gas->visible ? ImVec4(0.0f, 1.0f, 1.0f, 1.0f) : ImVec4(0.0f, 0.5f, 0.5f, 1.0f));
            ImGui::TreeNodeEx((void*)(intptr_t)gas.get(), flags, label.c_str());
            ImGui::PopStyleColor();
            
            if (ImGui::IsItemClicked()) {
                 ctx.selection.selectGasVolume(gas, (int)i, gas->name);
                 
                 // Auto-open Gas tab removed per user request
            }

            // Context Menu
            if (ImGui::BeginPopupContextItem()) {
                if (ImGui::MenuItem("Delete", "Del")) {
                    if (!is_selected) ctx.selection.selectGasVolume(gas, (int)i, gas->name);
                    triggerDelete(ctx);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Toggle Visibility", nullptr, gas->visible)) {
                    gas->visible = !gas->visible;
                    if (ctx.backend_ptr) {
                        ctx.renderer.updateBackendGasVolumes(ctx.scene);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                }
                ImGui::EndPopup();
            }

            ImGui::PopID();
        }
        
        ImGui::TreePop();
    }


    // ─────────────────────────────────────────────────────────────────────────
    // FORCE FIELDS
    // ─────────────────────────────────────────────────────────────────────────
    if (ImGui::TreeNode("Force Fields")) {
        auto& fields = ctx.scene.force_field_manager.force_fields;
        for (size_t i = 0; i < fields.size(); ++i) {
            auto& ff = fields[i];
            if (!ff) continue;
            
            ImGui::PushID((int)(20000 + i));

            // Visibility Toggle
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            if (ImGui::Button(ff->visible ? "(o)" : "( )")) {
                ff->visible = !ff->visible;
                ProjectManager::getInstance().markModified();
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();

            ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
            
            SelectableItem ff_item;
            ff_item.type = SelectableType::ForceField;
            ff_item.force_field = ff;
            ff_item.name = ff->name;
            bool is_selected = sel.isSelected(ff_item);
            
            if (is_selected) flags |= ImGuiTreeNodeFlags_Selected;
            
            std::string label = "[FF] " + ff->name;
            ImGui::PushStyleColor(ImGuiCol_Text, ff->visible ? ImVec4(0.7f, 1.0f, 0.7f, 1.0f) : ImVec4(0.35f, 0.5f, 0.35f, 1.0f));
            ImGui::TreeNodeEx((void*)(intptr_t)ff.get(), flags, label.c_str());
            ImGui::PopStyleColor();
            
            if (ImGui::IsItemClicked()) {
                 ctx.selection.selectForceField(ff, (int)i, ff->name);
                 show_forcefield_tab = true;
            }

            // Context Menu
            if (ImGui::BeginPopupContextItem()) {
                if (ImGui::MenuItem("Delete", "Del")) {
                    if (!is_selected) ctx.selection.selectForceField(ff, (int)i, ff->name);
                    triggerDelete(ctx);
                }
                ImGui::EndPopup();
            }

            ImGui::PopID();
        }
        ImGui::TreePop();
    }


    // ─────────────────────────────────────────────────────────────────────────
    // OBJECTS LIST (HIERARCHY)
    // ─────────────────────────────────────────────────────────────────────────
    if (ImGui::TreeNode("Objects")) {

        // Ensure cache is valid
        if (!mesh_cache_valid) rebuildMeshCache(ctx.scene.world.objects);

        // SELECT ALL / SELECT NONE / NEW GROUP buttons
        if (ImGui::Button("Select All##obj")) {
            ctx.selection.clearSelection();
            for (auto& [name, triangles] : mesh_cache) {
                if (triangles.empty()) continue;
                if (ctx.scene.isEditorPendingDeleteObjectName(name)) continue;

                // Check if all triangles share same transform (skip procedurals)
                auto firstHandle = triangles[0].second->getTransformHandle();
                bool all_same = true;
                for (size_t i = 1; i < triangles.size() && all_same; ++i) {
                    auto h = triangles[i].second->getTransformHandle();
                    if (h.get() != firstHandle.get()) all_same = false;
                }

                if (all_same) {
                    SelectableItem item;
                    item.type = SelectableType::Object;
                    item.object = triangles[0].second;
                    item.object_index = triangles[0].first;
                    item.name = name;
                    ctx.selection.addToSelection(item);
                }
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Select None##obj")) {
            ctx.selection.clearSelection();
        }
        ImGui::SameLine();
        
        // NEW GROUP button - creates group from current selection
        if (ctx.selection.multi_selection.size() > 1) {
            if (ImGui::Button("New Group##obj")) {
                static int group_counter = 0;
                SceneData::SceneGroup new_group;
                new_group.name = "Group_" + std::to_string(++group_counter);
                
                for (const auto& item : ctx.selection.multi_selection) {
                    if (item.type == SelectableType::Object && !item.name.empty()) {
                        new_group.member_names.push_back(item.name);
                    }
                }
                
                if (!new_group.member_names.empty()) {
                    ctx.scene.object_groups.push_back(new_group);
                    SCENE_LOG_INFO("Created group '" + new_group.name + "' with " + 
                                   std::to_string(new_group.member_names.size()) + " objects");
                }
            }
            ImGui::SameLine();
        }
        
        const auto live_objects = HierarchyUI::buildLiveObjectView(
            mesh_ui_cache,
            [&ctx](const std::string& name) {
                return ctx.scene.hasLiveSimulationObject(name);
            },
            [](const std::string&) { return true; });
        ImGui::Text("(%d objects)", static_cast<int>(live_objects.size()));

        // ─────────────────────────────────────────────────────────────────────
        // GROUPS SECTION
        // ─────────────────────────────────────────────────────────────────────
        if (!ctx.scene.object_groups.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.9f, 0.8f, 0.4f, 1.0f));
            for (size_t gi = 0; gi < ctx.scene.object_groups.size(); ++gi) {
                auto& grp = ctx.scene.object_groups[gi];
                ImGui::PushID((int)(10000 + gi));
                
                // Group Visibility Toggle
                bool group_visible = true;
                if (!grp.member_names.empty()) {
                    auto it = mesh_cache.find(grp.member_names[0]);
                    if (it != mesh_cache.end() && !it->second.empty()) group_visible = it->second[0].second->visible;
                }

                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
                if (ImGui::Button(group_visible ? "(o)" : "( )")) {
                    for (const auto& member : grp.member_names) {
                        if (ctx.scene.isEditorPendingDeleteObjectName(member)) continue;
                        setHierarchyObjectVisibility(member, !group_visible);
                    }
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();

                ImGuiTreeNodeFlags grp_flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
                if (grp.expanded) grp_flags |= ImGuiTreeNodeFlags_DefaultOpen;
                
                std::string grp_label = "[GRP] " + grp.name + " (" + 
                                        std::to_string(grp.member_names.size()) + ")";
                
                ImGui::PushStyleColor(ImGuiCol_Text, group_visible ? ImVec4(0.9f, 0.8f, 0.4f, 1.0f) : ImVec4(0.45f, 0.4f, 0.2f, 1.0f));
                bool grp_open = ImGui::TreeNodeEx(grp_label.c_str(), grp_flags);
                ImGui::PopStyleColor();

                grp.expanded = grp_open;
                
                // Click on group = select all members
                if (ImGui::IsItemClicked()) {
                    ctx.selection.clearSelection();
                    for (const auto& member_name : grp.member_names) {
                        if (ctx.scene.isEditorPendingDeleteObjectName(member_name)) continue;
                        auto cache_it = mesh_cache.find(member_name);
                        if (cache_it != mesh_cache.end() && !cache_it->second.empty()) {
                            SelectableItem item;
                            item.type = SelectableType::Object;
                            item.object = cache_it->second[0].second;
                            item.object_index = cache_it->second[0].first;
                            item.name = member_name;
                            ctx.selection.addToSelection(item);
                        }
                    }
                }
                
                // Right-click context menu for group
                if (ImGui::BeginPopupContextItem()) {
                    if (ImGui::MenuItem("Select Members")) {
                         ctx.selection.clearSelection();
                         for (const auto& member_name : grp.member_names) {
                             if (ctx.scene.isEditorPendingDeleteObjectName(member_name)) continue;
                             auto cache_it = mesh_cache.find(member_name);
                             if (cache_it != mesh_cache.end() && !cache_it->second.empty()) {
                                 SelectableItem item;
                                 item.type = SelectableType::Object;
                                 item.object = cache_it->second[0].second;
                                 item.object_index = cache_it->second[0].first;
                                 item.name = member_name;
                                 ctx.selection.addToSelection(item);
                             }
                         }
                    }
                    if (ImGui::MenuItem("Toggle Visibility", nullptr, group_visible)) {
                        for (const auto& member : grp.member_names) {
                            if (ctx.scene.isEditorPendingDeleteObjectName(member)) continue;
                            setHierarchyObjectVisibility(member, !group_visible);
                        }
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Delete Group")) {
                        ctx.scene.object_groups.erase(ctx.scene.object_groups.begin() + gi);
                        ImGui::EndPopup();
                        ImGui::PopID();
                        break; // Exit loop since vector modified
                    }
                    ImGui::EndPopup();
                }

                
                if (grp_open) {
                    // Show group members
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.7f, 0.7f, 0.7f, 1.0f));
                    for (const auto& member_name : grp.member_names) {
                        if (ctx.scene.isEditorPendingDeleteObjectName(member_name)) continue;
                        ImGuiTreeNodeFlags mem_flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
                        
                        // Check if member is currently selected
                        bool mem_selected = false;
                        for (const auto& sel_item : ctx.selection.multi_selection) {
                            if (sel_item.name == member_name) {
                                mem_selected = true;
                                break;
                            }
                        }
                        if (mem_selected) mem_flags |= ImGuiTreeNodeFlags_Selected;
                        
                        ImGui::TreeNodeEx(member_name.c_str(), mem_flags);
                        
                        // Click on member = select just that member
                        if (ImGui::IsItemClicked()) {
                            auto cache_it = mesh_cache.find(member_name);
                            if (cache_it != mesh_cache.end() && !cache_it->second.empty()) {
                                bool ctrl = ImGui::GetIO().KeyCtrl;
                                SelectableItem item;
                                item.type = SelectableType::Object;
                                item.object = cache_it->second[0].second;
                                item.object_index = cache_it->second[0].first;
                                item.name = member_name;
                                
                                if (ctrl) {
                                    sel.isSelected(item) ? sel.removeFromSelection(item) : sel.addToSelection(item);
                                } else {
                                    sel.selectObject(item.object, item.object_index, member_name);
                                }
                            }
                        }
                    }
                    ImGui::PopStyleColor();
                    ImGui::TreePop();
                }
                
                ImGui::PopID();
            }
            ImGui::PopStyleColor();
            ImGui::Separator();
        }

        static ImGuiTextFilter filter;
        filter.Draw("Filter##objects");
        auto& smart_state = UI::OutlinerSmart::sharedState();
        UI::OutlinerSmart::drawSmartToolbar(ctx, smart_state);

        auto isLinkedSplineSkinDisplay = [&](const std::string& objectName) {
            for (const auto& splineEntry : spline_ui_cache) {
                const auto& spline = splineEntry.second.second;
                if (spline && spline->skin_display.enabled &&
                    spline->skin_display.host_name == objectName) return true;
            }
            return false;
        };

        auto isObjectVisibleInCache = [&](const std::string& obj_name,
                                          const std::vector<std::pair<int, std::shared_ptr<Triangle>>>& pairs) {
            bool vis = !pairs.empty() ? pairs[0].second->visible : true;
            if (ctx.scene.isEditorPendingDeleteObjectName(obj_name)) vis = false;
            return vis;
        };

        const auto visible_object_indices = HierarchyUI::buildLiveObjectView(
            mesh_ui_cache,
            [&ctx](const std::string& name) {
                return ctx.scene.hasLiveSimulationObject(name);
            },
            [&](const std::string& name) {
                if (isLinkedSplineSkinDisplay(name)) return false;
                if (filter.IsActive() && !filter.PassFilter(name.c_str())) return false;
                return true;
            },
            [&ctx](const std::string& name) {
                for (const auto& group : ctx.scene.object_groups) {
                    if (group.contains(name)) return true;
                }
                return false;
            });

        // Apply smart filter chip & prepare names table for import/runtime partitioning.
        std::vector<std::string> cache_names(mesh_ui_cache.size());
        std::vector<std::size_t> smart_filtered_indices;
        smart_filtered_indices.reserve(visible_object_indices.size());
        for (const std::size_t cache_index : visible_object_indices) {
            const auto& kv = mesh_ui_cache[cache_index];
            cache_names[cache_index] = kv.first;
            const bool has_skin = !kv.second.empty() && kv.second[0].second->hasSkinData();
            const bool all_vis = isObjectVisibleInCache(kv.first, kv.second);
            const auto kind = UI::OutlinerSmart::classifyObject(ctx.scene, kv.first, has_skin);
            if (UI::OutlinerSmart::passesSmartFilter(ctx.scene, kv.first, all_vis, kind,
                                                     smart_state.filter_kind)) {
                smart_filtered_indices.push_back(cache_index);
            }
        }

        std::vector<UI::OutlinerSmart::ImportCluster> import_clusters;
        std::vector<std::size_t> standalone_indices;
        std::vector<std::size_t> runtime_indices;
        UI::OutlinerSmart::partitionObjects(ctx.scene, smart_filtered_indices, cache_names,
                                            smart_state.group_by_import, import_clusters,
                                            standalone_indices, runtime_indices);

        auto collectSelectedObjectNames = [&]() {
            std::vector<std::string> names;
            for (const auto& item : sel.multi_selection) {
                if (item.type == SelectableType::Object && !item.name.empty()) {
                    names.push_back(item.name);
                }
            }
            if (names.empty() && sel.selected.type == SelectableType::Object &&
                !sel.selected.name.empty()) {
                names.push_back(sel.selected.name);
            }
            return names;
        };

        auto drawObjectRow = [&](const std::size_t cache_index) {
                auto& kv = mesh_ui_cache[cache_index];
                const std::string& name = kv.first;

                SelectableItem obj_item;
                obj_item.type = SelectableType::Object;
                obj_item.name = name;
                if (!kv.second.empty()) {
                    obj_item.object = kv.second[0].second;
                    obj_item.object_index = kv.second[0].first;
                }
                bool is_selected = sel.isSelected(obj_item);
                bool has_skinning = !kv.second.empty() && kv.second[0].second->hasSkinData();
                bool all_visible = isObjectVisibleInCache(name, kv.second);
                bool is_locked = Core::isObjectLocked(ctx.scene, name);
                bool is_solo = Core::isSoloActive(ctx.scene) && Core::soloTarget(ctx.scene) == name;
                const auto obj_kind = UI::OutlinerSmart::classifyObject(ctx.scene, name, has_skinning);

                ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth;
                if (!is_selected && !has_skinning) flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
                if (is_selected) flags |= ImGuiTreeNodeFlags_Selected | ImGuiTreeNodeFlags_DefaultOpen;

                ImGui::PushID(static_cast<int>(cache_index));

                if (UI::OutlinerSmart::miniIconButton(
                        "##vis",
                        all_visible ? UI::OutlinerSmart::MiniIcon::EyeOpen
                                    : UI::OutlinerSmart::MiniIcon::EyeClosed,
                        all_visible,
                        ImVec4(0.76f, 0.86f, 0.96f, 0.92f),
                        ImVec4(0.45f, 0.48f, 0.54f, 0.55f),
                        all_visible ? "Hide object" : "Show object")) {
                    bool new_visible = !all_visible && !ctx.scene.isEditorPendingDeleteObjectName(name);
                    setHierarchyObjectVisibility(name, new_visible);
                }
                ImGui::SameLine(0.0f, 1.0f);
                if (UI::OutlinerSmart::miniIconButton(
                        "##lock",
                        is_locked ? UI::OutlinerSmart::MiniIcon::LockClosed
                                  : UI::OutlinerSmart::MiniIcon::LockOpen,
                        is_locked,
                        ImVec4(0.96f, 0.72f, 0.28f, 1.0f),
                        ImVec4(0.42f, 0.45f, 0.52f, 0.42f),
                        is_locked ? "Unlock viewport selection" : "Lock viewport selection")) {
                    rtapi::setObjectLocked(name, !is_locked);
                }
                ImGui::SameLine(0.0f, 1.0f);
                if (UI::OutlinerSmart::miniIconButton(
                        "##solo",
                        UI::OutlinerSmart::MiniIcon::Solo,
                        is_solo,
                        ImVec4(0.98f, 0.62f, 0.18f, 1.0f),
                        ImVec4(0.42f, 0.45f, 0.52f, 0.38f),
                        is_solo ? "Exit Solo (restore visibility)" : "Solo (isolate in viewport)")) {
                    if (is_solo) {
                        rtapi::clearSolo();
                    } else {
                        rtapi::setSoloObject(name);
                    }
                }
                ImGui::SameLine(0.0f, 3.0f);

                UI::OutlinerSmart::drawObjectKindIcon(obj_kind, 14.0f);
                ImGui::SameLine(0.0f, 2.0f);

                ImVec4 textColor = has_skinning ? ImVec4(0.92f, 0.74f, 0.52f, 1.0f)
                                                : ImVec4(0.84f, 0.87f, 0.92f, 1.0f);
                if (obj_kind == UI::OutlinerSmart::ObjectKind::RuntimeGenerated) {
                    textColor = ImVec4(0.62f, 0.70f, 0.82f, 0.88f);
                }
                if (!all_visible) textColor.w = 0.48f;

                ImGui::PushStyleColor(ImGuiCol_Text, textColor);
                std::string displayName = (name.empty() ? "Unnamed Object" : name);

                bool node_open = false;
                if (is_selected || has_skinning) {
                    node_open = ImGui::TreeNodeEx(displayName.c_str(), flags);
                } else {
                    ImGui::TreeNodeEx(displayName.c_str(), flags);
                }
                ImGui::PopStyleColor();

                if (smart_state.reveal_requested && is_selected) {
                    ImGui::SetScrollHereY(0.5f);
                }

                if (ImGui::IsItemClicked()) {
                    if (!kv.second.empty()) {
                        auto& first_pair = kv.second[0];
                        bool ctrl_held = ImGui::GetIO().KeyCtrl;
                        
                        if (ctrl_held) {
                            SelectableItem item;
                            item.type = SelectableType::Object;
                            item.object = first_pair.second;
                            item.mesh_object = first_pair.second->parentMesh;
                            item.mesh_face_index = first_pair.second->faceIndex;
                            item.object_index = first_pair.first;
                            item.name = name;
                            
                            if (sel.isSelected(item)) {
                                sel.removeFromSelection(item);
                            } else {
                                sel.addToSelection(item);
                            }
                        } else {
                            if (first_pair.second->parentMesh) {
                                sel.selectObject(first_pair.second->parentMesh, first_pair.first, name,
                                                 first_pair.second->faceIndex, first_pair.second);
                            } else {
                                sel.selectObject(first_pair.second, first_pair.first, name);
                            }
                        }
                        
                        TerrainObject* terrain = first_pair.second->terrain_id >= 0
                            ? TerrainManager::getInstance().getTerrain(first_pair.second->terrain_id)
                            : nullptr;
                        if (!terrain && name.find("Terrain_") == 0) {
                            std::string tName = name;
                            size_t chunkPos = tName.find("_Chunk");
                            if (chunkPos != std::string::npos) tName = tName.substr(0, chunkPos);

                            terrain = TerrainManager::getInstance().getTerrainByName(tName);
                        }
                        if (terrain) {
                            terrain_brush.active_terrain_id = terrain->id;
                            show_terrain_tab = true;
                        }
                    }
                }

                if (ImGui::BeginPopupContextItem()) {
                    if (ImGui::MenuItem("Rename...", "F2")) {
                        if (!is_selected && !kv.second.empty()) sel.selectObject(kv.second[0].second, kv.second[0].first, name);
                        UI::ObjectRenamePopup::open(name);
                    }
                    const auto sel_names = collectSelectedObjectNames();
                    if (sel_names.size() > 1 && ImGui::MenuItem("Batch Rename Selected...")) {
                        UI::ObjectRenamePopup::openBatch(sel_names);
                    }
                    if (ImGui::MenuItem("Duplicate", "Shift+D")) {
                        if (!is_selected && !kv.second.empty()) sel.selectObject(kv.second[0].second, kv.second[0].first, name);
                        triggerDuplicate(ctx);
                    }
                    if (ImGui::MenuItem("Delete", "Del")) {
                        if (!is_selected && !kv.second.empty()) sel.selectObject(kv.second[0].second, kv.second[0].first, name);
                        triggerDelete(ctx);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Toggle Visibility", nullptr, all_visible)) {
                        bool new_visible = !all_visible && !ctx.scene.isEditorPendingDeleteObjectName(name);
                        setHierarchyObjectVisibility(name, new_visible);
                    }
                    // Ray visibility: same core call as scene.set_ray_visibility.
                    {
                        rtapi::ObjectRayVisibility rv;
                        if (rtapi::getObjectRayVisibility(name, rv).ok) {
                            if (ImGui::MenuItem("Visible to Camera", nullptr, rv.camera))
                                rtapi::setObjectRayVisibility(name, !rv.camera, rv.shadow);
                            if (ImGui::IsItemHovered())
                                ImGui::SetTooltip("Off: the object still casts shadows, but the "
                                                  "camera, reflections and bounces do not see it "
                                                  "(Vulkan).");
                            if (ImGui::MenuItem("Casts Shadow", nullptr, rv.shadow))
                                rtapi::setObjectRayVisibility(name, rv.camera, !rv.shadow);
                        }
                    }
                    if (ImGui::MenuItem(is_locked ? "Unlock Selection" : "Lock Selection", nullptr, is_locked)) {
                        rtapi::setObjectLocked(name, !is_locked);
                    }
                    if (ImGui::MenuItem(is_solo ? "Exit Solo" : "Solo / Isolate", nullptr, is_solo)) {
                        if (is_solo) rtapi::clearSolo();
                        else rtapi::setSoloObject(name);
                    }
                    ImGui::EndPopup();
                }

                if (node_open) {
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.7f, 0.7f, 0.7f, 1.0f));
                    ImGui::Indent();
                    
                    SceneData::ImportedModelContext* model_ctx = nullptr;
                    for (auto& mctx : ctx.scene.importedModelContexts) {
                        if (!mctx.importName.empty() && name.find(mctx.importName + "_") == 0) {
                            model_ctx = &mctx;
                            break;
                        }
                    }
                    std::string prefix = (model_ctx ? model_ctx->importName : "") + "_";

                    if (has_skinning) {
                        bool has_bones = false;
                        for (const auto& [bn, bi] : ctx.scene.boneData.boneNameToIndex) {
                            if (bn.find(prefix) == 0) { has_bones = true; break; }
                        }

                        if (has_bones) {
                            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.9f, 0.6f, 0.3f, 1.0f));
                            if (ImGui::TreeNodeEx("Bones##skinned", ImGuiTreeNodeFlags_SpanAvailWidth)) {
                                ImGui::PopStyleColor();
                                
                                for (const auto& [boneName, boneIdx] : ctx.scene.boneData.boneNameToIndex) {
                                    if (boneName.find(prefix) == 0) {
                                        ImGui::BulletText("%d: %s", boneIdx, boneName.c_str());
                                    }
                                }
                                ImGui::TreePop();
                            } else {
                                ImGui::PopStyleColor();
                            }
                        }
                        
                        if (model_ctx && model_ctx->animator) {
                            auto& clips = model_ctx->animator->getAllClips();
                            if (!clips.empty()) {
                                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.4f, 1.0f, 0.6f, 1.0f));
                                if (ImGui::TreeNodeEx("Animations##skinned", ImGuiTreeNodeFlags_SpanAvailWidth)) {
                                    ImGui::PopStyleColor();
                                    
                                    std::string currentClip = model_ctx->animator->getCurrentClipName();
                                    for (size_t ai = 0; ai < clips.size(); ++ai) {
                                        auto& clip = clips[ai];
                                        bool is_active = (clip.name == currentClip);
                                        
                                        ImGui::PushID((int)ai);
                                        if (is_active) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.8f, 0.0f, 1.0f));
                                        
                                        if (ImGui::Selectable(clip.name.c_str(), is_active)) {
                                            model_ctx->animator->play(clip.name, 0.3f);
                                        }
                                        
                                        if (is_active) ImGui::PopStyleColor();
                                        ImGui::PopID();
                                    }
                                    ImGui::TreePop();
                                } else {
                                    ImGui::PopStyleColor();
                                }
                            }
                        }
                        
                        ImGui::Separator();
                    }

                    if (is_selected) {
                        Vec3 pos = sel.selected.position;
                        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x);
                        if (ImGui::DragFloat3("##Pos", &pos.x, 0.1f)) {
                            Vec3 delta = pos - sel.selected.position;
                            sel.selected.position = pos;
                            if (!kv.second.empty()) {
                                auto tri = kv.second[0].second;
                                auto t_handle = tri->getTransformHandle();
                                if (t_handle) {
                                    t_handle->base.m[0][3] = pos.x;
                                    t_handle->base.m[1][3] = pos.y;
                                    t_handle->base.m[2][3] = pos.z;
                                }
                                ctx.renderer.rebuildBVH(ctx.scene, ctx.render_settings.UI_use_embree);
                                ctx.renderer.resetCPUAccumulation();
                                if (ctx.backend_ptr) {
                                    ctx.backend_ptr->updateGeometry(ctx.scene.world.objects);
                                    ctx.backend_ptr->resetAccumulation();
                                }
                                sel.selected.has_cached_aabb = false;
                                ProjectManager::getInstance().markModified();
                            }
                        }
                        ImGui::PopItemWidth();

                        if (!kv.second.empty()) {
                            int matID = kv.second[0].second->getMaterialID();
                            ImGui::PushItemWidth(100);
                            if (ImGui::InputInt("Mat ID", &matID)) {
                                for (auto& pair : kv.second) pair.second->setMaterialID(matID);
                                if (ctx.backend_ptr) {
                                    ctx.backend_ptr->updateGeometry(ctx.scene.world.objects);
                                    ctx.backend_ptr->resetAccumulation();
                                }
                                ctx.renderer.resetCPUAccumulation();
                            }
                            ImGui::PopItemWidth();
                        }
                    }

                    ImGui::Unindent();
                    ImGui::PopStyleColor();
                    ImGui::TreePop();
                }
                ImGui::PopID();
        };

        // 1. Imported model clusters (collapsible folders with folder-level actions)
        for (size_t ci = 0; ci < import_clusters.size(); ++ci) {
            const auto& cluster = import_clusters[ci];
            ImGui::PushID(static_cast<int>(ci + 50000));
            bool cluster_has_selected = false;
            for (std::size_t idx : cluster.indices) {
                if (sel.selected.type == SelectableType::Object &&
                    sel.selected.name == mesh_ui_cache[idx].first) {
                    cluster_has_selected = true;
                    break;
                }
            }
            if ((smart_state.reveal_requested && cluster_has_selected) || filter.IsActive()) {
                ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            }
            const ImVec2 ipos = ImGui::GetCursorScreenPos();
            UI::OutlinerSmart::drawMiniIcon(ImGui::GetWindowDrawList(),
                                            UI::OutlinerSmart::MiniIcon::ImportFolder,
                                            ImVec2(ipos.x, ipos.y + 1.0f), 14.0f,
                                            IM_COL32(140, 195, 245, 235));
            ImGui::Dummy(ImVec2(16.0f, 14.0f));
            ImGui::SameLine(0.0f, 2.0f);
            const std::string folder_label = cluster.prefix + " (" +
                                             std::to_string(cluster.indices.size()) + ")###impfolder";
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.74f, 0.88f, 1.0f, 1.0f));
            const bool folder_open = ImGui::TreeNodeEx(folder_label.c_str(),
                                                       ImGuiTreeNodeFlags_SpanAvailWidth |
                                                       ImGuiTreeNodeFlags_OpenOnArrow);
            ImGui::PopStyleColor();
            if (ImGui::BeginPopupContextItem()) {
                std::vector<std::string> cluster_names;
                cluster_names.reserve(cluster.indices.size());
                for (std::size_t idx : cluster.indices) {
                    cluster_names.push_back(mesh_ui_cache[idx].first);
                }
                if (ImGui::MenuItem("Batch Rename Group...")) {
                    UI::ObjectRenamePopup::openBatch(cluster_names);
                }
                if (ImGui::MenuItem("Show All in Group")) {
                    for (const auto& n : cluster_names) setHierarchyObjectVisibility(n, true);
                }
                if (ImGui::MenuItem("Hide All in Group")) {
                    for (const auto& n : cluster_names) setHierarchyObjectVisibility(n, false);
                }
                if (ImGui::MenuItem("Lock All in Group")) {
                    for (const auto& n : cluster_names) rtapi::setObjectLocked(n, true);
                }
                if (ImGui::MenuItem("Unlock All in Group")) {
                    for (const auto& n : cluster_names) rtapi::setObjectLocked(n, false);
                }
                ImGui::EndPopup();
            }
            if (folder_open) {
                for (std::size_t idx : cluster.indices) {
                    drawObjectRow(idx);
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }

        // 2. Standalone user objects
        for (const std::size_t cache_index : standalone_indices) {
            drawObjectRow(cache_index);
        }

        // 3. SplineObjects (filtered, pending-delete aware, vector icon, right-click rename)
        for (size_t spline_index = 0; spline_index < spline_ui_cache.size(); ++spline_index) {
            auto& entry = spline_ui_cache[spline_index];
            const std::string& name = entry.first;
            if (ctx.scene.isEditorPendingDeleteObjectName(name)) continue;
            if (filter.IsActive() && !filter.PassFilter(name.c_str())) continue;
            if (!UI::OutlinerSmart::passesSmartFilter(ctx.scene, name, true,
                                                      UI::OutlinerSmart::ObjectKind::Spline,
                                                      smart_state.filter_kind)) {
                continue;
            }
            auto spline = entry.second.second;
            SelectableItem spline_item;
            spline_item.type = SelectableType::Object;
            spline_item.name = name;
            spline_item.object_index = entry.second.first;
            spline_item.spline_object = spline;
            const bool spline_selected = sel.isSelected(spline_item);

            ImGui::PushID(static_cast<int>(spline_index + 100000));
            UI::OutlinerSmart::drawObjectKindIcon(UI::OutlinerSmart::ObjectKind::Spline, 14.0f);
            ImGui::SameLine(0.0f, 3.0f);
            ImGuiTreeNodeFlags spline_flags = ImGuiTreeNodeFlags_Leaf |
                ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth;
            if (spline_selected) spline_flags |= ImGuiTreeNodeFlags_Selected;
            ImGui::PushStyleColor(ImGuiCol_Text, spline_selected
                ? ImVec4(0.25f, 1.0f, 0.85f, 1.0f)
                : ImVec4(0.65f, 0.9f, 0.85f, 1.0f));
            const std::string splineLabel = name +
                (spline->skin_display.enabled ? "  [Skin]" : "");
            ImGui::TreeNodeEx(splineLabel.c_str(), spline_flags);
            ImGui::PopStyleColor();
            if (smart_state.reveal_requested && spline_selected) {
                ImGui::SetScrollHereY(0.5f);
            }
            if (ImGui::IsItemClicked()) {
                if (ImGui::GetIO().KeyCtrl) {
                    sel.isSelected(spline_item) ? sel.removeFromSelection(spline_item)
                                                : sel.addToSelection(spline_item);
                } else {
                    sel.selectObject(spline, entry.second.first, name);
                }
            }
            if (ImGui::BeginPopupContextItem()) {
                if (ImGui::MenuItem("Rename...", "F2")) {
                    sel.selectObject(spline, entry.second.first, name);
                    UI::ObjectRenamePopup::open(name);
                }
                ImGui::EndPopup();
            }
            ImGui::PopID();
        }

        // 4. Runtime / Generated transient objects (collapsed by default so user scenes stay clean)
        if (!runtime_indices.empty()) {
            ImGui::Separator();
            if (smart_state.filter_kind == UI::OutlinerSmart::FilterKind::Runtime) {
                ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            }
            UI::OutlinerSmart::drawObjectKindIcon(UI::OutlinerSmart::ObjectKind::RuntimeGenerated, 14.0f);
            ImGui::SameLine(0.0f, 3.0f);
            const std::string rt_label = "Runtime / Generated (" +
                                         std::to_string(runtime_indices.size()) + ")###runtime_bucket";
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.62f, 0.72f, 0.86f, 0.90f));
            const bool rt_open = ImGui::TreeNodeEx(rt_label.c_str(),
                                                   ImGuiTreeNodeFlags_SpanAvailWidth |
                                                   ImGuiTreeNodeFlags_OpenOnArrow);
            ImGui::PopStyleColor();
            if (rt_open) {
                for (const std::size_t cache_index : runtime_indices) {
                    drawObjectRow(cache_index);
                }
                ImGui::TreePop();
            }
        }
        smart_state.reveal_requested = false;
        ImGui::TreePop();
    }

    AudioUI::drawHierarchy(ctx);
    ImGui::EndChild(); // End HierarchyTree
    UI::ObjectRenamePopup::handleHotkey(ctx);
    UI::ObjectRenamePopup::draw(ctx);
    
    // --- VERTICAL RESIZE SPLITTER ---
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(1, 1, 1, 0.05f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.1f, 0.9f, 0.8f, 0.4f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.1f, 0.9f, 0.8f, 0.6f));
    
    ImGui::Button("##H_Splitter", ImVec2(-1, 5)); // Thin horizontal bar
    if (ImGui::IsItemActive()) {
        hierarchy_panel_height += ImGui::GetIO().MouseDelta.y;
    }
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar();
    ImGui::Spacing();

    // ─────────────────────────────────────────────────────────────────────────
    // Selection Properties (Compact - Camera/Light only)
    // ─────────────────────────────────────────────────────────────────────────
    if (sel.hasSelection()) {
        {

            // Header with type and name + delete button
            const char* typeIcon = "[?]";
            ImVec4 typeColor = ImVec4(1, 1, 1, 1);
            switch (sel.selected.type) {
            case SelectableType::Camera: typeIcon = "[CAM]"; typeColor = ImVec4(0.4f, 0.8f, 1.0f, 1.0f); break;
            case SelectableType::Light: typeIcon = "[*]"; typeColor = ImVec4(1.0f, 0.9f, 0.4f, 1.0f); break;
            case SelectableType::Object: typeIcon = "[M]"; typeColor = ImVec4(0.7f, 0.8f, 0.9f, 1.0f); break;
            case SelectableType::VDBVolume: typeIcon = "[VOL]"; typeColor = ImVec4(1.0f, 0.5f, 0.0f, 1.0f); break;
            case SelectableType::GasVolume: typeIcon = "[GAS]"; typeColor = ImVec4(0.0f, 1.0f, 1.0f, 1.0f); break;
            case SelectableType::ParticleSystem: typeIcon = "[PART]"; typeColor = ImVec4(0.45f, 0.95f, 1.0f, 1.0f); break;
            case SelectableType::SimulationDomain: typeIcon = "[DOM]"; typeColor = ImVec4(0.50f, 0.78f, 1.0f, 1.0f); break;
            case SelectableType::ParticleEmitter: typeIcon = "[EMIT]"; typeColor = ImVec4(1.0f, 0.62f, 0.22f, 1.0f); break;
            case SelectableType::World: typeIcon = "[W]"; typeColor = ImVec4(1.0f, 0.7f, 1.0f, 1.0f); break;
            default: break;
            }
            ImGui::TextColored(typeColor, "%s %s", typeIcon, sel.selected.name.c_str());
            ImGui::TextDisabled("Active selection details and contextual editing controls.");

            // Gizmo, Rename and Delete not applicable for World (environment can't be transformed or deleted)
            if (sel.selected.type != SelectableType::World) {
                ImGui::Checkbox("Gizmo", &sel.show_gizmo);
                if (sel.selected.type == SelectableType::Object && !sel.selected.name.empty()) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Rename##SelectionHeaderRename")) {
                        UI::ObjectRenamePopup::open(sel.selected.name);
                    }
                }
                ImGui::SameLine();
                UIWidgets::PushControlSurfaceStyle(ImVec4(1.0f, 0.42f, 0.38f, 1.0f));
                if (UIWidgets::IconActionButton("DeleteSelectionQuick", UIWidgets::IconType::Stop, "",
                    false, ImVec4(1.0f, 0.42f, 0.38f, 1.0f), ImVec2(38.0f, 34.0f),
                    "Delete the current selection.")) {
                    triggerDelete(ctx);
                }
                UIWidgets::PopControlSurfaceStyle();
            }

            // ─────────────────────────────────────────────────────────────────
            // MANUAL TRANSFORM CONTROLS (POS / ROT / SCALE)
            // ─────────────────────────────────────────────────────────────────
            if (sel.selected.type != SelectableType::World &&
                (sel.selected.type == SelectableType::Object || sel.selected.type == SelectableType::Light ||
                 sel.selected.type == SelectableType::Camera || sel.selected.type == SelectableType::VDBVolume ||
                 sel.selected.type == SelectableType::GasVolume || sel.selected.type == SelectableType::ForceField ||
                 sel.selected.type == SelectableType::CameraTarget ||
                 sel.selected.type == SelectableType::SimulationDomain))
            {
                    ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1.0f), "Transform");

                    static bool lock_scale = false;

                    // The fields below are written back whole (pos+rot+scale) on any
                    // edit, so they must show the object's live transform, not the
                    // copy taken at selection time.
                    if (sel.selected.type == SelectableType::Object) {
                        sel.syncObjectTransformFromHandle();
                    }

                    bool transform_changed = false;
                    ImGui::PushItemWidth(std::max(100.0f, ImGui::GetContentRegionAvail().x - 60.0f));

                    if (ImGui::DragFloat3("Pos", &sel.selected.position.x, 0.1f)) transform_changed = true;
                    if (ImGui::DragFloat3("Rot", &sel.selected.rotation.x, 1.0f)) transform_changed = true;

                    Vec3 old_scale = sel.selected.scale;
                    if (ImGui::DragFloat3("Scl", &sel.selected.scale.x, 0.05f)) {
                        transform_changed = true;

                        if (lock_scale) {
                            float ratio = 1.0f;
                            float delta = 0.0f;

                            if (sel.selected.scale.x != old_scale.x) {
                                if (old_scale.x != 0.0f) ratio = sel.selected.scale.x / old_scale.x;
                                else delta = sel.selected.scale.x - old_scale.x;
                            } else if (sel.selected.scale.y != old_scale.y) {
                                if (old_scale.y != 0.0f) ratio = sel.selected.scale.y / old_scale.y;
                                else delta = sel.selected.scale.y - old_scale.y;
                            } else if (sel.selected.scale.z != old_scale.z) {
                                if (old_scale.z != 0.0f) ratio = sel.selected.scale.z / old_scale.z;
                                else delta = sel.selected.scale.z - old_scale.z;
                            }

                            if (ratio != 1.0f) {
                                sel.selected.scale = old_scale * ratio;
                            } else if (delta != 0.0f) {
                                sel.selected.scale.x = old_scale.x + delta;
                                sel.selected.scale.y = old_scale.y + delta;
                                sel.selected.scale.z = old_scale.z + delta;
                            }
                        }
                    }

                    ImGui::PopItemWidth();
                    ImGui::SameLine();

                    ImGui::PushStyleColor(ImGuiCol_Button, lock_scale ? ImVec4(0.3f, 0.6f, 0.3f, 1.0f) : ImVec4(0.3f, 0.3f, 0.3f, 1.0f));
                    if (ImGui::Button(lock_scale ? " L " : " U ")) {
                        lock_scale = !lock_scale;
                    }
                    ImGui::PopStyleColor();
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Uniform Scale Lock (L=Locked, U=Unlocked)");

                    if (transform_changed) {
                        for (auto& item : sel.multi_selection) {
                            // Apply same modified absolute transform
                            item.position = sel.selected.position;
                            item.rotation = sel.selected.rotation;
                            item.scale = sel.selected.scale;

                            if (item.type == SelectableType::Object && item.spline_object &&
                                item.spline_object->transform) {
                                item.spline_object->transform->setPivotMatrix(
                                    Matrix4x4::fromTRS(item.position, item.rotation, item.scale));
                                item.has_cached_aabb = false;
                            } else if (item.type == SelectableType::Object && item.object) {
                                auto transform = item.object->getTransformHandle();
                                if (transform) {
                                    transform->setPivotMatrix(Matrix4x4::fromTRS(item.position, item.rotation, item.scale));
                                    if (ctx.backend_ptr && ctx.backend_ptr->isUsingTLAS()) {
                                        ctx.backend_ptr->updateObjectTransform(item.object->getNodeName(), transform->base);
                                    } else {
                                        item.object->updateTransformedVertices();
                                    }
                                }
                            } else if (item.type == SelectableType::Light && item.light) {
                                item.light->position = item.position;
                            } else if (item.type == SelectableType::Camera && item.camera) {
                                Vec3 delta = item.position - item.camera->lookfrom;
                                item.camera->lookfrom = item.position;
                                item.camera->lookat = item.camera->lookat + delta;
                                item.camera->update_camera_vectors();
                            } else if (item.type == SelectableType::CameraTarget && item.camera) {
                                item.camera->lookat = item.position;
                                item.camera->update_camera_vectors();
                            } else if (item.type == SelectableType::VDBVolume && item.vdb_volume) {
                                item.vdb_volume->setPosition(item.position);
                                item.vdb_volume->setRotation(item.rotation);
                                item.vdb_volume->setScale(item.scale);
                            } else if (item.type == SelectableType::GasVolume && item.gas_volume) {
                                item.gas_volume->setPosition(item.position);
                                item.gas_volume->setRotation(item.rotation);
                                item.gas_volume->setScale(item.scale);
                            } else if (item.type == SelectableType::ForceField && item.force_field) {
                                item.force_field->position = item.position;
                                item.force_field->rotation = item.rotation;
                                item.force_field->scale = item.scale;
                            } else if (item.type == SelectableType::SimulationDomain &&
                                       item.particle_system_index >= 0 &&
                                       item.particle_system_index < static_cast<int>(ctx.scene.particle_systems.size())) {
                                auto& system = ctx.scene.particle_systems[static_cast<std::size_t>(item.particle_system_index)];
                                if (system.runtime &&
                                    item.simulation_domain_index >= 0 &&
                                    item.simulation_domain_index < static_cast<int>(system.runtime->gridDomains().size())) {
                                    auto& domain = system.runtime->gridDomains()[static_cast<std::size_t>(item.simulation_domain_index)];
                                    const Vec3 half_extent = Vec3::max(item.scale * 0.5f, Vec3(0.001f));
                                    domain.source_mode = RayTrophiSim::SimulationGridDomainSourceMode::ManualBox;
                                    domain.source_name.clear();
                                    domain.bounds_min = item.position - half_extent;
                                    domain.bounds_max = item.position + half_extent;
                                    domain.name = item.name.empty() ? domain.name : item.name;
                                    // Same rule as the viewport gizmo: the ManualBox
                                    // overlay and the RT volume read the runtime domain
                                    // STATE, which only synchronizeGridDomains() writes.
                                    // Without this the numbers change and nothing moves
                                    // until the next sim step (never, while parked).
                                    system.runtime->synchronizeGridDomainsNow();
                                    ctx.scene.clearSimFrameCache();
                                    ctx.scene.requestSimulationTimelineRenderResync();
                                }
                            }
                        }

                        // Trigger global visual updates
                        extern bool g_bvh_rebuild_pending;
                        if (sel.selected.type == SelectableType::Object) {
                            g_bvh_rebuild_pending = true;
                            sel.selected.has_cached_aabb = false;
                            if (ctx.backend_ptr) ctx.backend_ptr->updateGeometry(ctx.scene.world.objects);
                        } else if (sel.selected.type == SelectableType::Light) {
                            if (ctx.backend_ptr) ctx.backend_ptr->setLights(ctx.scene.lights);
                        } else if (sel.selected.type == SelectableType::Camera || sel.selected.type == SelectableType::CameraTarget) {
                            if (ctx.backend_ptr && sel.selected.camera) ctx.renderer.syncCameraToBackend(*sel.selected.camera);
                        } else if (sel.selected.type == SelectableType::VDBVolume) {
                            SceneUI::syncVDBVolumesToGPU(ctx);
                        } else if (sel.selected.type == SelectableType::GasVolume) {
                            ctx.renderer.updateBackendGasVolumes(ctx.scene);
                        }

                        if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
                        ctx.renderer.resetCPUAccumulation();
                        ProjectManager::getInstance().markModified();
                    }

                    if (sel.selected.type == SelectableType::Object &&
                        (sel.selected.object || sel.selected.spline_object) &&
                        (sel.multi_selection.size() == 1 || sel.selected.spline_object)) {
                        ImGui::Separator();
                        ImGui::TextColored(ImVec4(0.85f, 0.72f, 0.35f, 1.0f), "Pivot");

                        const bool pivot_button_active = pivot_edit_mode;
                        if (pivot_button_active) {
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.85f, 0.55f, 0.18f, 1.0f));
                        }
                        if (ImGui::Button("Edit Pivot")) {
                            pivot_edit_mode = !pivot_edit_mode;
                        }
                        if (pivot_button_active) {
                            ImGui::PopStyleColor();
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Move pivot with gizmo only");

                        ImGui::SameLine();
                        if (ImGui::Button("Center Pivot")) {
                            if (sel.selected.spline_object && sel.selected.spline_object->transform) {
                                AABB bounds;
                                if (sel.selected.spline_object->bounding_box(0.0f, 0.0f, bounds)) {
                                    const Vec3 center = (bounds.min + bounds.max) * 0.5f;
                                    const Matrix4x4 geometryTransform =
                                        sel.selected.spline_object->transform->getFinal();
                                    sel.selected.spline_object->transform->setPivotOffset(
                                        geometryTransform.inverse().transform_point(center), true);
                                    sel.updatePositionFromSelection();
                                }
                            } else if (sel.selected.object) {
                                std::string object_name = !sel.selected.name.empty()
                                    ? sel.selected.name : sel.selected.object->getNodeName();
                                if (object_name.empty()) object_name = "Unnamed";
                                recenterObjectPivotToBoundsCenter(ctx, object_name);
                            }
                            pivot_edit_mode = false;
                            ProjectManager::getInstance().markModified();
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Center pivot to geometry bounds");

                        Vec3 pivot_world = sel.selected.position;
                        if (ImGui::DragFloat3("Pivot Pos", &pivot_world.x, 0.1f)) {
                            if (sel.selected.spline_object && sel.selected.spline_object->transform) {
                                const Matrix4x4 geometryTransform =
                                    sel.selected.spline_object->transform->getFinal();
                                sel.selected.spline_object->transform->setPivotOffset(
                                    geometryTransform.inverse().transform_point(pivot_world), true);
                                sel.updatePositionFromSelection();
                            } else if (sel.selected.object) {
                                std::string object_name = !sel.selected.name.empty()
                                    ? sel.selected.name : sel.selected.object->getNodeName();
                                if (object_name.empty()) object_name = "Unnamed";
                                moveObjectPivot(ctx, object_name, pivot_world - sel.selected.position);
                            }
                            ProjectManager::getInstance().markModified();
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Set pivot world position directly");
                    }
                    else if (sel.multi_selection.size() == 1 &&
                             ((sel.selected.type == SelectableType::VDBVolume && sel.selected.vdb_volume) ||
                              (sel.selected.type == SelectableType::GasVolume && sel.selected.gas_volume))) {
                        ImGui::Separator();
                        ImGui::TextColored(ImVec4(0.85f, 0.72f, 0.35f, 1.0f), "Pivot");

                        const bool pivot_button_active = pivot_edit_mode;
                        if (pivot_button_active) {
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.85f, 0.55f, 0.18f, 1.0f));
                        }
                        if (ImGui::Button("Edit Pivot")) {
                            pivot_edit_mode = !pivot_edit_mode;
                        }
                        if (pivot_button_active) {
                            ImGui::PopStyleColor();
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Move pivot with gizmo only");

                        ImGui::SameLine();
                        if (ImGui::Button("Center Pivot")) {
                            AABB bounds;
                            bool has_bounds = false;
                            if (sel.selected.type == SelectableType::VDBVolume && sel.selected.vdb_volume) {
                                bounds = sel.selected.vdb_volume->getWorldBounds();
                                has_bounds = true;
                            } else if (sel.selected.type == SelectableType::GasVolume && sel.selected.gas_volume) {
                                Vec3 bmin, bmax;
                                sel.selected.gas_volume->getWorldBounds(bmin, bmax);
                                bounds = AABB(bmin, bmax);
                                has_bounds = true;
                            }

                            if (has_bounds) {
                                Vec3 target_pivot_world = (bounds.min + bounds.max) * 0.5f;
                                if (sel.selected.type == SelectableType::VDBVolume && sel.selected.vdb_volume) {
                                    Vec3 local = sel.selected.vdb_volume->getTransform().inverse().transform_point(target_pivot_world);
                                    sel.selected.vdb_volume->setPivotOffset(local);
                                    SceneUI::syncVDBVolumesToGPU(ctx);
                                } else if (sel.selected.type == SelectableType::GasVolume && sel.selected.gas_volume) {
                                    Vec3 local = sel.selected.gas_volume->getTransform().inverse().transform_point(target_pivot_world);
                                    sel.selected.gas_volume->setPivotOffset(local);
                                    ctx.renderer.updateBackendGasVolumes(ctx.scene);
                                }
                                ctx.selection.updatePositionFromSelection();
                                pivot_edit_mode = false;
                                if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
                                ctx.renderer.resetCPUAccumulation();
                                ProjectManager::getInstance().markModified();
                            }
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Center pivot to bounds center");

                        Vec3 pivot_world = sel.selected.position;
                        if (ImGui::DragFloat3("Pivot Pos", &pivot_world.x, 0.1f)) {
                            if (sel.selected.type == SelectableType::VDBVolume && sel.selected.vdb_volume) {
                                Vec3 local = sel.selected.vdb_volume->getTransform().inverse().transform_point(pivot_world);
                                sel.selected.vdb_volume->setPivotOffset(local);
                                SceneUI::syncVDBVolumesToGPU(ctx);
                            } else if (sel.selected.type == SelectableType::GasVolume && sel.selected.gas_volume) {
                                Vec3 local = sel.selected.gas_volume->getTransform().inverse().transform_point(pivot_world);
                                sel.selected.gas_volume->setPivotOffset(local);
                                ctx.renderer.updateBackendGasVolumes(ctx.scene);
                            }
                            ctx.selection.updatePositionFromSelection();
                            if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
                            ctx.renderer.resetCPUAccumulation();
                            ProjectManager::getInstance().markModified();
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Set pivot world position directly");
                    }
            } // End transform block




            // Custom Keyframe Buttons Helper (Draws Diamond Shape Manually)
            auto KeyframeButton = [&](const char* id, bool keyed) -> bool {
                ImGui::PushID(id);
                float s = ImGui::GetFrameHeight();
                ImVec2 pos = ImGui::GetCursorScreenPos();
                bool clicked = ImGui::InvisibleButton("kbtn", ImVec2(s, s));

                ImU32 bg = keyed ? IM_COL32(255, 200, 0, 255) : IM_COL32(40, 40, 40, 255);
                ImU32 border = IM_COL32(180, 180, 180, 255);

                if (ImGui::IsItemHovered()) {
                    border = IM_COL32(255, 255, 255, 255);
                    bg = keyed ? IM_COL32(255, 220, 50, 255) : IM_COL32(70, 70, 70, 255);
                }

                ImDrawList* dl = ImGui::GetWindowDrawList();
                float cx = pos.x + s * 0.5f;
                float cy = pos.y + s * 0.5f;
                float r = s * 0.22f;

                ImVec2 p[4] = {
                    ImVec2(cx, cy - r),
                    ImVec2(cx + r, cy),
                    ImVec2(cx, cy + r),
                    ImVec2(cx - r, cy)
                };

                dl->AddQuadFilled(p[0], p[1], p[2], p[3], bg);
                dl->AddQuad(p[0], p[1], p[2], p[3], border, 1.0f);

                ImGui::PopID();
                return clicked;
                };

            // CAMERA PROPERTIES
            if (sel.selected.type == SelectableType::Camera && sel.selected.camera) {
                auto& cam = *sel.selected.camera;
                LensWeatherUI::draw(ctx, cam);
                ImGui::Separator();

                // Helper lambda for camera per-property keyframes
                auto insertCamKey = [&](const std::string& prop_name,
                    bool key_pos, bool key_target, bool key_fov, bool key_focus, bool key_aperture) {
                        int current_frame = ctx.render_settings.animation_current_frame;
                        std::string cam_name = cam.nodeName.empty() ? "Camera" : cam.nodeName;
                        if (cam.nodeName.empty()) cam.nodeName = cam_name;

                        auto& track = ctx.scene.timeline.tracks[cam_name];

                        // TOGGLE BEHAVIOR: Check if property is already keyed, if so remove it
                        for (auto it = track.keyframes.begin(); it != track.keyframes.end(); ++it) {
                            if (it->frame == current_frame && it->has_camera) {
                                bool removed = false;
                                if (key_pos && it->camera.has_position) { it->camera.has_position = false; removed = true; }
                                if (key_target && it->camera.has_target) { it->camera.has_target = false; removed = true; }
                                if (key_fov && it->camera.has_fov) { it->camera.has_fov = false; removed = true; }
                                if (key_focus && it->camera.has_focus) { it->camera.has_focus = false; removed = true; }
                                if (key_aperture && it->camera.has_aperture) { it->camera.has_aperture = false; removed = true; }

                                if (removed) {
                                    // Check if keyframe is now empty
                                    bool hasAny = it->camera.has_position || it->camera.has_target ||
                                        it->camera.has_fov || it->camera.has_focus || it->camera.has_aperture;
                                    if (!hasAny) {
                                        it->has_camera = false;
                                        if (!it->has_transform && !it->has_light && !it->has_material && !it->has_world) {
                                            track.keyframes.erase(it);
                                        }
                                    }
                                    SCENE_LOG_INFO("Removed " + prop_name + " keyframe at frame " + std::to_string(current_frame));
                                    return;
                                }
                            }
                        }

                        // Not keyed - add new keyframe
                        Keyframe kf(current_frame);
                        kf.has_camera = true;
                        kf.camera.has_position = key_pos;
                        kf.camera.has_target = key_target;
                        kf.camera.has_fov = key_fov;
                        kf.camera.has_focus = key_focus;
                        kf.camera.has_aperture = key_aperture;
                        kf.camera.position = cam.lookfrom;
                        kf.camera.target = cam.lookat;
                        kf.camera.fov = (float)cam.vfov;
                        kf.camera.focus_distance = cam.focus_dist;
                        kf.camera.lens_radius = cam.lens_radius;

                        bool found = false;
                        for (auto& existing : track.keyframes) {
                            if (existing.frame == current_frame) {
                                existing.has_camera = true;
                                if (key_pos) { existing.camera.has_position = true; existing.camera.position = kf.camera.position; }
                                if (key_target) { existing.camera.has_target = true; existing.camera.target = kf.camera.target; }
                                if (key_fov) { existing.camera.has_fov = true; existing.camera.fov = kf.camera.fov; }
                                if (key_focus) { existing.camera.has_focus = true; existing.camera.focus_distance = kf.camera.focus_distance; }
                                if (key_aperture) { existing.camera.has_aperture = true; existing.camera.lens_radius = kf.camera.lens_radius; }
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            track.keyframes.push_back(kf);
                            std::sort(track.keyframes.begin(), track.keyframes.end(),
                                [](const Keyframe& a, const Keyframe& b) { return a.frame < b.frame; });
                        }
                        SCENE_LOG_INFO("Added " + prop_name + " keyframe at frame " + std::to_string(current_frame));
                    };

                // Check if camera property is keyed at current frame
                auto isCamKeyed = [&](bool check_pos, bool check_target, bool check_fov, bool check_focus, bool check_aperture) -> bool {
                    std::string cam_name = cam.nodeName.empty() ? "Camera" : cam.nodeName;
                    auto it = ctx.scene.timeline.tracks.find(cam_name);
                    if (it == ctx.scene.timeline.tracks.end()) return false;
                    int cf = ctx.render_settings.animation_current_frame;
                    for (auto& kf : it->second.keyframes) {
                        if (kf.frame == cf && kf.has_camera) {
                            if (check_pos && kf.camera.has_position) return true;
                            if (check_target && kf.camera.has_target) return true;
                            if (check_fov && kf.camera.has_fov) return true;
                            if (check_focus && kf.camera.has_focus) return true;
                            if (check_aperture && kf.camera.has_aperture) return true;
                        }
                    }
                    return false;
                    };

                // Position with Smart Slider
                Vec3 pos = cam.lookfrom;
                bool posKeyed = isCamKeyed(true, false, false, false, false);
                // Note: DrawSmartFloat handles 1 float, here we have 3 (DragFloat3). 
                // Currently DrawSmartFloat does not support Float3. We will keep DragFloat3 for vectors for now
                // Reverting Position change plan as DrawSmartFloat is for single floats.
                if (KeyframeButton("##CPos", posKeyed)) { insertCamKey("Position", true, false, false, false, false); }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(posKeyed ? "REMOVE Position key" : "ADD Position key");
                ImGui::SameLine();
                if (ImGui::DragFloat3("Position##cam", &pos.x, 0.1f)) {
                    Vec3 delta = pos - cam.lookfrom;
                    cam.lookfrom = pos;
                    cam.lookat = cam.lookat + delta;
                    cam.update_camera_vectors();
                    sel.selected.position = pos;
                    if (ctx.backend_ptr) {
                        ctx.renderer.syncCameraToBackend(cam);
                        ctx.backend_ptr->resetAccumulation();
                    }
                }

                // Target with ◇ key button
                Vec3 target = cam.lookat;
                bool targetKeyed = isCamKeyed(false, true, false, false, false);
                if (KeyframeButton("##CTgt", targetKeyed)) { insertCamKey("Target", false, true, false, false, false); }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(targetKeyed ? "REMOVE Target key" : "ADD Target key");
                ImGui::SameLine();
                if (ImGui::DragFloat3("Target", &target.x, 0.1f)) {
                    cam.lookat = target;
                    cam.update_camera_vectors();
                }

                ImGui::Separator();
                
                // ═══════════════════════════════════════════════════════════════════════════
                // CAMERA MODE SELECTOR (TOP - Controls what's visible below)
                // ═══════════════════════════════════════════════════════════════════════════
                // Mode determines complexity: Auto (simple), Pro (full control), Cinema (effects)
                {
                    ImGui::TextColored(ImVec4(0.9f, 0.8f, 0.4f, 1.0f), "Camera Mode");
                    
                    // Styled mode buttons (like radio buttons but prettier)
                    float btn_width = (ImGui::GetContentRegionAvail().x - 8) / 3.0f;
                    int current_mode = static_cast<int>(cam.camera_mode);
                    
                    auto ModeButton = [&](const char* label, int mode, ImVec4 color) -> bool {
                        bool selected = (current_mode == mode);
                        if (selected) {
                            ImGui::PushStyleColor(ImGuiCol_Button, color);
                            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(color.x + 0.1f, color.y + 0.1f, color.z + 0.1f, 1.0f));
                        } else {
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.2f, 0.2f, 0.25f, 1.0f));
                            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.3f, 0.3f, 0.35f, 1.0f));
                        }
                        bool clicked = ImGui::Button(label, ImVec2(btn_width, 0));
                        ImGui::PopStyleColor(2);
                        return clicked;
                    };
                    
                    if (ModeButton("Auto", 0, ImVec4(0.2f, 0.6f, 0.3f, 1.0f))) {
                        cam.camera_mode = CameraMode::Auto;
                        cam.auto_exposure = true;
                        cam.enable_chromatic_aberration = false;
                        cam.enable_vignetting = false;
                        cam.enable_camera_shake = false;
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                        ctx.renderer.resetCPUAccumulation();
                        ProjectManager::getInstance().markModified();
                    }
                    ImGui::SameLine(0, 4);
                    if (ModeButton("Pro", 1, ImVec4(0.3f, 0.5f, 0.8f, 1.0f))) {
                        cam.camera_mode = CameraMode::Pro;
                        cam.auto_exposure = false;
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                        ctx.renderer.resetCPUAccumulation();
                        ProjectManager::getInstance().markModified();
                    }
                    ImGui::SameLine(0, 4);
                    if (ModeButton("Cinema", 2, ImVec4(0.7f, 0.4f, 0.2f, 1.0f))) {
                        cam.camera_mode = CameraMode::Cinema;
                        cam.auto_exposure = false;
                        cam.enable_vignetting = true;
                        cam.vignetting_amount = 0.3f;
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                        ctx.renderer.resetCPUAccumulation();
                        ProjectManager::getInstance().markModified();
                    }
                    
                    // Mode description
                    const char* mode_desc[] = {
                        "Simple controls, automatic settings",
                        "Full manual control for professionals", 
                        "Cinematic effects & lens simulation"
                    };
                    ImGui::TextDisabled("%s", mode_desc[current_mode]);
                }
                
                ImGui::Separator();
                ImGui::Spacing();
                
                // ── DISTINCT INPUT FIELD STYLING FOR CAMERA PROPERTIES ────────────────
                ImVec4 camFrameBg = ImVec4(0.12f, 0.12f, 0.15f, 1.0f);
                ImVec4 camFrameBgHovered = ImVec4(0.18f, 0.20f, 0.25f, 1.0f);
                ImVec4 camFrameBgActive = ImVec4(0.22f, 0.25f, 0.30f, 1.0f);
                ImVec4 camSliderGrab = ImVec4(0.4f, 0.6f, 0.8f, 1.0f);
                ImVec4 camSliderGrabActive = ImVec4(0.5f, 0.7f, 0.9f, 1.0f);
                ImVec4 camBorder = ImVec4(0.35f, 0.38f, 0.45f, 0.8f);
                float camFrameRounding = 3.0f;
                
                if (ThemeManager::instance().getIconSettings().overridePanelAccentsWithTheme) {
                    const auto& curTheme = ThemeManager::instance().current();
                    camFrameBg = curTheme.colors.surface;
                    camFrameBgHovered = UIWidgets::ScaleColor(curTheme.colors.surface, 1.3f);
                    camFrameBgActive = UIWidgets::ScaleColor(curTheme.colors.surface, 1.5f);
                    camSliderGrab = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.92f);
                    camSliderGrabActive = ImVec4((std::min)(1.0f, curTheme.colors.accent.x + 0.10f), (std::min)(1.0f, curTheme.colors.accent.y + 0.10f), (std::min)(1.0f, curTheme.colors.accent.z + 0.10f), 1.0f);
                    camBorder = ImVec4(curTheme.colors.accent.x, curTheme.colors.accent.y, curTheme.colors.accent.z, 0.20f);
                    camFrameRounding = curTheme.style.frameRounding;
                }

                ImGui::PushStyleColor(ImGuiCol_FrameBg, camFrameBg);
                ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, camFrameBgHovered);
                ImGui::PushStyleColor(ImGuiCol_FrameBgActive, camFrameBgActive);
                ImGui::PushStyleColor(ImGuiCol_SliderGrab, camSliderGrab);
                ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, camSliderGrabActive);
                ImGui::PushStyleColor(ImGuiCol_Border, camBorder);
                ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, camFrameRounding);
                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);

                // ═══════════════════════════════════════════════════════════════════════════
                // PRO & CINEMA MODE: Full Camera Controls
                // ═══════════════════════════════════════════════════════════════════════════
                // Show professional controls only in Pro and Cinema modes
                bool show_pro_controls = (cam.camera_mode == CameraMode::Pro || cam.camera_mode == CameraMode::Cinema);
                
                if (show_pro_controls) {
                // ═══════════════════════════════════════════════════════════════════════════
                // CAMERA BODY - Sensor size affects crop factor and ISO limits
                // ═══════════════════════════════════════════════════════════════════════════
                // Use member index instead of static local
                int selected_body = cam.body_preset_index; 
                // Safety check
                if (selected_body < 0 || selected_body >= (int)CameraPresets::CAMERA_BODY_COUNT) selected_body = 0;

                if (ImGui::BeginCombo("Camera Body", CameraPresets::CAMERA_BODIES[selected_body].name)) {
                    for (size_t i = 0; i < CameraPresets::CAMERA_BODY_COUNT; ++i) {
                        bool is_selected = (selected_body == (int)i);
                        std::string label = std::string(CameraPresets::CAMERA_BODIES[i].name);
                        if (i > 0) {
                            label += " (" + std::string(CameraPresets::getSensorTypeName(CameraPresets::CAMERA_BODIES[i].sensor)) + ")";
                        }
                        if (ImGui::Selectable(label.c_str(), is_selected)) {
                            cam.body_preset_index = (int)i;
                            
                            // Apply Body Specs (Sensor Dimensions & ISO Limits)
                            if (i > 0) {
                                const auto& body = CameraPresets::CAMERA_BODIES[i];
                                cam.sensor_width_mm = body.sensor_width_mm;
                                cam.sensor_height_mm = body.sensor_height_mm;
                                
                                // Clamp ISO to camera capabilities
                                if (cam.iso < body.min_iso) cam.iso = body.min_iso;
                                if (cam.iso > body.max_iso) cam.iso = body.max_iso;
                                
                                // Recalculate FOV based on new Sensor Height (Crop Factor)
                                if (cam.use_physical_lens) {
                                    float vfov_rad = 2.0f * std::atan((cam.sensor_height_mm * 0.5f) / cam.focal_length_mm);
                                    cam.vfov = vfov_rad * (180.0f / 3.14159265f);
                                    cam.fov = cam.vfov;
                                }
                                cam.update_camera_vectors(); 
                                
                                cam.markDirty();
                            }
                        }
                        if (is_selected) ImGui::SetItemDefaultFocus();
                        if (ImGui::IsItemHovered() && i > 0) {
                            ImGui::SetTooltip("%s - %s\nCrop: %.2fx\nISO: %d - %d",
                                CameraPresets::CAMERA_BODIES[i].brand,
                                CameraPresets::CAMERA_BODIES[i].description,
                                CameraPresets::CAMERA_BODIES[i].crop_factor,
                                CameraPresets::CAMERA_BODIES[i].min_iso,
                                CameraPresets::CAMERA_BODIES[i].max_iso);
                        }
                    }
                    ImGui::EndCombo();
                }
                
                // Show current specs
                ImGui::TextDisabled("Sensor: %.1f x %.1f mm", cam.sensor_width_mm, cam.sensor_height_mm);
                if (cam.body_preset_index > 0) {
                   ImGui::TextDisabled("Native ISO: %d - %d", 
                       CameraPresets::CAMERA_BODIES[cam.body_preset_index].min_iso,
                       CameraPresets::CAMERA_BODIES[cam.body_preset_index].max_iso);
                }
                
                ImGui::SameLine();
                if (ImGui::Button("Reset to Custom")) {
                     cam.body_preset_index = 0; // Custom
                }
                    ImGui::SameLine();
                    ImGui::TextColored(ImVec4(0.6f, 0.8f, 1.0f, 1.0f), "%.1fx crop",
                        CameraPresets::CAMERA_BODIES[selected_body].crop_factor);
                

                // ═══════════════════════════════════════════════════════════════════════════
                // LENS PRESETS - Photographer-friendly focal length selection
                // ═══════════════════════════════════════════════════════════════════════════
                int selected_lens = cam.lens_preset_index;
                if (selected_lens < 0 || selected_lens >= (int)CameraPresets::LENS_PRESET_COUNT) selected_lens = 0;

                if (ImGui::BeginCombo("Lens Preset", CameraPresets::LENS_PRESETS[selected_lens].name)) {
                     for (int i = 0; i < (int)CameraPresets::LENS_PRESET_COUNT; i++) {
                         const auto& preset = CameraPresets::LENS_PRESETS[i];
                         
                         char label[128];
                         if (preset.is_zoom) {
                             snprintf(label, sizeof(label), "%s (%.0f-%.0fmm)", preset.name, preset.min_mm, preset.max_mm);
                         } else {
                             snprintf(label, sizeof(label), "%s (%.0fmm)", preset.name, preset.focal_mm);
                         }
                         
                         bool is_selected = (selected_lens == i);
                         if (ImGui::Selectable(label, is_selected)) {
                             cam.lens_preset_index = i;
                             selected_lens = i;
                             
                             if (i > 0) {
                                cam.vfov = preset.fov_deg;
                                cam.fov = preset.fov_deg;
                                cam.focal_length_mm = preset.focal_mm;
                             }
                             cam.update_camera_vectors();
                             cam.markDirty();
                         }
                         if (is_selected) ImGui::SetItemDefaultFocus();
                         
                         if (ImGui::IsItemHovered() && i > 0) {
                             if (preset.is_zoom)
                                ImGui::SetTooltip("%s\nZoom Range: %.0f-%.0fmm\nMax Aperture: f/%.1f\n%s", 
                                    preset.brand, preset.min_mm, preset.max_mm, preset.max_aperture, preset.description);
                             else
                                ImGui::SetTooltip("%s\nFocal Length: %.0fmm\nMax Aperture: f/%.1f\n%s", 
                                    preset.brand, preset.focal_mm, preset.max_aperture, preset.description);
                         }
                     }
                     ImGui::EndCombo();
                }

                if (selected_lens > 0) {
                    float current_fov = (float)cam.vfov;
                    float current_mm = 24.0f / (2.0f * tanf(current_fov * 0.5f * 3.14159f / 180.0f));
                    ImGui::SameLine();
                    ImGui::TextColored(ImVec4(0.6f, 1.0f, 0.8f, 1.0f), "%.0fmm", current_mm);
                }
                float fov = (float)cam.vfov;
                // FOV with ◇ key button
                // FOV with Smart Slider
                bool fovKeyed = isCamKeyed(false, false, true, false, false);
                if (SceneUI::DrawSmartFloat("fov", "FOV", &fov, 10.0f, 120.0f, "%.1f", fovKeyed,
                    [&](){ insertCamKey("FOV", false, false, true, false, false); }, 16)) {
                    cam.vfov = fov;
                    cam.fov = fov;
                    cam.update_camera_vectors();
                    selected_lens = 0; // Reset to Custom
                    cam.markDirty();
                }

                // Lens distortion: visible in every mode. It used to have no live
                // control at all while still being saved, restored and written by
                // Auto Lens Characteristics. Same field as camera.set_lens_distortion.
                {
                    const bool autoLens = cam.auto_lens_characteristics &&
                                          cam.camera_mode == CameraMode::Cinema;
                    float dist = cam.distortion;
                    ImGui::BeginDisabled(autoLens);
                    if (ImGui::SliderFloat("Lens Distortion", &dist, -0.5f, 0.5f, "%.3f")) {
                        cam.distortion = dist;
                        cam.markDirty();
                    }
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip(autoLens ?
                            "Set by Cinema Auto Lens Characteristics (turn it off to edit)." :
                            "Radial lens bend of the path-traced image: negative = barrel, "
                            "positive = pincushion, 0 = off. RayFusion does not apply it.");
                    }
                }


                

                ImGui::Separator();

                // ═══════════════════════════════════════════════════════════════════════════
                // ALAN DERINLIGI ANAHTARI
                // ★★★★ Bu onay kutusu 2026-09-06'da geri geldi. Eskiden tek
                //   kapali-anahtar "aciklik = 0" idi ve o bir DEGER degil
                //   SENTINEL'di: f-stop kadrani fiziksel bir buyukluk uretir,
                //   hicbir f-sayisi sifir aciklik vermez. Kadrani aciklaga
                //   baglamak, geri donusun tek yolunu yok etti.
                //   ★★ Anahtar aciklaga DOKUNMAZ: kapatip acmak eski
                //   bulanikligi aynen geri getirir.
                // ═══════════════════════════════════════════════════════════════════════════
                if (ImGui::Checkbox("Depth of Field", &cam.depth_of_field)) {
                    // ★ Acilirken aciklik hic yazilmamissa f-sayisindan turet;
                    //   yoksa "actim ama hicbir sey olmadi" sinifi bir kutu
                    //   olurdu (varsayilan kamerada aciklik 0'dir).
                    if (cam.depth_of_field && cam.aperture <= 1e-5f) {
                        cam.setFNumber(cam.fNumber());
                    }
                    cam.markDirty();
                    if (ctx.backend_ptr) {
                        ctx.renderer.syncCameraToBackend(cam);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                    ProjectManager::getInstance().markModified();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Off = pinhole lens (everything sharp).\n"
                                      "The f-stop below keeps driving exposure either way.");
                ImGui::SameLine();
                if (cam.depth_of_field) {
                    ImGui::TextColored(ImVec4(0.55f, 0.85f, 0.55f, 1.0f),
                                       "lens r %.4f", cam.effectiveLensRadius());
                } else {
                    ImGui::TextDisabled("pinhole");
                }

                // ═══════════════════════════════════════════════════════════════════════════
                // F-STOP PRESETS - Photographer-friendly aperture selection
                // ★★ f-sayisi HER ZAMAN aciklagi da yazar (ikisi ayni fiziksel
                //   buyukluk); goruntude bulaniklik olup olmadigina yukaridaki
                //   anahtar karar verir.
                // ═══════════════════════════════════════════════════════════════════════════
                bool fstop_changed = false;

                // FSTOP SELECTION (Dynamic based on Lens Body)
                float limit_min_f = 0.5f;    // Widest (Smallest number) - Custom default
                float limit_max_f = 128.0f;  // Tightest (Largest number) - Custom default

                if (cam.lens_preset_index > 0 && cam.lens_preset_index < (int)CameraPresets::LENS_PRESET_COUNT) {
                    limit_min_f = CameraPresets::LENS_PRESETS[cam.lens_preset_index].max_aperture;
                    limit_max_f = CameraPresets::LENS_PRESETS[cam.lens_preset_index].min_aperture;
                }

                // Combo Box (Presets Filtering)
                if (ImGui::BeginCombo("F-Stop Preset", CameraPresets::FSTOP_PRESETS[cam.fstop_preset_index].name)) {
                    for (size_t i = 0; i < CameraPresets::FSTOP_PRESET_COUNT; ++i) {
                        float f_val = CameraPresets::FSTOP_PRESETS[i].f_number;
                        
                        // Filter: Skip if out of lens range (Always show Custom=0)
                        if (i > 0 && (f_val < limit_min_f - 0.01f || f_val > limit_max_f + 0.01f)) {
                            continue;
                        }

                        bool is_selected = (cam.fstop_preset_index == (int)i);
                        if (ImGui::Selectable(CameraPresets::FSTOP_PRESETS[i].name, is_selected)) {
                            cam.fstop_preset_index = (int)i;

                            // Apply Preset -- ★ tek yazar: aciklik + indeks
                            //   birlikte yazilir, yoksa panelin gosterdigi
                            //   f-sayisi ile pozlamanin okudugu ayrisir.
                            if (cam.fstop_preset_index > 0) {
                                cam.setFNumber(CameraPresets::FSTOP_PRESETS[i].f_number);
                                cam.fstop_preset_index = (int)i;
                            }
                            cam.update_camera_vectors();
                            cam.markDirty();
                            fstop_changed = true;
                        }
                        if (is_selected) ImGui::SetItemDefaultFocus();
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s (f/%.1f)", CameraPresets::FSTOP_PRESETS[i].description, f_val);
                    }
                    ImGui::EndCombo();
                }

                // Manual F-Stop Slider
                // ★★ Burada IKI elmas vardi: bir `KeyframeButton("##CAp")` ve
                //   `DrawSmartFloat`in kendi cizdigi elmas. Ikisi de AYNI isi
                //   yapiyordu (`insertCamKey("Aperture", ...)`) ama farkli
                //   tooltip gosteriyordu, yani ayni eylem iki isimle duruyordu.
                //   Diger satirlar (FOV, Focus Dist) zaten tek elmas kullaniyor;
                //   fazlalik olan sokuldu.
                bool apKeyed = isCamKeyed(false, false, false, false, true);
                
                // ★★★★ Eskiden burada `focal_mm / aperture` vardi: yazma
                //   formulunun (`focal_mm / f * 0.01`) TERSI DEGILDI, yani
                //   combo'dan f/2.8 secince panel f/128'e (ust sinira)
                //   yapisiyordu. Tek okuyucu `fNumber()`.
                float current_f = cam.fNumber();
                current_f = std::max(limit_min_f, std::min(current_f, limit_max_f));

                if (SceneUI::DrawSmartFloat("fstop", "F-Stop", &current_f, limit_min_f, limit_max_f, "f/%.2f", apKeyed,
                    [&](){ insertCamKey("Aperture", false, false, false, false, true); }, 16)) {
                    // ★ `setFNumber` presete oturuyorsa indeksi de oturtur;
                    //   oturmuyorsa Custom (0) yazar. Elle yazilan iki satirlik
                    //   formul boylece ortadan kalkti.
                    cam.setFNumber(current_f);
                    cam.markDirty();
                    fstop_changed = true;
                }
                
                // Sync F-Stop change to exposure mode
                if (fstop_changed) {
                    cam.use_physical_exposure = true;
                    if (ctx.backend_ptr) {
                        ctx.renderer.syncCameraToBackend(cam);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                    // ★★ HUD ucgeninin yaptigi gibi: pozlama carpani post
                    //   zincirinden ekrana ulasir. Bu iki satir olmadan
                    //   durgun (converge olmus) bir viewport'ta panel kadrani
                    //   OLU gorunur -- batch A'da HUD icin duzeltilmisti,
                    //   panel ayni yoldan gecmiyordu.
                    rtpost::syncDisplay(ctx.color_processor, ctx.scene.camera.get(), false);
                    ctx.apply_tonemap = true;
                }

                // Lens & Aperture Shape Settings
                ImGui::Separator();
                if (ImGui::TreeNodeEx("Lens & Bokeh", ImGuiTreeNodeFlags_DefaultOpen)) {
                    // 1. Blade Count (Bokeh Shape)
                    bool blades_changed = false;
                    if (ImGui::SliderInt("Aperture Blades", &cam.blade_count, 0, 9, "%d blades")) {
                        blades_changed = true;
                    }
                    if (cam.blade_count < 3) ImGui::TextDisabled("Shape: Round (Modern / Perfect)");
                    else ImGui::TextDisabled("Shape: %d-sided Polygon (Vintage / Cinema)", cam.blade_count);

                    if (blades_changed) {
                        cam.markDirty();
                    }

                    // 2. Physical Lens Settings (mm)
                    bool lens_changed = false;
                    if (ImGui::Checkbox("Physical Lens (mm)", &cam.use_physical_lens)) {
                        lens_changed = true;
                    }

                    if (cam.use_physical_lens) {
                        // Focal Length
                        if (SceneUI::DrawSmartFloat("flen", "Focal Len", &cam.focal_length_mm, 10.0f, 200.0f, "%.1f mm", false, nullptr, 12)) {
                            lens_changed = true;
                        }

                        // Sensor Size presets
                        const char* sensor_names[] = { "Full Frame (35mm)", "Super 35", "APS-C", "Micro 4/3", "IMAX 65mm" };
                        static int sensor_idx = 0;
                        // Simple sync check
                        if (std::abs(cam.sensor_width_mm - 36.0f) < 0.1f) sensor_idx = 0;
                        else if (std::abs(cam.sensor_width_mm - 24.89f) < 0.1f) sensor_idx = 1;

                        if (ImGui::Combo("Sensor Size", &sensor_idx, sensor_names, IM_ARRAYSIZE(sensor_names))) {
                            if (sensor_idx == 0) { cam.sensor_width_mm = 36.0f; cam.sensor_height_mm = 24.0f; }
                            else if (sensor_idx == 1) { cam.sensor_width_mm = 24.89f; cam.sensor_height_mm = 18.66f; } // Approx S35
                            else if (sensor_idx == 2) { cam.sensor_width_mm = 22.2f; cam.sensor_height_mm = 14.8f; } // Canon APS-C
                            else if (sensor_idx == 3) { cam.sensor_width_mm = 17.3f; cam.sensor_height_mm = 13.0f; } // MFT
                            else if (sensor_idx == 4) { cam.sensor_width_mm = 70.0f; cam.sensor_height_mm = 48.5f; } // IMAX
                            lens_changed = true;
                        }

                        ImGui::TextDisabled("Sensor: %.1fx%.1f mm", cam.sensor_width_mm, cam.sensor_height_mm);
                    }

                    // Motion Blur Toggle
                    ImGui::Separator();
                    bool mb_changed = false;
                    if (ImGui::Checkbox("Motion Blur (Camera)", &cam.enable_motion_blur)) {
                        mb_changed = true;
                    }
                    if (cam.enable_motion_blur) {
                        ImGui::SameLine();
                        ImGui::TextDisabled("(Uses Shutter Speed)");
                    }

                    if (mb_changed) {
                        cam.markDirty();
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                        ctx.renderer.resetCPUAccumulation();
                    }

                    // Logic to update FOV from Lens settings
                    if (lens_changed && cam.use_physical_lens) {
                        // FOV = 2 * atan(SensorHeight / (2 * FocalLength))
                        // We use Sensor Height for VFOV to match standard vertical FOV usage in ray tracer
                        float vfov_rad = 2.0f * std::atan((cam.sensor_height_mm * 0.5f) / cam.focal_length_mm);
                        cam.vfov = vfov_rad * (180.0f / 3.14159265f);
                        cam.fov = cam.vfov;

                        cam.update_camera_vectors();
                        cam.markDirty();
                    }
                    ImGui::TreePop();
                }

                // Focus Distance with ◇ key button and Pick Focus button
                bool focKeyed = isCamKeyed(false, false, false, true, false);
                if (SceneUI::DrawSmartFloat("dist", "Focus Dist", &cam.focus_dist, 0.1f, 100.0f, "%.2f", focKeyed,
                    [&](){ insertCamKey("Focus", false, false, false, true, false); }, 16)) {
                    // Changed
                }             // Pick Focus mode - sets focus to clicked object distance
                ImGui::SameLine();
                if (is_picking_focus) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.8f, 0.4f, 0.1f, 1.0f));
                }
                if (ImGui::Button(is_picking_focus ? "Picking..." : "Pick")) {
                    is_picking_focus = !is_picking_focus;
                }
                if (is_picking_focus) {
                    ImGui::PopStyleColor();
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Click on an object in viewport to set focus distance (ignores selection)");
                }

                // ═══════════════════════════════════════════════════════════════════════════
                // AF NOKTALARI - viewport overlay popup'indan BURAYA tasindi
                // ★★★★ Tasima sebebi "yer acmak" degil: AF bir IZLEME overlay'i
                //   degildir, ODAK MESAFESINI YAZAR. AF-C modunda her karede
                //   `cam.focus_dist` degisir ve backend yeniden senkronlanir --
                //   yani bu, kamera durumunu degistiren bir aractir ve kamera
                //   panelinde, Focus Distance'in yaninda yasamalidir.
                //   ★★ Histogram/zebra/peaking ise gercekten izleme araci ve
                //   overlay popup'inda kaldi (orada da CPU render karesini
                //   okuduklari icin kaynak yokken kapali gosteriliyorlar).
                // ═══════════════════════════════════════════════════════════════════════════
                ImGui::Spacing();
                if (ImGui::Checkbox("AF Points", &viewport_settings.show_af_points))
                    ProjectManager::getInstance().markModified();
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Viewfinder AF grid. Points that are IN FOCUS light up green;\n"
                                      "click one to focus on it. Needs the Camera HUD to be on.");
                if (viewport_settings.show_af_points) {
                    ImGui::Indent();
                    if (!viewport_settings.show_camera_hud) {
                        // ★ Kapiyi SOYLE: HUD kapaliyken overlay hic cizilmez ve
                        //   kutu isaretli gorunurdu -- "actim, hicbir sey olmadi".
                        ImGui::TextColored(ImVec4(0.98f, 0.78f, 0.35f, 1.0f),
                                           "Camera HUD is off - AF grid is not drawn.");
                    }
                    if (ImGui::Combo("AF Area", &viewport_settings.af_mode,
                                     "Single\0Zone 9\0Zone 21\0Wide\0Center Weighted\0"))
                        ProjectManager::getInstance().markModified();
                    if (ImGui::Combo("Focus Mode", &viewport_settings.focus_mode,
                                     "MF (Manual)\0AF-S (Single)\0AF-C (Continuous)\0"))
                        ProjectManager::getInstance().markModified();
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("AF-C keeps writing Focus Distance every frame,\n"
                                          "so the slider above will move on its own.");
                    ImGui::Unindent();
                }

                // Camera navigation controls: angular look is intentionally
                // independent from world-space pan/zoom/fly scaling.
                ImGui::Spacing();
                SceneUI::DrawSmartFloat("msens", "Look Sens", &ctx.render_settings.mouse_sensitivity, 0.01f, 5.0f, "%.3f", false, nullptr, 12);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Yaw, pitch and orbit response");
                if (SceneUI::DrawSmartFloat("navscale", "Nav Scale", &ctx.render_settings.navigation_scale, 0.1f, 5.0f, "%.2fx", false, nullptr, 12)) {
                    ctx.render_settings.navigation_scale_auto = false;
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Master world-space scale for pan, zoom and fly");
                ImGui::Checkbox("Auto Terrain Navigation", &ctx.render_settings.navigation_scale_auto);
                SceneUI::DrawSmartFloat("pansens", "Pan", &ctx.render_settings.pan_sensitivity, 0.1f, 4.0f, "%.2fx", false, nullptr, 12);
                SceneUI::DrawSmartFloat("zoomsens", "Zoom", &ctx.render_settings.zoom_sensitivity, 0.1f, 4.0f, "%.2fx", false, nullptr, 12);
                SceneUI::DrawSmartFloat("flysens", "Fly", &ctx.render_settings.fly_speed_multiplier, 0.1f, 4.0f, "%.2fx", false, nullptr, 12);

                // ── Orbit pivot lock ───────────────────────────────────────
                // ★ Panel parity for camera.set_pivot_mode / camera.get_pivot.
                //   A field only script can write is as untestable as one only
                //   the panel can — the simulation node panel shipped without an
                //   inspector exactly once, and that cost a session.
                if (ctx.scene.camera) {
                    ImGui::Spacing();
                    int pivot_idx = (ctx.scene.camera->pivot_mode == Camera::PivotMode::Selection) ? 1 : 0;
                    if (ImGui::Combo("Orbit Pivot", &pivot_idx, "Free\0Lock to selection\0")) {
                        // ★ No markModified: the pivot mode is a per-session
                        //   viewport preference and is NOT serialised into the
                        //   project. Marking the project dirty here would claim a
                        //   persistence that does not exist — the instrument must
                        //   report what is applied, not what sounds right.
                        rtapi::setCameraPivotMode(pivot_idx == 1 ? "selection" : "free");
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Free: orbit and pan anchor on whatever the cursor is over.\n"
                                          "Lock to selection: orbit, dolly and pan speed all use the\n"
                                          "selected object's centre. Numpad '.' arms this lock.");

                    // ★★★ THE INSTRUMENT MUST SHOW THE TWO NUMBERS APART. The
                    //   navigation radius and the lens focal plane were the SAME
                    //   field until 2026-09-23, which is why pulling focus near
                    //   made panning and dollying seize up. Printing them side by
                    //   side is how a user — or an agent reading camera.get_pivot —
                    //   can see they stayed separate.
                    rtapi::CameraPivotState pv;
                    if (rtapi::getCameraPivot(pv).ok) {
                        ImGui::TextDisabled("Nav radius %.2fm  |  Focus %.2fm",
                                            pv.nav_distance, pv.focus_distance);
                        if (ImGui::IsItemHovered())
                            ImGui::SetTooltip("Navigation radius drives orbit, dolly step and pan speed.\n"
                                              "Focus is the depth-of-field plane. They are independent:\n"
                                              "pulling focus near must NOT slow panning down.");
                        if (pv.locked && !pv.selection_name.empty())
                            ImGui::TextDisabled("Locked to: %s", pv.selection_name.c_str());
                        else if (pivot_idx == 1)
                            ImGui::TextColored(ImVec4(0.98f, 0.78f, 0.35f, 1.0f),
                                               "Nothing selected - pivot is unarmed.");
                    }
                }

                // ═══════════════════════════════════════════════════════════════════════════
                // EXPOSURE SETTINGS - Professional camera exposure controls
                // ═══════════════════════════════════════════════════════════════════════════
                ImGui::Separator();
                if (UIWidgets::CollapsingHeader("Exposure", ImGuiTreeNodeFlags_DefaultOpen)) {
                    bool exposure_changed = false;

                    // ═══════════════════════════════════════════════════════════
                    // ★★★★ POZLAMA MODUNUN SAHIBI POST ZINCIRIDIR, KAMERA DEGIL.
                    //   Burada eskiden bir "Auto Exposure" checkbox'i vardi ve
                    //   `cam.auto_exposure`i yaziyordu. Yeni post yapisinda
                    //   (`rtpost::ExposureSettings`) mod uc degerden biridir ve
                    //   `rtpost::syncDisplay` mode==Physical iken kameranin
                    //   `auto_exposure` / `use_physical_exposure` bayraklarini
                    //   ZORLAR, diger modlarda kadranlari HIC okumaz -- yani o
                    //   checkbox ayari yaziyor ama goruntude karsiligi yoktu.
                    //   Ayni tek ayar: Render Settings > "Exposure & Color
                    //   Management" paneli, viewport'taki pozlama ucgeni ve
                    //   `post.configure_exposure` IPC'si. Ayrilmalari imkansiz.
                    // ═══════════════════════════════════════════════════════════
                    const auto& exposure_settings =
                        ctx.color_processor.params.exposure_settings;
                    int exp_mode = exposure_settings.mode;
                    const char* exp_mode_names[] = {"Manual EV", "Physical Camera", "Auto Histogram"};
                    const char* exp_mode_keys[]  = {"manual", "physical", "auto_histogram"};
                    ImGui::PushItemWidth(180);
                    if (ImGui::Combo("Mode", &exp_mode, exp_mode_names, 3)) {
                        exp_mode = std::max(0, std::min(exp_mode, 2));
                        const auto result = rtpost::configure(
                            ctx, nlohmann::json{{"mode", exp_mode_keys[exp_mode]}});
                        if (result.contains("__error"))
                            SCENE_LOG_INFO("Exposure mode rejected: " + result["__error"].get<std::string>());
                    }
                    ImGui::PopItemWidth();
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip(
                            "Manual EV       = only the post chain's own EV is applied.\n"
                            "Physical Camera = ISO, shutter, f-stop and camera EV compensation are applied.\n"
                            "Auto Histogram  = metered from the HDR frame.");

                    // ★ Kadranlar okunmuyorsa KAPALI cizilir. Cevirilebilir ama
                    //   etkisiz bir kadran, bu deponun en pahali hata sinifidir.
                    const bool dials_live = (exposure_settings.mode == 1);
                    if (!dials_live) ImGui::BeginDisabled();

                    ImGui::Spacing();

                    // ISO Settings (Dynamic based on Body)
                    int iso_min = 50;
                    int iso_max = 819200;
                    if (cam.body_preset_index > 0 && cam.body_preset_index < (int)CameraPresets::CAMERA_BODY_COUNT) {
                        iso_min = CameraPresets::CAMERA_BODIES[cam.body_preset_index].min_iso;
                        iso_max = CameraPresets::CAMERA_BODIES[cam.body_preset_index].max_iso;
                    }

                    ImGui::PushItemWidth(180);
                    // Find current preset name or show "Custom" if index is invalid/-1
                    const char* iso_preview = (cam.iso_preset_index >= 0 && cam.iso_preset_index < (int)CameraPresets::ISO_PRESET_COUNT) 
                         ? CameraPresets::ISO_PRESETS[cam.iso_preset_index].name 
                         : "Custom";

                    if (ImGui::BeginCombo("ISO", iso_preview)) {
                        for (size_t i = 0; i < CameraPresets::ISO_PRESET_COUNT; ++i) {
                            int p_iso = CameraPresets::ISO_PRESETS[i].iso_value;
                            // Filter based on body limits
                            if (p_iso < iso_min || p_iso > iso_max) continue;

                            bool is_selected = (cam.iso_preset_index == (int)i);
                            if (ImGui::Selectable(CameraPresets::ISO_PRESETS[i].name, is_selected)) {
                                cam.iso_preset_index = (int)i;
                                cam.iso = p_iso;
                                exposure_changed = true;
                            }
                            if (is_selected) ImGui::SetItemDefaultFocus();
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip("%s\nNoise: %.0f%%",
                                    CameraPresets::ISO_PRESETS[i].description,
                                    CameraPresets::ISO_PRESETS[i].noise_factor * 100.0f);
                            }
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::PopItemWidth();

                    // Shutter Speed Preset  
                    ImGui::PushItemWidth(180);
                    if (ImGui::BeginCombo("Shutter", CameraPresets::SHUTTER_SPEED_PRESETS[cam.shutter_preset_index].name)) {
                        for (size_t i = 0; i < CameraPresets::SHUTTER_SPEED_PRESET_COUNT; ++i) {
                            bool is_selected = (cam.shutter_preset_index == (int)i);
                            if (ImGui::Selectable(CameraPresets::SHUTTER_SPEED_PRESETS[i].name, is_selected)) {
                                cam.shutter_preset_index = (int)i;
                                cam.shutter_speed = 1.0f / CameraPresets::SHUTTER_SPEED_PRESETS[i].speed_seconds; // Optional sync
                                exposure_changed = true;
                            }
                            if (is_selected) ImGui::SetItemDefaultFocus();
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip("%s\nMotion Blur: %.0f%%",
                                    CameraPresets::SHUTTER_SPEED_PRESETS[i].description,
                                    CameraPresets::SHUTTER_SPEED_PRESETS[i].motion_blur_factor * 100.0f);
                            }
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::PopItemWidth();

                    // f-stop preset — ★ Bu panelde EKSIKTI: pozlama ucgeninin
                    //   ucuncu kadrani buradan duzenlenemiyordu, yani script ve
                    //   HUD'dan degistirilebilen bir alan panelde yoktu.
                    //   ★★ Alan derinligi HALA `aperture` kadranindan gelir;
                    //   bu preset pozlamayi ve Cinema lens kusurlarini surer.
                    ImGui::PushItemWidth(180);
                    {
                        int fs_idx = std::max(0, std::min(cam.fstop_preset_index,
                                                          (int)CameraPresets::FSTOP_PRESET_COUNT - 1));
                        if (ImGui::BeginCombo("f-stop", CameraPresets::FSTOP_PRESETS[fs_idx].name)) {
                            for (size_t i = 0; i < CameraPresets::FSTOP_PRESET_COUNT; ++i) {
                                bool is_selected = (cam.fstop_preset_index == (int)i);
                                if (ImGui::Selectable(CameraPresets::FSTOP_PRESETS[i].name, is_selected)) {
                                    cam.fstop_preset_index = (int)i;
                                    exposure_changed = true;
                                }
                                if (is_selected) ImGui::SetItemDefaultFocus();
                            }
                            ImGui::EndCombo();
                        }
                    }
                    ImGui::PopItemWidth();
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Drives EXPOSURE and Cinema lens imperfections.\n"
                                          "Depth of field still comes from the Aperture dial.");

                    // EV Compensation — ★★ bu da yalnizca Physical modda okunur
                    //   (`Camera::exposureFactor()` icinde carpilir). Manual ve
                    //   Auto modlarinda gecerli olan post zincirinin KENDI EV'si.
                    ImGui::PushItemWidth(150);
                    if (ImGui::SliderFloat("EV Comp", &cam.ev_compensation, -2.0f, 2.0f, "%+.1f EV")) {
                        exposure_changed = true;
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                        ImGui::SetTooltip("Physical Camera only: +1 EV doubles camera exposure.\n"
                                          "For brightness in any mode, use the post exposure gain.");
                    ImGui::PopItemWidth();

                    if (!dials_live) ImGui::EndDisabled();

                    // Trigger Update if changed
                    if (exposure_changed) {
                        // ★★★ Burada eskiden `cam.use_physical_exposure = true`
                        //   vardi; o bayrak artik modun kendisi tarafindan
                        //   suruluyor. Kadranin sonucu ekrana POST ZINCIRINDEN
                        //   ulasir: syncDisplay yeni carpani `g_display_post`e
                        //   yazar, `apply_tonemap` converge olmus karenin de
                        //   yeniden tonemap edilmesini saglar.
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                        ctx.renderer.resetCPUAccumulation();
                        rtpost::syncDisplay(ctx.color_processor, &cam, false);
                        ctx.apply_tonemap = true;
                    }

                    // ★★★ SONUC, AYAR DEGIL: shader'a giden carpan.
                    //   Buradaki eski satir `cam.calculated_ev`i kendi
                    //   formuluyle hesaplayip yaziyordu -- ve o formul f-sayisi
                    //   yerine DoF `aperture`ini kullaniyordu, yani hicbir yerde
                    //   uygulanmayan bir sayiyi "Exposure" diye gosteriyordu.
                    //   `g_display_post.camera_exposure` post modunun KAPISINDAN
                    //   gecmis degerdir; `post.get_exposure` ayni sayiyi doner.
                    ImGui::TextColored(ImVec4(0.6f, 0.9f, 0.7f, 1.0f),
                                       "Camera exposure: x%.4f", g_display_post.camera_exposure);
                    if (!dials_live) {
                        ImGui::SameLine();
                        ImGui::TextDisabled("(dials not read)");
                    }
                }
                
                } // END: if (show_pro_controls) - Pro & Cinema mode controls
                
                // ═══════════════════════════════════════════════════════════════════════════
                // AUTO MODE: Simplified Controls (Only FOV and Focus)
                // ═══════════════════════════════════════════════════════════════════════════
                if (cam.camera_mode == CameraMode::Auto) {
                    ImGui::TextColored(ImVec4(0.4f, 0.8f, 0.5f, 1.0f), "Basic Settings");
                    ImGui::Spacing();
                    
                    // Simple FOV slider
                    float fov = (float)cam.vfov;
                    if (ImGui::SliderFloat("Field of View", &fov, 20.0f, 100.0f, "%.0f°")) {
                        cam.vfov = fov;
                        cam.fov = fov;
                        cam.update_camera_vectors();
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Wider = More visible area\nNarrower = Zoom in effect");
                    
                    // Simple Focus Distance
                    if (ImGui::SliderFloat("Focus Distance", &cam.focus_dist, 0.5f, 50.0f, "%.1f m")) {
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Distance to the focused object");
                    
                    // Simple Depth of Field
                    float dof_strength = cam.depth_of_field
                                       ? (1.0f - std::min(1.0f, cam.aperture * 20.0f))
                                       : 1.0f;  // Invert for intuitive slider
                    if (ImGui::SliderFloat("Background Blur", &dof_strength, 0.0f, 1.0f, "%.2f")) {
                        cam.aperture = (1.0f - dof_strength) * 0.05f;
                        cam.lens_radius = cam.aperture * 0.5f;
                        // ★ Basit mod kadranini cevirmek anahtari da surer;
                        //   yoksa kadran hicbir sey yapmiyor gorunurdu.
                        cam.depth_of_field = (cam.aperture > 1e-5f);
                        if (ctx.backend_ptr) {
                            ctx.renderer.syncCameraToBackend(cam);
                            ctx.backend_ptr->resetAccumulation();
                        }
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("0 = Sharp everywhere\n1 = Blurry background (Portrait mode)");
                    
                    ImGui::Spacing();
                    ImGui::TextDisabled("Switch to Pro mode for full control");
                }
                
                // ═══════════════════════════════════════════════════════════════════════════
                // CINEMA MODE EFFECTS (Only visible in Cinema mode)
                // ═══════════════════════════════════════════════════════════════════════════
                if (cam.camera_mode == CameraMode::Cinema) {
                    ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.9f, 0.6f, 0.3f, 1.0f), "Cinema Effects");
                    ImGui::Spacing();
                        
                        bool cinema_changed = false;
                        
                        // Lens Quality slider
                        cinema_changed |= ImGui::SliderFloat("Lens Quality", &cam.lens_quality, 0.0f, 1.0f, "%.2f");
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                            "0.0 = Vintage/Budget lens (more aberrations)\n"
                            "1.0 = Perfect optical design (minimal aberrations)");
                        
                        // Auto-calculate toggle
                        cinema_changed |= ImGui::Checkbox("Auto Lens Characteristics", &cam.auto_lens_characteristics);
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                            "Calculate vignetting, CA, and distortion\n"
                            "from lens quality, focal length, and aperture");
                        
                        // If auto is on, recalculate and show the values read-only
                        if (cam.auto_lens_characteristics) {
                            cam.calculateLensCharacteristics();
                            ImGui::TextDisabled("Vignette: %.1f%% | CA: %.3f | Dist: %.2f",
                                cam.vignetting_amount * 100.0f,
                                cam.chromatic_aberration,
                                cam.distortion);
                        } else {
                            // Manual controls
                            ImGui::Spacing();
                            ImGui::TextColored(ImVec4(0.8f, 0.6f, 0.3f, 1.0f), "Manual Overrides");
                            
                            // Chromatic Aberration
                            cinema_changed |= ImGui::Checkbox("Chromatic Aberration##CA", &cam.enable_chromatic_aberration);
                            if (cam.enable_chromatic_aberration) {
                                ImGui::Indent();
                                cinema_changed |= ImGui::SliderFloat("Amount##CA", &cam.chromatic_aberration, 0.0f, 0.05f, "%.3f");
                                ImGui::Unindent();
                            }
                            
                            // Vignetting
                            cinema_changed |= ImGui::Checkbox("Vignetting##Vig", &cam.enable_vignetting);
                            if (cam.enable_vignetting) {
                                ImGui::Indent();
                                cinema_changed |= ImGui::SliderFloat("Amount##Vig", &cam.vignetting_amount, 0.0f, 1.0f, "%.2f");
                                cinema_changed |= ImGui::SliderFloat("Falloff##Vig", &cam.vignetting_falloff, 1.0f, 4.0f, "%.1f");
                                ImGui::Unindent();
                            }
                        }
                        
                        ImGui::Spacing();
                        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "Camera Motion");
                        
                        // Camera Shake
                        cinema_changed |= ImGui::Checkbox("Camera Shake (Handheld)##Shake", &cam.enable_camera_shake);
                        if (cam.enable_camera_shake) {
                            ImGui::Indent();
                            cinema_changed |= ImGui::SliderFloat("Intensity##Shake", &cam.shake_intensity, 0.0f, 1.0f, "%.2f");
                            cinema_changed |= ImGui::SliderFloat("Frequency##Shake", &cam.shake_frequency, 2.0f, 15.0f, "%.1f Hz");
                            
                            const char* skill_names[] = { "Amateur", "Intermediate", "Professional", "Expert" };
                            int skill = static_cast<int>(cam.operator_skill);
                            if (ImGui::Combo("Operator##Skill", &skill, skill_names, IM_ARRAYSIZE(skill_names))) {
                                cam.operator_skill = static_cast<Camera::OperatorSkill>(skill);
                                cinema_changed = true;
                            }
                            if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                                "Amateur: Maximum shake, unsteady hands\n"
                                "Intermediate: Moderate shake\n"
                                "Professional: Minimal shake, trained operator\n"
                                "Expert: Almost no shake, documentary/cinema pro");
                            
                            // IBIS (In-Body Image Stabilization)
                            cinema_changed |= ImGui::Checkbox("IBIS##Stab", &cam.ibis_enabled);
                            if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                                "In-Body Image Stabilization (IBIS)\n\n"
                                "Simulates sensor-shift stabilization found in\n"
                                "modern mirrorless cameras (Sony, Canon, etc.)\n\n"
                                "Reduces shake by compensating sensor movement.\n"
                                "Higher stops = more stabilization.\n\n"
                                "Typical values:\n"
                                "  3-4 stops: Basic IBIS\n"
                                "  5-6 stops: Advanced (Sony A7)\n"
                                "  7-8 stops: Professional (Olympus OM-1)");
                            if (cam.ibis_enabled) {
                                ImGui::SameLine();
                                ImGui::PushItemWidth(60);
                                cinema_changed |= ImGui::DragFloat("##IBISStops", &cam.ibis_effectiveness, 0.5f, 1.0f, 8.0f, "%.1f stops");
                                ImGui::PopItemWidth();
                            }
                            
                            ImGui::Spacing();
                            
                            // Focus Drift
                            cinema_changed |= ImGui::Checkbox("Focus Drift##FocDrift", &cam.enable_focus_drift);
                            if (ImGui::IsItemHovered()) ImGui::SetTooltip(
                                "When camera shakes, focus plane also moves.\n"
                                "This simulates real handheld focus breathing.\n\n"
                                "More noticeable with shallow DOF (wide aperture).");
                            if (cam.enable_focus_drift) {
                                ImGui::SameLine();
                                ImGui::PushItemWidth(60);
                                cinema_changed |= ImGui::DragFloat("##FocDriftAmt", &cam.focus_drift_amount, 0.01f, 0.0f, 0.5f, "%.2f m");
                                ImGui::PopItemWidth();
                            }
                            
                            ImGui::Unindent();
                        }
                        
                        if (cinema_changed) {
                            if (ctx.backend_ptr) {
                                ctx.renderer.syncCameraToBackend(cam);
                                ctx.backend_ptr->resetAccumulation();
                            }
                            ctx.renderer.resetCPUAccumulation();
                            ProjectManager::getInstance().markModified();
                        }
                } // END: Cinema mode effects

                // ═══════════════════════════════════════════════════════════════════════════
                // OUTPUT ASPECT RATIO - Syncs with Final Render
                // ═══════════════════════════════════════════════════════════════════════════
                ImGui::Separator();
                if (UIWidgets::CollapsingHeader("Output Aspect Ratio")) {
                    ImGui::PushItemWidth(200);
                    if (ImGui::BeginCombo("Aspect##CamOutput",
                        CameraPresets::ASPECT_RATIOS[cam.output_aspect_index].name))
                    {
                        for (size_t i = 0; i < CameraPresets::ASPECT_RATIO_COUNT; ++i) {
                            bool is_selected = (cam.output_aspect_index == (int)i);
                            std::string label = std::string(CameraPresets::ASPECT_RATIOS[i].name) +
                                " - " + CameraPresets::ASPECT_RATIOS[i].usage;
                            if (ImGui::Selectable(label.c_str(), is_selected)) {
                                cam.output_aspect_index = (int)i;
                                // Sync with Final Render settings
                                ctx.render_settings.aspect_ratio_index = cam.output_aspect_index;
                                // Also sync to viewport guide letterbox
                                guide_settings.aspect_ratio_index = cam.output_aspect_index;
                            }
                            if (is_selected) ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::PopItemWidth();

                    // Show calculated resolution preview
                    float ratio = CameraPresets::ASPECT_RATIOS[cam.output_aspect_index].ratio;
                    if (ratio > 0.01f) {
                        int base_h = ctx.render_settings.aspect_base_height;
                        int calc_w = (int)(base_h * ratio);
                        ImGui::TextColored(ImVec4(0.5f, 0.8f, 1.0f, 1.0f),
                            "Final Render: %d x %d (base %dp)", calc_w, base_h, base_h);
                    }
                    ImGui::TextDisabled("This syncs with Final Render aspect ratio");
                }


                // Set as Active Camera button
                bool is_active = (ctx.scene.camera.get() == &cam);
                if (!is_active) {
                    if (ImGui::Button("Set as Active Camera")) {
                        // Find camera index
                        for (size_t i = 0; i < ctx.scene.cameras.size(); ++i) {
                            if (ctx.scene.cameras[i].get() == &cam) {
                                ctx.scene.setActiveCamera(i);
                                if (ctx.backend_ptr) {
                                    ctx.renderer.syncCameraToBackend(*ctx.scene.camera);
                                    ctx.backend_ptr->resetAccumulation();
                                }
                                ctx.renderer.resetCPUAccumulation();
                                break;
                            }
                        }
                    }
                    ImGui::SameLine();
                }
                else {
                    ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.5f, 1.0f), "[Active]");
                    ImGui::SameLine();
                }

                // Reset Camera button
                if (ImGui::Button("Reset Camera")) {
                    cam.reset();
                    sel.selected.position = cam.lookfrom;
                    if (ctx.backend_ptr) {
                        ctx.renderer.syncCameraToBackend(cam);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                    ctx.start_render = true;
                }

                // ═══════════════════════════════════════════════════════════════════════════
                // VIEWPORT GUIDES (Safe Areas, Letterbox, Grids)
                // ═══════════════════════════════════════════════════════════════════════════
                ImGui::Separator();
                if (UIWidgets::CollapsingHeader("Viewport Guides")) {
                    // Safe Areas
                    ImGui::Checkbox("Safe Areas", &guide_settings.show_safe_areas);
                    if (guide_settings.show_safe_areas) {
                        ImGui::Indent();
                        const char* safe_types[] = { "Both", "Title Safe", "Action Safe" };
                        ImGui::Combo("Type##SafeArea", &guide_settings.safe_area_type, safe_types, 3);
                        ImGui::Unindent();
                    }

                    // Letterbox / Aspect Ratio
                    ImGui::Checkbox("Aspect Ratio Overlay", &guide_settings.show_letterbox);
                    if (guide_settings.show_letterbox) {
                        ImGui::Indent();
                        if (ImGui::BeginCombo("Aspect##Letterbox",
                            CameraPresets::ASPECT_RATIOS[guide_settings.aspect_ratio_index].name))
                        {
                            for (size_t i = 0; i < CameraPresets::ASPECT_RATIO_COUNT; ++i) {
                                bool is_selected = (guide_settings.aspect_ratio_index == (int)i);
                                if (ImGui::Selectable(CameraPresets::ASPECT_RATIOS[i].name, is_selected)) {
                                    guide_settings.aspect_ratio_index = (int)i;
                                }
                                if (is_selected) ImGui::SetItemDefaultFocus();
                            }
                            ImGui::EndCombo();
                        }
                        ImGui::SliderFloat("Opacity##Letterbox", &guide_settings.letterbox_opacity, 0.0f, 1.0f);
                        ImGui::Unindent();
                    }

                    // Composition Grid
                    ImGui::Checkbox("Composition Grid", &guide_settings.show_grid);
                    if (guide_settings.show_grid) {
                        ImGui::Indent();
                        const char* grid_types[] = { "Rule of Thirds", "Golden Ratio", "Center Cross", "Diagonal" };
                        ImGui::Combo("Grid##Comp", &guide_settings.grid_type, grid_types, 4);
                        ImGui::Unindent();
                    }

                    // Center Crosshair
                    ImGui::Checkbox("Center Crosshair", &guide_settings.show_center);
                }
                
                // Pop camera properties styling
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor(6);
            }

            // LIGHT PROPERTIES
            else if (sel.selected.type == SelectableType::Light && sel.selected.light) {
                auto& light = *sel.selected.light;
                bool light_changed = false;
                ImGui::Separator();

                // Helper lambda for light per-property keyframes
                auto insertLightKey = [&](const std::string& prop_name,
                    bool key_pos, bool key_color, bool key_intensity, bool key_dir) {
                        int current_frame = ctx.render_settings.animation_current_frame;
                        std::string light_name = light.nodeName.empty() ? "Light_" + std::to_string(sel.selected.light_index) : light.nodeName;
                        if (light.nodeName.empty()) light.nodeName = light_name;

                        auto& track = ctx.scene.timeline.tracks[light_name];

                        // TOGGLE BEHAVIOR: Check if property is already keyed, if so remove it
                        for (auto it = track.keyframes.begin(); it != track.keyframes.end(); ++it) {
                            if (it->frame == current_frame && it->has_light) {
                                bool removed = false;
                                if (key_pos && it->light.has_position) { it->light.has_position = false; removed = true; }
                                if (key_color && it->light.has_color) { it->light.has_color = false; removed = true; }
                                if (key_intensity && it->light.has_intensity) { it->light.has_intensity = false; removed = true; }
                                if (key_dir && it->light.has_direction) { it->light.has_direction = false; removed = true; }

                                if (removed) {
                                    // Check if keyframe is now empty
                                    bool hasAny = it->light.has_position || it->light.has_color ||
                                        it->light.has_intensity || it->light.has_direction;
                                    if (!hasAny) {
                                        it->has_light = false;
                                        if (!it->has_transform && !it->has_camera && !it->has_material && !it->has_world) {
                                            track.keyframes.erase(it);
                                        }
                                    }
                                    SCENE_LOG_INFO("Removed Light " + prop_name + " keyframe at frame " + std::to_string(current_frame));
                                    return;
                                }
                            }
                        }

                        // Not keyed - add new keyframe
                        Keyframe kf(current_frame);
                        kf.has_light = true;
                        kf.light.has_position = key_pos;
                        kf.light.has_color = key_color;
                        kf.light.has_intensity = key_intensity;
                        kf.light.has_direction = key_dir;
                        kf.light.position = light.position;
                        kf.light.color = light.color;
                        kf.light.intensity = light.intensity;
                        kf.light.direction = light.direction;

                        bool found = false;
                        for (auto& existing : track.keyframes) {
                            if (existing.frame == current_frame) {
                                existing.has_light = true;
                                if (key_pos) { existing.light.has_position = true; existing.light.position = kf.light.position; }
                                if (key_color) { existing.light.has_color = true; existing.light.color = kf.light.color; }
                                if (key_intensity) { existing.light.has_intensity = true; existing.light.intensity = kf.light.intensity; }
                                if (key_dir) { existing.light.has_direction = true; existing.light.direction = kf.light.direction; }
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            track.keyframes.push_back(kf);
                            std::sort(track.keyframes.begin(), track.keyframes.end(),
                                [](const Keyframe& a, const Keyframe& b) { return a.frame < b.frame; });
                        }
                        SCENE_LOG_INFO("Added Light " + prop_name + " keyframe at frame " + std::to_string(current_frame));
                    };

                // Check if property is keyed at current frame
                auto isLightKeyed = [&](bool check_pos, bool check_color, bool check_int, bool check_dir) -> bool {
                    std::string light_name = light.nodeName.empty() ? "Light_" + std::to_string(sel.selected.light_index) : light.nodeName;
                    auto it = ctx.scene.timeline.tracks.find(light_name);
                    if (it == ctx.scene.timeline.tracks.end()) return false;
                    int cf = ctx.render_settings.animation_current_frame;
                    for (auto& kf : it->second.keyframes) {
                        if (kf.frame == cf && kf.has_light) {
                            if (check_pos && kf.light.has_position) return true;
                            if (check_color && kf.light.has_color) return true;
                            if (check_int && kf.light.has_intensity) return true;
                            if (check_dir && kf.light.has_direction) return true;
                        }
                    }
                    return false;
                    };

                const char* lightTypes[] = { "Point", "Directional", "Spot", "Area" };
                int typeIdx = (int)light.type();
                int newTypeIdx = typeIdx;
                if (ImGui::Combo("Type", &newTypeIdx, lightTypes, IM_ARRAYSIZE(lightTypes))) {
                    if (newTypeIdx != typeIdx && newTypeIdx >= 0 && newTypeIdx < 4) {
                        // Preserve common properties from the current light
                        Vec3 pos = light.position;
                        Vec3 col = light.color;
                        float inten = light.intensity;
                        Vec3 dir = light.direction;
                        if (dir.length_squared() < 0.001f) dir = Vec3(0, -1, 0);
                        std::string name = light.nodeName;
                        float radius = light.getRadius();

                        std::shared_ptr<Light> new_light;
                        switch (newTypeIdx) {
                        case 0: // Point
                            new_light = std::make_shared<PointLight>(pos, col, inten);
                            new_light->setRadius(radius);
                            break;
                        case 1: // Directional
                            new_light = std::make_shared<DirectionalLight>(dir, col, inten);
                            new_light->setRadius(radius);
                            break;
                        case 2: // Spot
                            new_light = std::make_shared<SpotLight>(pos, dir, col, 45.0f, 10.0f);
                            new_light->intensity = inten;
                            break;
                        case 3: // Area
                            new_light = std::make_shared<AreaLight>(pos, Vec3(2, 0, 0), Vec3(0, 0, 2), 2.0f, 2.0f, col);
                            new_light->intensity = inten;
                            break;
                        }

                        if (new_light) {
                            // Explicitly override common fields — DirectionalLight ctor doesn't init
                            // position and re-packs color/intensity from input. Same for other ctors that
                            // may take a packed color*intensity. This keeps the swap visually consistent.
                            new_light->nodeName = name;
                            new_light->position = pos;
                            new_light->color = col;
                            new_light->intensity = inten;
                            new_light->direction = dir;
                            new_light->setRadius(radius);
                            new_light->cast_shadows = light.cast_shadows;
                            new_light->distance_falloff = light.distance_falloff;
                            new_light->influence_range = light.influence_range;
                            new_light->influence_box_enabled = light.influence_box_enabled;
                            new_light->influence_box_min = light.influence_box_min;
                            new_light->influence_box_max = light.influence_box_max;
                            new_light->visible = light.visible;

                            // Resolve scene index (selection.light_index may be stale)
                            size_t idx = 0;
                            bool found = false;
                            for (size_t k = 0; k < ctx.scene.lights.size(); ++k) {
                                if (ctx.scene.lights[k] == sel.selected.light) { idx = k; found = true; break; }
                            }
                            if (found) {
                                auto cmd = std::make_unique<ChangeLightTypeCommand>(idx, sel.selected.light, new_light);
                                cmd->execute(ctx);
                                history.record(std::move(cmd));
                            }
                        }
                        // Skip drawing the rest of the stale light reference this frame;
                        // next frame redraws from the new light pointer cleanly.
                        ImGui::TextDisabled("(type changed — refreshing)");
                        return;
                    }
                }

                // Position with ◇ key button
                bool posKeyed = isLightKeyed(true, false, false, false);
                if (KeyframeButton("##LPos", posKeyed)) { insertLightKey("Position", true, false, false, false); }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(posKeyed ? "REMOVE Position key" : "ADD Position key");
                ImGui::SameLine();
                if (ImGui::DragFloat3("Position##light", &light.position.x, 0.1f)) {
                    sel.selected.position = light.position;
                    light_changed = true;
                }

                // Direction with ◇ key button (only for Directional/Spot)
                if (light.type() == LightType::Directional || light.type() == LightType::Spot) {
                    bool dirKeyed = isLightKeyed(false, false, false, true);
                    if (KeyframeButton("##LDir", dirKeyed)) { insertLightKey("Direction", false, false, false, true); }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip(dirKeyed ? "REMOVE Direction key" : "ADD Direction key");
                    ImGui::SameLine();
                    if (ImGui::DragFloat3("Direction", &light.direction.x, 0.01f)) light_changed = true;
                }

                // Color with ◇ key button
                bool colKeyed = isLightKeyed(false, true, false, false);
                if (KeyframeButton("##LCol", colKeyed)) { insertLightKey("Color", false, true, false, false); }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(colKeyed ? "REMOVE Color key" : "ADD Color key");
                ImGui::SameLine();
                if (ImGui::ColorEdit3("Color", &light.color.x)) light_changed = true;

                // Intensity with Smart Slider
                bool intKeyed = isLightKeyed(false, false, true, false);
                if (SceneUI::DrawSmartFloat("lint", "Intensity", &light.intensity, 0.5f, 1000.0f, "%.1f", intKeyed,
                    [&](){ insertLightKey("Intensity", false, false, true, false); }, 16)) {
                    light_changed = true;
                }

                if (light.type() == LightType::Point || light.type() == LightType::Directional || light.type() == LightType::Spot) {
                    float rad = light.getRadius();
                    if (SceneUI::DrawSmartFloat("lrad", "Radius", &rad, 0.01f, 100.0f, "%.2f", false, nullptr, 16)) {
                        light.setRadius(rad);
                        light_changed = true;
                    }
                }

                if (auto sl = dynamic_cast<SpotLight*>(&light)) {
                    float angle = sl->getAngleDegrees();
                    if (SceneUI::DrawSmartFloat("lcne", "Cone Angle", &angle, 1.0f, 89.0f, "%.1f", false, nullptr, 16)) {
                        sl->setAngleDegrees(angle);
                        light_changed = true;
                    }
                }
                else if (auto al = dynamic_cast<AreaLight*>(&light)) {
                    float w = al->getWidth();
                    if (SceneUI::DrawSmartFloat("awid", "Width", &w, 0.01f, 100.0f, "%.2f", false, nullptr, 16)) {
                        al->setWidth(w);
                        light_changed = true;
                    }
                    float h = al->getHeight();
                    if (SceneUI::DrawSmartFloat("ahei", "Height", &h, 0.01f, 100.0f, "%.2f", false, nullptr, 16)) {
                        al->setHeight(h);
                        light_changed = true;
                    }
                }

                auto find_selected_light_index = [&]() -> int {
                    for (size_t k = 0; k < ctx.scene.lights.size(); ++k) {
                        if (ctx.scene.lights[k] == sel.selected.light) {
                            return static_cast<int>(k);
                        }
                    }
                    return -1;
                };

                bool cast_shadows = light.cast_shadows;
                if (ImGui::Checkbox("Cast Shadows", &cast_shadows)) {
                    const int light_index = find_selected_light_index();
                    if (light_index >= 0) {
                        if (rtapi::setLightCastShadows(light_index, cast_shadows)) {
                            g_lights_dirty = true;
                        }
                    }
                }

                if (light.type() != LightType::Directional) {
                    float distance_falloff = light.distance_falloff;
                    if (ImGui::SliderFloat("Distance Falloff", &distance_falloff, 0.0f, 2.0f,
                                           "%.2f")) {
                        const int light_index = find_selected_light_index();
                        if (light_index >= 0) {
                            if (rtapi::setLightDistanceFalloff(light_index, distance_falloff)) {
                                g_lights_dirty = true;
                            }
                        }
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip(
                            "2.0 = physical inverse-square, 1.0 = linear fill, 0.0 = constant");
                    }

                    // Realtime influence bound (range + optional confinement box).
                    if (LightInfluenceUI::draw(light)) light_changed = true;
                }

                if (light_changed) {
                    ctx.renderer.resetCPUAccumulation();
                    if (ctx.backend_ptr) {
                        ctx.backend_ptr->setLights(ctx.scene.lights);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    g_lights_dirty = true;
                    ProjectManager::getInstance().markModified();
                }
            }

            // WORLD PROPERTIES - Draw full World content when selected
            if (sel.selected.type == SelectableType::World) {
                ImGui::Separator();
                // Draw all World/Environment settings (Sky, Atmosphere, Clouds, etc.)
                drawWorldContent(ctx);
            }
        }


        // ─────────────────────────────────────────────────────────────────────────
        // MATERIAL EDITOR (Only for Objects - not Camera, Light, or World)
        // ─────────────────────────────────────────────────────────────────────────
        if (sel.selected.type == SelectableType::Object) {
            matter::drawObjectSubstance(ctx, sel.selected.name);
            ImGui::Separator();
            ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.52f, 1.0f), "Material Properties");
            drawMaterialPanel(ctx);
        }
    }
    // Light Gizmos and Transform Gizmos moved to main draw() loop for all tabs
    ImGui::PopStyleColor(11);
    ImGui::PopStyleVar(7);
    UIWidgets::PopControlSurfaceStyle();
}
