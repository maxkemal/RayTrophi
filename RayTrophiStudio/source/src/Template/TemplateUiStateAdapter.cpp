#include "Template/TemplateUiStateAdapter.h"

#include "Template/TemplateRegistry.h"
#include "scene_ui.h"

#include <unordered_map>

extern bool g_solid_viewport_active;
extern bool g_material_preview_viewport_active;

namespace raytrophi::templates {

int TemplateUiStateAdapter::workspaceTab(const std::string& mode) {
    static const std::unordered_map<std::string, int> tabs{
        {"scene_world", 0}, {"terrain_environment", 2}, {"lookdev_hair_paint", 1},
        {"sim_physics", 5}, {"gameplay_ui", 16},
    };
    const auto it = tabs.find(mode);
    return it == tabs.end() ? -1 : it->second;
}

TemplateUiApplyResult TemplateUiStateAdapter::apply(const TemplateUiState& state, SceneUI& ui) {
    TemplateUiApplyResult result;
    static const std::unordered_map<std::string, int> property_tabs{
        {"scene", 0}, {"render", 1}, {"terrain", 2}, {"water", 3},
        {"volumetric", 4}, {"simulation", 5}, {"world", 6},
        {"modeling", 7}, {"hair", 8}, {"system", 9}, {"paint", 10},
        {"scatter", 11}, {"stylize", 12}, {"sculpt", 13}};

    int target_tab = -1;
    const auto property = property_tabs.find(state.properties_context);
    const int workspace = workspaceTab(state.workspace_mode);
    if (property != property_tabs.end()) {
        target_tab = property->second;
    } else if (workspace >= 0) {
        target_tab = workspace;
    } else if (state.legacy_active_properties_tab >= 0 && state.legacy_active_properties_tab <= 16) {
        target_tab = state.legacy_active_properties_tab;
    }
    if (target_tab >= 0) {
        ui.active_properties_tab = target_tab;
        ui.focus_properties_panel_next_frame = true;
    } else {
        result.warnings.push_back("template properties context was not applied");
    }

    ui.show_animation_panel = state.show_timeline;
    if (state.dock_preset == "compact" || state.dock_preset == "wide") {
        const float width = state.dock_preset == "compact" ? 260.0f : 380.0f;
        if (!ui.applyTemplateRailWidth(width)) {
            result.warnings.push_back("dock_preset preserves the existing docked layout");
        }
    }
    ui.show_terrain_graph = state.bottom_editor == "terrain";
    ui.show_geometry_graph = state.bottom_editor == "geometry";
    ui.show_material_graph = state.bottom_editor == "material";
    ui.show_anim_graph = state.bottom_editor == "anim_graph";
    // The Nodes editor's simulation domain (D.4). The four names above still
    // address their own windows while their drawing is migrated one at a time;
    // keeping the template vocabulary per-domain means it survives that move
    // unchanged, because the domain is what a template actually means.
    ui.show_node_editor = state.bottom_editor == "simulation";
    if (state.bottom_editor == "simulation") {
        ui.node_editor_domain = SceneUI::NodeEditorDomain::Simulation;
    } else if (state.bottom_editor == "geometry") {
        ui.node_editor_domain = SceneUI::NodeEditorDomain::Geometry;
    } else if (state.bottom_editor == "material") {
        ui.node_editor_domain = SceneUI::NodeEditorDomain::Material;
    } else if (state.bottom_editor == "terrain") {
        ui.node_editor_domain = SceneUI::NodeEditorDomain::Terrain;
    } else if (state.bottom_editor == "anim_graph") {
        ui.node_editor_domain = SceneUI::NodeEditorDomain::Animation;
    }
    if (state.bottom_editor == "dope_sheet" || state.bottom_editor == "graph_editor") {
        ui.show_animation_panel = true;
    } else if (state.bottom_editor != "none" && state.bottom_editor != "terrain" &&
               state.bottom_editor != "geometry" && state.bottom_editor != "material" &&
               state.bottom_editor != "anim_graph" && state.bottom_editor != "simulation" &&
               state.bottom_editor != "assets" &&
               state.bottom_editor != "console") {
        result.warnings.push_back("bottom editor was not applied: " + state.bottom_editor);
    }

    if (state.contextual_dock != "none") {
        result.warnings.push_back(
            "contextual dock activation is deferred until the target authoring mode is active: " +
            state.contextual_dock);
    }

    static const std::unordered_map<std::string, int> shading_modes{
        {"solid", 0}, {"material_preview", 1}, {"rendered", 2}, {"matcap", 3}};
    const auto shading = shading_modes.find(state.viewport_shading);
    if (shading != shading_modes.end()) {
        // ★★★ Bir template AĞIR bir viewport modunu (Material/Rendered)
        //   DAYATAMAZ. Template açmak bir sahne yüklemesidir ve yükleme, ağır
        //   bir mod bağlıyken GPU durumunu söküp kurunca raster gönderiminde
        //   VK_ERROR_DEVICE_LOST üretiyor. Hafif modlar (Solid, Matcap) aynen
        //   uygulanır. Bkz. scene_ui.h'deki kural ve
        //   docs/dev/BUG_VIEWPORT_DEVICE_LOST_ON_PROJECT_OPEN.md
        //
        // ★ Kısıtlama SESSİZ DEĞİL: template ne istediğini beyan etti, biz
        //   uygulamadık — bu uyarı hub'ın detay panelinde görünür.
        int applied = shading->second;
        if (applied == 1 || applied == 2) {
            result.warnings.push_back(
                "viewport shading '" + state.viewport_shading +
                "' was downgraded to 'solid': scene load may not force a heavy viewport mode");
            applied = 0;
        }
        ui.viewport_settings.shading_mode = applied;
        g_solid_viewport_active = applied != 2;
        g_material_preview_viewport_active = applied == 1;
    } else {
        result.warnings.push_back("viewport shading was not applied: " + state.viewport_shading);
    }
    result.applied = true;
    return result;
}

} // namespace raytrophi::templates
