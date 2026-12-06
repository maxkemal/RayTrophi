#pragma once

#include "imgui.h"

#include <string>
#include <unordered_map>
#include <vector>

struct SceneData;
struct UIContext;

namespace UI {
namespace OutlinerSmart {

enum class FilterKind : int {
    All = 0,
    Mesh = 1,
    Hidden = 2,
    Locked = 3,
    Runtime = 4,
};

enum class ObjectKind : int {
    Mesh = 0,
    Skinned = 1,
    Terrain = 2,
    Water = 3,
    River = 4,
    Spline = 5,
    RuntimeGenerated = 6,
};

enum class MiniIcon : int {
    EyeOpen = 0,
    EyeClosed = 1,
    LockOpen = 2,
    LockClosed = 3,
    Solo = 4,
    Spline = 5,
    Runtime = 6,
    ImportFolder = 7,
};

struct ViewState {
    FilterKind filter_kind = FilterKind::All;
    bool group_by_import = true;
    bool show_runtime_folder = true;
    bool reveal_requested = false;
};

ViewState &sharedState();

// Classifies a scene object name into a semantic category so Terrain, Water,
// River, Skinned, Spline, and Runtime/Generated meshes receive distinct icons
// and filtering instead of appearing as plain generic meshes.
ObjectKind classifyObject(const SceneData &scene, const std::string &name, bool has_skin);
bool isRuntimeGeneratedObject(const SceneData &scene, const std::string &name);
std::string importGroupPrefixFor(const SceneData &scene, const std::string &name);

// Draws clean vector icons for Outliner rows (Eye, Lock, Solo, Spline, Runtime, Folder)
// plus semantic object type icons using UIWidgets::DrawIcon.
void drawMiniIcon(ImDrawList *dl, MiniIcon icon, ImVec2 pos, float size, ImU32 color);
bool miniIconButton(const char *id, MiniIcon icon, bool active, ImVec4 active_color,
                    ImVec4 idle_color, const char *tooltip);
void drawObjectKindIcon(ObjectKind kind, float size = 14.0f);

// Compact filter chip bar + Group-by-Import toggle + active Solo restore banner.
void drawSmartToolbar(const UIContext &ctx, ViewState &state);

// Returns true if an object passes the current smart filter chip.
bool passesSmartFilter(const SceneData &scene, const std::string &name, bool visible,
                       ObjectKind kind, FilterKind filter);

struct ImportCluster {
    std::string prefix;
    std::vector<std::size_t> indices;
};

// Partitions visible object indices into:
//   - import_clusters (2+ objects sharing an importedModelContexts prefix when group_by_import),
//   - standalone_indices (normal user objects),
//   - runtime_indices (transient / "__"-prefixed demo/runtime meshes).
void partitionObjects(const SceneData &scene, const std::vector<std::size_t> &visible_indices,
                      const std::vector<std::string> &names_by_index, bool group_by_import,
                      std::vector<ImportCluster> &out_clusters,
                      std::vector<std::size_t> &out_standalone,
                      std::vector<std::size_t> &out_runtime);

} // namespace OutlinerSmart
} // namespace UI
