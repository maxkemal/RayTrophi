#include "UI/OutlinerPanel.h"

#include "Api/RtApi.h"
#include "Game/GameRuntime.h"
#include "SceneSelection.h"
#include "TriangleMesh.h"
#include "UIContext.h"
#include "imgui.h"
#include "scene_data.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace OutlinerPanel {
namespace {
struct MeshEntry {
    std::string parent;
    std::vector<std::string> children;
    enum class Visit { New, Visiting, Done } visit = Visit::New;
};

using MeshEntries = std::map<std::string, MeshEntry>;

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

void drawNode(const std::string& name, const MeshEntry& node, const MeshEntries& entries,
              const SceneSelection& selection, std::string& error) {
    const bool selected = selection.hasSelection() && selection.selected.name == name;
    const bool hasChildren = !node.children.empty();
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth |
                              ImGuiTreeNodeFlags_OpenOnArrow;
    if (!hasChildren) {
        flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    }
    if (selected) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }

    ImGui::PushID(name.c_str());
    const bool open = ImGui::TreeNodeEx(name.c_str(), flags);
    if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
        const auto result = rtapi::selectObject(name, ImGui::GetIO().KeyCtrl);
        error = result.ok ? std::string{} : result.error;
    }
    if (open && hasChildren) {
        for (const auto& child : node.children) {
            drawNode(child, entries.find(child)->second, entries, selection, error);
        }
        ImGui::TreePop();
    }
    ImGui::PopID();
}
}

void draw() {
    static std::string error;
    const auto* context = rtapi::boundContext();
    if (!context) {
        return;
    }
    if (!error.empty()) {
        ImGui::TextWrapped("%s", error.c_str());
    }
    MeshEntries entries;
    for (const auto& object : context->scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (mesh && !mesh->nodeName.empty()) {
            entries.try_emplace(mesh->nodeName);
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
    if (!ImGui::TreeNodeEx("World", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }
    ImGui::TreeNodeEx(Game::playtestActive() ? "GameMode / Playtest" : "GameMode",
                      ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen);
    for (const auto& [name, entry] : entries) {
        if (entry.parent.empty()) {
            drawNode(name, entry, entries, context->selection, error);
        }
    }
    if (entries.empty()) {
        ImGui::TextDisabled("No mesh entities.");
    }
    ImGui::TreePop();
}
}
