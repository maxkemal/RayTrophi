#pragma once
// Private ProjectManager hook; no new SceneData or shared rig struct ABI.
#include "Animation/CinematicAnatomy.h"
#include "TriangleMesh.h"
#include "scene_data.h"
#include <algorithm>
#include <string>
#include <unordered_set>

namespace CinematicAnatomyPersistence {
using Json = nlohmann::json;

inline void saveContext(const SceneData& scene, const SceneData::ImportedModelContext& model,
                        Json& context) {
    // Derived flat meshes are transient and regenerated from the baked asset.
    // Do not save their names as canonical rig-bound game meshes either.
    const auto prefix = model.importName + "__Anatomy_";
    std::unordered_set<std::string> derived;
    for (const auto& member : model.members) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
        if (mesh && mesh->transient && mesh->nodeName.rfind(prefix, 0) == 0) {
            derived.insert(mesh->nodeName);
        }
    }
    if (!derived.empty()) {
        auto persistent = model.rigBoundMeshes;
        persistent.erase(std::remove_if(persistent.begin(), persistent.end(),
            [&](const std::string& name) { return derived.count(name) != 0; }), persistent.end());
        context["rigBoundMeshes"] = std::move(persistent);
    }
    Json report;
    std::string error;
    if (!CinematicAnatomy::get(scene, model.importName, report, error)) return;
    const auto quality = report.value("quality", std::string("game"));
    const auto view = report.value("view", std::string("skin"));
    const float effort = report.value("effort_multiplier", .8f);
    const auto swing = report.value("swing", Json::object());
    const auto requested = report.value("requested_quality", quality);
    if (quality == "game" && requested == "game" && view == "skin" && effort == .8f &&
        swing.value("enabled", true) && swing.value("amount", 1.f) == 1.f) {
        return; // Legacy game-only projects need no new persistent setting.
    }
    Json saved = {{"version", 1}, {"quality", requested}, {"view", view},
                  {"effort_multiplier", effort},
                  {"swing", {{"enabled", swing.value("enabled", true)},
                             {"amount", swing.value("amount", 1.f)}}}};
    // Base mesh visibility is hidden while cinematic is active. Preserve the
    // original flags so game fallback and quality switching still work.
    const auto visibility = report.find("game_visibility");
    if (visibility != report.end() && visibility->is_object()) {
        saved["game_visibility"] = *visibility;
    }
    context["cinematicAnatomy"] = std::move(saved);
}

inline bool restoreContext(SceneData& scene, const std::string& character, const Json& saved,
                           std::string& error) {
    // Never let a saved visibility map touch another character or a transient
    // mesh. The old game body is authoritative and is restored first.
    const auto model = std::find_if(scene.importedModelContexts.begin(),
        scene.importedModelContexts.end(), [&](const auto& candidate) {
            return candidate.importName == character;
        });
    if (model == scene.importedModelContexts.end()) {
        error = "cinematic_anatomy_character_missing";
        return false;
    }
    try {
        if (!saved.is_object() || !saved.contains("version") ||
            !saved["version"].is_number_integer() || saved["version"] != 1) {
            error = "cinematic_anatomy_persistence_schema";
            CinematicAnatomy::recordRestoreError(scene, character, "cinematic", error);
            return false;
        }
        const auto visibility = saved.find("game_visibility");
        if (visibility != saved.end() && visibility->is_object()) {
            for (const auto& member : model->members) {
                const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
                if (!mesh || mesh->transient ||
                    mesh->nodeName.rfind(character + "_", 0) != 0) {
                    continue;
                }
                const auto flag = visibility->find(mesh->nodeName);
                if (flag != visibility->end() && flag->is_boolean()) {
                    mesh->visible = flag->get<bool>();
                }
            }
        }
        Json patch = saved;
        patch.erase("version");
        patch.erase("game_visibility");
        Json report;
        if (CinematicAnatomy::set(scene, character, patch, report, error)) return true;

        // A missing or mismatched asset must not stop the rest of the project
        // opening. Restore game representation; retain scalar preferences if
        // they are still valid. Keep the explicit error for IPC/UI inspection.
        const std::string failed = error;
        const auto requested = saved.value("quality", std::string("cinematic"));
        patch["quality"] = "game";
        patch["view"] = "skin";
        std::string fallbackError;
        CinematicAnatomy::set(scene, character, patch, report, fallbackError);
        error = failed;
        CinematicAnatomy::recordRestoreError(scene, character, requested, error);
        return false;
    } catch (const std::exception&) {
        error = "cinematic_anatomy_persistence_schema";
        CinematicAnatomy::recordRestoreError(scene, character, "cinematic", error);
        return false;
    }
}

} // namespace CinematicAnatomyPersistence
