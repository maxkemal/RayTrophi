#pragma once

#include "json.hpp"
#include <functional>
#include <string>

struct SceneData;

namespace Paint {

// The paint module's sections of the project game_design document (Game/GameDesign.h):
// wet_paint (which objects are wet paint surfaces, each surface's paint model
// settings, how particle contacts become paint), balloon_demo and
// hidden_objects. The paint itself is session state and is never saved.
//
// There is no second copy of this state. Saving reads the live wet paint atlas
// and the live demo; loading applies the document on the shared simulation
// clock's first tick. These functions are plugged into the "paint" module's
// ModuleHooks (design_* / setup / reconcile) by PaintGameModule.cpp.

// Resize every registered surface through the Paint Edit texture service.
// Rebuilds the atlas and clears transient wet paint; settings remain unchanged.
bool resizeGamePaintSurfaces(SceneData& scene, int resolution, std::string& error);

// Null when paint has nothing authored (no surfaces and no demo).
// When project_filepath is non-empty, external hidden picture files are copied
// into "<project stem>_pictures/" next to the project and stored as relative paths.
nlohmann::json savePaintDesign(const std::string& project_filepath = {},
                               const std::string& source_project_filepath = {});
// Rebase live picture references only after the main project save succeeded.
void paintDesignSaved(const nlohmann::json& saved_design);
// Applies the paint sections of a loaded document. Problems go to `note`.
void applyPaintDesign(SceneData& scene, const nlohmann::json& design,
                      const std::function<void(const std::string&)>& note);
// A new document was queued (false) or the project is being replaced (true).
void resetPaintDesign(bool project_replaced);

// True while the balloon demo waits for its collider SDF cooks.
bool paintDesignPending();
// Shared simulation clock: advances the pending demo wait.
void tickPaintDesign(SceneData& scene);
// Empty: nothing applied. Otherwise "applied: ..." or the errors of the last apply.
std::string paintDesignStatus();
// Remove wet surfaces / paint colliders of deleted flat nodes.
bool reconcilePaintDesign(SceneData& scene);

} // namespace Paint
