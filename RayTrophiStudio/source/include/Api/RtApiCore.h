/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          Api/RtApiCore.h
* Author:        Kemal Demirtas
* Date:          July 2026
* License:       MIT
* =========================================================================
*
* RtApi — the single stable facade every scripting/automation entry point
* goes through (embedded Python "rt" module, ImGui console, headless CLI,
* future IPC/JSON listener). See docs/API_SCRIPTING_ROADMAP.md.
*
* Rules (must hold for every function added here):
*  - Objects are addressed by nodeName string, never by pointer.
*  - Scene mutations run on the main thread only; cross-thread callers use
*    enqueue() and the main loop drains once per frame.
*  - Mutations go through SceneCommand + SceneHistory so they are undoable.
*  - No exceptions across this boundary: mutations return Result.
*  - Keep this header light: forward declarations only, no heavy includes.
*/
#pragma once
#include "Api/RtApiResult.h"

#include <functional>
#include <string>
#include <vector>

class SceneHistory;

namespace rtapi {

// ---------------------------------------------------------------------------
// Lifecycle — called once from Main.cpp after UIContext / SceneUI exist.
// ---------------------------------------------------------------------------
void bind(UIContext* ctx, SceneHistory* history);
void unbind();
bool isBound();
// The bound context, for in-process callers that must run an IPC handler
// directly (the rt.agent script bindings reuse the agent.* dispatch instead of
// reimplementing it, so script and IPC cannot answer differently). Null when
// unbound. Not an IPC-visible value: nothing here crosses the wire.
UIContext* boundContext();
// ---------------------------------------------------------------------------
// Main-thread dispatch.
// enqueue() may be called from any thread; the callback runs inside the next
// drainMainThreadQueue(), which Main.cpp calls once per frame (skipped while
// a scene load is in progress).
// ---------------------------------------------------------------------------
void enqueue(std::function<void(UIContext&)> fn);
void drainMainThreadQueue();
// ---------------------------------------------------------------------------
// Events (Faz 3b). Callbacks fire on the main thread from drainMainThreadQueue,
// which runs once per frame with scene loads gated out. on_frame_change fires
// whenever the timeline frame differs from the previous drain; on_scene_load
// fires once after a project/scene finishes loading. Each add* returns an id
// used to unsubscribe. Exceptions thrown by a callback are caught by the
// runtime layer and never cross this boundary.
// ---------------------------------------------------------------------------
int addFrameChangeCallback(std::function<void(int)> fn);   // arg: new frame
int addSceneLoadCallback(std::function<void()> fn);
void removeFrameChangeCallback(int id);
void removeSceneLoadCallback(int id);
void clearEventCallbacks();

// Internal notification hooks. notifySceneLoaded() is called by the facade's
// own openProject and by Main.cpp once a UI-driven load completes.
void notifySceneLoaded();

struct TemplateOpenInfo {
    std::string template_id;
    std::string state;
    std::string code;
    bool opened = false;
    bool ui_state_applied = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};
Result openTemplate(const std::string& id, const std::string& conflict_policy,
                    TemplateOpenInfo& out);
Result saveUserTemplate(const std::string& display_name,
                        const std::string& description,
                        const std::string& category);
Result deleteUserTemplate(const std::string& template_id);
// ---------------------------------------------------------------------------
// Undo / redo (thin wrappers over SceneHistory).
// ---------------------------------------------------------------------------
Result undo();
Result undoTransaction(const std::string& transaction_id);
Result redo();
std::string undoDescription();
std::string redoDescription();
// ---------------------------------------------------------------------------
// Scripting. Execution stays on the main thread; Python exceptions are caught
// by the runtime layer and returned through the facade's normal Result model.
// ---------------------------------------------------------------------------
Result runScriptFile(const std::string& filepath);

} // namespace rtapi
