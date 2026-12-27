#pragma once
/*
* RtApiEditor.h - rtapi facade, editor view state (rt.editor).
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"

#include <string>
#include <vector>

namespace rtapi {

// ── Editor view state (rt.editor) ───────────────────────────────────────────
//
// ★★★ Not a hole in the "panels are not scripted" rule — a correction to what
// that rule was protecting. Drawing is exempt because a draw call has no meaning
// outside a frame's draw context, and `rt.ui` (register your own panel, emit
// widgets) stays in-process for exactly that reason. But which editor is OPEN is
// not a draw call, it is a VALUE, and leaving it unreadable made agents
// structurally blind to this repository's most expensive failure class: the
// panel disagreeing with the core. `Volume` as a default made the panel a liar;
// the gas shader reader answered from a field the writer never touched. Neither
// is visible to a caller that can only read the solver.
//
// ★★ What is deliberately NOT here: driving widgets ("click the button labelled
// X"). That would make labels load-bearing, break on every restyle, and restore
// the UI as an authority. If a button does something, that something needs its
// own API — which is rule 1, not an exception to it.
struct EditorState {
    // "none" | "dope_sheet" | "graph_editor" | "audio" | "audio_mixer" | "console" | "assets" |
    // "simulation" | "geometry" | "material" | "terrain" | "anim_graph"
    std::string bottom_editor;
    // "simulation" | "geometry" | "material" | "terrain" | "animation"
    std::string node_editor_domain;
    bool        node_editor_open = false;   // the Nodes window itself is showing
    // ★★★ EVERY bottom editor currently showing, not just the first one found.
    // `bottom_editor` above names one, and a reader that only ever names one
    // cannot report the failure it is most likely to be asked about: two panels
    // open at once because an exclusivity rule was routed around. A reader that
    // structurally cannot see a defect is the same trap as the gas shader reader
    // that answered from a field its writer never touched.
    std::vector<std::string> open_editors;
    // Which SCOPED simulation graph the Nodes canvas is on: "object" | "domain"
    // | "world", plus the owner's name (empty for world, and empty for the
    // other two when nothing has been picked yet). Reported even when the Nodes
    // window is closed — it is the selection, not a property of the window.
    std::string sim_graph_scope;
    std::string sim_graph_owner;
    std::string properties_tab;
};
EditorState editorState();
Result setBottomEditor(const std::string& name);
Result setNodeEditorDomain(const std::string& name);
Result setPropertiesTab(const std::string& name);
// ★ Selecting a scope does not require a graph to exist there: the panel draws
// an explicit empty state, which is how a user reaches graph creation at all.
Result setSimGraphScope(const std::string& scope, const std::string& owner);

} // namespace rtapi
