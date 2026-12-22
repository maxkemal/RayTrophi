#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace DNA {
class GeometryDetail;
}
namespace ModelGen {
struct Output;
}

// Text models: a short description is compiled into one mesh object. IPC (model.*) and Python
// (rt.model) both call these. Compiling needs no scene and may run on any thread; only the
// functions marked "main thread" read or change the scene.
// Failed results put {"line","hint"} into `out` when they are known.
namespace rtapi {

struct ModelDraft {
    std::string source;
    std::string object; // set by modelFind; a renamed or copied object keeps the model name of its text
    std::shared_ptr<ModelGen::Output> model;
    std::shared_ptr<DNA::GeometryDetail> geometry;
    // Set by modelFind: the geometry the edit was based on, so a change made meanwhile is noticed.
    bool hasBase = false;
    uint64_t base = 0;
};

// request: source, quality ("mobile"|"game"|"cinematic"), view (bool or list of views), size, path.
Result modelCompile(const nlohmann::json& request, nlohmann::json& out, ModelDraft& draft);

// Creates the object, or replaces the geometry of the one with the model's name as one undo step.
// request: position (new objects), overwrite (objects that no longer match their text), add (always
// a new object; the model is renamed when its name is taken).
Result modelCommit(const nlohmann::json& request, ModelDraft& draft, nlohmann::json& out); // main thread

// Text of a model in the scene: {"name","model","source","quality"}. Undo and redo are followed. With
// `latest`, a mesh edited by hand returns the last text it was built from.
Result modelFind(const std::string& name, bool latest, nlohmann::json& out, ModelDraft& draft); // main thread
// Names of the scene objects whose text is known in this session.
Result modelList(nlohmann::json& out); // main thread

// Applies changed lines to draft.source.
Result modelPatch(const std::string& lines, ModelDraft& draft, nlohmann::json& out);
// Writes parameter values ({"d": 80}) into draft.source. Out-of-range values fail, or are moved into
// range with `clamp`; values that had to follow are listed in out["adjusted"].
Result modelSetParameters(const nlohmann::json& values, bool clamp, ModelDraft& draft, nlohmann::json& out);
// Whether the object was built from a known text: 0 no, 1 yes, 2 edited by hand since. Cheap enough
// for a panel: other meshes are not read.
int modelState(const std::string& name); // main thread

// Measurements of a compiled draft; with `part`, one part and its anchors.
Result modelInspect(const ModelDraft& draft, const std::string& part, nlohmann::json& out);
Result modelHelp(const std::string& topic, nlohmann::json& out);

} // namespace rtapi
