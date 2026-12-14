#pragma once
#include "Api/RtApiResult.h"

#include <string>
#include <vector>

struct SceneData;
struct UIContext;

namespace Core {

// Per-scene object selection-lock and solo/isolate state kept out of scene_data.h
// so editor authoring enhancements stay header-cheap (incremental builds).
void setObjectLocked(const SceneData &scene, const std::string &name, bool locked);
bool isObjectLocked(const SceneData &scene, const std::string &name);
std::vector<std::string> lockedObjects(const SceneData &scene);
void renameLockedObject(const SceneData &scene, const std::string &old_name,
                        const std::string &new_name);
void clearOutlinerState(const SceneData &scene);

// Solo / isolate a single object (or set of objects) in the viewport, preserving
// every other object's previous visibility so clearSolo() restores the exact state.
bool setSoloObject(UIContext &ctx, const std::string &name, std::string &out_error);
bool clearSolo(UIContext &ctx);
bool isSoloActive(const SceneData &scene);
std::string soloTarget(const SceneData &scene);

} // namespace Core

namespace rtapi {
Result setObjectLocked(const std::string &name, bool locked);
Result isObjectLocked(const std::string &name, bool &out_locked);
Result setSoloObject(const std::string &name);
Result clearSolo();
} // namespace rtapi
