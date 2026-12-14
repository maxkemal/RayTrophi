#include "Core/SceneOutlinerState.h"

#include "Api/RtApiScene.h"
#include "Api/RtApiInternal.h"
#include "Triangle.h"
#include "TriangleMesh.h"
#include "UIContext.h"
#include "scene_data.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace Core {
namespace {

struct SceneState {
    std::unordered_set<std::string> locked;
    bool solo_active = false;
    std::string solo_target;
    std::unordered_map<std::string, bool> solo_saved_visibility;
};

std::mutex &stateMutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<const SceneData *, SceneState> &stateMap() {
    static std::unordered_map<const SceneData *, SceneState> map;
    return map;
}

void applyNodeVisibility(const std::string &name, bool visible) {
    (void)rtapi::setObjectVisible(name, visible);
}

} // namespace

void setObjectLocked(const SceneData &scene, const std::string &name, bool locked) {
    if (name.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(stateMutex());
    auto &st = stateMap()[&scene];
    if (locked) {
        st.locked.insert(name);
    } else {
        st.locked.erase(name);
    }
}

bool isObjectLocked(const SceneData &scene, const std::string &name) {
    if (name.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(stateMutex());
    const auto it = stateMap().find(&scene);
    if (it == stateMap().end()) {
        return false;
    }
    return it->second.locked.find(name) != it->second.locked.end();
}

std::vector<std::string> lockedObjects(const SceneData &scene) {
    std::vector<std::string> out;
    std::lock_guard<std::mutex> lock(stateMutex());
    const auto it = stateMap().find(&scene);
    if (it == stateMap().end()) {
        return out;
    }
    out.assign(it->second.locked.begin(), it->second.locked.end());
    std::sort(out.begin(), out.end());
    return out;
}

void renameLockedObject(const SceneData &scene, const std::string &old_name,
                        const std::string &new_name) {
    std::lock_guard<std::mutex> lock(stateMutex());
    const auto it = stateMap().find(&scene);
    if (it == stateMap().end()) {
        return;
    }
    auto &st = it->second;
    if (st.locked.erase(old_name) > 0 && !new_name.empty()) {
        st.locked.insert(new_name);
    }
    if (st.solo_active && st.solo_target == old_name) {
        st.solo_target = new_name;
    }
    const auto vis_it = st.solo_saved_visibility.find(old_name);
    if (vis_it != st.solo_saved_visibility.end()) {
        const bool saved = vis_it->second;
        st.solo_saved_visibility.erase(vis_it);
        st.solo_saved_visibility[new_name] = saved;
    }
}

void clearOutlinerState(const SceneData &scene) {
    std::lock_guard<std::mutex> lock(stateMutex());
    stateMap().erase(&scene);
}

bool setSoloObject(UIContext &ctx, const std::string &name, std::string &out_error) {
    if (name.empty()) {
        out_error = "Object name is required for solo.";
        return false;
    }
    SceneData &scene = ctx.scene;
    bool target_found = false;
    for (const auto &obj : scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName == name && !scene.isEditorPendingDeleteObjectName(name)) {
                target_found = true;
                break;
            }
        } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            if (tri->getNodeName() == name && !scene.isEditorPendingDeleteObjectName(name)) {
                target_found = true;
                break;
            }
        }
    }
    if (!target_found) {
        out_error = "Object not found: " + name;
        return false;
    }

    std::unordered_map<std::string, bool> snapshot;
    {
        std::lock_guard<std::mutex> lock(stateMutex());
        auto &st = stateMap()[&scene];
        if (!st.solo_active) {
            for (const auto &obj : scene.world.objects) {
                if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
                    if (!tm->nodeName.empty() && !tm->transient &&
                        tm->nodeName.rfind("__", 0) != 0) {
                        st.solo_saved_visibility.emplace(tm->nodeName, tm->visible);
                    }
                } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
                    const std::string &n = tri->getNodeName();
                    if (!n.empty() && n.rfind("__", 0) != 0) {
                        st.solo_saved_visibility.emplace(n, tri->visible);
                    }
                }
            }
        }
        st.solo_active = true;
        st.solo_target = name;
        snapshot = st.solo_saved_visibility;
    }

    for (const auto &kv : snapshot) {
        applyNodeVisibility(kv.first, kv.first == name);
    }
    applyNodeVisibility(name, true);
    return true;
}

bool clearSolo(UIContext &ctx) {
    std::unordered_map<std::string, bool> saved;
    {
        std::lock_guard<std::mutex> lock(stateMutex());
        const auto it = stateMap().find(&ctx.scene);
        if (it == stateMap().end() || !it->second.solo_active) {
            return false;
        }
        saved = std::move(it->second.solo_saved_visibility);
        it->second.solo_saved_visibility.clear();
        it->second.solo_active = false;
        it->second.solo_target.clear();
    }
    for (const auto &kv : saved) {
        applyNodeVisibility(kv.first, kv.second);
    }
    return true;
}

bool isSoloActive(const SceneData &scene) {
    std::lock_guard<std::mutex> lock(stateMutex());
    const auto it = stateMap().find(&scene);
    return it != stateMap().end() && it->second.solo_active;
}

std::string soloTarget(const SceneData &scene) {
    std::lock_guard<std::mutex> lock(stateMutex());
    const auto it = stateMap().find(&scene);
    if (it == stateMap().end() || !it->second.solo_active) {
        return {};
    }
    return it->second.solo_target;
}

} // namespace Core

namespace rtapi {

Result setObjectLocked(const std::string &name, bool locked) {
    if (!g_ctx) {
        return notBound();
    }
    if (!objectExists(name)) {
        return Result::fail("object not found: " + name);
    }
    Core::setObjectLocked(g_ctx->scene, name, locked);
    return Result::success();
}

Result isObjectLocked(const std::string &name, bool &out_locked) {
    out_locked = false;
    if (!g_ctx) {
        return notBound();
    }
    out_locked = Core::isObjectLocked(g_ctx->scene, name);
    return Result::success();
}

Result setSoloObject(const std::string &name) {
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (name.empty()) {
        Core::clearSolo(*g_ctx);
        return Result::success();
    }
    std::string error;
    if (!Core::setSoloObject(*g_ctx, name, error)) {
        return Result::fail(error);
    }
    return Result::success();
}

Result clearSolo() {
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    Core::clearSolo(*g_ctx);
    return Result::success();
}

} // namespace rtapi
