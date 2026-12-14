#include "Api/RtApiCore.h"
#include "Api/RtApiTemplateBundle.h"
#include "RtApiInternal.h"

#include "Template/TemplateSession.h"
#include "Template/UserTemplateManager.h"

namespace rtapi {

Result openTemplate(const std::string& id, const std::string& conflict_policy,
                    TemplateOpenInfo& out) {
    std::string projectPath;
    std::vector<std::string> scenes;
    return openTemplateAtDestination(id, conflict_policy, {}, out, projectPath, scenes);
}

Result openTemplateAtDestination(const std::string &id, const std::string &conflictPolicy,
                                 const std::string &destination, TemplateOpenInfo &out,
                                 std::string &projectPath, std::vector<std::string> &createdScenes) {
    out = {};
    projectPath.clear();
    createdScenes.clear();
    out.template_id = id;
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    const auto opened = raytrophi::templates::TemplateSession::instance().open(
        id, conflictPolicy, *g_ctx, ui, g_history, destination);
    out.template_id = opened.template_id;
    out.state = opened.state;
    out.code = opened.code;
    out.opened = opened.opened;
    out.ui_state_applied = opened.ui_state_applied;
    out.errors = opened.errors;
    out.warnings = opened.warnings;
    projectPath = opened.project_path;
    createdScenes = opened.created_scenes;
    if (!opened.opened) {
        return Result::fail(opened.errors.empty() ? opened.code : opened.errors.front());
    }
    if (projectPath.empty()) {
        notifySceneLoaded();
    }
    return Result::success();
}

Result saveUserTemplate(const std::string& display_name,
                        const std::string& description,
                        const std::string& category) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (display_name.empty()) return Result::fail("display_name cannot be empty");

    bool saved = raytrophi::templates::UserTemplateManager::instance().saveCurrentSceneAsTemplate(
        display_name, description, category, *g_ctx, ui, g_history);
    if (!saved) {
        return Result::fail("failed to save user template");
    }
    return Result::success();
}

Result deleteUserTemplate(const std::string& template_id) {
    if (template_id.empty()) return Result::fail("template_id cannot be empty");

    bool deleted = raytrophi::templates::UserTemplateManager::instance().deleteUserTemplate(template_id);
    if (!deleted) {
        return Result::fail("failed to delete user template or template not found");
    }
    return Result::success();
}

} // namespace rtapi
