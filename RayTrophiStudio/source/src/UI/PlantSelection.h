#pragma once

// Observe only selection changes. A draft or a linked scatter source opened
// explicitly must not be replaced just because an old selection still exists.
void followTreeSelection() {
    static std::string observed;
    static std::string project;
    const auto current = ProjectManager::getInstance().getCurrentFilePath();
    if (current != project) {
        project = current;
        observed.clear();
        stroke.reset();
        sceneEdit.stop();
        state.target = nullptr;
    }
    if (state.draft.meshView || state.draft.focused || state.draft.busy ||
        running.valid() || sceneEdit.pending || sceneEdit.job.valid() || stroke.dragging) {
        return;
    }
    std::string name;
    for (const auto& item : rtapi::listSelection()) {
        if (item.primary && item.type == "object") {
            name = item.name;
            break;
        }
    }
    if (name == observed) {
        return;
    }
    observed = name;
    if (name.empty()) {
        return;
    }
    json plant;
    if (!rtapi::vegetationSceneGet(name, plant).ok) {
        return;
    }
    if (state.target.is_object() && state.target.at("object") == name &&
        state.target.at("source_id") == plant.at("source_id") &&
        state.target.at("revision") == plant.at("revision")) {
        return;
    }
    if (!state.target.is_object() &&
        (!state.draft.parameters().empty() || state.draft.undoCount() > 0 ||
         state.draft.redoCount() > 0)) {
        report(rtapi::Result::fail("Draft kept. Save it before using Edit selected "
                                  "to replace it with the selected tree."), {});
        return;
    }
    if (state.target.is_object() && (!sceneEdit.enabled || state.failed) &&
        state.draft.undoCount() > 0) {
        // Never silently discard a manual draft or repoint it at the new tree.
        report(rtapi::Result::fail("Manual draft kept on the previous tree. "
            "Apply or cancel it, then use Edit selected to switch."), {});
        return;
    }
    stroke.reset();
    state.target = nullptr;
    openRecipe(name, true);
}
