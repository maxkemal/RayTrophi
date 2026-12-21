#pragma once

void drawScene() {
    if (running.valid()) {
        ImGui::TextDisabled("Generating...");
        if (UIWidgets::SecondaryButton("Cancel")) cancel = true;
    } else {
        if (UIWidgets::SecondaryButton("Edit selected")) {
            openRecipe("", true);
        }
        if (state.target.is_object()) {
            const auto name = state.target["object"].get<std::string>();
            const auto display = state.target["display_name"].get<std::string>();
            ImGui::TextWrapped("Editing %s. Choose another plant in the scene or Outliner "
                               "to load its settings.", display.c_str());
            if (name.rfind("plant:", 0) != 0 && UIWidgets::SecondaryButton("Frame in scene")) {
                json current;
                auto status = rtapi::vegetationSceneGet(name, current);
                if (status.ok && current.at("source_id") != state.target.at("source_id")) {
                    status = rtapi::Result::fail("Plant changed. Use Edit selected again.");
                }
                if (status.ok) {
                    status = rtapi::selectObject(name);
                }
                if (status.ok) {
                    status = rtapi::frameSelected(false);
                }
                if (status.ok) {
                    state.draft.setMeshView(false);
                }
                report(status, "Framed the applied plant. Compare shows draft changes.");
            }
            if (supportsBranches() && !state.draft.meshView && !wideWorkspace() && stroke.mode) {
                stroke.inspector();
            }
            ImGui::BeginDisabled(running.valid());
            if (UIWidgets::PrimaryButton("Apply changes")) {
                start(false, true);
            }
            if (UIWidgets::SecondaryButton("Cancel edits")) {
                openRecipe(name, true);
                state.target = nullptr;
            }
            ImGui::EndDisabled();
        } else {
            Form::textRow("name", "Name", state.name, "Species");
            if (state.draft.meshView) {
                Form::vec3Row("position", "Position", state.position);
            }
            if (UIWidgets::PrimaryButton("Add to scene")) {
                start(false, true);
            }
        }
    }
}

