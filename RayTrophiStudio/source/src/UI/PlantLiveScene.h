#pragma once

// Included once inside VegetationUI. Only explicit editor gestures enqueue scene
// writes. Reading or setting a script draft alone must never mutate a scene.
struct LiveSceneEdit {
    bool enabled = true;
    bool pending = false;
    uint64_t wanted = 0;
    uint64_t submitted = 0;
    double changedAt = 0.0;
    std::string project;
    std::string source;
    std::atomic<bool> cancel{false};
    std::future<Finished> job;

    bool available() const {
        return state.visible && !state.draft.meshView && !state.draft.focused &&
               state.target.is_object() && !running.valid() && !state.draft.busy;
    }

    void stop() {
        pending = false;
        cancel = true;
    }

    void queue() {
        if (!enabled || !available()) {
            return;
        }
        pending = true;
        wanted = state.draft.revision;
        changedAt = ImGui::GetTime();
        project = ProjectManager::getInstance().getCurrentFilePath();
        source = state.target.at("source_id").get<std::string>();
        if (job.valid() && submitted != wanted) {
            cancel = true;
        }
    }

    bool current() const {
        return enabled && available() && wanted == state.draft.revision &&
               state.target.at("source_id") == source &&
               ProjectManager::getInstance().getCurrentFilePath() == project;
    }

    void tick() {
        if (!pending && !job.valid()) {
            return;
        }
        if (!current()) {
            stop();
        }
        if (job.valid()) {
            if (job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                return;
            }
            Finished frame = job.get();
            if (!cancel && submitted == wanted && current()) {
                if (!frame.result.ok) {
                    report(frame.result, {});
                    return;
                }
                // Commit checks the original object, source ID and scene revision.
                const auto status = rtapi::vegetationCommitScene(*frame.scene, frame.out);
                if (!status.ok) {
                    report(status, {});
                    return;
                }
                state.target = std::move(frame.out);
                state.stats = state.target.at("stats");
                state.failed = false;
                state.message.clear();
                // Keep draft history and active widget state intact.
            }
        }
        if (!pending || !current() || live.job.valid()) {
            return;
        }
        // Coalesce motion. A short pause or pointer release submits the latest
        // shape without disabling the active slider or queuing intermediate meshes.
        const double quiet = ImGui::IsMouseDown(0) ? 0.18 : 0.045;
        if (ImGui::GetTime() - changedAt < quiet) {
            return;
        }
        json request = {{"species", state.species}, {"parameters", state.values}};
        for (const auto* key : {"object", "source_id", "revision"}) {
            request[key] = state.target.at(key);
        }
        submitted = wanted;
        pending = false;
        cancel = false;
        job = std::async(std::launch::async, [this, request = std::move(request)] {
            Finished frame;
            try {
                frame.scene = std::make_shared<Vegetation::PreviewCache>();
                frame.result = rtapi::vegetationPrepareScene(request, *frame.scene, frame.out, &cancel);
            } catch (const std::exception& e) {
                frame.result = rtapi::Result::fail(e.what());
            }
            return frame;
        });
    }

    void controls() {
        if (!state.target.is_object()) {
            ImGui::TextWrapped("Choose a tree or use Edit selected to enable live editing.");
            return;
        }
        if (ImGui::Checkbox("Live scene updates", &enabled) && !enabled) {
            stop();
        }
        ImGui::TextWrapped("Editing %s", state.target.at("display_name").get_ref<const std::string&>().c_str());
        if (pending || (job.valid() && !cancel)) {
            ImGui::TextDisabled("Updating tree...");
            ImGui::SameLine();
            if (ImGui::SmallButton("Stop")) {
                stop();
            }
        } else if (!enabled) {
            ImGui::TextWrapped("Use Apply changes to update the tree.");
        }
    }
};

LiveSceneEdit sceneEdit;

void cancelSceneEdit() {
    sceneEdit.stop();
}

// Mark only changes originating from a control drawn within this scope.
struct SceneEditGesture {
    const uint64_t before = state.draft.revision;
    ~SceneEditGesture() {
        if (before != state.draft.revision) {
            sceneEdit.queue();
        }
    }
};
