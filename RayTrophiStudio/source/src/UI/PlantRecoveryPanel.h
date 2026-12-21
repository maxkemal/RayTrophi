#pragma once

struct PlantRecoveryPanel {
    std::atomic<bool> stop{false};
    json last;
    std::future<json> job;

    void scan() {
        if (job.valid()) {
            return;
        }
        stop = false;
        job = std::async(std::launch::async, [this] {
            json result;
            const auto status = rtapi::vegetationRepair(json::object(), result, &stop);
            if (!status.ok) {
                return json{{"failure", status.error}};
            }
            return result;
        });
    }

    void tick(bool entering) {
        if (job.valid() && job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            last = job.get();
            if (last.contains("failure")) {
                report(rtapi::Result::fail(last.at("failure").get<std::string>()), {});
            } else {
                if (last.value("writes", 0) > 0) {
                    rtapi::vegetationPublish();
                }
                state.presetsLoaded = false;
                refreshSaved();
                if (!last.at("errors").empty()) {
                    report(rtapi::Result::fail("Check Saved plants for recovery issues."), {});
                }
            }
        }
        if (entering) {
            scan();
        }
    }

    void draw() {
        if (job.valid()) {
            ImGui::TextWrapped("Checking recipes and restoring missing files...");
            if (ImGui::Button("Cancel scan")) {
                stop = true;
            }
            return;
        }
        if (ImGui::Button("Repair missing files")) {
            scan();
        }
        ImGui::SetItemTooltip("Restore missing generated files and presets. Existing files stay intact.");
        if (!last.is_object()) {
            return;
        }
        if (last.contains("failure")) {
            ImGui::TextWrapped("%s", last.at("failure").get_ref<const std::string&>().c_str());
            return;
        }
        if (last.value("cancelled", false)) {
            ImGui::TextWrapped("Scan cancelled. Completed repairs were kept.");
        }
        ImGui::TextWrapped("%zu backed up, %zu restored, %zu issues",
                           last.at("backed_up").size(), last.at("repaired").size(),
                           last.at("errors").size());
        if (ImGui::TreeNode("Backup location")) {
            const auto& path = last.at("backup_directory").get_ref<const std::string&>();
            ImGui::TextWrapped("%s", path.c_str());
            if (ImGui::Button("Copy folder path")) {
                ImGui::SetClipboardText(path.c_str());
            }
            ImGui::TreePop();
        }
        for (const auto& problem : last.at("errors")) {
            ImGui::TextWrapped("%s - %s", problem.at("asset").get_ref<const std::string&>().c_str(),
                               problem.at("error").get_ref<const std::string&>().c_str());
        }
    }
};

PlantRecoveryPanel recoveryPanel;
