// Included inside VfxActorUI. All authored changes use the actor command history.
QuickPanel::State panel;

void trackEdit(const std::string& id, const Json& pose, bool changed) {
    if (changed && !cancelled && !ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        preview(id, pose, false);
    }
    if (gesture.id == id && !gesture.gizmo) {
        if (ImGui::IsItemActive()) {
            gesture.frame = ImGui::GetFrameCount();
        }
        if (ImGui::IsItemDeactivatedAfterEdit() || (changed && !ImGui::IsItemActive())) {
            finish(!cancelled);
        }
    }
}

void palette(const std::string& id, Json& pose) {
    constexpr Point colors[] = {{1, 1, 1}, {1, .28f, .08f}, {1, .7f, .15f},
                                {.1f, 1, .6f}, {.15f, .55f, 1}, {.7f, .2f, 1}};
    int index = 0;
    for (const auto& c : colors) {
        if (index) {
            VfxLibraryUI::beside("   ");
        }
        ImGui::PushID(index++);
        if (ImGui::ColorButton("##swatch", {c[0], c[1], c[2], 1})) {
            pose["tint"] = c;
            run("actor.update", {{"id", id}, {"tint", c}});
        }
        ImGui::PopID();
    }
    auto rgb = pose.value("tint", Point{1, 1, 1});
    ImGui::SetNextItemWidth((std::min)(15.f * ImGui::GetFontSize(),
                                        ImGui::GetContentRegionAvail().x));
    const bool changed = ImGui::ColorEdit3("##Tint", rgb.data(), ImGuiColorEditFlags_Float);
    if (changed) {
        pose["tint"] = rgb;
    }
    trackEdit(id, pose, changed);
}

void transport(const std::string& id, Json& pose, bool compact) {
    const auto state = VfxTimeline::state(id);
    const auto mode = state.value("state", "");
    const bool portal = state.value("portal", false);
    ImGui::BeginDisabled(state.empty());
    ImGui::BeginDisabled(mode == "playing");
    if (ImGui::Button(mode == "paused" ? "Resume" : "Play")) {
        VfxTimeline::command(id, "actor.play");
    }
    ImGui::EndDisabled();
    VfxLibraryUI::beside("Pause");
    ImGui::BeginDisabled(mode != "playing");
    if (ImGui::Button("Pause")) {
        VfxTimeline::command(id, "actor.pause");
    }
    ImGui::EndDisabled();
    VfxLibraryUI::beside("Stop");
    if (ImGui::Button("Stop")) {
        VfxTimeline::command(id, "actor.stop");
    }
    ImGui::EndDisabled();
    VfxLibraryUI::beside("Loop    ");
    bool loop = pose.value("loop", state.value("loop", true));
    if (ImGui::Checkbox("Loop", &loop)) {
        run("actor.update", {{"id", id}, {"loop", loop}});
    }
    if (compact) {
        VfxLibraryUI::beside("    ");
        const auto c = pose.value("tint", Point{1, 1, 1});
        ImGui::BeginDisabled(!portal);
        if (ImGui::ColorButton("##Color", {c[0], c[1], c[2], 1}, ImGuiColorEditFlags_NoTooltip)) {
            ImGui::OpenPopup("Actor color");
        }
        ImGui::SetItemTooltip("%s", portal ? "Portal tint" : "Requires an active portal layer");
        ImGui::SetNextWindowSize({17.f * ImGui::GetFontSize(), 0.f});
        if (ImGui::BeginPopup("Actor color")) {
            ImGui::PushItemWidth(15 * ImGui::GetFontSize());
            palette(id, pose);
            ImGui::PopItemWidth();
            ImGui::EndPopup();
        }
        ImGui::EndDisabled();
    }
    VfxLibraryUI::beside("Edit");
    if (ImGui::Button("Edit")) {
        VfxLibraryUI::editActor(id, pose.at("preset").get<std::string>());
    }
    ImGui::SetItemTooltip("Open the linked effect in VFX Composer");
    if (compact) {
        VfxLibraryUI::beside("Inspector");
        if (ImGui::Button("Inspector")) {
            panel.toggle();
        }
        return;
    }
    VfxLibraryUI::beside("Curves");
    if (ImGui::Button("Curves")) {
        VfxLibraryUI::editActor(id, pose.at("preset").get<std::string>(), true);
    }
    ImGui::SetItemTooltip("Jump to lifetime curves in VFX Composer");
    if (!state.empty()) {
        ImGui::TextDisabled("%s  %.2f / %.2f s", mode.c_str(), state.value("time_s", 0.),
                            state.value("duration_s", 0.));
    }
    ImGui::SeparatorText("Instance");
    if (portal) {
        ImGui::TextDisabled("Portal tint / white restores source");
        palette(id, pose);
    } else {
        ImGui::TextWrapped("Tint and brightness require an active portal layer.");
    }
    const auto scalar = [&](const char* label, const char* key, float low, float high) {
        ImGui::TextUnformatted(label);
        ImGui::SetNextItemWidth(-1.f);
        float value = pose.value(key, 1.f);
        ImGui::PushID(key);
        const bool changed = ImGui::DragFloat("##local", &value, .01f, low, high, "%.3f",
                                              ImGuiSliderFlags_AlwaysClamp);
        if (changed) {
            pose[key] = value;
        }
        trackEdit(id, pose, changed);
        ImGui::SetItemTooltip("Ctrl-click for precise input");
        ImGui::PopID();
    };
    scalar("Size", "scale", .01f, 100.f);
    if (portal) {
        scalar("Portal brightness", "brightness", 0.f, 8.f);
    }
    scalar("Speed", "speed", .01f, 8.f);
    if (ImGui::Button("Reset instance settings")) {
        run("actor.update", {{"id", id}, {"scale", 1}, {"brightness", 1}, {"speed", 1},
                             {"tint", {1, 1, 1}}, {"loop", true}});
    }
}
