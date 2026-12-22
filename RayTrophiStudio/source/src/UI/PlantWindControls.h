// Included inside VegetationUI so all edits share the active plant and feedback.
static void windClockButton(bool start) {
    json out;
    const auto result = rtapi::vegetationScatter(
        {{"action", start ? "wind_play" : "wind_stop"}, {"group", "*"}}, out);
    if (!result.ok) {
        report(result, {});
    }
}

static void drawPlantWind() {
    if (!ImGui::CollapsingHeader("Real-time wind")) {
        return;
    }
    ImGui::PushID("plantWind");
    ImGui::TextWrapped("Play wind previews enabled plants and groups for 60 s in Material "
                       "view. Wind settings are saved with the scene.");
    bool gpu = rtapi::rasterGpuWind();
    if (ImGui::Checkbox("GPU wind (viewport)", &gpu)) {
        report(rtapi::setRasterGpuWind(gpu), gpu ? "GPU wind on" : "GPU wind off");
    }
    const float elapsed = Vegetation::WindClock::elapsed();
    ImGui::BeginDisabled(!gpu && elapsed < 0);
    if (ImGui::Button(elapsed < 0 ? "Play wind" : "Stop preview", ImVec2(-1, 0))) {
        windClockButton(elapsed < 0);
    }
    ImGui::EndDisabled();
    if (elapsed >= 0) {
        ImGui::ProgressBar(elapsed / 60.0f, ImVec2(-1, 0), "Wind preview");
    }
    if (!state.target.is_object()) {
        ImGui::TextWrapped("Add a tree or grass to the scene, or edit a selected plant.");
        ImGui::PopID();
        return;
    }
    const auto uuid = state.target.at("source_id").get<std::string>();
    const std::string key = "plant:" + uuid;
    auto drawWind = [&](const std::string& id, const InstanceGroup* group) {
        rtapi::ScatterWindInfo wind;
        if (!rtapi::getScatterWind(id, wind).ok) {
            if (!group) {
                ImGui::TextWrapped("Select a plant in the scene to enable wind.");
            }
            return;
        }
        ImGui::PushID(id.c_str());
        ImGui::Separator();
        if (group) {
            ImGui::TextWrapped("%s (%zu placements)", group->name.c_str(), group->instances.size());
        } else {
            ImGui::TextWrapped("Selected plant");
        }
        rtapi::ScatterWindPatch patch;
        bool changed = false;
        if (ImGui::Checkbox(group ? "Wind for entire group" : "Enable wind", &wind.enabled)) {
            patch.enabled = wind.enabled;
            changed = true;
        }
        if (wind.enabled && !gpu) {
            ImGui::TextWrapped("Turn on GPU wind to preview motion.");
        }
        if (ImGui::Checkbox("Follow atmosphere", &wind.inherit_atmosphere)) {
            patch.inherit_atmosphere = wind.inherit_atmosphere;
            changed = true;
        }
        auto slider = [&](const char* label, float value, std::optional<float>& dst,
                          float low, float high) {
            ImGui::TextUnformatted(label);
            ImGui::SetNextItemWidth(-1);
            ImGui::PushID(label);
            if (ImGui::SliderFloat("##value", &value, low, high, "%.2f",
                                   ImGuiSliderFlags_AlwaysClamp)) {
                dst = value;
                changed = true;
            }
            ImGui::PopID();
        };
        slider("Strength", wind.strength, patch.strength, 0, 1);
        slider("Speed", wind.speed, patch.speed, 0, 5);
        if (!wind.inherit_atmosphere) {
            float angle = std::atan2(wind.direction.z, wind.direction.x);
            ImGui::TextUnformatted("Direction");
            ImGui::SetNextItemWidth(-1);
            if (ImGui::SliderAngle("##angle", &angle, -180, 180)) {
                patch.direction = Vec3(std::cos(angle), 0, std::sin(angle));
                changed = true;
            }
        } else {
            ImGui::TextWrapped("Effective strength %.2f, speed %.2f",
                               wind.effective_strength, wind.effective_speed);
            if (wind.enabled && wind.effective_strength == 0) {
                ImGui::TextWrapped("Check atmosphere wind and plant strength, or use local wind.");
            }
        }
        if (ImGui::TreeNode("Wind response")) {
            slider("Turbulence", wind.turbulence, patch.turbulence, 0, 5);
            slider("Trunk bend", wind.trunk_bend, patch.trunk_bend, 0, 5);
            slider("Branch bend", wind.branch_bend, patch.branch_bend, 0, 5);
            slider("Leaf flutter", wind.leaf_flutter, patch.leaf_flutter, 0, 5);
            slider("Sway frequency", wind.sway_frequency, patch.sway_frequency, 0.1f, 5);
            ImGui::TreePop();
        }
        if (changed) {
            const auto result = rtapi::setScatterWind(id, patch);
            if (!result.ok) {
                report(result, {});
            } else if (patch.enabled.value_or(false) && gpu) {
                windClockButton(true);
            }
        }
        ImGui::PopID();
    };
    drawWind(key, nullptr);
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.transient || group.instances.empty()) {
            continue;
        }
        if (std::any_of(group.sources.begin(), group.sources.end(),
                        [&](const ScatterSource& src) { return src.asset_id == key; })) {
            drawWind(std::to_string(group.id), &group);
        }
    }
    ImGui::PopID();
}
