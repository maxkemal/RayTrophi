#pragma once

// Included in VegetationUI's private namespace. The path is part of draft history.
// Sampling settings are tools, not dependencies of the saved plant.
void drawPlantPath(json path, const json& preset) {
    static int selected = 0;
    static std::string spline;
    static std::string target;
    static std::string message;
    static std::string previous;
    static int projection = 0;
    static float reach = .5f;
    static float step = .25f;
    static float normal[3]{};
    const bool ivy = state.species == "Climbing Ivy";
    if (previous != state.species) {
        previous = state.species;
        normal[0] = 0;
        normal[1] = ivy ? 0.f : 1.f;
        normal[2] = ivy ? 1.f : 0.f;
        projection = selected = 0;
        message.clear();
    }
    ImGui::PushID("plantGuide");
    auto commit = [&](const json& points, const std::string& key = {}) {
        json next = state.values;
        next["path"] = points;
        state.draft.replace(std::move(next), key);
        message.clear();
    };
    if (ImGui::Button("Reset path")) {
        commit(preset);
        path = preset;
    }
    auto validPoint = [](const json& point) {
        return point.is_array() && (point.size() == 3 || point.size() == 6) &&
               std::all_of(point.begin(), point.end(), [](const json& v) {
                   return v.is_number();
               });
    };
    if (!path.is_array() || path.size() < 2 || path.size() > 256 ||
        !std::all_of(path.begin(), path.end(), validPoint)) {
        ImGui::TextWrapped("Invalid guide. Reset path to edit.");
        ImGui::PopID();
        return;
    }
    const int count = int(path.size());
    selected = std::clamp(selected, 0, count - 1);
    int number = selected + 1;
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##Point", &number, 1, count, "Guide point %d", ImGuiSliderFlags_AlwaysClamp);
    selected = number - 1;
    auto& row = path[selected];
    float xyz[3] = {row[0].get<float>(), row[1].get<float>(), row[2].get<float>()};
    if (Form::vec3Row("guidePos", "Local XYZ", xyz)) {
        for (int i = 0; i < 3; ++i) {
            row[i] = xyz[i];
        }
        commit(path, "path" + std::to_string(selected));
    }
    ImGui::BeginDisabled(count >= 256);
    if (ImGui::Button("Insert after")) {
        auto point = row;
        const bool last = selected == count - 1;
        const auto& other = path[last ? selected - 1 : selected + 1];
        for (int i = 0; i < 3; ++i) {
            point[i] = xyz[i] + (other[i].get<float>() - xyz[i]) * (last ? -1.f : .5f);
        }
        path.insert(path.begin() + (++selected), point);
        commit(path);
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(count <= 2);
    if (ImGui::Button("Remove")) {
        path.erase(path.begin() + selected);
        commit(path);
    }
    ImGui::EndDisabled();
    if (!state.target.is_object() && ImGui::TreeNode("Sample world guide")) {
        Form::vec3Row("pathAnchor", "Origin", state.position);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##Source", spline.empty() ? "Current points" : spline.c_str())) {
            if (ImGui::Selectable("Current points", spline.empty())) {
                spline.clear();
            }
            std::vector<rtapi::SplineInfo> curves;
            rtapi::listSplines(curves);
            for (const auto& curve : curves) {
                if (ImGui::Selectable(curve.name.c_str(), spline == curve.name)) {
                    spline = curve.name;
                }
            }
            ImGui::EndCombo();
        }
        const char* modes[] = {"none", "mesh", "terrain", "follow"};
        const char* labels[] = {"No projection", "Mesh", "Terrain", "Follow mesh"};
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##Snap", &projection, labels, ivy ? 4 : 3) && projection == 3) {
            step = .08f;
        }
        if (projection == 3) {
            ImGui::TextWrapped("Tracks the first named mesh. Keep the guide near its surface.");
        }
        if (projection == 1 || projection == 3) {
            Form::textRow("target", "Target", target, "Any nearest mesh");
        }
        if (projection != 2 && (ivy || projection)) {
            Form::vec3Row("direction", "Outward", normal);
        }
        if (projection) {
            ImGui::DragFloat("Reach (m)", &reach, .01f, .01f, 20.f);
        }
        ImGui::DragFloat("Step (m)", &step, .01f, .02f, 10.f);
        ImGui::TextWrapped("Snapshot only. Resample after moving the source.");
        if (ImGui::Button("Sample path")) {
            auto at = state.position;
            json request = {{"species", state.species}, {"projection", modes[projection]},
                            {"distance", reach}, {"step", step}, {"origin", {at[0], at[1], at[2]}}};
            if (projection == 1 || projection == 3) {
                request["target"] = target;
            }
            if (projection != 2) {
                request["normal"] = {normal[0], normal[1], normal[2]};
            }
            if (!spline.empty()) {
                request["spline"] = spline;
            } else {
                for (const auto& point : path) {
                    request["points"].push_back({point[0].get<float>() + at[0],
                                                 point[1].get<float>() + at[1],
                                                 point[2].get<float>() + at[2]});
                }
            }
            json sampled;
            auto result = rtapi::vegetationPath(request, sampled);
            if (result.ok) {
                commit(sampled.at("path"));
                selected = 0;
                message = sampled.at("count").dump() + " samples";
                if (sampled.contains("target")) {
                    message += " on " + sampled.at("target").get<std::string>();
                }
            } else {
                message = result.error;
            }
        }
        ImGui::TextWrapped("%s", message.c_str());
        ImGui::TreePop();
    }
    ImGui::PopID();
}
