#pragma once

    // BranchStroke members. The overlay is temporary. The persisted operation is
    // a branchEdits entry validated by the same service used by scripts and IPC.
    void shapeInspector() {
        ImGui::TextUnformatted(mode == Shape ? "Shape branches" : "Prune branches");
        ImGui::TextWrapped(mode == Shape ?
            "Drag a generated branch or fork to bend it. Use Edit for drawn stems." :
            "Draw across a limb or click the cut point. Red shows what will be removed.");
        if (mode == Prune) {
            ImGui::Checkbox("Remove whole branch", &whole);
        }
        ImGui::TextWrapped("Esc cancels. Undo restores the last change.");
        if (!state.values.contains("branchEdits")) {
            return;
        }
        auto params = state.values;
        auto& rows = params["branchEdits"];
        ImGui::Separator();
        ImGui::Text("Branch edits (%d)", int(rows.size()));
        if (ImGui::Button("Reset branch edits")) {
            params.erase("branchEdits");
            submit(std::move(params));
            return;
        }
        for (size_t i = rows.size(); i-- > 0;) {
            const auto& e = rows[i];
            const bool cut = e.contains("prune");
            ImGui::PushID(int(i));
            const bool restore = ImGui::SmallButton(cut ? "Regrow" : "Unbend");
            ImGui::SameLine();
            ImGui::TextWrapped("%s", e.at("axis").get_ref<const std::string&>().c_str());
            if (cut && e.contains("at")) {
                ImGui::SameLine();
                ImGui::TextDisabled("%.1f%%", e.at("at").get<double>() * 100);
            }
            ImGui::PopID();
            if (restore) {
                rows.erase(i);
                if (rows.empty()) {
                    params.erase("branchEdits");
                }
                submit(std::move(params));
                return;
            }
        }
    }

    // Intersect the projected blade stroke with the projected wood in one
    // pass. Convert the screen interpolation back to perspective-correct t.
    bool crossAxis(const View& view, ImVec2 from, ImVec2 to) {
        const float dx = to.x - from.x, dy = to.y - from.y;
        float first = 2.0f;
        for (const auto& a : axes) {
            if (a.id == "t" || (!whole && a.end <= 0.02)) {
                continue;
            }
            ImVec2 p, q;
            float z = view.project(a.path.front(), p);
            for (size_t i = 1; i < a.path.size(); ++i) {
                const float end = view.project(a.path[i], q);
                const float x = q.x - p.x, y = q.y - p.y;
                const float det = dx * y - dy * x;
                if (z > 0.01f && end > 0.01f && std::abs(det) > 1e-5f) {
                    const float px = p.x - from.x, py = p.y - from.y;
                    const float blade = (px * y - py * x) / det;
                    const float u = (px * dy - py * dx) / det;
                    if (blade >= 0 && blade <= 1 && blade < first && u >= 0 && u <= 1) {
                        const float t = view.camera.orthographic ? u :
                            u * z / ((1 - u) * end + u * z);
                        const auto at = a.fraction(i - 1) + t * (a.fraction(i) - a.fraction(i - 1));
                        if (whole || (at >= 0.02 && at <= 0.999 && at < a.end)) {
                            first = blade;
                            parent = a.id;
                            attach = at;
                            origin = a.path[i - 1] + (a.path[i] - a.path[i - 1]) * t;
                        }
                    }
                }
                p = q;
                z = end;
            }
        }
        return first <= 1;
    }

    void shapeGesture(const View& view, bool hover, bool click) {
        const auto mouse = ImGui::GetMousePos();
        if (mode == Prune && click) {
            dragging = true;
            press = last = mouse;
            parent.clear();
        }
        if (mode == Prune && dragging) {
            auto* ink = ImGui::GetForegroundDrawList();
            ink->AddLine(press, mouse, IM_COL32(255, 200, 110, 230), 2.0f);
            if (parent.empty() && hover && !crossAxis(view, last, mouse) &&
                ImGui::IsMouseReleased(0) && distance(mouse, press) <= 4) {
                snap(view, mouse);
            }
            last = mouse;
            if (parent.empty()) {
                dragging = ImGui::IsMouseDown(0);
                return;
            }
        } else if (!dragging && (!hover || !snap(view, mouse))) {
            return;
        }
        if (click && !dragging) {
            dragging = true;
            press = mouse;
            attach = (std::max)(0.05, attach);
        }
        const Vec3 delta = dragging && mode != Prune ?
            view.onPlane(mouse, origin) - view.onPlane(press, origin) : Vec3(0);
        const auto offset = [&](double t) {
            const double u = std::clamp(t / (std::max)(0.05, attach), 0.0, 1.0);
            return delta * float(u * u * (3 - 2 * u));
        };
        const auto color = mode == Prune ? IM_COL32(255, 99, 68, 255) : IM_COL32(32, 218, 167, 255);
        // Axes are parent-first, including manual branches grafted on generated wood.
        std::vector<std::pair<const Axis*, Vec3>> affected;
        for (const auto& axis : axes) {
            const bool main = axis.id == parent;
            Vec3 shift(0);
            if (!main) {
                const auto host = std::find_if(affected.begin(), affected.end(),
                    [&](const auto& entry) { return entry.first->id == axis.host; });
                if (host == affected.end()) {
                    continue;
                }
                if (mode == Prune && !whole && axis.host == parent && axis.joint < attach) {
                    continue;
                }
                shift = axis.host == parent ? offset(axis.joint) : host->second;
            }
            affected.emplace_back(&axis, shift);
            auto points = axis.path;
            if (mode == Prune && main && !whole) {
                const int first = (std::min)(int(points.size() - 1), int(attach * axis.segments));
                points.erase(points.begin(), points.begin() + first);
                points.front() = origin;
            } else {
                for (size_t i = 0; i < points.size(); ++i) {
                    points[i] = points[i] + (main ? offset(axis.fraction(i)) : shift);
                }
            }
            curve(view, points, false, color, main ? 4.0f : 1.6f);
        }
        ImVec2 marker;
        if (view.project(origin + delta, marker) > 0.01f) {
            ImGui::GetForegroundDrawList()->AddCircleFilled(marker, 5, color);
        }
        if (!dragging || ImGui::IsMouseDown(0)) {
            return;
        }
        dragging = false;
        if (!hover || !ImGui::IsMouseReleased(0)) {
            return;
        }
        auto params = state.values;
        auto& rows = params["branchEdits"];
        if (mode == Prune) {
            json cut = {{"axis", parent}, {"prune", true}};
            if (!whole) {
                cut["at"] = attach;
            }
            rows.push_back(std::move(cut));
        } else {
            if (distance(mouse, press) <= 2) {
                return;
            }
            rows.push_back({{"axis", parent}, {"at", attach},
                            {"delta", {delta.x, delta.y, delta.z}}});
        }
        submit(std::move(params));
    }
