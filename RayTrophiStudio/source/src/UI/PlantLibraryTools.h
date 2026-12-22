// Included inside VegetationUI's private namespace.
static void saveLibrary(const json& patch) {
    json out;
    const auto status = rtapi::vegetationCatalogPreferences(patch, out);
    if (!status.ok) {
        report(status, {});
    }
}

static void favoriteStar(const std::string& name, const json& favorites, float size) {
    const bool on = std::find(favorites.begin(), favorites.end(), name) != favorites.end();
    ImGui::PushID(name.c_str());
    const auto p = ImGui::GetCursorScreenPos();
    if (ImGui::InvisibleButton("##favorite", {size, size}, ImGuiButtonFlags_EnableNav)) {
        auto next = favorites;
        if (on) {
            next.erase(std::find(next.begin(), next.end(), name));
        } else {
            next.push_back(name);
        }
        saveLibrary({{"favorites", std::move(next)}});
    }
    const bool hot = ImGui::IsItemHovered() || ImGui::IsItemFocused();
    if (hot) {
        ImGui::SetTooltip(on ? "Remove %s from favorites" : "Add %s to favorites", name.c_str());
    }
    const auto color = on ? IM_COL32(246, 189, 70, 255) :
        ImGui::GetColorU32(hot ? ImGuiCol_Text : ImGuiCol_TextDisabled);
    const ImVec2 center(p.x + size / 2, p.y + size / 2);
    ImVec2 points[10];
    for (int i = 0; i < 10; ++i) {
        const float angle = (i - 2.5f) * 0.62831853f;
        const float radius = size * (i % 2 ? 0.18f : 0.38f);
        points[i] = {center.x + radius * std::cos(angle), center.y + radius * std::sin(angle)};
    }
    auto* draw = ImGui::GetWindowDrawList();
    if (on) {
        draw->AddConcavePolyFilled(points, 10, color);
    }
    draw->AddPolyline(points, 10, color, ImDrawFlags_Closed, hot ? 2.f : 1.f);
    ImGui::PopID();
}

static void libraryGrip(float em, float stored, float& preview) {
    static float start = 0;
    const float w = ImGui::GetContentRegionAvail().x;
    const auto p = ImGui::GetCursorScreenPos();
    const float h = em * 0.85f;
    ImGui::InvisibleButton("##LibraryHeight", {std::max(1.f, w), h}, ImGuiButtonFlags_EnableNav);
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    const bool focused = ImGui::IsItemFocused();
    const bool hot = active || hovered || focused;
    if (hovered || active) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    }
    if (ImGui::IsItemActivated()) {
        start = stored;
    }
    if (hovered && ImGui::IsMouseDoubleClicked(0)) {
        preview = 0;
        saveLibrary({{"height_em", 15}});
    } else if (active && ImGui::IsMouseDragging(0)) {
        preview = std::clamp(start + ImGui::GetMouseDragDelta(0).y / em, 5.f, 48.f);
    }
    if (ImGui::IsItemDeactivated() && preview > 0) {
        saveLibrary({{"height_em", preview}});
        preview = 0;
    }
    if (focused) {
        const int delta = int(ImGui::IsKeyPressed(ImGuiKey_Equal)) -
                          int(ImGui::IsKeyPressed(ImGuiKey_Minus));
        if (delta) {
            saveLibrary({{"height_em", std::clamp(stored + delta, 5.f, 48.f)}});
        } else if (ImGui::IsKeyPressed(ImGuiKey_Home)) {
            saveLibrary({{"height_em", 15}});
        }
    }
    if (hot) {
        ImGui::SetTooltip("Drag to resize   +/- adjust   Double-click or Home resets");
    }
    const float y = p.y + h / 2;
    const float half = std::min(w * 0.28f, 2.1f * em);
    auto* draw = ImGui::GetWindowDrawList();
    draw->AddLine({p.x, y}, {p.x + w, y}, ImGui::GetColorU32(ImGuiCol_Separator));
    const float thickness = em * (hot ? 0.14f : 0.09f);
    draw->AddRectFilled({p.x + w / 2 - half, y - thickness},
                        {p.x + w / 2 + half, y + thickness},
                        ImGui::GetColorU32(hot ? ImGuiCol_CheckMark : ImGuiCol_TextDisabled), h);
}
