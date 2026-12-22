// Included inside PlantTextureBrush. Both canvases commit through vegetation.draft.
int selected = 0;
int panelFrame = -2;
bool surfaceMode = false;
bool draggingSurface = false;
ImVec2 lastPoint{};
std::vector<ImVec2> trail;

json layers() {
    auto paint = state.values.value("texturePaint", json::array());
    if (paint.is_object()) {
        return paint.at("layers");
    }
    return json::array({newLayer(1, std::move(paint))});
}

static json newLayer(int index, json dabs = json::array()) {
    return {{"name", "Layer " + std::to_string(index)}, {"visible", true},
            {"opacity", 1.0}, {"blend", "normal"}, {"dabs", std::move(dabs)}};
}

static size_t dabCount(const json& list) {
    size_t total = 0;
    for (const auto& layer : list) {
        total += layer.at("dabs").size();
    }
    return total;
}

void saveLayers(json list, const std::string& gesture = {}) {
    stroke.clear();
    draggingSurface = false;
    trail.clear();
    commit({{"layers", std::move(list)}}, gesture);
}

bool layerTools(json& list) {
    selected = std::clamp(selected, 0, int(list.size()) - 1);
    auto& layer = list[selected];
    ImGui::SetNextItemWidth(-1);
    if (ImGui::BeginCombo("##PaintLayers", layer["name"].get_ref<const std::string&>().c_str())) {
        for (int i = int(list.size()) - 1; i >= 0; --i) {
            ImGui::PushID(i);
            const auto& item = list[i];
            const std::string title = std::to_string(i + 1) + "  " +
                item["name"].get<std::string>() + (item["visible"].get<bool>() ? "" : " (hidden)");
            if (ImGui::Selectable(title.c_str(), selected == i)) {
                selected = i;
                stroke.clear();
            }
            ImGui::PopID();
        }
        ImGui::EndCombo();
        return false;
    }
    bool changed = false;
    char name[65]{};
    std::snprintf(name, sizeof(name), "%s", layer["name"].get_ref<const std::string&>().c_str());
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputTextWithHint("##LayerName", "Layer name", name, sizeof(name),
                                 ImGuiInputTextFlags_EnterReturnsTrue) ||
        ImGui::IsItemDeactivatedAfterEdit()) {
        if (*name && layer["name"] != name) {
            layer["name"] = name;
            saveLayers(std::move(list));
            return false;
        }
    }
    ImGui::BeginDisabled(list.size() >= 8);
    if (ImGui::SmallButton("+ Layer")) {
        selected = int(list.size());
        list.push_back(newLayer(selected + 1));
        changed = true;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(selected + 1 >= int(list.size()));
    if (ImGui::SmallButton("Up")) {
        std::swap(list[selected], list[selected + 1]);
        ++selected;
        changed = true;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(selected == 0);
    if (ImGui::SmallButton("Down")) {
        std::swap(list[selected], list[selected - 1]);
        --selected;
        changed = true;
    }
    ImGui::EndDisabled();
    ImGui::BeginDisabled(list.size() == 1);
    if (ImGui::SmallButton("Delete layer")) {
        list.erase(list.begin() + selected);
        selected = std::min(selected, int(list.size()) - 1);
        changed = true;
    }
    ImGui::EndDisabled();
    if (changed) {
        saveLayers(std::move(list));
        return false;
    }
    ImGui::SameLine();
    bool visible = layer["visible"].get<bool>();
    if (ImGui::Checkbox("Visible", &visible)) {
        layer["visible"] = visible;
        changed = true;
    }
    const auto& modes = Vegetation::TexturePaint::modes;
    int mode = int(std::find(modes.begin(), modes.end(), layer["blend"]) - modes.begin());
    ImGui::SetNextItemWidth(-1);
    if (ImGui::Combo("##Blend", &mode, modes.data(), int(modes.size()))) {
        layer["blend"] = modes[mode];
        changed = true;
    }
    float amount = layer["opacity"].get<float>();
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderFloat("##LayerOpacity", &amount, 0, 1, "Layer opacity %.2f",
                           ImGuiSliderFlags_AlwaysClamp)) {
        layer["opacity"] = amount;
        saveLayers(std::move(list), "plant-layer-opacity-" + std::to_string(selected));
        return false;
    }
    if (changed) {
        saveLayers(std::move(list));
        return false;
    }
    if (!visible || amount <= 0) {
        ImGui::TextWrapped("Show this layer and raise its opacity to paint.");
        return false;
    }
    return true;
}

bool activeSurface() const {
    return surfaceMode && panelFrame >= ImGui::GetFrameCount() - 1 &&
           !live.impostor && live.enabled && supportsBranches();
}

bool ready() const {
    return live.enabled && !live.impostor && live.ready && !live.dirty &&
           !live.job.valid() && !running.valid() && live.requested.is_object() &&
           live.requested.at("species") == state.species &&
           live.requested.at("parameters") == state.values;
}

bool surfaceInput(ImVec2 origin, float side) {
    if (!activeSurface() || !ready() || live.b.cache.surface.empty() || side <= 0) {
        draggingSurface = false;
        trail.clear();
        return false;
    }
    const bool hovered = ImGui::IsItemHovered();
    const auto mouse = ImGui::GetMousePos();
    const auto sample = [&](ImVec2 pos) {
        return live.b.cache.hit((pos.x - origin.x) / side, (pos.y - origin.y) / side);
    };
    if (ImGui::IsItemActivated()) {
        draggingSurface = !ImGui::GetIO().KeyShift;
        strokeRevision = state.draft.revision;
        stroke.clear();
        trail.clear();
        lastPoint = mouse;
    }
    if (strokeRevision != state.draft.revision || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        draggingSurface = false;
        stroke.clear();
        trail.clear();
    }
    auto* draw = ImGui::GetWindowDrawList();
    if (hovered && !ImGui::GetIO().KeyShift) {
        const auto* hit = sample(mouse);
        draw->AddCircle(mouse, 6, hit ? IM_COL32_WHITE : IM_COL32(255, 110, 80, 255));
        if (hit) {
            ImGui::SetTooltip("%s  UV %.3f, %.3f   Shift + drag to orbit",
                hit->slot == Vegetation::Slot::Bark ? "Bark" : "Leaf", hit->u, hit->v);
        }
    }
    if (!draggingSurface) {
        return hovered && !ImGui::IsItemActive() && !ImGui::GetIO().KeyShift;
    }
    auto list = layers();
    if (selected >= int(list.size()) || !list[selected]["visible"].get<bool>() ||
        list[selected]["opacity"] == 0) {
        draggingSurface = false;
        stroke.clear();
        return true;
    }
    const auto total = dabCount(list);
    if ((ImGui::IsItemActive() || ImGui::IsItemDeactivated()) && hovered) {
        const float length = std::hypot(mouse.x - lastPoint.x, mouse.y - lastPoint.y);
        const int steps = std::clamp(int(std::ceil(length * Vegetation::PreviewCache::rasterSize / side)), 1, 640);
        for (int i = 1; i <= steps && total + stroke.size() < 512; ++i) {
            const float t = float(i) / steps;
            ImVec2 pos(std::lerp(lastPoint.x, mouse.x, t), std::lerp(lastPoint.y, mouse.y, t));
            const auto* hit = sample(pos);
            if (!hit) {
                continue;
            }
            const char* target = hit->slot == Vegetation::Slot::Bark ? "bark" : "leaf";
            if (!stroke.empty() && stroke.back()["slot"] == target &&
                std::hypot(stroke.back()["u"].get<float>() - hit->u,
                           stroke.back()["v"].get<float>() - hit->v) < radius * spacing) {
                continue;
            }
            stroke.push_back({{"slot", target}, {"u", hit->u}, {"v", hit->v},
                              {"rgb", {rgb[0], rgb[1], rgb[2]}}, {"radius", radius},
                              {"opacity", opacity}, {"falloff", falloff}});
            trail.push_back(pos);
        }
    }
    lastPoint = mouse;
    for (auto p : trail) {
        draw->AddCircleFilled(p, 3, ImGui::GetColorU32(ImVec4(rgb[0], rgb[1], rgb[2], opacity)));
    }
    if (ImGui::IsItemDeactivated()) {
        draggingSurface = false;
        if (!stroke.empty()) {
            for (const auto& dab : stroke) {
                list[selected]["dabs"].push_back(dab);
            }
            saveLayers(std::move(list));
        }
    }
    return true;
}
