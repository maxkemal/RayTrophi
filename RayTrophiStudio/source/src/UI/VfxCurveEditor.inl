// Part of the layer editor. The graph and runtime share the same sampler.
namespace VC = Game::TransientVfx::Curves;

Json initialCurve(const Json& layer, int channel) {
    const auto& action = layer.at("action");
    const auto preset = Game::TransientVfx::defaults(action.at("kind").get<std::string>());
    Json start = 1.f;
    Json end = layer.value("end_scale", 1.f);
    if (channel == VC::Bloom) {
        start = end = action.value("bloom", preset.bloom);
    } else if (channel == VC::Emission) {
        start = action.value("emission", preset.emission);
        end = layer.value("end_emission", start.get<float>());
    } else if (channel == VC::Color) {
        start = end = layer.value("color", Point{.12f, .4f, 1.f});
    }
    return {{"mode", "smooth"}, {"keys", Json::array({{0, start}, {1, end}})}};
}

void moveKey(Json& keys, int index, float t) {
    if (index > 0 && index + 1 < int(keys.size())) {
        const float lo = std::nextafter(keys[index - 1][0].get<float>(), 1.f);
        const float hi = std::nextafter(keys[index + 1][0].get<float>(), 0.f);
        keys[index][0] = std::clamp(t, lo, hi);
    }
}

// Prefer an existing curve on an enabled layer. Never author keys just to navigate.
void selectCurve(const Json& tracks, LayerEditor& state) {
    if (state.curveChosen) {
        return;
    }
    int best = -1;
    for (int i = 0; i < static_cast<int>(tracks.size()); ++i) {
        const auto& layer = tracks.at(i);
        const int rank = (layer.value("enabled", true) ? 2 : 0) +
                         (layer.contains("curves") ? 1 : 0);
        if (rank > best) {
            best = rank;
            state.selected = i;
        }
    }
    const auto& target = tracks.at(state.selected);
    state.channel = VC::Scale;
    if (target.contains("curves")) {
        for (int ch = 0; ch < VC::Count; ++ch) {
            if (target.at("curves").contains(VC::names[ch])) {
                state.channel = ch;
                break;
            }
        }
    }
    state.key = 0;
    state.curveChosen = true;
}

bool editCurves(Json& layer, LayerEditor& state, bool focusCurves) {
    const auto& action = layer.at("action");
    const bool energy = action.at("kind") == "portal" || action.at("kind") == "plasma";
    const int count = energy ? VC::Count : VC::Emission;
    const char* labels[] = {"Size multiplier", "Bloom", "Emission", "Color"};
    int& ch = state.channel;
    int& index = state.key;
    if (ch >= count) {
        ch = VC::Scale;
    }
    ImGui::TextWrapped("Lifetime curves  /  %d  %s  /  %s  %.3f s", state.selected + 1,
                       action.at("kind").get_ref<const std::string&>().c_str(),
                       state.linkedActor.empty() ? "Draft" : state.linkedActor.c_str(), state.time);
    if (focusCurves) {
        ImGui::SetScrollHereY(0.f);
        ImGui::SetKeyboardFocusHere();
    }
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##channel", labels[ch])) {
        for (int i = 0; i < count; ++i) {
            const bool active = layer.contains("curves") && layer["curves"].contains(VC::names[i]);
            const std::string label = std::string(labels[i]) + (active ? "  *" : "");
            if (ImGui::Selectable(label.c_str(), ch == i)) {
                state.curveChosen = true;
                ch = i;
                index = 0;
            }
        }
        ImGui::EndCombo();
    }
    const auto name = VC::names[ch];
    bool seek = false;
    if (!layer.contains("curves") || !layer["curves"].contains(name)) {
        if (!ImGui::Button("Create curve")) {
            return false;
        }
        seek = true;
        state.curveChosen = true;
        layer["curves"][name] = initialCurve(layer, ch);
        index = 0;
    }
    auto& doc = layer["curves"][name];
    auto& keys = doc["keys"];
    const int last = int(keys.size()) - 1;
    index = std::clamp(index, 0, last);
    ImGui::PushID(ch);
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##interpolation", doc["mode"].get_ref<const std::string&>().c_str())) {
        for (auto mode : {"smooth", "linear", "step"}) {
            if (ImGui::Selectable(mode, doc["mode"] == mode)) {
                doc["mode"] = mode;
                seek = true;
            }
        }
        ImGui::EndCombo();
    }
    VC::Curve curve;
    curve.load(doc, ch);
    const bool rgb = ch == VC::Color;
    const float delay = action.value("delay_s", 0.f);
    const float duration = layerDuration(action);
    const float cursor = (state.time - delay) / duration;
    const float low = VC::minimum[ch];
    const float high = VC::maximum[ch];
    const float font = ImGui::GetFontSize();
    const float width = (std::max)(font, ImGui::GetContentRegionAvail().x);
    const float height = font * (rgb ? 3.f : 6.f);
    const auto p = ImGui::GetCursorScreenPos();
    const float w = (std::max)(1.f, width - font);
    const float h = height - font;
    const auto point = [&](float t, float v) {
        return ImVec2(p.x + .5f * font + t * w, p.y + .5f * font +
                      (rgb ? .5f : (high - v) / (high - low)) * h);
    };
    auto* draw = ImGui::GetWindowDrawList();
    const auto ink = ImGui::GetColorU32(ImGuiCol_Text);
    const auto accent = ImGui::GetColorU32(ImGuiCol_SliderGrabActive);
    draw->AddRectFilled(p, ImVec2(p.x + width, p.y + height),
                        ImGui::GetColorU32(ImGuiCol_FrameBg), 3.f);
    for (int i = 0; i <= 4; ++i) {
        const float x = point(.25f * i, low).x;
        draw->AddLine(ImVec2(x, p.y), ImVec2(x, p.y + height), ImGui::GetColorU32(ImGuiCol_Border));
    }
    for (int k = 1; k <= last; ++k) {
        const auto& left = curve.keys[k - 1];
        const auto& right = curve.keys[k];
        const float span = right.time - left.time;
        const int steps = curve.mode == VC::Curve::Step ? 1 : 1 + int(span * 128.f);
        auto prev = point(left.time, left.value[0]);
        for (int i = 1; i <= steps; ++i) {
            const float u = i == steps ? right.time : left.time + span * i / steps;
            const auto v = curve.sample(u);
            const auto pos = point(u, v[0]);
            if (rgb) {
                const auto c = curve.sample(left.time + span * (i - 1) / steps);
                draw->AddRectFilled(ImVec2(prev.x, p.y + .5f * font),
                                    ImVec2(pos.x + 1.f, p.y + height - .5f * font),
                                    ImGui::GetColorU32(ImVec4(c[0], c[1], c[2], 1.f)));
            } else {
                if (curve.mode == VC::Curve::Step) {
                    draw->AddLine(prev, ImVec2(pos.x, prev.y), accent, 2.f);
                    prev.x = pos.x;
                }
                draw->AddLine(prev, pos, accent, 2.f);
            }
            prev = pos;
        }
    }
    if (cursor >= 0.f && cursor <= 1.f) {
        const float x = point(cursor, low).x;
        draw->AddLine(ImVec2(x, p.y), ImVec2(x, p.y + height), ink);
    }
    const auto mouse = ImGui::GetMousePos();
    int hit = -1;
    float distance = .55f * font;
    for (int i = 0; i <= last; ++i) {
        const auto& key = curve.keys[i];
        const auto pos = point(key.time, key.value[0]);
        draw->AddCircleFilled(pos, font * .36f, IM_COL32(20, 25, 30, 255));
        draw->AddCircleFilled(pos, font * .26f, index == i ? ink : accent);
        const float d = std::hypot(pos.x - mouse.x, pos.y - mouse.y);
        if (d < distance) {
            distance = d;
            hit = i;
        }
    }
    ImGui::InvisibleButton("##curve", ImVec2(width, height));
    ImGui::SetItemTooltip("Drag a key or scrub the background. Double-click to insert.");
    const float t = std::clamp((mouse.x - p.x - .5f * font) / w, 0.f, 1.f);
    const bool insert = ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(0) && hit < 0;
    if (ImGui::IsItemActivated()) {
        state.movingKey = hit >= 0;
        if (hit >= 0) {
            index = hit;
            seek = true;
        }
    }
    if (ImGui::IsItemActive()) {
        if (!state.movingKey) {
            state.time = delay + duration * t;
            if (state.linkedActor.empty()) {
                state.started = -1.;
            }
        } else if (ImGui::IsMouseDragging(0)) {
            moveKey(keys, index, t);
            if (!rgb) {
                const float y = (mouse.y - p.y - .5f * font) / h;
                keys[index][1] = std::clamp(high - y * (high - low), low, high);
            }
            seek = true;
        }
    }
    const bool scrub = ImGui::IsItemActive() && !state.movingKey;
    if (!state.linkedActor.empty() && !state.movingKey) {
        VfxTimeline::scrubItem(state.linkedActor, state.time, scrub);
    }
    ImGui::Text("Key %d / %d    %.3f s", index + 1, last + 1,
                delay + duration * keys[index][0].get<float>());
    ImGui::BeginDisabled(index == 0);
    if (ImGui::Button("Previous")) {
        --index;
        seek = true;
    }
    ImGui::EndDisabled();
    besideIfRoom("Next");
    ImGui::BeginDisabled(index == last);
    if (ImGui::Button("Next")) {
        ++index;
        seek = true;
    }
    ImGui::EndDisabled();
    const bool endpoint = index == 0 || index == last;
    ImGui::BeginDisabled(endpoint);
    float time = keys[index][0].get<float>();
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::DragFloat("##keyTime", &time, .001f, 0.f, 1.f, "Time %.5f")) {
        moveKey(keys, index, time);
        seek = true;
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Normalized lifetime. Ctrl-click for precise input. End times are fixed.");
    ImGui::SetNextItemWidth(-1.f);
    if (rgb) {
        auto color = keys[index][1].get<Point>();
        if (ImGui::ColorEdit3("##keyRGB", color.data(), ImGuiColorEditFlags_Float)) {
            keys[index][1] = color;
            seek = true;
        }
    } else {
        float value = keys[index][1].get<float>();
        if (ImGui::DragFloat("##keyValue", &value, .005f, low, high, "Value %.4f",
                             ImGuiSliderFlags_AlwaysClamp)) {
            keys[index][1] = value;
            seek = true;
        }
    }
    float at = insert ? t : cursor;
    int dest = 1;
    while (dest < last && curve.keys[dest].time < at) {
        ++dest;
    }
    if (!(at > curve.keys[dest - 1].time && at < curve.keys[dest].time)) {
        dest = (std::min)(index + 1, last);
        at = .5f * (curve.keys[dest - 1].time + curve.keys[dest].time);
    }
    const bool allowed = last + 1 < VC::limit && at > curve.keys[dest - 1].time &&
                         at < curve.keys[dest].time;
    ImGui::BeginDisabled(!allowed);
    const bool add = ImGui::Button("Add key") || insert;
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Insert at playhead or halfway to the adjacent key. Maximum 32.");
    besideIfRoom("Delete key");
    ImGui::BeginDisabled(endpoint);
    const bool remove = ImGui::Button("Delete key");
    ImGui::EndDisabled();
    if (add && allowed) {
        const auto v = curve.sample(at);
        Json key = Json::array({at, rgb ? Json(v) : Json(v[0])});
        keys.insert(keys.begin() + dest, key);
        index = dest;
        seek = true;
    } else if (remove) {
        keys.erase(keys.begin() + index);
        seek = true;
    }
    if (seek) {
        // The exact end is outside the visible lifetime.
        state.time = (std::min)(delay + duration * keys[index][0].get<float>(),
                                std::nextafter(delay + duration, delay));
    }
    if (ImGui::Button("Remove curve")) {
        layer["curves"].erase(name);
        if (layer["curves"].empty()) {
            layer.erase("curves");
        }
        seek = true;
    }
    ImGui::SetItemTooltip("Restore the base settings for this channel.");
    ImGui::TextWrapped("Drag keys or double-click to add. Ctrl-click numbers for exact values. "
                       "Curves override base settings.");
    if (ch == VC::Bloom) {
        ImGui::TextWrapped("HDR bloom uses the strongest eligible layer in view.");
    }
    ImGui::PopID();
    state.curveChosen |= seek || scrub;
    return seek || (scrub && state.linkedActor.empty());
}
