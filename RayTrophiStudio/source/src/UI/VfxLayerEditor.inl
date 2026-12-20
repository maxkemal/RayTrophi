// Included inside TransientVfxUI. Only the action document is persisted.
namespace {
struct LayerEditor {
    std::string last;
    std::string baseline;
    std::string undo;
    std::string message;
    int channel = 0;
    int key = 0;
    bool movingKey = false;
    bool curveChosen = false;
    bool singleCurves = false;
    bool followActor = true;
    std::string linkedActor;
    float draftTime = 0.f;
    int selected = 0;
    int solo = -1;
    float time = 0.f;
    float dragStart = 0.f;
    float dragScale = 0.f;
    double started = -1.;
    bool frozen = false;
    bool editing = false;
};

void besideIfRoom(const char* label) {
    const float need = ImGui::CalcTextSize(label).x + 2.f * ImGui::GetStyle().FramePadding.x;
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (right - ImGui::GetItemRectMax().x > need + ImGui::GetStyle().ItemSpacing.x) {
        ImGui::SameLine();
    }
}

float layerDuration(const Json& action) {
    if (action.contains("duration_s")) {
        return action.at("duration_s").get<float>();
    }
    const auto fallback = Game::TransientVfx::defaults(action.at("kind").get<std::string>());
    if (!action.contains("cache_asset")) {
        return fallback.duration;
    }
    const auto path = action.at("cache_asset").get<std::string>();
    auto [it, fresh] = clipDurations.try_emplace(path, fallback.duration);
    if (fresh) {
        Json info;
        const auto result = rtapi::gameEffectsCommand("asset_info", {{"cache_asset", path}}, info);
        if (result.ok) {
            it->second = info.at("duration_s").get<float>();
        }
    }
    return it->second;
}

#include "VfxCurveEditor.inl"

void showTracks(Json& tracks, LayerEditor& state, float span) {
    const float line = ImGui::GetFrameHeight();
    const float font = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const bool compact = width < 21.f * font;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(.35f * font, .22f * font));
    for (int index = 0; index < static_cast<int>(tracks.size()); ++index) {
        ImGui::PushID(index);
        auto& track = tracks[index];
        auto& action = track["action"];
        bool enabled = track.value("enabled", true);
        if (ImGui::Checkbox("##enabled", &enabled)) {
            track["enabled"] = enabled;
        }
        ImGui::SetItemTooltip("Enable this layer during playback");
        ImGui::SameLine();
        const auto label = std::to_string(index + 1) + "  " + action.at("kind").get<std::string>();
        const float nameWidth = compact ? (std::max)(font, width - line - font) : 8.f * font;
        if (ImGui::Selectable(label.c_str(), state.selected == index, 0, ImVec2(nameWidth, line))) {
            state.selected = index;
            state.curveChosen = true;
        }
        if (!compact) {
            ImGui::SameLine();
        }
        const auto pos = ImGui::GetCursorScreenPos();
        const float pixels = (std::max)(font, ImGui::GetContentRegionAvail().x);
        float delay = action.value("delay_s", 0.f);
        const float duration = layerDuration(action);
        const float x = pos.x + pixels * delay / span;
        const float end = (std::min)(pos.x + pixels, x + pixels * duration / span);
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(pos, ImVec2(pos.x + pixels, pos.y + line),
                            ImGui::GetColorU32(ImGuiCol_FrameBg), 3.f);
        const bool visible = state.linkedActor.empty() && state.solo >= 0 ?
            state.solo == index : enabled;
        const auto color = !visible ? ImGuiCol_TextDisabled :
            (state.selected == index ? ImGuiCol_SliderGrabActive : ImGuiCol_SliderGrab);
        draw->AddRectFilled(ImVec2(x, pos.y + 2.f), ImVec2(end, pos.y + line - 2.f),
                            ImGui::GetColorU32(color), 3.f);
        const float cursor = pos.x + pixels * std::clamp(state.time / span, 0.f, 1.f);
        draw->AddLine(ImVec2(cursor, pos.y), ImVec2(cursor, pos.y + line),
                      ImGui::GetColorU32(ImGuiCol_Text), 1.5f);
        ImGui::InvisibleButton("##track", ImVec2(pixels, line));
        if (ImGui::IsItemActivated()) {
            state.selected = index;
            state.curveChosen = true;
            state.dragStart = delay;
            state.dragScale = span / pixels;
        }
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0)) {
            const float move = ImGui::GetMouseDragDelta(0).x * state.dragScale;
            action["delay_s"] = std::clamp(state.dragStart + move, 0.f, 30.f);
        }
        ImGui::SetItemTooltip("Drag to shift start. %.3f s to %.3f s", delay, delay + duration);
        ImGui::PopID();
    }
    ImGui::PopStyleVar();
}

LayerEditor& editorFor(const std::string& text) {
    static std::map<ImGuiID, LayerEditor> editors;
    auto& state = editors[ImGui::GetID("##layerTimeline")];
    if (state.last != text) {
        state = LayerEditor{};
        state.last = state.baseline = text;
    }
    return state;
}

bool chooseClock(LayerEditor& state, const std::string& actorId, bool focusCurves) {
    const bool available = VfxTimeline::available(actorId);
    if (available) {
        if (focusCurves) {
            state.followActor = true;
        }
        ImGui::Checkbox("Follow actor", &state.followActor);
        ImGui::SetItemTooltip("Switch off to preview unsaved edits independently at the camera.");
    }
    const bool linked = available && state.followActor;
    if (linked && state.linkedActor.empty()) {
        state.draftTime = state.time;
    } else if (!linked && !state.linkedActor.empty()) {
        state.time = state.draftTime;
    }
    state.linkedActor = linked ? actorId : std::string();
    if (linked) {
        ImGui::TextWrapped("Actor %s  /  Saved effect. Turn off Follow actor to preview edits.",
                           actorId.c_str());
        state.time = VfxTimeline::draw(actorId);
    } else {
        ImGui::TextDisabled("Draft preview  /  Independent clock");
    }
    return linked;
}

bool editLayers(std::string& text, Json& group, bool focusCurves, const std::string& actorId) {
    auto& state = editorFor(text);
    auto& tracks = group["layers"];
    if (focusCurves) {
        selectCurve(tracks, state);
    }
    const int count = static_cast<int>(tracks.size());
    state.selected = std::clamp(state.selected, 0, count - 1);
    ImGui::Text("VFX timeline    %d / 12", count);
    float span = .05f;
    for (const auto& track : tracks) {
        const auto& action = track.at("action");
        const float tail = action.at("kind") == "plasma" ? .92f : 0.f;
        span = (std::max)(span, action.value("delay_s", 0.f) + layerDuration(action) + tail);
    }
    const Json previous = group;
    const int oldSolo = state.solo;
    const bool linked = chooseClock(state, actorId, focusCurves);
    if (!linked && state.started >= 0.) {
        state.time = static_cast<float>(ImGui::GetTime() - state.started);
        if (state.time >= span) {
            state.started = -1.;
        }
    }
    bool seek = false;
    if (!linked) {
        state.time = std::clamp(state.time, 0.f, span);
        ImGui::SetNextItemWidth(-1.f);
        seek = ImGui::SliderFloat("##seek", &state.time, 0.f, span, "%.3f s",
                                  ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetItemTooltip("Scrub preview. Ctrl-click for exact seconds.");
    }
    showTracks(tracks, state, span);
    const bool play = ImGui::Button("Play");
    besideIfRoom("Freeze");
    const bool freeze = ImGui::Button(linked ? "Pause" : "Freeze");
    besideIfRoom("Stop");
    const bool stop = ImGui::Button("Stop");
    if (linked) {
        VfxTimeline::transport(actorId, play, freeze, stop);
    }
    ImGui::BeginDisabled(linked);
    besideIfRoom("Solo off");
    if (ImGui::Button(state.solo == state.selected ? "Solo off" : "Solo")) {
        state.solo = state.solo == state.selected ? -1 : state.selected;
    }
    ImGui::EndDisabled();
    if (!linked && state.solo >= 0) {
        ImGui::Text("Solo preview only: %d", state.solo + 1);
    }
    ImGui::BeginDisabled(count >= 12);
    if (ImGui::Button("Add layer")) {
        Json child = {{"type", "vfx.spawn"}, {"kind", "fire"}, {"position", "$position"}};
        tracks.push_back(Json{{"action", child}});
        state.selected = count;
    }
    besideIfRoom("Duplicate");
    if (ImGui::Button("Duplicate")) {
        Json clone = tracks[state.selected];
        tracks.push_back(std::move(clone));
        state.selected = count;
    }
    ImGui::EndDisabled();
    besideIfRoom("Delete");
    ImGui::BeginDisabled(count <= 1);
    if (ImGui::Button("Delete")) {
        tracks.erase(tracks.begin() + state.selected);
        if (state.solo == state.selected) {
            state.solo = -1;
        } else if (state.solo > state.selected) {
            --state.solo;
        }
        state.selected = (std::min)(state.selected, count - 2);
    }
    ImGui::EndDisabled();
    for (int step : {-1, 1}) {
        const int dest = state.selected + step;
        const char* label = step < 0 ? "Up" : "Down";
        besideIfRoom(label);
        ImGui::BeginDisabled(dest < 0 || dest >= static_cast<int>(tracks.size()));
        if (ImGui::Button(label)) {
            std::swap(tracks[dest], tracks[state.selected]);
            if (state.solo == dest) {
                state.solo = state.selected;
            } else if (state.solo == state.selected) {
                state.solo = dest;
            }
            state.selected = dest;
        }
        ImGui::EndDisabled();
    }
    ImGui::BeginDisabled(state.undo.empty());
    const bool undo = ImGui::Button("Undo edit");
    ImGui::EndDisabled();
    besideIfRoom("Reset draft");
    const bool reset = ImGui::Button("Reset draft");
    if (undo || reset) {
        text = reset ? state.baseline : state.undo;
        state.last = text;
        state.undo.clear();
        state.solo = -1;
        state.frozen = false;
        state.started = -1.;
        if (!linked) {
            Json output;
            rtapi::gameEffectsCommand("stop_preview", Json::object(), output);
        }
        return true;
    }

    ImGui::Separator();
    auto& track = tracks[state.selected];
    auto& action = track["action"];
    ImGui::PushID(state.selected);
    ImGui::Text("Layer %d", state.selected + 1);
    seek |= editCurves(track, state, focusCurves);
    const auto animated = [&](const char* name) {
        return track.contains("curves") && track["curves"].contains(name);
    };
    ImGui::BeginDisabled(animated("scale"));
    number(track, "end_scale", "Final size multiplier", 1.f, .05f, 4.f);
    ImGui::EndDisabled();
    if (action["kind"] == "portal" || action["kind"] == "plasma") {
        ImGui::BeginDisabled(animated("color"));
        bool custom = track.contains("color");
        if (ImGui::Checkbox("Custom energy color", &custom)) {
            if (custom) {
                track["color"] = Point{.12f, .4f, 1.f};
            } else {
                track.erase("color");
            }
        }
        if (custom) {
            constexpr Point palette[] = {{1, .3f, .08f}, {1, .75f, .22f}, {.1f, 1, .6f},
                                         {.15f, .55f, 1}, {.7f, .2f, 1}};
            int swatch = 0;
            for (const auto& c : palette) {
                if (swatch) {
                    besideIfRoom("    ");
                }
                ImGui::PushID(swatch++);
                if (ImGui::ColorButton("##palette", {c[0], c[1], c[2], 1})) {
                    track["color"] = c;
                }
                ImGui::PopID();
            }
            auto tint = track["color"].get<Point>();
            ImGui::SetNextItemWidth(-1.f);
            if (ImGui::ColorEdit3("##tint", tint.data())) {
                track["color"] = tint;
            }
        }
        ImGui::EndDisabled();
        ImGui::BeginDisabled(animated("emission"));
        number(track, "end_emission", "Final emission", action.value("emission", 1.f), 0.f, 8.f);
        ImGui::EndDisabled();
    }
    std::string child = action.dump(2);
    if (drawSingle(child, false, track.contains("curves") ? &track.at("curves") : nullptr)) {
        action = Json::parse(child);
        if (action["kind"] != "portal" && action["kind"] != "plasma") {
            track.erase("color");
            track.erase("end_emission");
            if (track.contains("curves")) {
                track["curves"].erase("emission");
                track["curves"].erase("color");
                if (track["curves"].empty()) {
                    track.erase("curves");
                }
            }
        }
    }
    ImGui::PopID();
    const bool changed = previous != group;
    if (!ImGui::IsAnyItemActive()) {
        state.editing = false;
    }
    if (changed) {
        if (!state.editing) {
            state.undo = text;
        }
        state.editing = ImGui::IsAnyItemActive();
        text = state.last = group.dump(2);
    }
    if (linked) {
        if (seek) {
            VfxTimeline::seek(actorId, state.time);
        }
        return changed;
    }
    if (play || freeze || stop || seek || state.solo != oldSolo || (changed && state.frozen)) {
        Json config = {{"action", group}, {"origin", cameraPoint()}};
        if (!play && !stop) {
            config["time_s"] = state.time;
        }
        if (state.solo >= 0) {
            config["solo"] = state.solo;
        }
        Json output;
        const auto result = rtapi::gameEffectsCommand(stop ? "stop_preview" : "preview",
                                                       stop ? Json::object() : config, output);
        state.message = result.ok ? std::string() : result.error;
        if (result.ok) {
            state.frozen = !play && !stop;
            state.started = play ? ImGui::GetTime() : -1.;
            if (play || stop) {
                state.time = 0.f;
            }
        }
    }
    if (!state.message.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, state.message.c_str());
    }
    ImGui::TextWrapped("Preview uses the camera for event positions. Apply saves the draft.");
    return changed;
}
} // namespace

bool draw(std::string& text, bool focusCurves, const std::string& actorId) {
    auto action = Json::parse(text, nullptr, false);
    if (!action.is_object() || !action.contains("kind") || action["kind"] != "layers") {
        std::string error;
        if (!action.is_object() || !Game::TransientVfx::validateAction(action, error)) {
            if (focusCurves) {
                ImGui::TextWrapped("Fix the VFX action before editing its curves.");
                ImGui::SetScrollHereY(0.f);
            }
            return drawSingle(text, true);
        }
        auto& state = editorFor(text);
        const bool linked = chooseClock(state, actorId, focusCurves);
        state.singleCurves |= focusCurves;
        if (state.singleCurves) {
            Json layer = {{"action", action}};
            ImGui::TextWrapped("Creating a curve converts this draft to a layered effect.");
            if (editCurves(layer, state, focusCurves)) {
                text = Json{{"type", "vfx.spawn"}, {"kind", "layers"},
                            {"layers", Json::array({layer})}}.dump(2);
                state.last = text;
                state.undo = state.baseline;
                return true;
            }
        }
        if (ImGui::Button("Convert to layers")) {
            Json layer = {{"action", action}};
            text = Json{{"type", "vfx.spawn"}, {"kind", "layers"},
                        {"layers", Json::array({layer})}}.dump(2);
            return true;
        }
        return drawSingle(text, !linked);
    }
    if (action.contains("layers") && action["layers"].is_array() && action["layers"].empty()) {
        ImGui::TextDisabled("This composition has no layers yet.");
        if (focusCurves) {
            ImGui::SetScrollHereY(0.f);
        }
        if (ImGui::Button("Add layer")) {
            action["layers"].push_back(Json{{"action", Json{
                {"type", "vfx.spawn"}, {"kind", "fire"}, {"position", "$position"}}}});
            text = action.dump(2);
            return true;
        }
        return false;
    }
    std::string error;
    if (!Game::TransientVfx::validateAction(action, error)) {
        ImGui::TextWrapped("Check the layer JSON below (%s).", error.c_str());
        if (focusCurves) {
            ImGui::SetScrollHereY(0.f);
        }
        return false;
    }
    return editLayers(text, action, focusCurves, actorId);
}
