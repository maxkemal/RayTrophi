// Shared by the viewport, Composer and curve background. Session state only.
namespace VfxTimeline {
namespace {
using Json = nlohmann::json;
int snapshotFrame = -1;
Json snapshot;
std::string issue;
std::string issueActor;

struct Scrub {
    std::string id;
    ImGuiID owner = 0;
    double before = 0.;
    std::string mode;
    int frame = -1;
    bool numeric = false;
};
Scrub scrub;

Json state(const std::string& id) {
    if (snapshotFrame != ImGui::GetFrameCount()) {
        snapshotFrame = ImGui::GetFrameCount();
        snapshot = Game::TransientVfx::actorPlayback();
    }
    return snapshot.value(id, Json::object());
}

bool command(const std::string& id, const char* operation, Json config = Json::object()) {
    config["id"] = id;
    Json output;
    const auto result = rtapi::gameEffectsCommand(operation, config, output);
    issueActor = id;
    issue = result.ok ? "" : result.error;
    if (result.ok) {
        snapshot = std::move(output.at("playback"));
        snapshotFrame = ImGui::GetFrameCount();
    }
    return result.ok;
}

void finish(bool cancel) {
    const auto previous = std::exchange(scrub, Scrub{});
    if (previous.id.empty() || Game::playtestActive() || state(previous.id).empty()) {
        return;
    }
    if (previous.mode == "stopped" && (cancel || !previous.numeric)) {
        command(previous.id, "actor.stop");
        return;
    }
    if (cancel && !command(previous.id, "actor.seek", {{"time_s", previous.before}})) {
        return;
    }
    if (previous.mode == "playing") {
        command(previous.id, "actor.play");
    }
}

void endFrame() {
    if (!scrub.id.empty() && (scrub.frame != ImGui::GetFrameCount() ||
        scrub.id != Game::VfxActors::selection())) {
        finish(true);
    }
}
} // namespace

bool available(const std::string& id) {
    return !id.empty() && !Game::playtestActive() && !state(id).empty();
}

void transport(const std::string& id, bool play, bool pause, bool stop) {
    if (play || pause || stop) {
        command(id, play ? "actor.play" : pause ? "actor.pause" : "actor.stop");
    }
}

void seek(const std::string& id, float seconds) {
    const auto row = state(id);
    if (!row.empty()) {
        const float time = std::clamp(seconds, 0.f, row.at("duration_s").get<float>());
        command(id, "actor.seek", {{"time_s", time}});
    }
}

void scrubItem(const std::string& id, float seconds, bool changed) {
    const ImGuiID item = ImGui::GetItemID();
    if (scrub.id.empty() && changed && !ImGui::IsItemActive() &&
        !ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        // A typed value can commit on the same frame that the text input closes.
        seek(id, seconds);
        return;
    }
    if (ImGui::IsItemActivated() && scrub.id.empty()) {
        const auto row = state(id);
        if (row.empty()) {
            return;
        }
        scrub = {id, item, row.at("time_s").get<double>(), row.at("state").get<std::string>(),
                 ImGui::GetFrameCount(), ImGui::GetIO().KeyCtrl};
        if (!command(id, "actor.seek", {{"time_s", scrub.before}})) {
            scrub = {};
            return;
        }
    }
    if (scrub.id != id || scrub.owner != item) {
        return;
    }
    scrub.frame = ImGui::GetFrameCount();
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        finish(true);
        return;
    }
    if (changed) {
        seek(id, seconds);
    }
    if (ImGui::IsItemDeactivated() || !ImGui::IsItemActive()) {
        finish(false);
    }
}

float draw(const std::string& id) {
    if (!available(id)) {
        return 0.f;
    }
    ImGui::PushID("ActorTime");
    ImGui::PushID(id.c_str());
    const auto& style = ImGui::GetStyle();
    const float buttons = ImGui::CalcTextSize("-1+1").x + 4.f * style.FramePadding.x +
                          2.f * style.ItemSpacing.x;
    if (ImGui::Button("-1")) {
        command(id, "actor.step", {{"frames", -1}});
    }
    ImGui::SetItemTooltip("Pause and step back 1/60 s");
    ImGui::SameLine();
    if (ImGui::Button("+1")) {
        command(id, "actor.step", {{"frames", 1}});
    }
    ImGui::SetItemTooltip("Pause and step forward 1/60 s");
    if (ImGui::GetContentRegionAvail().x > buttons + 6.f * ImGui::GetFontSize()) {
        ImGui::SameLine();
    }
    const auto row = state(id);
    float time = row.at("time_s").get<float>();
    const float duration = row.at("duration_s").get<float>();
    ImGui::SetNextItemWidth(-1.f);
    const bool changed = ImGui::SliderFloat("##seconds", &time, 0.f, duration, "%.4f s",
        ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_NoRoundToFormat);
    scrubItem(id, time, changed);
    ImGui::SetItemTooltip("%s  /  %.4f s. Drag to scrub, Ctrl-click for seconds, Esc to cancel.",
                          id.c_str(), duration);
    if (!issue.empty() && issueActor == id) {
        ImGui::TextWrapped("%s", issue.c_str());
    }
    ImGui::PopID();
    ImGui::PopID();
    return state(id).value("time_s", 0.f);
}
} // namespace VfxTimeline
