// Included inside VegetationUI. Playback advances only from a completed preview.
// It uses the same revision-checked draft.set operation as IPC and Python.
struct GrowthControls {
    bool seasonal = false;

    const char* field() const { return seasonal ? "seasonDay" : "growthAge"; }
    int limit() const { return seasonal ? 365 : 500; }
    bool playing = false;
    uint64_t revision = 0;
    double nextFrame = 0;
    int stride = 1;
    int lastDraw = -1;

    bool current() const {
        return live.enabled && live.ready && !live.job.valid() && live.requested.is_object() &&
               live.requested["species"] == state.species &&
               live.requested["parameters"] == state.values;
    }

    void pause() {
        if (playing) {
            state.draft.finishGesture();
            playing = false;
        }
    }

    void advance() {
        const int age = state.values.value(field(), 0);
        json next = state.values;
        next[field()] = (std::min)(limit(), age + stride);
        const char* gesture = seasonal ? "seasonPlayback" : "growthPlayback";
        json out;
        const auto result = rtapi::vegetationDraft(
            {{"action", "set"}, {"revision", state.draft.revision}, {"parameters", next},
             {"gesture", playing ? gesture : ""}}, out);
        if (!result.ok) {
            pause();
            report(result, {});
            return;
        }
        revision = state.draft.revision;
        nextFrame = ImGui::GetTime() + 0.35;
        if (age + stride >= limit()) {
            pause();
        }
    }

    void tick() {
        if (!playing) {
            return;
        }
        if (ImGui::GetFrameCount() > lastDraw + 1 || !state.visible ||
            !state.draft.meshView || !state.centralAvailable ||
            !live.enabled || state.draft.busy || revision != state.draft.revision ||
            !live.error.empty()) {
            pause();
        } else if (current() && ImGui::GetTime() >= nextFrame) {
            advance();
        }
    }

    void draw() {
        lastDraw = ImGui::GetFrameCount();
        const int age = state.values.value(field(), 0);
        const bool preview = state.draft.meshView && state.centralAvailable && live.enabled;
        ImGui::PushID(field());
        ImGui::BeginDisabled(!playing && (!preview || age >= limit()));
        if (ImGui::Button(playing ? "Pause" : seasonal ? "Play year" : "Grow")) {
            if (playing) {
                pause();
            } else {
                playing = true;
                advance();
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(playing || age >= limit());
        if (ImGui::Button("Step")) {
            advance();
        }
        ImGui::EndDisabled();
        if (!preview) {
            ImGui::TextWrapped("Use Compare with Live preview for playback.");
        }
        const int steps[] = {1, seasonal ? 7 : 5, seasonal ? 30 : 10};
        for (const int step : steps) {
            if (step > 1 && ImGui::GetContentRegionAvail().x >= 15 * ImGui::GetFontSize()) {
                ImGui::SameLine();
            }
            const auto label = std::to_string(step) + (seasonal ? " d" : " yr");
            ImGui::RadioButton(label.c_str(), &stride, step);
        }
        ImGui::PopID();
        if (seasonal && age > 0) {
            ImGui::TextWrapped("Optional temperate climate. Replaces surface cover, "
                               "temperature and weather sequence. Keeps current precipitation.");
            ImGui::BeginDisabled(playing);
            if (ImGui::Button("Apply day to weather", ImVec2(-1, 0))) {
                json out;
                const auto result = rtapi::studioAtmosphere("season", {{"day", age}}, out);
                report(result, "Weather updated. Undo in World > Live Atmosphere.");
            }
            ImGui::EndDisabled();
        }
        if (!seasonal && age > 0 && current() && !live.b.annualHeight.empty()) {
            const auto& h = live.b.annualHeight;
            ImGui::PlotLines("##heightHistory", h.data(), int(h.size()), 0, "Height before pruning",
                             0.0f, FLT_MAX, ImVec2(-1, 4 * ImGui::GetFontSize()));
            ImGui::TextWrapped("Year %d   %.2f m", age, double(h.back()));
        }
    }
};

GrowthControls growthControls;
GrowthControls seasonControls{.seasonal = true, .stride = 7};
