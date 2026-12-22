// UI host measurements only. SDL_UpdateTexture queues work and does not
// measure GPU completion. Dispatch and delivery are shared by both panes.
struct PlantPreviewTiming {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    Time submitted;
    Time started;
    Time finished;
    double dispatch = 0;
    double delivery = 0;
    double pair = 0;

    static double ms(Time a, Time b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    void collect(const json& result) {
        dispatch = ms(submitted, started);
        delivery = ms(finished, Clock::now());
        pair = result.is_object() ? result.value("pair_ms", 0.0) : 0.0;
    }

    void draw() const {
        if (pair > 0) {
            ImGui::TextWrapped("A + B %.2f ms   Dispatch %.2f ms   Ready wait %.2f ms",
                               pair, dispatch, delivery);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Worker time for both previews, thread start delay and time "
                                  "until the editor picked up the result.");
            }
        }
    }

    static std::string upload(const json& result, Time start, Time end) {
        char text[128];
        std::snprintf(text, sizeof(text), "\n%s   SDL %.2f ms\n%.2f MiB mesh / %.2f MiB image",
                      result.at("stats").value("cache_hit", false) ? "Cached" : "Built",
                      ms(start, end), result.at("stats").value("mesh_bytes", 0.0) / 1048576.0,
                      result.value("preview_bytes", 0.0) / 1048576.0);
        return text;
    }
};
static PlantPreviewTiming plantTiming;
