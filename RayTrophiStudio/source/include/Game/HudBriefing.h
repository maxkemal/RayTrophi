#pragma once

#include "json.hpp"

#include <string>
#include <vector>

struct SceneData;
union SDL_Event;

namespace Game {

struct BriefingLine {
    std::string title;
    std::string text;
    float chars_per_sec = 42.0f;
    float hold_s = 2.6f;
    std::string audio_cue = "hud_typewriter_blip";
};

// Engine-generic, boxless, high-contrast typewriter mission briefing & tactical HUD feed.
// Floats cleanly on the scene (default top-right) with crisp drop-shadow/outline typography
// and optional synthesized electronic blip audio — no heavy blue bar or translucent box.
class HudBriefing {
public:
    bool start(const nlohmann::json &config, std::string &error);
    void advance();
    void skip();
    void stop();
    void clear();

    bool active() const { return active_; }
    bool locksGameplay() const { return active_ && pause_mode_ != "none"; }
    bool freezesWorld() const { return active_ && pause_mode_ == "frozen"; }

    void tick(SceneData &scene, double dt);
    bool routeInput(const SDL_Event &event, bool blocked);
    void draw() const;

    nlohmann::json status() const;

private:
    void playBlip(SceneData &scene, const std::string &cue_id);
    void finishBriefing(bool skipped);

    bool active_ = false;
    bool skippable_ = true;
    bool auto_advance_ = true;
    std::string anchor_ = "top_right";       // top_right | top_left | center | bottom_center
    std::string pause_mode_ = "live_locked"; // live_locked | frozen | none
    std::string cursor_ = "_";
    int sound_every_n_chars_ = 2;
    float blip_gain_ = 0.65f;

    std::vector<BriefingLine> lines_;
    std::size_t line_index_ = 0;
    double char_accum_ = 0.0;
    std::size_t revealed_chars_ = 0;
    std::size_t blip_counter_ = 0;
    double hold_elapsed_ = 0.0;
    double fade_alpha_ = 0.0;
    bool line_complete_ = false;
    bool finishing_ = false;
    std::uint32_t blip_seq_ = 0;
};

HudBriefing &hudBriefing();

} // namespace Game
