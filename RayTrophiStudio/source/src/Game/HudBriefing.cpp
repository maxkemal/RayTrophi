#include "Game/HudBriefing.h"

#include "Audio/AudioService.h"
#include "Camera.h"
#include "Game/GameEvents.h"
#include "imgui.h"
#include "scene_data.h"

#include <SDL.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace Game {

namespace {

// UTF-8 aware codepoint count and prefix extraction so Turkish/Unicode characters
// (ş, ğ, ü, ö, ç, İ, ı) never split mid-sequence during letter-by-letter reveal.
std::size_t utf8CodepointCount(const std::string &s) {
    std::size_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0u) != 0x80u) {
            ++count;
        }
    }
    return count;
}

std::string utf8Prefix(const std::string &s, std::size_t codepoints, char &last_ascii) {
    last_ascii = 0;
    std::size_t count = 0;
    std::size_t i = 0;
    while (i < s.size() && count < codepoints) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        std::size_t len = 1;
        if ((c & 0x80u) == 0x00u) {
            last_ascii = static_cast<char>(c);
        } else if ((c & 0xE0u) == 0xC0u) {
            len = 2;
            last_ascii = 'a';
        } else if ((c & 0xF0u) == 0xE0u) {
            len = 3;
            last_ascii = 'a';
        } else if ((c & 0xF8u) == 0xF0u) {
            len = 4;
            last_ascii = 'a';
        }
        i = (std::min)(s.size(), i + len);
        ++count;
    }
    return s.substr(0, i);
}

// High-contrast boxless typography: crisp 8-way 2px dark halo + soft drop shadow
// so text stays razor-sharp against bright snow/sky AND dark interiors without any box.
void drawCrispFloatingText(ImDrawList *draw, ImFont *font, float font_size, ImVec2 pos,
                           ImU32 color, float wrap_w, const std::string &text, float alpha) {
    if (text.empty() || alpha <= 0.01f) {
        return;
    }
    const auto scaleAlpha = [alpha](ImU32 c) -> ImU32 {
        const unsigned a = static_cast<unsigned>(((c >> 24) & 0xFFu) * alpha);
        return (c & 0x00FFFFFFu) | ((a & 0xFFu) << 24);
    };
    const ImU32 shadow = scaleAlpha(IM_COL32(0, 0, 0, 235));
    const ImU32 halo = scaleAlpha(IM_COL32(4, 8, 14, 210));
    const ImU32 fg = scaleAlpha(color);

    // Soft drop shadow
    draw->AddText(font, font_size, ImVec2(pos.x + 2.5f, pos.y + 3.0f), shadow,
                  text.c_str(), nullptr, wrap_w);
    // 8-way 1.8px dark halo for maximum legibility on bright snow/sky without a box
    constexpr float kOffsets[8][2] = {
        {-1.8f, 0.0f}, {1.8f, 0.0f}, {0.0f, -1.8f}, {0.0f, 1.8f},
        {-1.3f, -1.3f}, {1.3f, -1.3f}, {-1.3f, 1.3f}, {1.3f, 1.3f},
    };
    for (const auto &o : kOffsets) {
        draw->AddText(font, font_size, ImVec2(pos.x + o[0], pos.y + o[1]), halo,
                      text.c_str(), nullptr, wrap_w);
    }
    draw->AddText(font, font_size, pos, fg, text.c_str(), nullptr, wrap_w);
}

} // namespace

bool HudBriefing::start(const nlohmann::json &config, std::string &error) {
    if (!config.is_object()) {
        error = "hud.briefing start config must be an object";
        return false;
    }
    std::vector<BriefingLine> parsed;
    const float default_cps = std::clamp(config.value("chars_per_sec", 42.0f), 8.0f, 160.0f);
    const float default_hold = std::clamp(config.value("hold_s", 2.6f), 0.2f, 30.0f);
    const std::string default_cue = config.value("audio_cue", std::string("hud_typewriter_blip"));

    if (config.contains("lines") && config["lines"].is_array()) {
        for (const auto &item : config["lines"]) {
            BriefingLine line;
            line.chars_per_sec = default_cps;
            line.hold_s = default_hold;
            line.audio_cue = default_cue;
            if (item.is_string()) {
                line.text = item.get<std::string>();
            } else if (item.is_object()) {
                line.title = item.value("title", std::string{});
                line.text = item.value("text", std::string{});
                line.chars_per_sec =
                    std::clamp(item.value("chars_per_sec", default_cps), 8.0f, 160.0f);
                line.hold_s = std::clamp(item.value("hold_s", default_hold), 0.2f, 30.0f);
                line.audio_cue = item.value("audio_cue", default_cue);
            } else {
                continue;
            }
            if (!line.text.empty() || !line.title.empty()) {
                parsed.push_back(std::move(line));
            }
        }
    } else if (config.contains("text") && config["text"].is_string()) {
        BriefingLine line;
        line.title = config.value("title", std::string{});
        line.text = config["text"].get<std::string>();
        line.chars_per_sec = default_cps;
        line.hold_s = default_hold;
        line.audio_cue = default_cue;
        if (!line.text.empty() || !line.title.empty()) {
            parsed.push_back(std::move(line));
        }
    }
    if (parsed.empty()) {
        error = "hud.briefing requires non-empty lines or text";
        return false;
    }

    const std::string anchor = config.value("anchor", std::string("top_right"));
    if (anchor != "top_right" && anchor != "top_left" && anchor != "center" &&
        anchor != "bottom_center") {
        error = "hud.briefing anchor must be top_right, top_left, center or bottom_center";
        return false;
    }
    const std::string pause_mode = config.value("pause_mode", std::string("live_locked"));
    if (pause_mode != "live_locked" && pause_mode != "frozen" && pause_mode != "none") {
        error = "hud.briefing pause_mode must be live_locked, frozen or none";
        return false;
    }

    lines_ = std::move(parsed);
    anchor_ = anchor;
    pause_mode_ = pause_mode;
    skippable_ = config.value("skippable", true);
    auto_advance_ = config.value("auto_advance", true);
    cursor_ = config.value("cursor", std::string("_"));
    sound_every_n_chars_ = std::clamp(config.value("sound_every_n_chars", 2), 1, 12);
    blip_gain_ = std::clamp(config.value("blip_gain", 0.65f), 0.0f, 2.0f);

    active_ = true;
    finishing_ = false;
    line_index_ = 0;
    char_accum_ = 0.0;
    revealed_chars_ = 0;
    blip_counter_ = 0;
    hold_elapsed_ = 0.0;
    fade_alpha_ = 0.0;
    line_complete_ = false;
    return true;
}

void HudBriefing::advance() {
    if (!active_ || lines_.empty()) {
        return;
    }
    const std::size_t total = utf8CodepointCount(lines_[line_index_].text);
    if (!line_complete_ && revealed_chars_ < total) {
        revealed_chars_ = total;
        line_complete_ = true;
        hold_elapsed_ = 0.0;
        return;
    }
    if (line_index_ + 1 < lines_.size()) {
        ++line_index_;
        char_accum_ = 0.0;
        revealed_chars_ = 0;
        blip_counter_ = 0;
        hold_elapsed_ = 0.0;
        line_complete_ = false;
    } else {
        finishBriefing(false);
    }
}

void HudBriefing::skip() {
    if (!active_ || !skippable_) {
        return;
    }
    finishBriefing(true);
}

void HudBriefing::stop() {
    active_ = false;
    finishing_ = false;
    lines_.clear();
    line_index_ = 0;
    fade_alpha_ = 0.0;
}

void HudBriefing::clear() { stop(); }

void HudBriefing::finishBriefing(bool skipped) {
    active_ = false;
    finishing_ = false;
    lines_.clear();
    line_index_ = 0;
    fade_alpha_ = 0.0;
    Event ev;
    ev.type = "hud.briefing_finished";
    ev.target = skipped ? "skipped" : "completed";
    postEvent(std::move(ev));
}

void HudBriefing::playBlip(SceneData &scene, const std::string &cue_id) {
    if (!scene.audio || cue_id.empty() || blip_gain_ <= 0.001f) {
        return;
    }
    try {
        if (!scene.audio->hasPreparedCue(cue_id)) {
            if (cue_id != "hud_typewriter_blip") {
                return;
            }
            scene.audio->invoke(
                "cue_ensure",
                {{"id", "hud_typewriter_blip"},
                 {"recipe",
                  {{"preset", "zone_chime"},
                   {"frequency_hz", 1180.0},
                   {"duration_seconds", 0.055},
                   {"decay_seconds", 0.025},
                   {"brightness", 0.72},
                   {"gain", 0.85}}}});
        }
        // Play at the active camera/listener position with rolloff 0 so HUD blips
        // are always equally loud and clear anywhere on the map.
        const Vec3 cam_pos = scene.camera ? scene.camera->lookfrom : Vec3(0.0f, 0.0f, 0.0f);
        const float pitch = 0.96f + static_cast<float>((blip_seq_++ * 17u) % 9u) * 0.01f;
        scene.audio->invoke("cue_play",
                            {{"id", cue_id},
                             {"position", {cam_pos.x, cam_pos.y, cam_pos.z}},
                             {"min_distance", 10.0},
                             {"max_distance", 200.0},
                             {"rolloff", 0.0},
                             {"gain", blip_gain_},
                             {"pitch", pitch}});
    } catch (...) {
        // Never interrupt gameplay or UI if audio device is unavailable.
    }
}

void HudBriefing::tick(SceneData &scene, double dt) {
    if (!active_ || lines_.empty() || !std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    const double step = (std::min)(dt, 0.1);
    fade_alpha_ = (std::min)(1.0, fade_alpha_ + step * 5.0);

    const auto &line = lines_[line_index_];
    const std::size_t total = utf8CodepointCount(line.text);
    if (!line_complete_) {
        char_accum_ += step * static_cast<double>(line.chars_per_sec);
        const std::size_t target = (std::min)(total, static_cast<std::size_t>(char_accum_));
        if (target > revealed_chars_) {
            for (std::size_t c = revealed_chars_ + 1; c <= target; ++c) {
                char ch = 0;
                (void)utf8Prefix(line.text, c, ch);
                if (ch != ' ' && ch != '\n' && ch != '\t') {
                    ++blip_counter_;
                    if (blip_counter_ == 1 ||
                        (blip_counter_ % static_cast<std::size_t>(sound_every_n_chars_) == 0)) {
                        playBlip(scene, line.audio_cue);
                    }
                }
            }
            revealed_chars_ = target;
        }
        if (revealed_chars_ >= total) {
            line_complete_ = true;
            hold_elapsed_ = 0.0;
        }
    } else if (auto_advance_) {
        hold_elapsed_ += step;
        if (hold_elapsed_ >= static_cast<double>(line.hold_s)) {
            advance();
        }
    }
}

bool HudBriefing::routeInput(const SDL_Event &event, bool blocked) {
    if (!active_ || blocked) {
        return false;
    }
    if (event.type == SDL_KEYDOWN && !event.key.repeat) {
        const auto sym = event.key.keysym.sym;
        if (sym == SDLK_SPACE || sym == SDLK_RETURN || sym == SDLK_KP_ENTER) {
            advance();
            return true;
        }
        if (sym == SDLK_ESCAPE && skippable_) {
            skip();
            return true;
        }
    } else if (event.type == SDL_MOUSEBUTTONDOWN && event.button.button == SDL_BUTTON_LEFT &&
               locksGameplay()) {
        advance();
        return true;
    } else if (event.type == SDL_CONTROLLERBUTTONDOWN) {
        if (event.cbutton.button == SDL_CONTROLLER_BUTTON_A) {
            advance();
            return true;
        }
        if (event.cbutton.button == SDL_CONTROLLER_BUTTON_B && skippable_) {
            skip();
            return true;
        }
    }
    return false;
}

void HudBriefing::draw() const {
    if (!active_ || lines_.empty()) {
        return;
    }
    const ImGuiViewport *vp = ImGui::GetMainViewport();
    if (!vp || vp->Size.x < 100.0f || vp->Size.y < 100.0f) {
        return;
    }
    ImDrawList *draw = ImGui::GetForegroundDrawList();
    if (!draw) {
        return;
    }

    const auto &line = lines_[line_index_];
    char ignored_ch = 0;
    std::string shown = utf8Prefix(line.text, revealed_chars_, ignored_ch);
    const bool blink_on = std::fmod(ImGui::GetTime(), 0.7) < 0.38;
    if (!line_complete_ && !cursor_.empty() && blink_on) {
        shown += cursor_;
    }

    ImFont *font = ImGui::GetFont();
    // A centred briefing is the only thing to read, so it is larger than a corner message.
    const float h_scale = std::clamp(vp->Size.y / 900.0f, 1.0f, 1.55f) * (anchor_ == "center" ? 1.4f : 1.0f);
    const float base_size = ImGui::GetFontSize();
    const float title_size = base_size * 1.12f * h_scale;
    const float body_size = base_size * 1.52f * h_scale;
    const float hint_size = base_size * 0.96f * h_scale;
    const float margin = 32.0f * h_scale;
    const float max_w = (std::min)(540.0f * h_scale, vp->Size.x * 0.46f);
    const float alpha = static_cast<float>(fade_alpha_);

    const ImVec2 body_sz = font->CalcTextSizeA(body_size, max_w, max_w, shown.c_str());
    const float title_h = line.title.empty() ? 0.0f : (title_size + 8.0f);
    const float hint_h = locksGameplay() ? (hint_size + 14.0f) : 0.0f;
    const float total_h = title_h + body_sz.y + hint_h;

    float x = vp->Pos.x + vp->Size.x - margin - max_w;
    float y = vp->Pos.y + margin;
    if (anchor_ == "top_left") {
        x = vp->Pos.x + margin;
    } else if (anchor_ == "center") {
        x = vp->Pos.x + (vp->Size.x - max_w) * 0.5f;
        y = vp->Pos.y + (vp->Size.y - total_h) * 0.42f;
    } else if (anchor_ == "bottom_center") {
        x = vp->Pos.x + (vp->Size.x - max_w) * 0.5f;
        y = vp->Pos.y + vp->Size.y - margin - total_h - 32.0f;
    }

    // Crisp boxless floating text — zero heavy background band or blue stripe.
    float cur_y = y;
    if (!line.title.empty()) {
        drawCrispFloatingText(draw, font, title_size, ImVec2(x, cur_y),
                              IM_COL32(132, 246, 212, 255), max_w, line.title, alpha);
        cur_y += title_h;
    }
    drawCrispFloatingText(draw, font, body_size, ImVec2(x, cur_y),
                          IM_COL32(252, 254, 255, 255), max_w, shown, alpha);
    cur_y += body_sz.y + 12.0f;

    if (locksGameplay()) {
        std::string hint;
        if (lines_.size() > 1) {
            hint = std::to_string(line_index_ + 1) + "/" + std::to_string(lines_.size()) + "  ·  ";
        }
        hint += skippable_ ? "[Space] Devam   [Esc] Geç" : "[Space] Devam";
        drawCrispFloatingText(draw, font, hint_size, ImVec2(x, cur_y),
                              IM_COL32(214, 228, 244, 235), max_w, hint, alpha);
    }
}

nlohmann::json HudBriefing::status() const {
    return {
        {"active", active_},
        {"line_index", line_index_},
        {"line_count", lines_.size()},
        {"revealed_chars", revealed_chars_},
        {"line_complete", line_complete_},
        {"anchor", anchor_},
        {"pause_mode", pause_mode_},
        {"locks_gameplay", locksGameplay()},
        {"freezes_world", freezesWorld()},
    };
}

HudBriefing &hudBriefing() {
    static HudBriefing instance;
    return instance;
}

} // namespace Game
