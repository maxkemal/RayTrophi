// HUD widget animation: the `anim` authoring block (parse/serialise) and the per-widget
// runtime state that turns value changes, thresholds and visibility edges into a pose.
#include "Game/HudCanvas.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>

namespace Game {
namespace {

constexpr double kPending = -2.0; // "start at the next evaluate()"
constexpr double kPi = 3.14159265358979323846;

float easeOut(float t) { return 1.0f - (1.0f - t) * (1.0f - t); }
float easeIn(float t) { return t * t; }

// Fast attack, quadratic decay: a pulse that "pops" on the change instead of swelling.
float attackDecay(float t) {
    if (t < 0.2f) {
        return t / 0.2f;
    }
    const float d = 1.0f - (t - 0.2f) / 0.8f;
    return d * d;
}

float blinkWave(double now, float rate_hz) {
    return 0.5f + 0.5f * static_cast<float>(std::sin(2.0 * kPi * rate_hz * now));
}

bool numberIn(const nlohmann::json &j, double lo, double hi, double &out) {
    if (!j.is_number()) {
        return false;
    }
    const double v = j.get<double>();
    if (!std::isfinite(v) || v < lo || v > hi) {
        return false;
    }
    out = v;
    return true;
}

bool onlyKeys(const nlohmann::json &obj, std::initializer_list<const char *> keys,
              const std::string &where, std::string &error) {
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        bool known = false;
        for (const char *key : keys) {
            known |= it.key() == key;
        }
        if (!known) {
            error = "unknown_hud_anim_field: " + where + "." + it.key();
            return false;
        }
    }
    return true;
}

bool parseTransition(const nlohmann::json &j, HudAnimTransition &out, const std::string &id,
                     const char *block, std::string &error) {
    const std::string where = id + "." + block;
    if (!j.is_object()) {
        error = std::string("invalid_hud_anim_") + block + ": " + id;
        return false;
    }
    if (!onlyKeys(j, {"kind", "from", "duration_s"}, where, error)) {
        return false;
    }
    HudAnimTransition t;
    t.enabled = true;
    if (const auto kind = j.find("kind"); kind != j.end()) {
        if (!kind->is_string() ||
            (kind->get_ref<const std::string &>() != "fade" &&
             kind->get_ref<const std::string &>() != "slide")) {
            error = std::string("invalid_hud_anim_") + block + "_kind (fade|slide): " + id;
            return false;
        }
        t.kind = kind->get<std::string>();
    }
    if (const auto from = j.find("from"); from != j.end()) {
        double dx = 0.0;
        double dy = 0.0;
        if (!from->is_array() || from->size() != 2 || !numberIn((*from)[0], -4096, 4096, dx) ||
            !numberIn((*from)[1], -4096, 4096, dy)) {
            error = std::string("invalid_hud_anim_") + block + "_from ([dx, dy] px): " + id;
            return false;
        }
        t.from_x = static_cast<float>(dx);
        t.from_y = static_cast<float>(dy);
    }
    if (const auto dur = j.find("duration_s"); dur != j.end()) {
        double d = 0.0;
        if (!numberIn(*dur, 0.05, 10.0, d)) {
            error = std::string("invalid_hud_anim_") + block + "_duration_s (0.05..10): " + id;
            return false;
        }
        t.duration_s = static_cast<float>(d);
    }
    out = t;
    return true;
}

nlohmann::json transitionToJson(const HudAnimTransition &t) {
    return {{"kind", t.kind}, {"from", {t.from_x, t.from_y}}, {"duration_s", t.duration_s}};
}

} // namespace

bool parseHudAnim(const nlohmann::json &j, HudAnim &out, const std::string &id,
                  std::string &error) {
    if (!j.is_object()) {
        error = "invalid_hud_anim: " + id;
        return false;
    }
    if (!onlyKeys(j, {"on_change", "below", "enter", "exit"}, id + ".anim", error)) {
        return false;
    }
    HudAnim anim;
    if (const auto it = j.find("on_change"); it != j.end()) {
        if (!it->is_object()) {
            error = "invalid_hud_anim_on_change: " + id;
            return false;
        }
        if (!onlyKeys(*it, {"kind", "scale", "color", "duration_s", "flash_opacity"},
                      id + ".anim.on_change", error)) {
            return false;
        }
        HudAnimChange c;
        c.enabled = true;
        if (const auto kind = it->find("kind"); kind != it->end()) {
            if (!kind->is_string() || (kind->get_ref<const std::string &>() != "pulse" &&
                                       kind->get_ref<const std::string &>() != "flash")) {
                error = "invalid_hud_anim_on_change_kind (pulse|flash): " + id;
                return false;
            }
            c.kind = kind->get<std::string>();
        }
        c.scale = c.kind == "flash" ? 1.0f : 1.25f;
        if (const auto scale = it->find("scale"); scale != it->end()) {
            double v = 0.0;
            if (!numberIn(*scale, 0.1, 4.0, v)) {
                error = "invalid_hud_anim_on_change_scale (0.1..4): " + id;
                return false;
            }
            c.scale = static_cast<float>(v);
        }
        if (const auto color = it->find("color"); color != it->end()) {
            if (!parseHudColor(*color, c.color)) {
                error = "invalid_hud_anim_on_change_color: " + id;
                return false;
            }
            c.has_color = true;
        }
        if (const auto dur = it->find("duration_s"); dur != it->end()) {
            double v = 0.0;
            if (!numberIn(*dur, 0.05, 10.0, v)) {
                error = "invalid_hud_anim_on_change_duration_s (0.05..10): " + id;
                return false;
            }
            c.duration_s = static_cast<float>(v);
        }
        if (const auto fo = it->find("flash_opacity"); fo != it->end()) {
            if (!fo->is_boolean()) {
                error = "invalid_hud_anim_on_change_flash_opacity: " + id;
                return false;
            }
            c.flash_opacity = fo->get<bool>();
        }
        anim.on_change = c;
    }
    if (const auto it = j.find("below"); it != j.end()) {
        if (!it->is_object()) {
            error = "invalid_hud_anim_below: " + id;
            return false;
        }
        if (!onlyKeys(*it, {"threshold", "threshold_ratio", "kind", "rate_hz", "color"},
                      id + ".anim.below", error)) {
            return false;
        }
        HudAnimBelow b;
        b.enabled = true;
        const bool has_abs = it->contains("threshold");
        const bool has_ratio = it->contains("threshold_ratio");
        if (has_abs == has_ratio) {
            error = "invalid_hud_anim_below_threshold (give exactly one of threshold, "
                    "threshold_ratio): " + id;
            return false;
        }
        double v = 0.0;
        if (has_abs) {
            if (!numberIn((*it)["threshold"], -1e12, 1e12, v)) {
                error = "invalid_hud_anim_below_threshold: " + id;
                return false;
            }
            b.threshold = v;
        } else {
            if (!numberIn((*it)["threshold_ratio"], 0.0, 1.0, v)) {
                error = "invalid_hud_anim_below_threshold_ratio (0..1): " + id;
                return false;
            }
            b.threshold = v;
            b.ratio = true;
        }
        if (const auto kind = it->find("kind");
            kind != it->end() && (!kind->is_string() || kind->get_ref<const std::string &>() != "blink")) {
            error = "invalid_hud_anim_below_kind (blink): " + id;
            return false;
        }
        if (const auto rate = it->find("rate_hz"); rate != it->end()) {
            if (!numberIn(*rate, 0.1, 20.0, v)) {
                error = "invalid_hud_anim_below_rate_hz (0.1..20): " + id;
                return false;
            }
            b.rate_hz = static_cast<float>(v);
        }
        if (const auto color = it->find("color"); color != it->end()) {
            if (!parseHudColor(*color, b.color)) {
                error = "invalid_hud_anim_below_color: " + id;
                return false;
            }
            b.has_color = true;
        }
        anim.below = b;
    }
    if (const auto it = j.find("enter");
        it != j.end() && !parseTransition(*it, anim.enter, id, "enter", error)) {
        return false;
    }
    if (const auto it = j.find("exit");
        it != j.end() && !parseTransition(*it, anim.exit, id, "exit", error)) {
        return false;
    }
    out = anim;
    return true;
}

nlohmann::json hudAnimToJson(const HudAnim &anim) {
    nlohmann::json j = nlohmann::json::object();
    if (anim.on_change.enabled) {
        const auto &c = anim.on_change;
        nlohmann::json block{{"kind", c.kind}, {"scale", c.scale}, {"duration_s", c.duration_s}};
        if (c.has_color) {
            block["color"] = hudColorToJson(c.color);
        }
        if (c.flash_opacity) {
            block["flash_opacity"] = true;
        }
        j["on_change"] = std::move(block);
    }
    if (anim.below.enabled) {
        const auto &b = anim.below;
        nlohmann::json block{{"kind", "blink"}, {"rate_hz", b.rate_hz}};
        block[b.ratio ? "threshold_ratio" : "threshold"] = b.threshold;
        if (b.has_color) {
            block["color"] = hudColorToJson(b.color);
        }
        j["below"] = std::move(block);
    }
    if (anim.enter.enabled) {
        j["enter"] = transitionToJson(anim.enter);
    }
    if (anim.exit.enabled) {
        j["exit"] = transitionToJson(anim.exit);
    }
    return j;
}

bool HudAnimState::validKind(std::string_view kind) {
    return kind == "pulse" || kind == "flash" || kind == "blink" || kind == "enter" ||
           kind == "exit";
}

void HudAnimState::trigger(std::string_view kind, double duration_s) {
    const double duration = std::isfinite(duration_s) && duration_s > 0.0 ? duration_s : 0.0;
    if (kind == "enter") {
        enter_start_ = kPending;
        enter_duration_override_ = duration;
        exit_start_ = -1.0;
        held_hidden_ = false;
        manual_exit_ = false;
    } else if (kind == "exit") {
        exit_start_ = kPending;
        exit_duration_override_ = duration;
        enter_start_ = -1.0;
        manual_exit_ = true;
    } else {
        manual_kind_ = std::string(kind);
        manual_duration_ = duration;
        manual_start_ = kPending;
    }
}

HudAnimPose HudAnimState::evaluate(const HudWidget &w, double now, bool visible, bool has_value,
                                   double value, double max_value) {
    const HudAnim &a = w.anim;
    HudAnimPose pose;
    active_.clear();
    for (double *t : {&change_start_, &enter_start_, &exit_start_, &manual_start_}) {
        if (*t == kPending) {
            *t = now;
        }
    }

    // Visibility edges. The first sight of a visible widget counts as entering.
    if (!initialised_) {
        initialised_ = true;
        prev_visible_ = visible;
        if (visible && a.enter.enabled && enter_start_ < 0.0) {
            enter_start_ = now;
        }
    } else if (visible != prev_visible_) {
        prev_visible_ = visible;
        held_hidden_ = false;
        manual_exit_ = false;
        if (visible) {
            enter_start_ = a.enter.enabled ? now : -1.0;
            enter_duration_override_ = 0.0;
            exit_start_ = -1.0;
        } else {
            exit_start_ = a.exit.enabled ? now : -1.0;
            exit_duration_override_ = 0.0;
            enter_start_ = -1.0;
        }
    }

    if (has_value) {
        if (has_prev_value_ && a.on_change.enabled &&
            std::fabs(value - prev_value_) > 1e-9) {
            change_start_ = now;
        }
        prev_value_ = value;
        has_prev_value_ = true;
    }

    const auto mixFlash = [&](const HudColor &color, float mix) {
        if (mix > pose.flash_mix) {
            pose.flash = color;
            pose.flash_mix = std::clamp(mix, 0.0f, 1.0f);
        }
    };
    float flash_env = 0.0f;
    const auto applyChange = [&](const HudAnimChange &c, const std::string &kind, float t) {
        const float env = kind == "flash" ? (1.0f - t) * (1.0f - t) : attackDecay(t);
        flash_env = (std::max)(flash_env, env);
        pose.scale *= 1.0f + (c.scale - 1.0f) * env;
        if (kind == "flash" || c.has_color) {
            const HudColor color = c.has_color ? c.color : HudColor{255, 255, 255, 255};
            mixFlash(color, env * (color.a / 255.0f));
        }
        active_.push_back(kind);
    };
    const auto applyBlink = [&](const HudAnimBelow &b) {
        const float wave = blinkWave(now, b.rate_hz);
        if (b.has_color) {
            mixFlash(b.color, wave * (b.color.a / 255.0f));
        } else {
            pose.opacity *= 1.0f - 0.65f * wave;
        }
        active_.push_back("blink");
    };

    if (change_start_ >= 0.0) {
        const double dur = (std::max)(0.05f, a.on_change.duration_s);
        const float t = static_cast<float>((now - change_start_) / dur);
        if (t >= 1.0f) {
            change_start_ = -1.0;
        } else {
            applyChange(a.on_change, a.on_change.kind, t);
        }
    }

    if (manual_start_ >= 0.0 && !manual_kind_.empty()) {
        const bool blink = manual_kind_ == "blink";
        const HudAnimChange change = a.on_change.enabled ? a.on_change : HudAnimChange{};
        const double dur = manual_duration_ > 0.0 ? manual_duration_
                                                  : (blink ? 1.0 : (std::max)(0.05f, change.duration_s));
        const double elapsed = now - manual_start_;
        if (elapsed >= dur) {
            manual_start_ = -1.0;
            manual_kind_.clear();
        } else if (blink) {
            applyBlink(a.below.enabled ? a.below : HudAnimBelow{});
        } else {
            applyChange(change, manual_kind_, static_cast<float>(elapsed / dur));
        }
    }

    if (a.on_change.flash_opacity) {
        pose.opacity *= flash_env;
    }

    if (a.below.enabled && has_value) {
        const double limit = a.below.ratio ? a.below.threshold * max_value : a.below.threshold;
        if (value < limit) {
            applyBlink(a.below);
        }
    }

    const auto offsetOf = [](const HudAnimTransition &t, float amount, HudAnimPose &p) {
        if (t.kind == "slide") {
            p.dx += t.from_x * amount;
            p.dy += t.from_y * amount;
        }
    };
    bool exiting = false;
    bool exit_finished = false;
    if (enter_start_ >= 0.0) {
        const HudAnimTransition cfg = a.enter.enabled ? a.enter : HudAnimTransition{true};
        const double dur = enter_duration_override_ > 0.0 ? enter_duration_override_
                                                          : cfg.duration_s;
        const float t = static_cast<float>((now - enter_start_) / dur);
        if (t >= 1.0f) {
            enter_start_ = -1.0;
        } else {
            const float e = easeOut((std::max)(0.0f, t));
            pose.opacity *= e;
            offsetOf(cfg, 1.0f - e, pose);
            active_.push_back("enter");
        }
    }
    if (exit_start_ >= 0.0) {
        const HudAnimTransition cfg = a.exit.enabled ? a.exit : HudAnimTransition{true};
        const double dur = exit_duration_override_ > 0.0 ? exit_duration_override_
                                                         : cfg.duration_s;
        const float t = static_cast<float>((now - exit_start_) / dur);
        if (t >= 1.0f) {
            exit_start_ = -1.0;
            exit_finished = true;
            if (manual_exit_) {
                held_hidden_ = true;
                manual_exit_ = false;
            }
        } else {
            const float p = easeIn((std::max)(0.0f, t));
            pose.opacity *= 1.0f - p;
            offsetOf(cfg, p, pose);
            exiting = true;
            active_.push_back("exit");
        }
    }

    pose.draw = (exiting || (visible && !held_hidden_ && !exit_finished)) &&
                (!a.on_change.flash_opacity || pose.opacity > 0.001f);
    return pose;
}

HudColor resolveProgressBarFill(const HudWidget &w, float fraction) {
    if (!w.has_low_fill_color && !w.has_mid_fill_color) {
        return w.fill_color;
    }
    const float f = std::clamp(fraction, 0.0f, 1.0f);
    const auto lerp = [](const HudColor &a, const HudColor &b, float t) {
        return HudColor{
            static_cast<std::uint8_t>(a.r + (b.r - a.r) * t),
            static_cast<std::uint8_t>(a.g + (b.g - a.g) * t),
            static_cast<std::uint8_t>(a.b + (b.b - a.b) * t),
            static_cast<std::uint8_t>(a.a + (b.a - a.a) * t),
        };
    };
    if (w.has_low_fill_color && w.has_mid_fill_color) {
        return f <= 0.5f ? lerp(w.low_fill_color, w.mid_fill_color, f * 2.0f)
                         : lerp(w.mid_fill_color, w.fill_color, (f - 0.5f) * 2.0f);
    }
    return w.has_low_fill_color ? lerp(w.low_fill_color, w.fill_color, f)
                                : lerp(w.mid_fill_color, w.fill_color, f);
}

void drawHudVignette(ImDrawList &draw, const ImVec2 &p0, const ImVec2 &p1,
                     std::uint32_t edge, std::uint32_t center) {
    const float t = (std::min)(p1.x - p0.x, p1.y - p0.y) * 0.24f;
    draw.AddRectFilledMultiColor(p0, ImVec2(p1.x, p0.y + t), edge, edge, center, center);
    draw.AddRectFilledMultiColor(ImVec2(p0.x, p1.y - t), p1, center, center, edge, edge);
    draw.AddRectFilledMultiColor(p0, ImVec2(p0.x + t, p1.y), edge, center, center, edge);
    draw.AddRectFilledMultiColor(ImVec2(p1.x - t, p0.y), p1, center, edge, edge, center);
}

nlohmann::json HudAnimState::describe() const {
    return {{"active", active_}, {"held_hidden", held_hidden_}};
}

} // namespace Game
