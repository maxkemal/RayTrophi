#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>

namespace AppRuntime {

struct VirtualInputCommand {
    float move_x = 0.0f;
    float move_y = 0.0f;
    float look_dx = 0.0f;
    float look_dy = 0.0f;
    float lean = 0.0f;
    bool sprint = false;
    bool crouch = false;      // held for duration_s
    bool interact = false;
    bool fire = false;        // held for duration_s; at least one shot
    bool aim = false;         // held for duration_s
    bool reload = false;      // one-shot
    float duration_s = 0.0f;
};

struct VirtualInputSample {
    float move_x = 0.0f;
    float move_y = 0.0f;
    float look_dx = 0.0f;
    float look_dy = 0.0f;
    float lean = 0.0f;
    bool sprint = false;
    bool crouch = false;
    bool interact = false;
    bool fire = false;        // held
    bool fire_pressed = false;   // first sample of a fire command
    bool aim = false;
    bool reload = false;      // first sample only
    bool active = false;
};

class VirtualInputQueue final {
public:
    static constexpr size_t kMaxQueued = 64;
    static constexpr float kMaxDurationSeconds = 30.0f;

    bool push(const VirtualInputCommand& raw, bool replace = false) {
        if (replace) {
            clear();
        }
        if (queue_.size() >= kMaxQueued) {
            return false;
        }
        VirtualInputCommand cmd;
        cmd.move_x = sanitizeAxis(raw.move_x);
        cmd.move_y = sanitizeAxis(raw.move_y);
        cmd.look_dx = sanitizeRadians(raw.look_dx);
        cmd.look_dy = sanitizeRadians(raw.look_dy);
        cmd.lean = sanitizeAxis(raw.lean);
        cmd.sprint = raw.sprint;
        cmd.crouch = raw.crouch;
        cmd.interact = raw.interact;
        cmd.fire = raw.fire;
        cmd.aim = raw.aim;
        cmd.reload = raw.reload;
        cmd.duration_s = sanitizeDuration(raw.duration_s);
        queue_.push_back(cmd);
        return true;
    }

    void clear() {
        queue_.clear();
        current_ = {};
        elapsed_ = 0.0f;
        has_current_ = false;
        interact_fired_ = false;
    }

    bool active() const {
        return has_current_ || !queue_.empty();
    }

    size_t queuedCount() const {
        return queue_.size() + (has_current_ ? 1u : 0u);
    }

    float remainingSeconds() const {
        float total = 0.0f;
        if (has_current_ && current_.duration_s > elapsed_) {
            total += current_.duration_s - elapsed_;
        }
        for (const auto& cmd : queue_) {
            total += cmd.duration_s;
        }
        return total;
    }

    VirtualInputSample sample(float dt) {
        if (!has_current_) {
            if (queue_.empty()) {
                return {};
            }
            current_ = queue_.front();
            queue_.pop_front();
            elapsed_ = 0.0f;
            has_current_ = true;
            interact_fired_ = false;
        }

        VirtualInputSample out;
        out.active = true;
        out.move_x = current_.move_x;
        out.move_y = current_.move_y;
        out.lean = current_.lean;
        out.sprint = current_.sprint;
        out.crouch = current_.crouch;
        out.interact = current_.interact && !interact_fired_;
        out.fire = current_.fire;
        out.fire_pressed = current_.fire && !interact_fired_;
        out.aim = current_.aim;
        out.reload = current_.reload && !interact_fired_;
        interact_fired_ = true;   // edge latch for every one-shot of this command

        if (current_.duration_s <= 0.0f) {
            out.look_dx = current_.look_dx;
            out.look_dy = current_.look_dy;
            has_current_ = false;
            return out;
        }

        const float safe_dt = (std::isfinite(dt) && dt > 0.0f) ? dt : 0.0f;
        const float remaining = (std::max)(0.0f, current_.duration_s - elapsed_);
        const float step_dt = (std::min)(safe_dt, remaining);
        const float frac = step_dt / current_.duration_s;
        out.look_dx = current_.look_dx * frac;
        out.look_dy = current_.look_dy * frac;
        elapsed_ += safe_dt;

        if (elapsed_ >= current_.duration_s - 1e-5f) {
            has_current_ = false;
        }
        return out;
    }

private:
    static float sanitizeAxis(float v) {
        return std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
    }

    static float sanitizeRadians(float v) {
        return std::isfinite(v) ? std::clamp(v, -12.5663706f, 12.5663706f) : 0.0f;
    }

    static float sanitizeDuration(float v) {
        return std::isfinite(v) ? std::clamp(v, 0.0f, kMaxDurationSeconds) : 0.0f;
    }

    std::deque<VirtualInputCommand> queue_;
    VirtualInputCommand current_{};
    float elapsed_ = 0.0f;
    bool has_current_ = false;
    bool interact_fired_ = false;
};

} // namespace AppRuntime
