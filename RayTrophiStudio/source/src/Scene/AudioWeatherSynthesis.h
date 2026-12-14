#pragma once

#include "Audio/AudioWeatherPresets.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace audio::weather {

// Offline only. Both the WAV writer and Designer feed this generator through
// their existing envelope, gain, cancellation and output paths.
class Generator {
    struct Filter {
        double state = 0;
        double alpha = 0;

        void tune(double hz, double rate) {
            alpha = 1 - std::exp(-6.283185307179586 * hz / rate);
        }

        double low(double sample) {
            state += alpha * (sample - state);
            return state;
        }
    };

    struct Pulse {
        double onset = 0;
        double strength = 0;
        double tail = 0;
    };

    Kind kind_ = Kind::Thunder;
    std::uint32_t seed_ = 0;
    double rate_ = 48000;
    double brightness_ = 0;
    double decay_ = 1;
    double roll_ = 0;
    double snap_ = 0;
    double drop_ = 0;
    double gust_ = 0;
    double gustTarget_ = 0;
    double gustUntil_ = 0;
    double gustSpeed_ = 0;
    double dropDecay_ = 0;
    Filter floor_, bass_, body_, air_;
    std::array<Pulse, 12> fronts_{};
    std::size_t next_ = 0;

    double uniform() {
        seed_ = seed_ * 1664525u + 1013904223u;
        return static_cast<double>(seed_) / 4294967296.0;
    }

public:
    void init(const Preset& preset, double rate, double duration, double frequency,
              double decay, double brightness, std::uint32_t seed) {
        kind_ = preset.kind;
        rate_ = rate;
        brightness_ = brightness;
        seed_ = seed;
        for (int i = 0; i < 5; ++i) {
            uniform();
        }
        floor_.tune(26, rate);
        bass_.tune(frequency, rate);
        body_.tune(std::min(8500.0, frequency * (2.4 + brightness)), rate);
        air_.tune(900 + brightness * 11500, rate);
        decay_ = std::exp(-1 / (rate * decay));
        dropDecay_ = std::exp(-1 / (rate * std::clamp(decay * .065, .002, .12)));
        gustSpeed_ = 1 - std::exp(-1 / (rate * (.035 + .12 * decay)));
        gust_ = .25 + .45 * uniform();
        if (kind_ != Kind::Thunder) {
            return;
        }
        // Cluster early wave fronts. Broader, darker returns follow at
        // irregular intervals and decay according to the chosen roll length.
        double span = std::min(duration * .76, decay * 2.25);
        fronts_[0] = {0, 1, .65};
        for (std::size_t i = 1; i < fronts_.size(); ++i) {
            double u = (i - .8 + uniform() * .75) / fronts_.size();
            double at = span * u * u;
            fronts_[i] = {at, (.22 + .64 * uniform()) * std::exp(-at / decay),
                          .35 + uniform() * .65};
        }
    }

    double process(double time, double texture) {
        if (time >= gustUntil_) {
            gustTarget_ = .12 + .88 * uniform();
            gustUntil_ = time + .13 + uniform() * 1.1;
        }
        gust_ += gustSpeed_ * (gustTarget_ - gust_);
        double white = 2 * uniform() - 1;
        double base = floor_.low(white);
        double bass = bass_.low(white) - base;
        double body = body_.low(white) - base - bass;
        double air = air_.low(white) - base;
        if (kind_ == Kind::Rain) {
            // Short random splashes above a continuously changing hiss.
            if (uniform() < (30 + 145 * gust_) / rate_) {
                drop_ = .3 + uniform();
            }
            drop_ *= dropDecay_;
            return (.28 + gust_) * (bass * .64 + body * .32) +
                   (air - bass) * (.2 + texture) * (.15 + drop_);
        }
        if (kind_ == Kind::Wind) {
            return gust_ * (bass + body * (.18 + .7 * brightness_)) +
                   gust_ * gust_ * texture * (air - bass) * .35;
        }
        while (next_ < fronts_.size() && fronts_[next_].onset <= time) {
            const auto& pulse = fronts_[next_++];
            roll_ += pulse.strength * pulse.tail;
            snap_ += pulse.strength / (1 + 14 * time);
        }
        roll_ *= decay_;
        snap_ *= dropDecay_;
        return (bass + .34 * body) * roll_ * (.35 + .65 * gust_) +
               snap_ * (.65 * body + texture * brightness_ * air);
    }
};

} // namespace audio::weather
