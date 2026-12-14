#pragma once

#include <algorithm>
#include <cmath>

namespace audio::step {

enum class Surface {
    Ground, Grass, Rock, Mud, Ice, Snow, Packed, Water, Wood, Metal, Concrete, Wet
};

// One generator per prepared mono variant. Two impacts model heel and toe.
// Noise excites a short grit response or the longer compression of soft ground.
// No generation or allocation takes place on the mixer thread.
class Generator {
    double low_ = 0;
    double mid_ = 0;
    double grit_ = 0;
    double snowWeight_ = 0;
    double snowGrain_ = 0;
    double bubble_ = 0;
    double bubblePhase_ = 0;
    double bubbleRate_ = 0;
    static constexpr double tau = 6.283185307179586;

public:
    double sample(Surface surface, double t, double rate, double hz, double decay,
                  double brightness, double timing, double noise, double filtered) {
        low_ += 0.037 * (noise - low_);
        mid_ += 0.19 * (noise - mid_);
        const double band = mid_ - low_;
        if (surface == Surface::Snow || surface == Surface::Packed) {
            // A single compression with irregular, muffled grain fractures.
            // Keep both the boot weight and the crunch free of pitched oscillators.
            const bool packed = surface == Surface::Packed;
            const double age = t / timing;
            const double attack = packed ? 0.006 : 0.018;
            const double load = (1.0 - std::exp(-age / attack)) * std::exp(-age / decay);
            snowWeight_ += 0.022 * (low_ - snowWeight_);
            snowGrain_ += (packed ? 0.34 : 0.18) * (band - snowGrain_);
            grit_ *= 0.996;
            if (noise > (packed ? 0.995 : 0.997)) {
                grit_ = 1.0;
            }
            const double weight = snowWeight_ * (packed ? 2.0 : 1.5);
            const double grain = snowGrain_ * (0.20 + brightness * 0.25 + grit_);
            return load * (weight + 0.65 * low_ + grain);
        }
        const double high = (noise - mid_) * (0.25 + brightness);
        const double tail = t - 0.061 * timing;
        const double heel = std::exp(-t / (decay * 0.55));
        const double toe = tail > 0 ? (1 - std::exp(-tail * 320)) * std::exp(-tail / decay) : 0;
        const double pressure = heel + 0.78 * toe;
        const double body = heel * std::sin(tau * hz * (t + 0.004 * (1 - heel))) +
                            0.58 * toe * std::sin(tau * hz * 0.82 * tail);
        const double texture = (1 - std::exp(-t * 150)) * std::exp(-t / decay) + toe;
        const bool soft = surface == Surface::Grass;
        grit_ *= soft ? 0.989 : 0.977;
        if (noise > (soft ? 0.991 : 0.996)) {
            grit_ = 1.0;
        }
        const double crunch = texture * ((band + 0.34 * high) * (0.32 + grit_) + low_);
        switch (surface) {
        case Surface::Grass:
            return 0.38 * body + texture * (0.7 * high * grit_ + band + 1.1 * low_);
        case Surface::Rock:
            return 0.58 * body + 1.24 * crunch + pressure * 0.34 * high;
        case Surface::Wood:
            return 0.80 * body + pressure * (0.28 * std::sin(tau * hz * 2.31 * t) +
                                            0.67 * filtered);
        case Surface::Metal:
        case Surface::Ice: {
            const bool ice = surface == Surface::Ice;
            const double ring = std::sin(tau * hz * 3.72 * t) +
                                0.55 * std::sin(tau * hz * 6.19 * t);
            return 0.60 * body + pressure * (0.70 * band + 0.38 * high) +
                   (ice ? 0.11 : 0.31) * ring * std::exp(-t / decay) +
                   (ice ? crunch : 0.0);
        }
        case Surface::Water:
        case Surface::Mud:
        case Surface::Wet: {
            const bool mud = surface == Surface::Mud;
            const double liquid = surface == Surface::Water ? 1.0 : mud ? 0.60 : 0.36;
            if (noise > 0.9987) {
                bubble_ = 1.0;
                bubblePhase_ = 0;
                bubbleRate_ = tau * (mud ? 350 : 1100) * (1.2 + band) / rate;
            }
            bubblePhase_ += bubbleRate_ * (1.35 - 0.55 * bubble_);
            bubble_ *= 0.997;
            const double splash = 0.46 * bubble_ * std::sin(bubblePhase_) +
                                  1.45 * band + (mud ? 1.6 * low_ : 0.60 * high);
            return (0.76 - 0.45 * liquid) * body + pressure * filtered * 0.6 +
                   liquid * texture * splash;
        }
        case Surface::Concrete:
            return 0.82 * body + pressure * (1.34 * filtered + 0.36 * high);
        default:
            return 0.68 * body + pressure * (1.2 * low_ + band) + 0.57 * crunch;
        }
    }
};

} // namespace audio::step
