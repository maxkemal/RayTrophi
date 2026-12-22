#include "Audio/AudioWaterVoices.h"

#include "../../../external/miniaudio/miniaudio.h"

#include <algorithm>
#include <cmath>

namespace audio {

struct AudioWaterVoices::Voice {
    std::uint64_t key = 0;
    ma_audio_buffer_ref buffer{};
    ma_sound sound{};
    std::shared_ptr<const std::vector<float>> pcm; // outlives the sound reading it
    WaterVoiceTarget now;
    bool wanted = false;
    bool ready = false; // `sound` was initialised

    ~Voice() {
        if (ready) ma_sound_uninit(&sound);
        ma_audio_buffer_ref_uninit(&buffer);
    }
};

AudioWaterVoices::AudioWaterVoices() = default;
AudioWaterVoices::~AudioWaterVoices() = default;

std::vector<float> renderWaterLoop(double seconds, std::uint32_t seed) {
    constexpr double kRate = 48000.0;
    constexpr double kTau = 6.283185307179586;
    const std::size_t frames = static_cast<std::size_t>((std::max)(seconds, 1.0) * kRate);
    const std::size_t fade = static_cast<std::size_t>(0.6 * kRate);
    std::vector<float> raw(frames + fade);
    auto uniform = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(seed) / 4294967296.0;
    };
    struct OnePole {
        double alpha, state = 0.0;
        double low(double x) { return state += alpha * (x - state); }
    };
    auto pole = [&](double hz) { return OnePole{1.0 - std::exp(-kTau * hz / kRate)}; };
    // Roar, body and hiss: three bands of one noise. The bands breathe on
    // their own slow walks, or the loop reads as static.
    OnePole dc = pole(35.0), roar = pole(160.0), body = pole(900.0), air = pole(5200.0);
    double gust[3] = {0.7, 0.7, 0.7}, goal[3] = {0.7, 0.7, 0.7};
    const double glide = 1.0 - std::exp(-1.0 / (0.25 * kRate));
    double until = 0.0;
    // Bubbles: short falling-then-steady tones, dense enough to blur.
    struct Bubble { double phase = 0.0, step = 0.0, gain = 0.0, decay = 0.0; };
    Bubble bubbles[10];
    std::size_t next = 0;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const double t = static_cast<double>(i) / kRate;
        if (t >= until) {
            for (double& g : goal) g = 0.55 + 0.45 * uniform();
            until = t + 0.15 + 0.5 * uniform();
        }
        for (int k = 0; k < 3; ++k) gust[k] += glide * (goal[k] - gust[k]);
        const double white = 2.0 * uniform() - 1.0;
        const double d = dc.low(white), r = roar.low(white), b = body.low(white), a = air.low(white);
        double v = 5.0 * (r - d) * gust[0] + 1.7 * (b - r) * gust[1] + 0.42 * (a - b) * gust[2];
        if (uniform() < 42.0 / kRate) {
            const double hz = 380.0 * std::pow(5.5, uniform());
            bubbles[next] = {0.0, kTau * hz / kRate, 0.05 + 0.10 * uniform(),
                             std::exp(-1.0 / (kRate * (0.012 + 9.0 / hz)))};
            next = (next + 1u) % 10u;
        }
        for (Bubble& u : bubbles) {
            if (u.gain < 1e-4) continue;
            v += u.gain * std::sin(u.phase);
            u.phase += u.step;
            u.gain *= u.decay;
        }
        raw[i] = static_cast<float>(v);
    }
    // The tail past the end fades into the head: equal power, the two are uncorrelated.
    std::vector<float> loop(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(frames));
    for (std::size_t i = 0; i < fade; ++i) {
        const double x = (static_cast<double>(i) + 0.5) / static_cast<double>(fade) * 0.25 * kTau;
        loop[i] = static_cast<float>(raw[i] * std::sin(x) + raw[frames + i] * std::cos(x));
    }
    float peak = 1e-6f;
    for (float s : loop) peak = (std::max)(peak, std::fabs(s));
    for (float& s : loop) s *= 0.9f / peak;
    return loop;
}

void AudioWaterVoices::update(ma_engine& engine, ma_sound* group, const std::vector<WaterVoiceTarget>& targets,
                              float gainScale, double dtSeconds) {
    for (auto& v : voices_) v->wanted = false;
    for (const WaterVoiceTarget& t : targets) {
        auto it = std::find_if(voices_.begin(), voices_.end(), [&](const auto& v) { return v->key == t.key; });
        if (it == voices_.end()) {
            if (!loop_) loop_ = std::make_shared<const std::vector<float>>(renderWaterLoop(7.0, 0x5eau));
            auto v = std::make_unique<Voice>();
            v->key = t.key;
            v->pcm = loop_;
            v->now = t;
            v->now.gain = 0.0f; // fades in
            ma_audio_buffer_ref_init(ma_format_f32, 1, v->pcm->data(), v->pcm->size(), &v->buffer);
            v->buffer.sampleRate = 48000;
            if (ma_sound_init_from_data_source(&engine, reinterpret_cast<ma_data_source*>(&v->buffer), 0,
                                               group, &v->sound) != MA_SUCCESS) {
                continue;
            }
            v->ready = true;
            ma_sound_set_looping(&v->sound, true);
            ma_sound_set_spatialization_enabled(&v->sound, true);
            ma_sound_set_rolloff(&v->sound, 1.0f);
            ma_sound_set_volume(&v->sound, 0.0f);
            // Two voices of one loop started together would comb each other.
            const std::uint64_t scramble = t.key * 0x9e3779b97f4a7c15ull;
            ma_sound_seek_to_pcm_frame(&v->sound, (scramble >> 20) % v->pcm->size());
            if (ma_sound_start(&v->sound) != MA_SUCCESS) continue;
            voices_.push_back(std::move(v));
            it = voices_.end() - 1;
        }
        Voice& v = **it;
        v.wanted = true;
        const float k = 1.0f - std::exp(-static_cast<float>(std::clamp(dtSeconds, 0.0, 0.25)) / 0.35f);
        for (int a = 0; a < 3; ++a) v.now.position[a] += k * (t.position[a] - v.now.position[a]);
        v.now.gain += k * (t.gain - v.now.gain);
        v.now.pitch += k * (t.pitch - v.now.pitch);
        v.now.minDistance = t.minDistance;
        v.now.maxDistance = t.maxDistance;
    }
    const float out = std::exp(-static_cast<float>(std::clamp(dtSeconds, 0.0, 0.25)) / 0.35f);
    for (auto& v : voices_) {
        if (!v->wanted) v->now.gain *= out;
        ma_sound_set_position(&v->sound, v->now.position[0], v->now.position[1], v->now.position[2]);
        ma_sound_set_volume(&v->sound, v->now.gain * gainScale);
        ma_sound_set_pitch(&v->sound, v->now.pitch);
        ma_sound_set_min_distance(&v->sound, v->now.minDistance);
        ma_sound_set_max_distance(&v->sound, v->now.maxDistance);
    }
    voices_.erase(std::remove_if(voices_.begin(), voices_.end(),
                                 [](const auto& v) { return !v->wanted && v->now.gain < 0.002f; }),
                  voices_.end());
}

void AudioWaterVoices::stop() { voices_.clear(); }
std::size_t AudioWaterVoices::size() const { return voices_.size(); }

nlohmann::json AudioWaterVoices::status() const {
    nlohmann::json out = nlohmann::json::array();
    for (const auto& v : voices_) {
        out.push_back({{"key", v->key}, {"playing", bool(ma_sound_is_playing(&v->sound))},
                       {"position", v->now.position}, {"gain", v->now.gain}, {"pitch", v->now.pitch},
                       {"min_distance", v->now.minDistance}, {"max_distance", v->now.maxDistance}});
    }
    return out;
}

} // namespace audio
