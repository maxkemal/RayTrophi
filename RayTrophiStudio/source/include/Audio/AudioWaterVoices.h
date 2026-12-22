#pragma once

// W6b: the sound of falls and rapids. Not authored sources: the voices follow
// what the water itself reports (Water::collectWaterSounds), so a fall is
// heard as soon as it exists and goes silent with it. One procedural mono
// loop is shared by every voice; pitch and gain make a brook or a cataract.

#include "json.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

struct ma_engine;
struct ma_sound;

namespace audio {

struct WaterVoiceTarget {
    std::uint64_t key = 0;               // stable: the same place keeps its voice
    std::array<float, 3> position{};
    float gain = 0.0f;
    float pitch = 1.0f;
    float minDistance = 2.0f;
    float maxDistance = 100.0f;
};

class AudioWaterVoices {
public:
    AudioWaterVoices();
    ~AudioWaterVoices();
    // Main thread. Voices glide to their targets and are released once silent.
    void update(ma_engine& engine, ma_sound* group, const std::vector<WaterVoiceTarget>& targets,
                float gainScale, double dtSeconds);
    void stop();
    std::size_t size() const;
    nlohmann::json status() const;

private:
    struct Voice;
    std::vector<std::unique_ptr<Voice>> voices_;
    std::shared_ptr<const std::vector<float>> loop_;
};

// The loop: 48 kHz mono, seamless, peak below 1. Exposed for the offline test.
std::vector<float> renderWaterLoop(double seconds, std::uint32_t seed);

} // namespace audio
