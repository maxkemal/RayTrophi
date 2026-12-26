#pragma once

#include "Vec3.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

// Wildlife sound: which animals are heard, and recorded clips made ready for the mixer.
// No engine dependencies. Clips are assets/audio/wildlife/<stem>_<n>.wav, mono PCM16 48 kHz.
namespace Fauna::Sound {

inline constexpr uint32_t kMaxVoices = 8;
inline constexpr float kPeakCeiling = 0.707f; // -3 dBFS
inline constexpr uint32_t kSampleRate = 48000;

enum class Kind : uint8_t {
    Silent = 0, // e.g. butterfly
    Cricket,
    GnatBuzz,
    DeerBellow,
    HareRustle,
    SparrowChirp,
    CrowCaw,
    HawkCry,
    OwlHoot,
    WolfHowl,
    BeeBuzz,
    StepSnow,
    StepGrass,
    StepStone,
};

struct Emitter {
    Vec3 at{0.0f, 0.0f, 0.0f};
    Kind kind = Kind::Silent;
    float intensity = 1.0f; // 0..1
    float pitch = 1.0f;
    uint64_t seed = 1;
};

struct ActiveVoice {
    Vec3 at{0.0f, 0.0f, 0.0f};
    Kind kind = Kind::Silent;
    float gain = 0.0f;
    float pitch = 1.0f;
    uint64_t seed = 1;
};

// File stem of a kind's clips; null for Silent.
const char* clipStem(Kind kind);

// Parses a species JSON sound name (stem or snake_case kind name) into Kind; Silent if unknown.
Kind kindFromName(std::string_view name);

// Picks up to 8 loudest non-silent voices for the listener.
std::vector<ActiveVoice> selectVoices(std::span<const Emitter> emitters, const Vec3& listener,
                                      float max_distance_m = 60.0f);

// Mono PCM16 48 kHz WAV bytes to samples. Empty: not such a file.
std::vector<float> readWav(std::span<const uint8_t> bytes);

// One playback of a clip: repitched, duller with distance, faded to 0 at both ends.
std::vector<float> renderClip(std::span<const float> clip, Kind kind, float gain, float pitch,
                              float distance_m);

} // namespace Fauna::Sound
