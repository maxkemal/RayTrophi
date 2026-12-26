#pragma once
#include <cstdint>
class Vec3;
namespace audio { class AudioService; }
namespace Fauna {
struct SoundPlayback {
    unsigned voices = 0;
    uint64_t started = 0;
    uint64_t steps = 0;
    uint64_t howls = 0;
};
SoundPlayback wildlifePlayback();
void tickWildlifeSound(audio::AudioService&, const Vec3&, double, bool);
}
