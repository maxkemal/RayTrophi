#pragma once
#include <array>
#include <memory>
#include <vector>
struct ma_engine;
struct ma_sound;
namespace audio {
class GeneratedAudio {
    struct Voice;
    std::array<std::unique_ptr<Voice>, 8> voices;
public:
    GeneratedAudio();
    ~GeneratedAudio();
    bool busy(unsigned slot) const;
    void stop();
    bool play(ma_engine&, ma_sound*, std::vector<float>, unsigned slot);
};
}
