#pragma once

#include <string_view>

namespace audio::weather {

enum class Kind { Thunder, Rain, Wind };

struct Preset {
    const char* id;
    const char* name;
    Kind kind;
    double duration;
    double frequency;
    double decay;
};

inline constexpr double maxSeconds = 30.0;
inline constexpr Preset presets[] = {
    {"thunder", "Thunder roll", Kind::Thunder, 12, 72, 4},
    {"rain", "Rain on ground", Kind::Rain, 8, 1800, 0.18},
    {"storm_wind", "Storm wind", Kind::Wind, 10, 240, 2.4},
};

inline constexpr const Preset* find(std::string_view id) {
    for (const auto& preset : presets) {
        if (id == preset.id) {
            return &preset;
        }
    }
    return nullptr;
}

} // namespace audio::weather
