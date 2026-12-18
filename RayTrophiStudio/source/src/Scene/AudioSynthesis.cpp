#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "Audio/AudioSynthesis.h"
#include "AudioWeatherSynthesis.h"
#include "AudioStepSynthesis.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <Windows.h>
#endif

namespace audio {
namespace {
using json = nlohmann::json;
constexpr double pi = 3.14159265358979323846;
constexpr unsigned rate = 48000;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

double number(const json& params, const char* key, double fallback, double low, double high) {
    if (params.contains(key)) {
        require(params.at(key).is_number(), "Synthesis controls must be numeric");
    }
    const double value = params.value(key, fallback);
    require(std::isfinite(value) && value >= low && value <= high,
            "Synthesis control must be finite and within its documented range");
    return value;
}

void word(std::ofstream& stream, std::uint32_t value, unsigned bytes) {
    for (unsigned index = 0; index < bytes; ++index) {
        stream.put(static_cast<char>((value >> (index * 8)) & 255));
    }
}
enum class Voice {
    Tone, Wind, Metal, Wood, Balloon, Latch, Chime, PulseTransient, Weather, Step, Breath
};

struct Preset {
    const char* id;
    const char* name;
    Voice voice;
    double duration;
    double frequency;
    double decay;
    double listed_decay;
    step::Surface surface = step::Surface::Ground;
};

constexpr Preset presets[] = {
    {"tone", "Tone", Voice::Tone, 2, 440, .8, 1},
    {"wind", "Wind texture", Voice::Wind, 2, 220, .8, 1},
    {"breath", "Soft exhale", Voice::Breath, .90, 540, .48, .48},
    {"metal", "Metal impact", Voice::Metal, 2, 330, .8, .8},
    {"wood", "Wood impact", Voice::Wood, 2, 180, .15, .15},
    {"balloon_pop", "Balloon pop", Voice::Balloon, .18, 185, .045, .045},
    {"door_latch", "Door latch", Voice::Latch, .2, 295, .053, .053},
    {"zone_chime", "Zone chime", Voice::Chime, .36, 495, .095, .095},
    {"pulse_transient", "Pulse transient", Voice::PulseTransient, .20, 155, .052, .052},
    {"step_ground", "Step on soil", Voice::Step, .24, 91, .047, .047},
    {"step_grass", "Step on grass", Voice::Step, .24, 78, .070, .070, step::Surface::Grass},
    {"step_rock", "Step on gravel", Voice::Step, .24, 134, .048, .048, step::Surface::Rock},
    {"step_mud", "Step in mud", Voice::Step, .24, 72, .077, .077, step::Surface::Mud},
    {"step_ice", "Step on ice", Voice::Step, .24, 205, .034, .034, step::Surface::Ice},
    {"step_snow", "Step in snow", Voice::Step, .24, 83, .081, .081, step::Surface::Snow},
    {"step_snow_packed", "Step on packed snow", Voice::Step, .24, 112, .048, .048,
     step::Surface::Packed},
    {"step_water", "Step in a puddle", Voice::Step, .24, 105, .075, .075, step::Surface::Water},
    {"step_wood", "Step on wood", Voice::Step, .24, 131, .053, .053, step::Surface::Wood},
    {"step_metal", "Step on metal", Voice::Step, .24, 170, .069, .069, step::Surface::Metal},
    {"step_concrete", "Step on concrete", Voice::Step, .24, 110, .037, .037,
     step::Surface::Concrete},
    {"step_wet", "Step on wet ground", Voice::Step, .24, 101, .051, .051, step::Surface::Wet},
};

struct Recipe {
    Preset preset;
    double duration;
    double frequency;
    double decay;
    double brightness;
    double gain;
    std::uint32_t seed;
};

Recipe parseRecipe(const json& params, bool allowPath) {
    require(params.is_object(), "Synthesis parameters must be an object");
    constexpr const char* allowed[] = {"preset", "duration_seconds", "seed", "frequency_hz",
        "decay_seconds", "brightness", "gain"};
    for (auto entry = params.begin(); entry != params.end(); ++entry) {
        require((allowPath && entry.key() == "path") ||
                    std::find(std::begin(allowed), std::end(allowed), entry.key()) != std::end(allowed),
                "Unknown synthesis parameter");
    }
    const std::string name = params.value("preset", std::string("metal"));
    const auto* preset = std::find_if(std::begin(presets), std::end(presets),
        [&](const Preset& value) { return value.id == name; });
    const auto* atmosphere = weather::find(name);
    require(atmosphere || preset != std::end(presets), "Unknown synthesis preset");
    const auto selected = atmosphere
        ? Preset{atmosphere->id, atmosphere->name, Voice::Weather, atmosphere->duration,
                 atmosphere->frequency, atmosphere->decay, atmosphere->decay}
        : *preset;
    const double limit = atmosphere ? weather::maxSeconds : 10;
    if (params.contains("seed")) {
        require(params.at("seed").is_number_integer(), "Synthesis seed must be an integer");
    }
    return {selected, number(params, "duration_seconds", selected.duration, .05, limit),
        number(params, "frequency_hz", selected.frequency, 20, 4000),
        number(params, "decay_seconds", selected.decay, .01, limit),
        number(params, "brightness", .5, 0, 1), number(params, "gain", .5, 0, 1),
        static_cast<std::uint32_t>(number(params, "seed", 1, 0, 4294967295.0))};
}

double nextNoise(std::uint32_t& random) {
    random = random * 1664525U + 1013904223U;
    return static_cast<double>(random) / 4294967295.0 * 2 - 1;
}

double modal(double frequency, double time, double decay, double brightness, bool metal) {
    const double ratios[3] = {1, metal ? 2.756 : 1.47, metal ? 5.404 : 2.09};
    double value = 0;
    for (int mode = 0; mode < 3; ++mode) {
        value += std::sin(2 * pi * frequency * ratios[mode] * time) *
            std::exp(-time * (1 + mode * (1 - brightness)) / decay) / (1 + mode * 1.5);
    }
    return value;
}

AudioPcm render(const Recipe& recipe, double* rms = nullptr) {
    const auto frames = static_cast<std::uint32_t>(std::llround(recipe.duration * rate));
    AudioPcm pcm{1, rate, std::vector<float>(frames)};
    std::uint32_t random = recipe.seed;
    // Mix the seed before deriving variations so consecutive seeds are audibly different.
    std::uint32_t variation = recipe.seed + 0x9e3779b9U;
    variation ^= variation >> 16;
    variation *= 0x21f0aaadU;
    variation ^= variation >> 15;
    variation *= 0x735a2d97U;
    variation ^= variation >> 15;
    const double detune = 1 + .075 * nextNoise(variation);
    const double timing = 1 + .18 * nextNoise(variation);
    const double body = .55 + .14 * nextNoise(variation);
    const double alpha = 1 - std::exp(-2 * pi * (80 + recipe.brightness * 6000) / rate);
    double filtered = 0, peak = 0;
    double breathLow = 0, breathHigh = 0, breathSoft = 0;
    weather::Generator generator;
    step::Generator foot;
    if (const auto* spec = weather::find(recipe.preset.id)) {
        generator.init(*spec, rate, recipe.duration, recipe.frequency, recipe.decay,
                       recipe.brightness, recipe.seed);
    }
    for (std::uint32_t frame = 0; frame < frames; ++frame) {
        const double time = static_cast<double>(frame) / rate;
        const double noise = nextNoise(random);
        const double previous_filtered = filtered;
        filtered += alpha * (noise - filtered);
        double value = 0, attack = .003;
        switch (recipe.preset.voice) {
        case Voice::Step:
            attack = .0018;
            value = foot.sample(recipe.preset.surface, time, rate, recipe.frequency * detune,
                                recipe.decay, recipe.brightness, timing, noise, filtered);
            break;
        case Voice::Weather:
            value = generator.process(time, .5);
            break;
        case Voice::Tone:
            value = std::sin(2 * pi * recipe.frequency * time);
            break;
        case Voice::Breath: {
            // Short unvoiced air release. Avoid the slow, regular throbbing of a snore.
            const double u = time / recipe.duration;
            const double center = recipe.frequency * detune * (1.82 - .28 * u);
            const double smooth = (std::min)(.31, 1 - std::exp(-2 * pi * center / rate));
            breathLow += smooth * .73 * (noise - breathLow);
            breathHigh += smooth * (2.1 + recipe.brightness) * (noise - breathHigh);
            breathSoft += smooth * 1.6 * (breathHigh - breathLow - breathSoft);
            const double attackAir = 1. - std::exp(-u * (18. + 12. * body));
            const double tail = (1. - u) * (1. - u);
            const double airy = .78 * breathSoft + .22 * (breathHigh - breathLow);
            value = airy * attackAir * tail * std::exp(-time / (recipe.decay * timing));
            break;
        }
        case Voice::Wind:
            value = filtered * (.7 + .3 * std::sin(2 * pi * .7 * time + recipe.seed * .01));
            break;
        case Voice::Metal:
        case Voice::Wood:
            value = modal(recipe.frequency, time, recipe.decay, recipe.brightness,
                          recipe.preset.voice == Voice::Metal);
            value += filtered * .4 * std::exp(-time / .015);
            break;
        case Voice::Balloon: {
            attack = .0006;
            const double pressure = std::sin(2 * pi * recipe.frequency * detune *
                                             (time + .008 * (1 - std::exp(-time * 55))));
            value = body * pressure * std::exp(-time / (recipe.decay * timing * .5)) +
                (.4 * filtered + (.24 + recipe.brightness * .24) * noise) *
                    std::exp(-time / (.008 * timing));
            break;
        }
        case Voice::Latch: {
            attack = .0008;
            const double tail = time - .021 * timing;
            value = body * modal(recipe.frequency * detune, time, recipe.decay * .36,
                                 recipe.brightness, true) + .32 * filtered * std::exp(-time / .008);
            if (tail >= 0) {
                value += .43 * modal(recipe.frequency * detune * .64, tail, recipe.decay,
                                     recipe.brightness, false) * std::min(1.0, tail / .002);
            }
            break;
        }
        case Voice::Chime: {
            attack = .004;
            const double tail = time - .062 * timing;
            const double base = recipe.frequency * detune;
            value = body * std::sin(2 * pi * base * time) * std::exp(-time / recipe.decay);
            if (tail >= 0) {
                value += .62 * std::sin(2 * pi * base * 1.5 * tail) *
                    std::exp(-tail / recipe.decay) * std::min(1.0, tail / .006);
            }
            break;
        }
        case Voice::PulseTransient: {
            attack = .0005;
            const double decay = recipe.decay * timing;
            const double bend_time = .012 * timing;
            const double phase = 2 * pi * recipe.frequency * detune *
                (time + .7 * bend_time * (1 - std::exp(-time / bend_time)));
            const double crack = (noise - previous_filtered) *
                (.40 + .45 * recipe.brightness) * std::exp(-time / (decay * .16));
            const double pressure = body * std::sin(phase) * std::exp(-time / decay);
            const double surface = .23 * filtered * std::exp(-time / (decay * .46));
            value = crack + pressure + surface;
            break;
        }
        }
        const double release = recipe.preset.voice == Voice::Weather
            ? std::min(.65, recipe.duration * .18) : .02;
        const double envelope = std::min(1.0, time / attack) *
            std::min(1.0, static_cast<double>(frames - 1 - frame) / (rate * release));
        pcm.samples[frame] = static_cast<float>(value * envelope);
        peak = std::max(peak, std::abs(static_cast<double>(pcm.samples[frame])));
    }
    const double scale = peak > 0 ? recipe.gain / peak : 0;
    double sum = 0;
    for (auto& sample : pcm.samples) {
        sample = static_cast<float>(sample * scale);
        if (rms) {
            sum += static_cast<double>(sample) * sample;
        }
    }
    if (rms) {
        *rms = std::sqrt(sum / frames);
    }
    return pcm;
}
} // namespace

json synthesisPresets() {
    auto entries = json::array();
    for (const auto& preset : presets) {
        entries.push_back({{"id", preset.id}, {"name", preset.name},
            {"frequency_hz", preset.frequency}, {"decay_seconds", preset.listed_decay}});
        if (preset.duration != 2) {
            entries.back()["duration_seconds"] = preset.duration;
        }
    }
    for (const auto& preset : weather::presets) {
        entries.push_back({{"id", preset.id}, {"name", preset.name},
            {"frequency_hz", preset.frequency}, {"decay_seconds", preset.decay},
            {"duration_seconds", preset.duration}, {"max_duration_seconds", weather::maxSeconds},
            {"max_decay_seconds", weather::maxSeconds}});
    }
    return {{"version", 1}, {"sample_rate", rate}, {"channels", 1}, {"presets", std::move(entries)}};
}

AudioPcm renderSyntheticAudio(const json& params) {
    return render(parseRecipe(params, false));
}

json generateSyntheticAudio(const json& params) {
    const auto recipe = parseRecipe(params, true);
    const auto text = params.at("path").get<std::string>();
    require(!text.empty(), "Synthesis output path is required");
    const auto path = std::filesystem::path(std::u8string(text.begin(), text.end()));
    require(path.is_absolute() && (path.extension() == ".wav" || path.extension() == ".WAV"),
            "Synthesis requires an absolute WAV path");
    require(std::filesystem::is_directory(path.parent_path()), "Output directory does not exist");
    require(!std::filesystem::exists(path), "Synthesis output already exists; choose a new path");

    double rms = 0;
    const auto pcm = render(recipe, &rms);
    const auto frames = static_cast<std::uint32_t>(pcm.frames());
    // Exclusive temporary file beside the destination, then no-replace publication.
    std::filesystem::path temporary;
#ifdef _WIN32
    wchar_t buffer[MAX_PATH];
    require(GetTempFileNameW(path.parent_path().c_str(), L"rta", 0, buffer) != 0,
            "Cannot reserve synthesis temporary file");
    temporary = buffer;
#else
    throw std::runtime_error("Synthesis publication currently requires Windows");
#endif
    try {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        require(output.good(), "Cannot open synthesis output");
        output.write("RIFF", 4);
        word(output, 48 + frames * 4, 4);
        output.write("WAVEfmt ", 8);
        word(output, 16, 4);
        word(output, 3, 2);
        word(output, 1, 2);
        word(output, rate, 4);
        word(output, rate * 4, 4);
        word(output, 4, 2);
        word(output, 32, 2);
        output.write("fact", 4);
        word(output, 4, 4);
        word(output, frames, 4);
        output.write("data", 4);
        word(output, frames * 4, 4);
        for (float sample : pcm.samples) {
            output.write(reinterpret_cast<const char*>(&sample), sizeof(sample));
        }
        output.flush();
        require(output.good(), "Synthesis WAV write failed");
        output.close();
#ifdef _WIN32
        require(MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_WRITE_THROUGH) != 0,
                "Cannot publish synthesis output; destination may already exist");
#endif
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
    return {{"path", text}, {"preset", recipe.preset.id}, {"seed", recipe.seed}, {"frames", frames},
        {"sample_rate", rate}, {"duration_seconds", static_cast<double>(frames) / rate},
        {"frequency_hz", recipe.frequency}, {"decay_seconds", recipe.decay},
        {"brightness", recipe.brightness},
        {"gain", recipe.gain}, {"peak", recipe.gain}, {"rms", rms}, {"version", 1}};
}
}
