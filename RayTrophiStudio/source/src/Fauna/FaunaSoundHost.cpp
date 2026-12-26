#include "FaunaSoundHost.h"
#include "AnimalHost.h"
#include "AnimalSceneFeed.h"
#include "BirdSceneFeed.h"
#include "FaunaHostState.h"
#include "SpeciesFiles.h"
#include "Sound/FaunaSound.h"
#include "Audio/AudioService.h"
#include "LiveWorld/WorldState.h"
#include "json.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace Fauna {
namespace {

SoundPlayback playback;

using Clip = std::shared_ptr<const std::vector<float>>;

struct SpeciesSoundSpec {
    Sound::Kind call = Sound::Kind::Silent;
    double periodS = 0.0;      // 0 = continuous while in range / moving
    double windowS = 1.0;
    float gain = 0.3f;
    float maxDistanceM = 60.0f;
    float minSpeedMps = 0.0f;  // >0 = emit only while moving faster than threshold
    bool scaleGain = false;    // multiply gain by pose scale (e.g. swarms)
    bool awakeOnly = true;
};

SpeciesSoundSpec parseSoundSpec(const nlohmann::json& soundsObj) {
    SpeciesSoundSpec spec;
    if (!soundsObj.is_object()) {
        return spec;
    }
    if (soundsObj.contains("call") && soundsObj["call"].is_string()) {
        spec.call = Sound::kindFromName(soundsObj["call"].get_ref<const std::string&>());
    }
    if (soundsObj.contains("period_s") && soundsObj["period_s"].is_number()) {
        spec.periodS = (std::max)(0.0, soundsObj["period_s"].get<double>());
    }
    if (soundsObj.contains("window_s") && soundsObj["window_s"].is_number()) {
        spec.windowS = (std::max)(0.05, soundsObj["window_s"].get<double>());
    }
    if (soundsObj.contains("gain") && soundsObj["gain"].is_number()) {
        spec.gain = std::clamp(soundsObj["gain"].get<float>(), 0.0f, 1.0f);
    }
    if (soundsObj.contains("max_distance_m") && soundsObj["max_distance_m"].is_number()) {
        spec.maxDistanceM = (std::max)(1.0f, soundsObj["max_distance_m"].get<float>());
    }
    if (soundsObj.contains("min_speed_mps") && soundsObj["min_speed_mps"].is_number()) {
        spec.minSpeedMps = (std::max)(0.0f, soundsObj["min_speed_mps"].get<float>());
    }
    if (soundsObj.contains("scale_gain") && soundsObj["scale_gain"].is_boolean()) {
        spec.scaleGain = soundsObj["scale_gain"].get<bool>();
    }
    if (soundsObj.contains("awake_only") && soundsObj["awake_only"].is_boolean()) {
        spec.awakeOnly = soundsObj["awake_only"].get<bool>();
    }
    return spec;
}

const std::unordered_map<std::string, SpeciesSoundSpec>& soundCatalog() {
    static std::mutex lock;
    static uint64_t cachedRev = 0;
    static std::unordered_map<std::string, SpeciesSoundSpec> specs;
    std::lock_guard<std::mutex> guard(lock);
    if (cachedRev == catalogRevision && !specs.empty()) {
        return specs;
    }
    specs.clear();
    cachedRev = catalogRevision;

    namespace fs = std::filesystem;
    fs::path root = "assets/fauna";
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        root = fs::path("RayTrophiStudio") / root;
    }
    for (const char* group : {"animals", "birds", "insects", "fish"}) {
        const fs::path dir = root / group;
        if (!fs::is_directory(dir, ec)) {
            continue;
        }
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".json") {
                continue;
            }
            std::ifstream in(entry.path());
            if (!in) {
                continue;
            }
            const auto doc = nlohmann::json::parse(in, nullptr, false);
            if (!doc.is_object() || !doc.contains("id") || !doc["id"].is_string() ||
                !doc.contains("sounds")) {
                continue;
            }
            const auto spec = parseSoundSpec(doc["sounds"]);
            if (spec.call != Sound::Kind::Silent) {
                specs[doc["id"].get<std::string>()] = spec;
            }
        }
    }
    // Project-level species overrides (from SpeciesCatalog) take precedence.
    if (catalogDefinitions.is_object()) {
        for (const auto& [group, entries] : catalogDefinitions.items()) {
            if (!entries.is_object()) {
                continue;
            }
            for (const auto& [id, def] : entries.items()) {
                if (def.is_object() && def.contains("sounds")) {
                    const auto spec = parseSoundSpec(def["sounds"]);
                    if (spec.call != Sound::Kind::Silent) {
                        specs[id] = spec;
                    } else {
                        specs.erase(id);
                    }
                }
            }
        }
    }
    return specs;
}

bool shouldEmit(const SpeciesSoundSpec& spec, double clockSeconds, uint64_t seed,
                float distanceM, float speedMps, bool sleeping) {
    if (spec.call == Sound::Kind::Silent || distanceM > spec.maxDistanceM) {
        return false;
    }
    if (spec.awakeOnly && sleeping) {
        return false;
    }
    if (spec.minSpeedMps > 0.0f && speedMps <= spec.minSpeedMps) {
        return false;
    }
    if (spec.periodS > 0.0) {
        const double phase = std::fmod(clockSeconds + double(seed % uint64_t((std::max)(1.0, spec.periodS))),
                                       spec.periodS);
        if (phase >= spec.windowS) {
            return false;
        }
    }
    return true;
}

// Clips of a kind, read once on the worker that first needs them.
const std::vector<Clip>& clipsOf(Sound::Kind kind) {
    static std::mutex lock;
    static std::unordered_map<int, std::vector<Clip>> bank;
    std::lock_guard<std::mutex> guard(lock);
    const auto [slot, added] = bank.try_emplace(int(kind));
    if (!added) {
        return slot->second;
    }
    namespace fs = std::filesystem;
    fs::path root = "assets/audio/wildlife";
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        root = fs::path("RayTrophiStudio") / root;
    }
    const char* stem = Sound::clipStem(kind);
    if (!stem) {
        return slot->second;
    }
    for (int n = 1; n <= 8; ++n) {
        std::ifstream file(root / (std::string(stem) + "_" + std::to_string(n) + ".wav"),
                           std::ios::binary);
        if (!file) {
            break;
        }
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
        auto pcm = Sound::readWav({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()});
        if (!pcm.empty()) {
            slot->second.push_back(std::make_shared<const std::vector<float>>(std::move(pcm)));
        }
    }
    return slot->second; // unordered_map keeps element addresses
}

} // namespace

SoundPlayback wildlifePlayback() { return playback; }

void tickWildlifeSound(audio::AudioService& service,
                       const Vec3& eye, double seconds, bool playing) {
    using namespace Sound;
    struct Channel {
        uint64_t seed = 0;
        Kind kind = Kind::Silent;
        std::future<std::vector<float>> samples;
    };
    static std::array<Channel, kMaxVoices> channels;
    static std::unordered_map<uint64_t, int> phases;
    static uint64_t plays = 0;
    if (!playing || !animalSettings().sounds) {
        playback = {};
        phases.clear();
        for (auto& slot : channels) {
            slot.kind = Kind::Silent;
        }
        service.stopGenerated();
        return;
    }
    if (!std::isfinite(seconds) || seconds < 0) {
        return;
    }
    playback.voices = 0;
    for (unsigned i = 0; i < channels.size(); ++i) {
        auto& ch = channels[i];
        if (ch.samples.valid()) {
            if (ch.samples.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                continue;
            }
            auto pcm = ch.samples.get();
            if (ch.kind != Kind::Silent && service.playGenerated(std::move(pcm), i)) {
                ++playback.started;
                ++playback.voices;
                if (ch.kind == Kind::WolfHowl) {
                    ++playback.howls;
                }
                if (ch.kind == Kind::StepGrass || ch.kind == Kind::StepSnow ||
                    ch.kind == Kind::StepStone) {
                    ++playback.steps;
                }
                continue;
            }
        }
        if (service.generatedBusy(i)) {
            ++playback.voices;
        } else {
            ch.kind = Kind::Silent;
        }
    }

    const auto& specs = soundCatalog();
    std::unordered_map<uint64_t, int> next;
    const auto& clock = LiveWorld::worldState().clock;
    std::vector<Emitter> emitters;

    const auto species = animalSpecies();
    for (const auto& p : animalPoses()) {
        if (p.species >= species.size()) {
            continue;
        }
        const auto& id = species[p.species].id;
        const auto seed = LiveWorld::hashKey(p.key);
        const float dist = (p.at - eye).length();
        const int phase = int((p.stride - std::floor(p.stride)) * 4);
        next[seed] = phase;
        const auto old = phases.find(seed);
        if (p.speed_mps > 0.05f && old != phases.end() && old->second != phase && dist < 16.0f) {
            const auto ground = footSurface(p.at);
            if (ground != FootSurface::Unknown) {
                const auto kind = ground == FootSurface::Snow ? Kind::StepSnow :
                    (ground == FootSurface::Rock ? Kind::StepStone : Kind::StepGrass);
                emitters.push_back({p.at, kind, 0.2f, 1.0f, seed});
            }
        }
        const auto it = specs.find(id);
        if (it != specs.end() &&
            shouldEmit(it->second, clock.seconds, seed, dist, p.speed_mps,
                       p.act == AnimalAct::Sleep)) {
            emitters.push_back({p.at, it->second.call, it->second.gain, 1.0f, seed});
        }
    }

    const auto birds = birdSpecies();
    for (const auto& p : birdPoses()) {
        if (p.species >= birds.size()) {
            continue;
        }
        const float dist = (p.at - eye).length();
        const auto seed = LiveWorld::hashKey(p.key);
        const auto it = specs.find(birds[p.species].id);
        if (it != specs.end() &&
            shouldEmit(it->second, clock.seconds, seed, dist, p.speed_mps, false)) {
            emitters.push_back({p.at, it->second.call, it->second.gain, 1.0f, seed});
        }
    }

    if (detail::running) {
        const auto& list = detail::running->species;
        for (const auto& p : drawFrame().poses) {
            if (p.species >= list.size()) {
                continue;
            }
            const auto it = specs.find(list[p.species].id);
            if (it == specs.end()) {
                continue;
            }
            const float dist = (p.at - eye).length();
            const auto seed = LiveWorld::hashKey(p.key);
            if (shouldEmit(it->second, clock.seconds, seed, dist, 1.0f, false)) {
                const float gain = it->second.scaleGain ? (it->second.gain * p.scale)
                                                        : it->second.gain;
                emitters.push_back({p.at, it->second.call, gain, 1.0f, seed});
            }
        }
    }

    phases.swap(next);
    for (const auto& voice : selectVoices(emitters, eye)) {
        Channel* free = nullptr;
        bool duplicate = false;
        for (auto& slot : channels) {
            if (slot.kind == voice.kind && slot.seed == voice.seed) {
                duplicate = true;
            }
            if (!slot.samples.valid() && slot.kind == Kind::Silent) {
                free = &slot;
            }
        }
        if (!free || duplicate) {
            continue;
        }
        free->kind = voice.kind;
        free->seed = voice.seed;
        const uint64_t roll = LiveWorld::mix(voice.seed ^ (++plays << 20));
        free->samples = std::async(std::launch::async, [voice, roll, eye] {
            const auto& clips = clipsOf(voice.kind);
            if (clips.empty()) {
                return std::vector<float>{};
            }
            const float pitch =
                voice.pitch * (0.95f + 0.1f * float((roll >> 32) & 0xffff) / 65535.0f);
            return renderClip(*clips[roll % clips.size()], voice.kind, voice.gain, pitch,
                              (voice.at - eye).length());
        });
    }
}

} // namespace Fauna
