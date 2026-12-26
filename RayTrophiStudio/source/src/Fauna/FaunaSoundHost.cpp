#include "FaunaSoundHost.h"
#include "AnimalHost.h"
#include "BirdSceneFeed.h"
#include "AnimalSceneFeed.h"
#include "FaunaHostState.h"
#include "Sound/FaunaSound.h"
#include "Audio/AudioService.h"
#include "LiveWorld/WorldState.h"
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <memory>
#include <string>
#include <unordered_map>

namespace Fauna {
namespace {
SoundPlayback playback;

using Clip = std::shared_ptr<const std::vector<float>>;

// Clips of a kind, read once on the worker that first needs them.
const std::vector<Clip>& clipsOf(Sound::Kind kind) {
    static std::mutex lock;
    static std::unordered_map<int, std::vector<Clip>> bank;
    std::lock_guard<std::mutex> guard(lock);
    const auto [slot, added] = bank.try_emplace(int(kind));
    if (!added) return slot->second;
    namespace fs = std::filesystem;
    fs::path root = "assets/audio/wildlife";
    std::error_code ec;
    if (!fs::is_directory(root, ec)) root = fs::path("RayTrophiStudio") / root;
    for (int n = 1; n <= 8; ++n) {
        std::ifstream file(root / (std::string(Sound::clipStem(kind)) + "_" + std::to_string(n) + ".wav"),
                           std::ios::binary);
        if (!file) break;
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
        auto pcm = Sound::readWav({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()});
        if (!pcm.empty()) slot->second.push_back(std::make_shared<const std::vector<float>>(std::move(pcm)));
    }
    return slot->second; // unordered_map keeps element addresses
}
}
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
        for (auto& slot : channels) slot.kind = Kind::Silent;
        service.stopGenerated();
        return;
    }
    if (!std::isfinite(seconds) || seconds < 0) return;
    playback.voices = 0;
    for (unsigned i = 0; i < channels.size(); ++i) {
        auto& ch = channels[i];
        if (ch.samples.valid()) {
            if (ch.samples.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                continue;
            auto pcm = ch.samples.get();
            if (ch.kind != Kind::Silent && service.playGenerated(std::move(pcm), i)) {
                ++playback.started;
                ++playback.voices;
                if (ch.kind == Kind::WolfHowl) ++playback.howls;
                if (ch.kind == Kind::StepGrass || ch.kind == Kind::StepSnow ||
                    ch.kind == Kind::StepStone) ++playback.steps;
                continue;
            }
        }
        if (service.generatedBusy(i)) ++playback.voices;
        else ch.kind = Kind::Silent;
    }
    std::unordered_map<uint64_t, int> next;
    const auto& clock = LiveWorld::worldState().clock;
    std::vector<Emitter> emitters;
    const auto species = animalSpecies();
    for (const auto& p : animalPoses()) {
        if (p.species >= species.size()) continue;
        const auto& id = species[p.species].id;
        const auto seed = LiveWorld::hashKey(p.key);
        const int phase = int((p.stride - std::floor(p.stride)) * 4);
        next[seed] = phase;
        const auto old = phases.find(seed);
        if (p.speed_mps > 0.05f && old != phases.end() && old->second != phase &&
            (p.at - eye).length() < 16) {
            const auto ground = footSurface(p.at);
            if (ground != FootSurface::Unknown) {
                const auto kind = ground == FootSurface::Snow ? Kind::StepSnow :
                    (ground == FootSurface::Rock ? Kind::StepStone : Kind::StepGrass);
                emitters.push_back({p.at, kind, 0.2f, 1, seed});
            }
        }
        if (id == "animal.wolf" && p.act != AnimalAct::Sleep &&
            std::fmod(clock.seconds + double(seed % 41), 41.0) < 1.0)
            emitters.push_back({p.at, Kind::WolfHowl, 0.55f, 1, seed});
        if (id == "animal.hare" && p.speed_mps > 0.2f)
            emitters.push_back({p.at, Kind::HareRustle, 0.25f, 1, seed});
        if (id == "animal.red_deer" && p.act != AnimalAct::Sleep &&
            std::fmod(clock.seconds + double(seed % 23), 23.0) < 1.0)
            emitters.push_back({p.at, Kind::DeerBellow, 0.65f, 1, seed});
    }
    const auto birds = birdSpecies();
    for (const auto& p : birdPoses()) {
        if (p.species >= birds.size() || (p.at - eye).length() > 60) continue;
        const auto seed = LiveWorld::hashKey(p.key);
        const auto& id = birds[p.species].id;
        const int period = id == "bird.sparrow" ? 23 : 37;
        if (std::fmod(clock.seconds + double(seed % period), double(period)) >= 0.5) continue;
        Kind kind = Kind::Silent;
        if (id == "bird.sparrow") kind = Kind::SparrowChirp;
        if (id == "bird.crow") kind = Kind::CrowCaw;
        if (id == "bird.hawk") kind = Kind::HawkCry;
        if (id == "bird.owl") kind = Kind::OwlHoot;
        if (kind != Kind::Silent) emitters.push_back({p.at, kind, 0.3f, 1, seed});
    }
    if (detail::running) {
        for (const auto& p : drawFrame().poses) {
            const auto& list = detail::running->species;
            if (p.species < list.size() && list[p.species].id == "insect.bee" &&
                (p.at - eye).length() < 4)
                emitters.push_back({p.at, Kind::BeeBuzz, 0.1f, 1, LiveWorld::hashKey(p.key)});
            if (p.species < list.size() && list[p.species].id == "insect.gnat_swarm" &&
                (p.at - eye).length() < 6)
                emitters.push_back({p.at, Kind::GnatBuzz, 0.12f * p.scale, 1, LiveWorld::hashKey(p.key)});
            if (p.species < list.size() && list[p.species].id == "insect.grasshopper" &&
                (p.at - eye).length() < 15) {
                const auto seed = LiveWorld::hashKey(p.key);
                if (std::fmod(clock.seconds + double(seed % 13), 13.0) < 0.5)
                    emitters.push_back({p.at, Kind::Cricket, 0.12f, 1, seed});
            }
        }
    }
    phases.swap(next);
    for (const auto& voice : selectVoices(emitters, eye)) {
        Channel* free = nullptr;
        bool duplicate = false;
        for (auto& slot : channels) {
            if (slot.kind == voice.kind && slot.seed == voice.seed) duplicate = true;
            if (!slot.samples.valid() && slot.kind == Kind::Silent) free = &slot;
        }
        if (!free || duplicate) continue;
        free->kind = voice.kind;
        free->seed = voice.seed;
        // Rendered off the simulation thread. The audio device owns the clip until its real end,
        // independent of clock rate. A caller never repeats itself exactly.
        const uint64_t roll = LiveWorld::mix(voice.seed ^ (++plays << 20));
        free->samples = std::async(std::launch::async, [voice, roll, eye] {
            const auto& clips = clipsOf(voice.kind);
            if (clips.empty()) return std::vector<float>{};
            const float pitch = voice.pitch * (0.95f + 0.1f * float((roll >> 32) & 0xffff) / 65535.0f);
            return renderClip(*clips[roll % clips.size()], voice.kind, voice.gain, pitch,
                              (voice.at - eye).length());
        });
    }
}
}
