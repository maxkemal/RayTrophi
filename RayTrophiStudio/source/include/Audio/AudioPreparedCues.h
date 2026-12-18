#pragma once

#include "Audio/AudioMixerRuntime.h"
#include "Audio/AudioSynthesis.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace audio {

struct PreparedCueBuffer {
    std::shared_ptr<const AudioPcm> pcm;
    ma_audio_buffer_ref buffer{};
    bool initialized = false;

    ~PreparedCueBuffer() {
        if (initialized) {
            ma_audio_buffer_ref_uninit(&buffer);
        }
    }
};

class PreparedAudioCues {
    using Json = nlohmann::json;

    struct Cue {
        std::vector<std::shared_ptr<const AudioPcm>> variants;
        std::size_t bytes = 0;
        std::size_t next = 0;
        int lastVariant = -1;
        std::uint64_t played = 0;
        std::uint64_t dropped = 0;
        float minDistance = 1.f;
        float maxDistance = 40.f;
        float rolloff = 1.f;
    };

    std::map<std::string, Cue, std::less<>> cues_;
    std::size_t bytes_ = 0;
    std::uint64_t missing_ = 0;

public:
    bool contains(std::string_view id) const noexcept {
        return cues_.find(id) != cues_.end();
    }

    // Registers a single synthetic cue if it does not already exist, without touching
    // any authored cues (used for built-in UI/HUD electronic blips).
    void ensureCue(const std::string& id, const Json& recipe_params) {
        if (id.empty() || id.size() > 64 || cues_.find(id) != cues_.end() ||
            cues_.size() >= 32) {
            return;
        }
        Cue cue;
        cue.variants.reserve(3);
        for (unsigned v = 0; v < 3; ++v) {
            Json recipe = recipe_params;
            recipe["seed"] = recipe_params.value("seed", 101u) + v * 37u;
            auto pcm = std::make_shared<AudioPcm>(renderSyntheticAudio(recipe));
            if (pcm->channels != 1 || pcm->sample_rate != 48000 || pcm->frames() == 0 ||
                pcm->frames() > 48000) {
                return;
            }
            const auto bytes = pcm->samples.size() * sizeof(float);
            if (bytes_ + bytes > 4 * 1024 * 1024) {
                return;
            }
            bytes_ += bytes;
            cue.bytes += bytes;
            cue.variants.push_back(std::move(pcm));
        }
        cues_.emplace(id, std::move(cue));
    }

    void prepare(const Json& descriptors) {
        if (!descriptors.is_array() || descriptors.size() > 32) {
            throw std::invalid_argument("cue_prepare expects at most 32 cues");
        }

        // Failed generation leaves the previously prepared scene intact.
        PreparedAudioCues candidate;
        for (const auto& descriptor : descriptors) {
            if (!descriptor.is_object() || !descriptor.contains("id") ||
                !descriptor.at("id").is_string() || !descriptor.contains("preset") ||
                !descriptor.at("preset").is_string()) {
                throw std::invalid_argument("Each cue needs a string id and preset");
            }
            const auto& id = descriptor.at("id").get_ref<const std::string&>();
            if (id.empty() || id.size() > 64 || candidate.contains(id)) {
                throw std::invalid_argument("Cue ids must be unique and contain 1..64 bytes");
            }
            const auto variants = descriptor.value("variants", Json(4));
            if (!variants.is_number_integer() || variants.get<double>() < 1 ||
                variants.get<double>() > 8) {
                throw std::invalid_argument("Cue variants must be an integer within 1..8");
            }
            const auto seed = descriptor.value("seed", Json(1));
            if (!seed.is_number_integer() || seed.get<double>() < 0 ||
                seed.get<double>() > UINT32_MAX) {
                throw std::invalid_argument("Cue seed must be an unsigned 32-bit integer");
            }
            if (descriptor.contains("duration_seconds")) {
                const auto& duration = descriptor.at("duration_seconds");
                if (!duration.is_number() || !std::isfinite(duration.get<double>()) ||
                    duration.get<double>() < .05 || duration.get<double>() > 1) {
                    throw std::invalid_argument("Cue duration must be within .05..1 seconds");
                }
            }

            Cue cue;
            if (descriptor.contains("min_distance")) {
                cue.minDistance = scalar(descriptor, "min_distance", .1f, 200.f, 1.f);
            }
            if (descriptor.contains("max_distance")) {
                cue.maxDistance = scalar(descriptor, "max_distance", 1.f, 500.f, 40.f);
            }
            if (cue.maxDistance < cue.minDistance) {
                cue.maxDistance = cue.minDistance;
            }
            if (descriptor.contains("rolloff")) {
                cue.rolloff = scalar(descriptor, "rolloff", 0.f, 10.f, 1.f);
            }
            Json recipe = descriptor;
            recipe.erase("id");
            recipe.erase("variants");
            recipe.erase("min_distance");
            recipe.erase("max_distance");
            recipe.erase("rolloff");
            cue.variants.reserve(variants.get<unsigned>());
            for (unsigned index = 0; index < variants.get<unsigned>(); ++index) {
                recipe["seed"] = seed.get<std::uint32_t>() + std::uint32_t{0x9e3779b9} * index;
                auto pcm = std::make_shared<AudioPcm>(renderSyntheticAudio(recipe));
                if (pcm->channels != 1 || pcm->sample_rate != 48000 || pcm->samples.empty() ||
                    pcm->frames() > 48000) {
                    throw std::invalid_argument("Prepared cues require short mono 48 kHz PCM");
                }
                const auto bytes = pcm->samples.size() * sizeof(float);
                if (candidate.bytes_ + bytes > 4 * 1024 * 1024) {
                    throw std::invalid_argument("Prepared cue PCM budget reached (4 MiB)");
                }
                candidate.bytes_ += bytes;
                cue.bytes += bytes;
                cue.variants.push_back(std::move(pcm));
            }
            candidate.cues_.emplace(id, std::move(cue));
        }
        *this = std::move(candidate);
    }

    Json status() const {
        Json cues = Json::array();
        std::uint64_t played = 0;
        std::uint64_t dropped = missing_;
        for (const auto& [id, cue] : cues_) {
            played += cue.played;
            dropped += cue.dropped;
            cues.push_back({{"id", id}, {"variants", cue.variants.size()}, {"bytes", cue.bytes},
                            {"played", cue.played}, {"dropped", cue.dropped},
                            {"last_variant", cue.lastVariant},
                            {"min_distance", cue.minDistance},
                            {"max_distance", cue.maxDistance},
                            {"rolloff", cue.rolloff}});
        }
        return {{"ready", !cues_.empty()}, {"cues", std::move(cues)}, {"bytes", bytes_},
                {"played", played}, {"dropped", dropped}};
    }

    template<typename State>
    void prewarmDevice(State& state) const {
        if (cues_.empty()) {
            return;
        }
        try {
            state.ensureDevice();
        } catch (const std::exception&) {
            // A muted or unavailable device must not prevent the scene loading.
            // The prepared PCM remains usable if an output becomes available.
        }
    }

    template<typename State>
    Json play(State& state, const Json& params, const Json& position) {
        if (!params.contains("id") || !params.contains("position")) {
            throw std::invalid_argument("cue_play needs an id and a world position");
        }
        const auto& id = params.at("id").get_ref<const std::string&>();
        const auto found = cues_.find(id);
        if (found == cues_.end()) {
            ++missing_;
            return {{"played", false}, {"reason", "cue_not_prepared"}};
        }
        auto& cue = found->second;
        const auto drop = [&cue](const char* reason) -> Json {
            ++cue.dropped;
            return {{"played", false}, {"reason", reason}};
        };
        const float gain = scalar(params, "gain", 0, 4);
        const float pitch = scalar(params, "pitch", .25f, 4);
        const float minDistance =
            scalar(params, "min_distance", .1f, 200.f, cue.minDistance);
        const float maxDistance =
            (std::max)(minDistance, scalar(params, "max_distance", 1.f, 500.f, cue.maxDistance));
        const float rolloff =
            scalar(params, "rolloff", 0.f, 10.f, cue.rolloff);
        if (state.preview || state.designer.playing() || state.arrangement.playing()) {
            return drop("asset_preview_active");
        }
        const auto oneShots = std::count_if(state.thunderVoices.begin(), state.thunderVoices.end(),
            [](const auto& voice) { return voice.event.contains("source_id"); });
        if (oneShots >= 16 || state.sounds.size() + state.thunderVoices.size() +
            state.clips.voices() >= 32) {
            return drop("voice_budget (16 one-shots / 32 total)");
        }

        try {
            state.ensureDevice();
        } catch (const std::exception&) {
            return drop("audio_device_unavailable");
        }
        const auto next = cue.next;
        auto buffer = std::make_unique<PreparedCueBuffer>();
        buffer->pcm = cue.variants.at(next);
        if (ma_audio_buffer_ref_init(ma_format_f32, buffer->pcm->channels,
                buffer->pcm->samples.data(), buffer->pcm->frames(), &buffer->buffer) != MA_SUCCESS) {
            return drop("cue_buffer_initialization_failed");
        }
        buffer->initialized = true;
        buffer->buffer.sampleRate = buffer->pcm->sample_rate;

        auto sound = std::make_unique<ma_sound>();
        Json event = {{"key", "cue/" + id + "/" + std::to_string(++state.oneShotSerial)},
                      {"source_id", id}, {"cue_id", id}, {"variant", next},
                      {"position", position}, {"gain", gain}, {"pitch", pitch}};
        state.thunderVoices.reserve(32);
        if (ma_sound_init_from_data_source(&state.engine,
                reinterpret_cast<ma_data_source*>(&buffer->buffer), 0,
                state.mixer.group("Effects"), sound.get()) != MA_SUCCESS) {
            return drop("cue_voice_initialization_failed");
        }
        ma_sound_set_looping(sound.get(), false);
        ma_sound_set_volume(sound.get(), gain);
        ma_sound_set_pitch(sound.get(), pitch);
        ma_sound_set_spatialization_enabled(sound.get(), true);
        ma_sound_set_position(sound.get(), position[0], position[1], position[2]);
        ma_sound_set_min_distance(sound.get(), minDistance);
        ma_sound_set_max_distance(sound.get(), maxDistance);
        ma_sound_set_rolloff(sound.get(), rolloff);
        if (ma_sound_start(sound.get()) != MA_SUCCESS) {
            ma_sound_uninit(sound.get());
            return drop("cue_voice_start_failed");
        }
        state.thunderVoices.push_back({std::move(sound), std::move(event), 0, false, std::move(buffer)});
        cue.next = (next + 1) % cue.variants.size();
        cue.lastVariant = static_cast<int>(next);
        ++cue.played;
        return {{"played", true}, {"variant", next}};
    }

private:
    static float scalar(const Json& params, const char* field, float minimum, float maximum,
                        float fallback = 1.f) {
        const auto value = params.value(field, Json(static_cast<double>(fallback)));
        if (!value.is_number() || !std::isfinite(value.get<double>()) ||
            value.get<double>() < minimum || value.get<double>() > maximum) {
            throw std::invalid_argument(std::string("Invalid cue ") + field);
        }
        return value.get<float>();
    }
};

} // namespace audio
