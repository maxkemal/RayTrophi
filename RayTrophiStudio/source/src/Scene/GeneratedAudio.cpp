#include "GeneratedAudio.h"
#include "../../../external/miniaudio/miniaudio.h"
#include <algorithm>
namespace audio {
struct GeneratedAudio::Voice {
    std::vector<float> pcm;
    ma_audio_buffer_ref buffer{};
    ma_sound sound{};
    bool ready = false;
    ~Voice() {
        if (ready) ma_sound_uninit(&sound);
        ma_audio_buffer_ref_uninit(&buffer);
    }
};
GeneratedAudio::GeneratedAudio() = default;
GeneratedAudio::~GeneratedAudio() = default;
bool GeneratedAudio::busy(unsigned slot) const {
    if (slot >= voices.size()) return true;
    const auto& voice = voices[slot];
    return voice && !ma_sound_at_end(&voice->sound);
}
void GeneratedAudio::stop() {
    for (auto& voice : voices) voice.reset();
}
bool GeneratedAudio::play(ma_engine& engine, ma_sound* group, std::vector<float> samples,
                          unsigned slot) {
    if (samples.empty() || busy(slot)) return false;
    auto v = std::make_unique<Voice>();
    v->pcm = std::move(samples);
    const size_t fade = (std::min)(size_t(480), v->pcm.size() / 2);
    for (size_t i = 0; i < fade; ++i) {
        v->pcm[i] *= float(i) / fade;
        v->pcm[v->pcm.size() - 1 - i] *= float(i) / fade;
    }
    if (ma_audio_buffer_ref_init(ma_format_f32, 1, v->pcm.data(), v->pcm.size(),
                                 &v->buffer) != MA_SUCCESS) return false;
    v->buffer.sampleRate = 48000;
    if (ma_sound_init_from_data_source(&engine, reinterpret_cast<ma_data_source*>(&v->buffer),
            MA_SOUND_FLAG_NO_SPATIALIZATION, group, &v->sound) != MA_SUCCESS) return false;
    v->ready = true;
    if (ma_sound_start(&v->sound) != MA_SUCCESS) return false;
    voices[slot] = std::move(v);
    return true;
}
}
