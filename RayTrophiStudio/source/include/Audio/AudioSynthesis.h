#pragma once
#include "Audio/AudioPcm.h"

namespace audio {
nlohmann::json synthesisPresets();
// Deterministic mono PCM. The caller prepares and retains it outside playback.
AudioPcm renderSyntheticAudio(const nlohmann::json& params);
// Bounded, deterministic offline synthesis. Never runs in the device callback.
nlohmann::json generateSyntheticAudio(const nlohmann::json& params);
}
