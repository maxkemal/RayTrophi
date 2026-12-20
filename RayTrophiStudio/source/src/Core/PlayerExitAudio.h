#pragma once

#include "Audio/AudioService.h"
#include "globals.h"

namespace AppRuntime {

// The loader can replace scene audio. Only call from the main thread after
// it owns the scene again. Muting the output also covers already mixed loops.
inline void silencePlayerExit(audio::AudioService* service) noexcept {
    if (!service) {
        return;
    }
    try {
        service->invoke("preview_mute", {{"muted", true}});
    } catch (...) {
        SCENE_LOG_WARN("[PlayerShutdown] Audio mute failed");
    }
    try {
        service->invoke("stop_all", nlohmann::json::object());
    } catch (...) {
        SCENE_LOG_WARN("[PlayerShutdown] Audio stop failed");
    }
}

} // namespace AppRuntime
