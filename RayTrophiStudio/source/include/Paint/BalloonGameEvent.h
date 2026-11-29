#pragma once

#include "Game/GameSession.h"
#include "Audio/AudioService.h"
#include "Vec3.h"

namespace Paint {

inline Game::Event balloonPopEvent(const nlohmann::json& config, size_t first_index,
                                   const Vec3& first_position, int count, double time) {
    Game::Event event;
    event.type = "balloon.pop";
    event.value = static_cast<float>(count);
    event.time_s = time;
    if (count == 1) {
        const auto visuals = config.find("visual_nodes");
        event.target = visuals != config.end() && first_index < visuals->size()
            ? (*visuals)[first_index].get<std::string>() : std::to_string(first_index);
    }
    event.position[0] = first_position.x;
    event.position[1] = first_position.y;
    event.position[2] = first_position.z;
    return event;
}

inline bool replacesLegacyPopAudio(const audio::AudioService* service, const Game::Event& event) {
    return service && Game::session().hasMatchingCue(event, service,
        [](const void* audio_service, std::string_view id) {
            return static_cast<const audio::AudioService*>(audio_service)->hasPreparedCue(id);
        });
}

} // namespace Paint
