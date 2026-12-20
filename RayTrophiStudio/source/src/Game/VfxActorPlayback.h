#pragma once

#include "Game/TransientVfx.h"

namespace Game::TransientVfx {
struct ActorSample {
    Instance draw;
    std::array<float, 3> rotation{};
};

bool installActors(const nlohmann::json& resolved, std::string& error);
std::vector<ActorSample> sampleActors(nlohmann::json* samples = nullptr);
nlohmann::json actorPlayback();
bool controlActor(const std::string& operation, const nlohmann::json& config,
                  std::string& error);
void actorClock(bool simulation);
void previewActorTransform(const std::string& id, const nlohmann::json& transform);
} // namespace Game::TransientVfx
