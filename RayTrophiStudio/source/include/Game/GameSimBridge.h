#pragma once

#include "Game/GameEvents.h"
#include "Vec3.h"
#include "json.hpp"

#include <string>
#include <vector>

struct SceneData;

namespace Game {

class SimBridge {
public:
    void reset();
    void tick(SceneData &scene, double dt, double current_time_s, const Vec3 *player_feet,
              std::vector<Event> &emitted);

    static bool applyPhysicsImpulse(SceneData &scene, const std::string &entity,
                                    const Vec3 &impulse, std::string &error);
    static bool setLightParams(SceneData &scene, const nlohmann::json &action, std::string &error);

private:
    double surface_poll_accum_s_ = 0.0;
    double hazard_poll_accum_s_ = 0.0;
    bool player_in_fluid_ = false;
    bool player_in_fire_ = false;
};

SimBridge &simBridge();

} // namespace Game
