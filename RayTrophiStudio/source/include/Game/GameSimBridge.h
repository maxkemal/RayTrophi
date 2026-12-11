#pragma once

#include "Game/GameEvents.h"
#include "Vec3.h"
#include "json.hpp"

#include <string>
#include <vector>

struct SceneData;

namespace Game {

// Thresholds of the sampled probes. Each pair is a hysteresis band: the state
// turns ON at `*_on` and back OFF only below `*_off`, so a value hovering on
// the edge cannot spam enter/exit events.
struct SimBridgeConfig {
    float feet_probe_radius_m = 0.30f;   // liquid probe at the feet (+0.15 m up)
    float body_probe_radius_m = 0.50f;   // heat probe at the body centre
    float body_probe_height_m = 0.90f;
    float liquid_on = 0.30f;             // occupied share of the feet sphere
    float liquid_off = 0.10f;
    float flame_on = 0.15f;              // gas flame field (0..1+)
    float flame_off = 0.05f;
    float heat_on_k = 450.0f;            // gas / surface temperature, Kelvin
    float heat_off_k = 400.0f;
    float melt_on = 0.25f;               // melted share of a meltable object's surface
    float melt_off = 0.10f;
};

class SimBridge {
public:
    void reset();
    void tick(SceneData &scene, double dt, double current_time_s, const Vec3 *player_feet,
              std::vector<Event> &emitted);

    // at_point (world) applies the impulse there (adds spin); null = through the centre of
    // mass. require_body false: an entity without a dynamic body is skipped, not an error
    // (a shot hits walls and props alike; only bodies react).
    static bool applyPhysicsImpulse(SceneData &scene, const std::string &entity,
                                    const Vec3 &impulse, std::string &error,
                                    const Vec3 *at_point = nullptr, bool require_body = true);
    static bool setLightParams(SceneData &scene, const nlohmann::json &action, std::string &error);

    SimBridgeConfig &config() { return config_; }
    // Last published probe values (what `sim.probe` returns under "bridge").
    const nlohmann::json &lastProbeJson() const { return last_probe_; }

private:

    SimBridgeConfig config_;
    double surface_poll_accum_s_ = 0.0;
    double hazard_poll_accum_s_ = 0.0;
    double melt_poll_accum_s_ = 0.0;
    bool player_in_fluid_ = false;
    bool player_in_fire_ = false;
    std::vector<std::string> melted_objects_;   // objects past `melt_on`, not yet back under `melt_off`
    nlohmann::json last_probe_ = nlohmann::json::object();
};

SimBridge &simBridge();

} // namespace Game
