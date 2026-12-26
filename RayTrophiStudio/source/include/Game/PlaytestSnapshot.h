#pragma once
// Studio Playtest scene snapshot: Stop returns the authored scene to the state it had
// when Play was pressed (Unity behaviour). Rules, components, physics and the player
// controller mutate the user's authored scene during a session; without this the
// in-game state would be saved into the project.
//
// What is captured is everything the game runtime and its rule actions can change:
//   - per flat mesh (by nodeName): transform->current + visible
//   - lights: intensity / color / visible / cast_shadows (light.set)
//   - force fields (sim.set_force_field), world climate (weather.set_climate)
//   - rigid constraint definitions (physics.set_constraint_motor)
//   - blackboard, component registry and rules-v2 runtime state (value copies)
// Restore writes the fields directly: nothing goes through SceneHistory.

#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameRulesV2.h"
#include "LiveWorld/WorldState.h"
#include "Matrix4x4.h"
#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct SceneData;

namespace Game {

class PlaytestSnapshot {
public:
    // Replaces any previous snapshot. Call right before the session becomes active
    // (or when a checkpoint is reached, passing the checkpoint pose).
    void capture(SceneData &scene, const Vec3 *override_player_pos = nullptr,
                 float override_player_yaw_rad = 0.0f, bool has_override_yaw = false);
    // Writes the captured state back. Objects that no longer exist are skipped and
    // counted; objects that did not exist at capture time are never touched, except the ones
    // LiveWorld spawned after it: those are removed.
    // When keep_snapshot is true, the baseline snapshot remains active for repeated restarts.
    void restore(SceneData &scene, bool keep_snapshot = false);
    bool active() const { return active_; }
    void clear();
    // Counts for the playtest status JSON (what was captured / last restored).
    nlohmann::json status() const;

private:
    struct ObjectState {
        Matrix4x4 transform;
        bool has_transform = false;
        bool visible = true;
        bool seen = false; // restore bookkeeping
    };
    struct LightState {
        std::string name;
        float intensity = 0.0f;
        Vec3 color{0.0f};
        Vec3 position{0.0f};
        bool visible = true;
        bool cast_shadows = true;
    };

    bool active_ = false;
    LiveWorld::WorldState world_;  // clock and ledger at Play
    std::uint64_t spawn_mark_ = 0; // objects made while running, since here, go away on restore
    std::unordered_map<std::string, ObjectState> objects_;
    std::vector<LightState> lights_;

    // Force fields and climate are stored as rtapi value structs (defined in RtApi.h);
    // they are kept in the .cpp-private Impl to avoid including RtApi.h here.
    struct Impl;
    std::shared_ptr<Impl> impl_;

    // Game runtime state (value copies, see capture()).
    Blackboard blackboard_;
    EntityComponentRegistry components_;
    RulesV2 rules_;
    nlohmann::json authored_variables_;
    nlohmann::json authored_components_;
    nlohmann::json authored_rules_;

    // Last restore report.
    struct Report {
        std::size_t objects_restored = 0;
        std::size_t objects_missing = 0;
        std::size_t spawned_removed = 0;
        std::size_t lights_restored = 0;
        std::size_t force_fields_restored = 0;
        std::size_t constraints_restored = 0;
        bool climate_restored = false;
        bool game_state_restored = false;
        bool game_state_skipped_authored_edit = false;
    } report_;
    std::size_t captured_force_fields_ = 0;
    std::size_t captured_constraints_ = 0;
    std::size_t last_object_count_ = 0;
    std::size_t last_light_count_ = 0;
    bool has_player_pose_ = false;
    Vec3 player_pos_{0.0f};
    bool has_player_yaw_ = false;
    float player_yaw_rad_ = 0.0f;
};

PlaytestSnapshot &playtestSnapshot();
PlaytestSnapshot &checkpointSnapshot();

} // namespace Game
