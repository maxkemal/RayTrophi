#pragma once

#include "Game/GameEvents.h"
#include "Vec3.h"
#include "json.hpp"

#include <string>
#include <vector>

namespace Game {

struct NpcAgentComponent;

struct NpcTacticalDecision {
    bool active = false;
    bool override_move = false;
    bool face_target = false;
    bool hold_position = false;
    Vec3 desired_move_dir{0.0f, 0.0f, 0.0f};
    float speed_scale = 1.0f;
    std::string pose_override;
};

struct NpcTacticsSnapshot {
    std::string mode = "normal"; // normal, hit, melee, backpedal, strafe, crouch
    bool under_fire = false;
    bool crouching = false;
    bool hit_reacting = false;
    int strafe_dir = 1;
    double melee_cooldown_s = 0.0;
};

// Called when any Game::Event arrives (GameRuntime / GameSession).
// Triggers hit-reaction & under-fire tactical state on `entity.damaged`.
void observeNpcTacticsEvent(const Event& event);

// Evaluates close-quarters melee, backpedal, strafe, crouch, and hit-reaction
// for a single NPC tick. May emit `npc.melee` and apply melee damage.
NpcTacticalDecision evaluateNpcTactics(const std::string& entity_id,
                                       const NpcAgentComponent& npc,
                                       const Vec3& npc_pos,
                                       bool has_target,
                                       bool sees_target,
                                       const Vec3& target_pos,
                                       float target_dist,
                                       double current_time_s,
                                       std::vector<Event>& emitted);

// Records whether the NPC actually translated this tick (used by tickNpcAnimations
// so stationary NPCs never loop Walk/Run in place).
void recordNpcMoved(const std::string& entity_id,
                    bool moved,
                    const std::string& pose_override);

bool npcMovedLastTick(const std::string& entity_id);
std::string npcTacticalPoseOverride(const std::string& entity_id, double current_time_s);
nlohmann::json npcTacticsStatusJson(const std::string& entity_id, double current_time_s);

void resetNpcTactics();

} // namespace Game
