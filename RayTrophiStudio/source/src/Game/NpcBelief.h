#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <string>

namespace Game {

// Game-agnostic belief layer between raw senses and the decision FSM.
// Transient runtime data only: it never enters NpcAgentComponent or an RTP.
struct NpcBeliefInput {
    const std::string* id = nullptr;
    Vec3 feet{0.0f, 0.0f, 0.0f};
    bool visible = false;
    Vec3 observed{0.0f, 0.0f, 0.0f};
    float sight_range = 0.0f;
    bool has_health = false;
    float hp_ratio = 1.0f;
    double now = 0.0;
};

// Call once per agent tick, before updateNpcDecision.
void updateNpcBelief(const NpcBeliefInput& in);

// Where a target that just left sight is most likely heading. False when the
// memory is not a moving vision contact or no walkable point was found.
bool npcBeliefPursuitPoint(const std::string& id, double now, Vec3& out);

// Heard or noticed something but not investigating (route-only patrol, fixed
// post): stop and face it for a short moment, then resume duty. Rate-limited.
bool npcBeliefGlanceYaw(const std::string& id, double now, float& yaw);

// Environmental anomaly (open door, corpse, broken object, ...). Raises the
// suspicion of nearby agents; "investigate" (default true) also emits a
// "clue" sound so the existing hearing and group-bid path sends someone.
bool emitNpcClueFromJson(const nlohmann::json& config,
                         double now,
                         nlohmann::json& output,
                         std::string& error);

nlohmann::json npcBeliefStatus(const std::string& id, double now);
void resetNpcBelief();

} // namespace Game
