#pragma once

#include "Game/GameNpc.h"

namespace Game {

// Transient decisions never enter the authored component or an RTP save.
void updateNpcDecision(const std::string& id, const std::vector<std::string>& tags,
                       NpcAgentComponent& npc, const Vec3& feet, float yaw,
                       bool visible, const Vec3& observed, bool heard, double now);
bool npcScanHeading(const std::string& id, double now, float& yaw);
bool isNpcInternalGoal(const std::string& id);
void cancelNpcDecision(const std::string& id);
void resetNpcDecisions();
nlohmann::json npcDecisionStatus(const std::string& id, double now);

} // namespace Game
