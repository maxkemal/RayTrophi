#pragma once
#include <string>
struct SceneData;
class Vec3;
namespace Game {
struct NpcAgentComponent;
struct NpcTierDecision;
void beginNpcAnimationFrame();
void clearNpcAnimationGate();
void scheduleNpcPose(const SceneData&, const NpcAgentComponent&, const Vec3&, const NpcTierDecision&);
bool deferNpcPose(const std::string&, float dt, float& elapsed);
}
