#pragma once

#include "Vec3.h"
#include "json.hpp"
#include <string>
#include <vector>

struct SceneData;
class Matrix4x4;

namespace Game {
struct Event;
}

namespace PhysicalAnimation {

// Main-thread entry points shared by the Player, Studio and automation.
bool command(SceneData& scene, const std::string& operation, const nlohmann::json& params,
             nlohmann::json& output, std::string& error);
void observe(const Game::Event& event);
// Classifies a world-space hit point on a skinned target entity into a general anatomical
// region ("head", "arm", "leg", "torso") using the live skeleton pose. Returns "" if unavailable.
std::string classifyHitRegion(const SceneData& scene,
                              const std::string& target_entity,
                              const Vec3& world_point,
                              std::string* out_bone = nullptr);
bool holdsMovement(const std::string& character);
void setDefeated(const std::string& character, bool defeated);
float graphTime(const std::string& character, float timelineSeconds, float dt);
void blocked(const std::string& character, float dx, float dz, float dt);
bool applySecondary(SceneData& scene, size_t index, float dt, std::vector<Matrix4x4>& palette);
// Authored timeline owns the sampled pose; its controller may be paused.
// Apply presentation layers once, before skinning, using the authored frame clock.
bool applyAuthoringSecondary(SceneData&,size_t index,std::vector<Matrix4x4>& palette,
                             const std::string& clip,float fps,double durationSeconds,
                             bool timelinePlaying,bool editing);
void suspendAuthoringSecondary(const std::string& character);

bool apply(SceneData& scene, size_t modelIndex, float dt, std::vector<Matrix4x4>& palette);
void clear();
void release(const std::string& character); // Physics and secondary; face settings stay.
// Face layer: active while enabled, or until a disabled face is restored once.
bool faceActive(const std::string& character);
bool anyFaceActive();
bool faceNeedsEvaluation(int frame); // New setting, new timeline frame or pending restore.
void applyFace(SceneData& scene, size_t index, float dt, std::vector<Matrix4x4>& palette);
bool facePoseChanged(const SceneData& scene, size_t index, const std::vector<Matrix4x4>& palette,bool includeSecondary=true);

} // namespace PhysicalAnimation
