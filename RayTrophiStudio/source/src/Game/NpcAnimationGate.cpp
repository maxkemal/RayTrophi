#include "NpcAnimationGate.h"
#include "Game/GameNpc.h"
#include "Game/GameComponents.h"
#include "Game/GameNpcLocomotion.h"
#include "Core/PlayerCharacterController.h"
#include "Animation/PhysicalAnimation.h"
#include "scene_data.h"
#include "Camera.h"
#include <cmath>
#include <unordered_map>
#include <utility>

namespace Game {
namespace {
struct State {
    uint64_t frame = 0;
    bool skip = false;
    float elapsed = 0;
};
std::unordered_map<std::string, State> poses;
uint64_t frame = 0;
}
void beginNpcAnimationFrame() {
    ++frame;
    std::erase_if(poses, [](const auto& row) { return row.second.frame + 1 < frame; });
}
void clearNpcAnimationGate() { poses.clear(); }
void scheduleNpcPose(const SceneData& scene, const NpcAgentComponent& npc, const Vec3& feet,
                     const NpcTierDecision& tier) {
    if (npc.character.empty()) return;
    const auto& player = AppRuntime::characterController().config();
    if ((player.enabled && player.character == npc.character) || !npc.physical_animation.empty())
        return;
    bool outside = false;
    if (scene.camera) {
        const auto& c = *scene.camera;
        const Vec3 delta = feet - c.lookfrom;
        // Enlarge the view on every side to cover limbs near the screen edge.
        constexpr float margin = 3.0f;
        const float depth = -delta.dot(c.w);
        outside = depth < -margin;
        if (c.orthographic && c.ortho_height > 0 && c.aspect_ratio > 0) {
            const float half = c.ortho_height * 0.5f;
            outside |= std::abs(delta.dot(c.u)) > half * c.aspect_ratio + margin ||
                       std::abs(delta.dot(c.v)) > half + margin;
        } else if (!c.orthographic && c.focus_dist > 0 &&
                   c.horizontal.length() > 0 && c.vertical.length() > 0) {
            const float scale = (depth + margin) / (2 * c.focus_dist);
            outside |= std::abs(delta.dot(c.u)) > scale * c.horizontal.length() + margin ||
                       std::abs(delta.dot(c.v)) > scale * c.vertical.length() + margin;
        }
    }
    auto& state = poses[npc.character];
    const bool skip = !tier.just_woke && (tier.tier == NpcSimTier::Sleep || outside);
    state.skip = state.frame == frame ? state.skip && skip : skip;
    state.frame = frame;
}
bool deferNpcPose(const std::string& name, float dt, float& elapsed) {
    elapsed = dt;
    const auto it = poses.find(name);
    if (it == poses.end()) return false;
    auto& state = it->second;
    if (dt < 0 || PhysicalAnimation::holdsMovement(name)) {
        state.elapsed = 0;
        return false;
    }
    if (state.frame == frame && state.skip) {
        state.elapsed += dt;
        return true;
    }
    elapsed += std::exchange(state.elapsed, 0.f);
    return false;
}
}
