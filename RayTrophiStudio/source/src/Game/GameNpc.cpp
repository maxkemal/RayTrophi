#include "Game/GameNpc.h"
#include "NpcAnimationGate.h"
#include "Core/PlayerCharacterController.h"
#include "GameNpcDecision.h"
#include "NpcCrowd.h"
#include "NpcBlast.h"
#include "NpcBelief.h"
#include "NpcMotion.h"
#include "NpcInjury.h"
#include "NpcDutyTeam.h"
#include "NpcSafety.h"
#include "NpcVisibility.h"
#include "Animation/BoneAttachment.h"
#include "Animation/PhysicalAnimation.h"

#include "Api/RtApiAnimation.h"
#include "Game/GameCombat.h"
#include "Game/GameComponents.h"
#include "Game/GameNavigation.h"
#include "Game/GameNpcLocomotion.h"
#include "Game/GameNpcPerception.h"
#include "Game/GameNpcTactics.h"
#include "Game/GameRl.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "../LiveWorld/AnimalBodiesHost.h"
#include "../Fauna/FaunaAlerts.h"
#include "../Fauna/FaunaSceneFeed.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <unordered_set>

namespace Game {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr size_t kMaxNpcWaypoints = 64;
constexpr float kDefaultAnimBlendS = 0.2f;
constexpr float kDefaultFireHoldS = 0.3f;
size_t last_auto_bake_count = 0;
int auto_bake_wait_ticks = 0;
double retry_bake_at = 0;

// Runtime of the skeletal presentation, per agent. Kept out of the component so the
// authored JSON round-trips untouched; pruned every tick.
struct NpcAnimRuntime {
    NpcMotion motion;
    NpcInjury injury;
    NpcDeath death;
    float transition_progress = 0.f;
    double transition_advanced_at = 0;
    NpcSafety safety;
    std::string pose;        // resolved pose key ("aim", "patrol", ...)
    std::string clip;        // clip last requested
    std::string error;       // last playback failure ("" = none)
    std::string failed_clip; // a clip that failed is not retried until the choice changes
    double fire_time_s = -1e9;
    bool defending = false;
    bool low_pose = false;
    bool prone = false;
    bool permitProne = false;
};

std::map<std::string, NpcAnimRuntime, std::less<>>& npcAnimRuntime() {
    static std::map<std::string, NpcAnimRuntime, std::less<>> runtime;
    return runtime;
}

// Missing poses fall back along this chain, ending at "idle".
const std::vector<std::string>& poseFallback(const std::string& pose) {
    static const std::map<std::string, std::vector<std::string>> chains{
        {"hit", {"hit", "aim"}},
        {"melee", {"melee", "fire", "aim"}},
        {"fire", {"fire", "aim", "chase"}},
        {"backpedal", {"backpedal", "chase", "patrol"}},
        {"strafe", {"strafe", "chase", "patrol"}},
        {"crouch", {"crouch", "aim"}},
        {"crouch_fire", {"crouch_fire", "crouch", "aim"}},
        {"prone", {"prone", "crouch", "aim"}},
        {"prone_enter", {"prone_enter"}},
        {"prone_exit", {"prone_exit"}},
        {"prone_fire", {"prone_fire", "prone", "crouch", "aim"}},
        {"aim", {"aim", "chase"}},
        {"aim_walk", {"aim_walk", "chase", "patrol"}},
        {"chase", {"chase", "patrol"}},
        {"flee", {"flee", "patrol"}},
        {"move_to", {"move_to", "patrol"}},
        {"patrol", {"patrol"}},
        {"talk", {"talk"}},
        {"point", {"point", "talk"}},
        {"dead_prone", {"dead_prone", "prone"}},
        {"dead_crouch", {"dead_crouch", "crouch"}},
        {"dead_moving", {"dead_moving", "dead"}},
        {"dead", {"dead"}},
    };
    static const std::vector<std::string> none;
    const auto it = chains.find(pose);
    return it != chains.end() ? it->second : none;
}

void tickNpcAnimations(std::map<std::string, EntityRecord, std::less<>>& entities) {
    auto& runtime = npcAnimRuntime();
    std::set<std::string, std::less<>> seen;
    const double now = runtimeClockSeconds();
    for (auto& kv : entities) {
        const auto& rec = kv.second;
        const auto& npc = rec.npc_agent;
        if (!npc.enabled || npc.character.empty() || !npc.animations.is_object() ||
            npc.animations.empty()) {
            continue;
        }
        seen.insert(rec.entity_id);
        auto& rt = runtime[rec.entity_id];
        const bool shutdown = rec.health.enabled && rec.health.dead;
        rt.death.update(shutdown, npc, rt.pose, rt.low_pose, rt.prone,
                        shutdown && npcMovedLastTick(rec.entity_id));
        // Claim the authored pose once even when the character starts asleep.
        // Otherwise the import graph evaluates an arbitrary clip every frame.
        const bool bootstrap = !shutdown && rt.clip.empty() && rt.failed_clip.empty();
        if (!shutdown && !bootstrap && !shouldUpdateNpcAnimation(rec.entity_id, now)) {
            continue;
        }
        PhysicalAnimation::setDefeated(npc.character, shutdown);
        if (!shutdown && PhysicalAnimation::holdsMovement(npc.character)) {
            continue;
        }

        rtapi::AnimPlaybackInfo info;
        const bool known = rtapi::getAnimPlayback(npc.character, 0, info).ok;
        const bool completing = NpcMotion::transition(rt.pose);
        if (completing && !shutdown) {
            // Blend state reports the outgoing clip. Wait for the authored one-shot
            // itself to finish, including at reduced simulation update rates.
            const float progress = known && !info.blending && info.clip == rt.clip
                ? info.normalized_time : 0.f;
            if (progress > rt.transition_progress) {
                rt.transition_progress = progress;
                rt.transition_advanced_at = now;
            }
            // A malformed zero-duration clip must not lock locomotion forever.
            if (known && (info.blending || info.clip == rt.clip) && progress < 0.999f &&
                now - rt.transition_advanced_at < 1.0) {
                continue;
            }
            if (rt.pose == "prone_enter") {
                rt.motion.lowUntil = now + 0.45;
            } else {
                rt.motion.standUntil = now + 0.15;
            }
        }

        std::string phase;
        double last_fire = -1e9;
        const bool armed = npcWeaponPhase(rec.entity_id, phase, last_fire);
        float hold = kDefaultFireHoldS;
        if (const auto f = npc.animations.find("fire"); f != npc.animations.end()) {
            hold = f->value("hold_s", kDefaultFireHoldS);
        }
        const std::string tactical_pose = npcTacticalPoseOverride(rec.entity_id, now);
        const bool moving = npcMovedLastTick(rec.entity_id);
        const bool action = armed && now >= last_fire && now - last_fire < hold;
        // Finish the active transition before re-evaluating a change of stance.
        const bool canLieDown = rt.permitProne && npc.animations.contains("prone");
        const bool requested = !rt.injury.retreating && tactical_pose == "crouch" &&
            (npc.animations.contains("crouch") || canLieDown) &&
            !(rt.low_pose && rt.prone && !canLieDown);
        if (requested && !rt.low_pose && now >= rt.motion.standUntil) {
            rt.prone = canLieDown;
        }
        const bool wasLow = rt.low_pose;
        const bool low = rt.motion.updateStance(requested, wasLow, rt.prone, now);
        const std::string edge = low ? "prone_enter" : "prone_exit";
        rt.low_pose = low;
        std::string wanted = npc.state;
        if (rec.health.enabled && rec.health.dead) {
            wanted = rt.death.pose;
        } else if (wasLow != low && rt.prone && npc.animations.contains(edge) &&
                   npc.animations[edge].value("clip", std::string()) != rt.failed_clip) {
            wanted = edge;
        } else if (!low && (tactical_pose == "hit" || tactical_pose == "melee")) {
            wanted = tactical_pose;
        } else if (low && rt.prone && npc.animations.contains("prone")) {
            wanted = action ? "prone_fire" : "prone";
        } else if (low && npc.animations.contains("crouch")) {
            wanted = action ? "crouch_fire" : "crouch";
        } else if (now < npc.talk_until_s && !moving && npc.state != "chase" &&
                   npc.state != "flee") {
            wanted = npc.talk_pose;
        } else if (now < rt.motion.standUntil) {
            wanted = npc.animations.contains("aim") ? "aim" : "idle";
        } else if (moving && rt.injury.limping && npc.animations.contains("flee")) {
            wanted = "flee";
        } else if (moving && !tactical_pose.empty() && npc.animations.contains("aim_walk")) {
            wanted = tactical_pose;
        } else if (moving && npc.state == "chase" && npc.animations.contains("aim_walk")) {
            wanted = "aim_walk";
        } else if (action) {
            wanted = "fire";
        } else if (!tactical_pose.empty() && !rt.injury.retreating) {
            wanted = tactical_pose;
        } else if (armed && phase == "aiming") {
            wanted = "aim";
        } else if ((wanted == "chase" || wanted == "patrol" || wanted == "move_to" ||
                    wanted == "flee") &&
                   !moving) {
            wanted = (wanted == "chase") ? "aim" : "idle";
        }
        std::string pose;
        for (const auto& candidate : poseFallback(wanted)) {
            if (npc.animations.contains(candidate)) {
                pose = candidate;
                break;
            }
        }
        if (pose.empty() && !shutdown && wanted != "dead" && npc.animations.contains("idle")) {
            pose = "idle";
        }
        if (pose.empty()) {
            continue; // nothing authored for this pose: leave the current playback alone
        }
        const auto& entry = npc.animations[pose];
        const std::string clip = entry.value("clip", std::string());
        if (!completing && !NpcMotion::transition(pose) && pose != rt.pose &&
            !shutdown && pose != "dead" && pose != "hit" && pose != "melee" &&
            NpcMotion::stance(rt.pose) == NpcMotion::stance(pose) &&
            now < rt.motion.changedAt + rt.motion.lastBlend) {
            continue;
        }
        const float authored = entry.value("blend_s", kDefaultAnimBlendS);
        const float blend = bootstrap ? 0.f :
            (shutdown ? authored : NpcMotion::blend(rt.pose, pose, authored));

        const bool loop = !shutdown && !NpcMotion::transition(pose) &&
            entry.value("loop", pose != "point" && pose != "fire" && pose != "hit" && pose != "melee");
        // While a crossfade runs the controller still reports the OUTGOING clip; the
        // clip we asked for last owns the layer. Re-issuing play() here would reset the
        // blend every tick and the character would never leave the old clip.
        const bool owns =
            known && (info.blending ? rt.clip == clip : info.clip == clip);
        // A finished one-shot (dead) still owns the pose: replaying it would loop it.
        const bool playing = owns && (info.playing || info.paused || !loop);
        if (!playing) {
            if (rt.failed_clip == clip) {
                continue;
            }
            const rtapi::Result played = rtapi::playAnimClip(npc.character, clip, blend, 0);
            if (!played.ok) {
                rt.error = played.error;
                rt.failed_clip = clip;
                if (NpcMotion::transition(rt.pose)) {
                    rt.pose.clear();
                }
                continue;
            }
            (void)rtapi::setAnimLoop(npc.character, loop, 0);
            rt.error.clear();
            rt.failed_clip.clear();
            rt.fire_time_s = last_fire;
        } else if ((pose == "fire" || pose == "crouch_fire" || pose == "prone_fire") &&
                   last_fire != rt.fire_time_s) {
            // Automatic fire: every new shot restarts the recoil from its first frame.
            (void)rtapi::setAnimTime(npc.character, 0.0f, 0);
            if (!info.playing) {
                (void)rtapi::playAnimClip(npc.character, clip, 0.0f, 0);
                (void)rtapi::setAnimTime(npc.character, 0.0f, 0);
            }
            rt.fire_time_s = last_fire;
        }
        rt.death.freezeFallback(npc, owns);
        if (rt.pose != pose) {
            rt.transition_progress = 0.f;
            rt.transition_advanced_at = now;
            rt.motion.changedAt = now;
            rt.motion.lastBlend = blend;
        }
        const float rate = rt.motion.cadence(pose);
        if ((!playing || std::abs(rate - rt.motion.appliedRate) > 0.06f) &&
            rtapi::setAnimSpeed(npc.character, rate, 0).ok) {
            rt.motion.appliedRate = rate;
        }
        rt.pose = pose;
        rt.clip = clip;
    }
    for (auto it = runtime.begin(); it != runtime.end();) {
        it = seen.count(it->first) ? std::next(it) : runtime.erase(it);
    }
}

bool parseVec3Field(const nlohmann::json& j, Vec3& out) {
    if (!j.is_array() || j.size() != 3 || !j[0].is_number() || !j[1].is_number() ||
        !j[2].is_number()) {
        return false;
    }
    const float x = j[0].get<float>();
    const float y = j[1].get<float>();
    const float z = j[2].get<float>();
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return false;
    }
    out = Vec3(x, y, z);
    return true;
}

nlohmann::json vec3ToJson(const Vec3& v) {
    return nlohmann::json::array({v.x, v.y, v.z});
}

bool validNpcRole(const std::string& role) {
    return role == "idle" || role == "patrol" || role == "guard" ||
           role == "chase" || role == "flee" || role == "friend";
}

bool validNpcState(const std::string& state) {
    return state == "idle" || state == "patrol" || state == "chase" ||
           state == "flee" || state == "move_to";
}

void setWorldPositionAndYaw(Transform& transform,
                            const Vec3& local_foot,
                            const Vec3& world_pos,
                            float yaw_rad) {
    Matrix4x4 final_mat = transform.current * transform.base;
    const float sx = Vec3(final_mat.m[0][0], final_mat.m[1][0], final_mat.m[2][0]).length();
    const float sy = Vec3(final_mat.m[0][1], final_mat.m[1][1], final_mat.m[2][1]).length();
    const float sz = Vec3(final_mat.m[0][2], final_mat.m[1][2], final_mat.m[2][2]).length();
    const float safe_sx = sx > 1e-5f ? sx : 1.0f;
    const float safe_sy = sy > 1e-5f ? sy : 1.0f;
    const float safe_sz = sz > 1e-5f ? sz : 1.0f;

    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);

    Matrix4x4 rot_scale = Matrix4x4::identity();
    rot_scale.m[0][0] = c * safe_sx;
    rot_scale.m[2][0] = -s * safe_sx;
    rot_scale.m[1][1] = safe_sy;
    rot_scale.m[0][2] = s * safe_sz;
    rot_scale.m[2][2] = c * safe_sz;

    const Vec3 offset = rot_scale.transform_vector(local_foot);
    rot_scale.m[0][3] = world_pos.x - offset.x;
    rot_scale.m[1][3] = world_pos.y - offset.y;
    rot_scale.m[2][3] = world_pos.z - offset.z;
    transform.setCurrent(rot_scale * transform.base.inverse());
}

// A kinematic collider may be centred on an OBB rather than the agent's feet.
// Carry its existing offset through the same rigid step as the visible mesh.
void syncAgentCollider(SceneData& scene, const std::string& entity,
                       const Matrix4x4& before, const Matrix4x4& after) {
    auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (!world) {
        return;
    }
    for (const auto& body : scene.rigid_bodies) {
        if (!body.enabled || !body.created || body.source_name != entity ||
            body.kind != RayTrophiSim::BodyKind::Rigid ||
            body.motion_type != RayTrophiSim::RigidBodyMotionType::Kinematic) {
            continue;
        }
        const Matrix4x4 step = after * before.inverse();
        const Matrix4x4 pose = world->getBodyTransform(body.handle);
        world->setBodyTransform(body.handle, step * pose);
    }
}

// Collects the primary mesh for `entity_id` plus any sibling meshes belonging to
// the same entity name or imported skinned character (e.g. head + body, or multi-material splits).
std::vector<TriangleMesh*> collectNpcMeshes(SceneData& scene,
                                            const std::string& entity_id,
                                            const std::string& character_id) {
    std::vector<TriangleMesh*> meshes;
    std::unordered_set<const TriangleMesh*> seen;
    auto addMesh = [&](TriangleMesh* m) {
        if (m && m->transform && seen.insert(m).second) {
            meshes.push_back(m);
        }
    };

    addMesh(scene.getFlatNodeMesh(entity_id));

    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (mesh && mesh->nodeName == entity_id) {
            addMesh(mesh.get());
        }
    }

    if (!character_id.empty()) {
        const std::string prefix = character_id + "_";
        for (const auto& ctx : scene.importedModelContexts) {
            if (ctx.importName != character_id) {
                continue;
            }
            for (const auto& member : ctx.members) {
                auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
                if (mesh && mesh->hasSkinWeights()) {
                    addMesh(mesh.get());
                }
            }
            break;
        }
        for (const auto& obj : scene.world.objects) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
            if (mesh && mesh->hasSkinWeights() &&
                (mesh->nodeName == character_id ||
                 mesh->nodeName.rfind(prefix, 0) == 0)) {
                addMesh(mesh.get());
            }
        }
    }
    return meshes;
}

bool computeCombinedLocalBounds(const std::vector<TriangleMesh*>& meshes,
                                Vec3& out_lo,
                                Vec3& out_hi) {
    bool initialized = false;
    Vec3 lo(0.0f, 0.0f, 0.0f);
    Vec3 hi(0.0f, 0.0f, 0.0f);
    for (const TriangleMesh* mesh : meshes) {
        if (!mesh || !mesh->geometry) {
            continue;
        }
        const size_t n = mesh->geometry->get_positions_orig_count();
        const Vec3* pts = mesh->geometry->get_positions_orig();
        if (n == 0 || !pts) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if (!initialized) {
                lo = pts[i];
                hi = pts[i];
                initialized = true;
            } else {
                lo.x = (std::min)(lo.x, pts[i].x);
                lo.y = (std::min)(lo.y, pts[i].y);
                lo.z = (std::min)(lo.z, pts[i].z);
                hi.x = (std::max)(hi.x, pts[i].x);
                hi.y = (std::max)(hi.y, pts[i].y);
                hi.z = (std::max)(hi.z, pts[i].z);
            }
        }
    }
    if (!initialized) {
        return false;
    }
    out_lo = lo;
    out_hi = hi;
    return true;
}

Vec3 computeCombinedLocalFootCenter(const std::vector<TriangleMesh*>& meshes) {
    Vec3 lo, hi;
    if (!computeCombinedLocalBounds(meshes, lo, hi)) {
        return Vec3(0.0f, 0.0f, 0.0f);
    }
    return Vec3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
}

float computeCombinedFootprintRadius(const std::vector<TriangleMesh*>& meshes,
                                     const Matrix4x4& final_mat) {
    Vec3 lo, hi;
    if (!computeCombinedLocalBounds(meshes, lo, hi)) {
        return 0.0f;
    }
    const float sx = Vec3(final_mat.m[0][0], final_mat.m[1][0], final_mat.m[2][0]).length();
    const float sz = Vec3(final_mat.m[0][2], final_mat.m[1][2], final_mat.m[2][2]).length();
    return (std::min)((hi.x - lo.x) * 0.5f * sx, (hi.z - lo.z) * 0.5f * sz);
}

float computeCombinedMeshHeight(const std::vector<TriangleMesh*>& meshes,
                                const Matrix4x4& final_mat) {
    Vec3 lo, hi;
    if (!computeCombinedLocalBounds(meshes, lo, hi)) {
        return 0.0f;
    }
    const float sy = Vec3(final_mat.m[0][1], final_mat.m[1][1], final_mat.m[2][1]).length();
    return (hi.y - lo.y) * sy;
}

void applyNpcPose(SceneData& scene,
                  const std::string& entity_id,
                  const std::vector<TriangleMesh*>& meshes,
                  const Vec3& local_foot,
                  const Vec3& world_pos,
                  float yaw_rad) {
    if (meshes.empty() || !meshes[0] || !meshes[0]->transform) {
        return;
    }
    Transform* primary_tf = meshes[0]->transform.get();
    const Matrix4x4 before = primary_tf->getFinal();
    setWorldPositionAndYaw(*primary_tf, local_foot, world_pos, yaw_rad);
    const Matrix4x4 after = primary_tf->getFinal();

    if (meshes.size() > 1) {
        std::unordered_set<Transform*> updated;
        updated.insert(primary_tf);
        const bool primary_skinned = meshes[0]->hasSkinWeights();
        Matrix4x4 step = Matrix4x4::identity();
        bool step_ready = false;
        auto baseMatches = [](const Matrix4x4& a, const Matrix4x4& b) {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    if (std::abs(a.m[r][c] - b.m[r][c]) > 1e-5f) {
                        return false;
                    }
                }
            }
            return true;
        };
        for (size_t i = 1; i < meshes.size(); ++i) {
            Transform* tf = meshes[i] ? meshes[i]->transform.get() : nullptr;
            if (!tf || !updated.insert(tf).second) {
                continue;
            }
            // Skinned sibling meshes (e.g. Soldier_head + Soldier_body) share the same
            // skeleton palette and must stay bit-locked to the primary world transform;
            // multiplying incremental `after * before.inverse()` every frame accumulates
            // 32-bit float shear/stretch on small-scale (0.01) Mixamo rigs when turning.
            if (primary_skinned && meshes[i]->hasSkinWeights()) {
                if (baseMatches(tf->base, primary_tf->base)) {
                    tf->setCurrent(primary_tf->current);
                } else {
                    tf->setCurrent(after * tf->base.inverse());
                }
                continue;
            }
            if (!step_ready) {
                step = after * before.inverse();
                step_ready = true;
            }
            const Matrix4x4 sibling_after = step * tf->getFinal();
            tf->setCurrent(sibling_after * tf->base.inverse());
        }
    }

    syncAgentCollider(scene, entity_id, before, after);
    npcCrowd().commit(entity_id, world_pos);
}

float extractYawRad(const Matrix4x4& mat) {
    return std::atan2(mat.m[0][2], mat.m[2][2]);
}

float wrapAngle(float a) {
    while (a > kPi) {
        a -= 2.0f * kPi;
    }
    while (a < -kPi) {
        a += 2.0f * kPi;
    }
    return a;
}

// Movement collision: a vertical capsule swept through the Jolt world along the step.
// The capsule starts kAgentStepClearance above the feet so the floor and anything a
// step can clear are not obstacles (a probe 1.5 cm above the body bottom hit the floor
// under a robot whose wheels sit 2 cm deep and froze it), and its radius comes from the
// mesh rest pose, not the collider bounds (an authored Box reached 0.25 m below the
// floor; a turned body's world AABB inflates). The agent's own bodies are ignored, so
// the test also works where the agent has no kinematic body (Studio Playtest).
constexpr float kAgentStepClearance = 0.10f;
constexpr float kAgentSkin = 0.02f;

std::unordered_set<std::string> g_phys_configured;
std::unordered_set<std::string> g_death_clamped;

void ensureNpcPhysicalAnimation(SceneData& scene,
                                const std::string& entity_id,
                                const NpcAgentComponent& npc) {
    if (npc.character.empty() || !npc.physical_animation.is_object() ||
        npc.physical_animation.empty()) {
        return;
    }
    if (g_phys_configured.count(entity_id) != 0) {
        return;
    }
    nlohmann::json params = npc.physical_animation;
    params["character"] = npc.character;
    params["target"] = entity_id;
    nlohmann::json out;
    std::string err;
    if (PhysicalAnimation::command(scene, "configure", params, out, err)) {
        g_phys_configured.insert(entity_id);
    }
}

bool moveAgent(SceneData& scene, const std::string& id, Vec3& pos, float x, float z,
               const std::string& character, float dt, float body_radius, float body_height) {
    Vec3 next = pos;
    if (!navigation().tryMoveAlongSurface(next, x, z)) {
        return false;
    }
    auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    const float capsule_height = body_height - kAgentStepClearance;
    if (!world || body_radius <= 1e-4f || capsule_height <= 1e-3f) {
        pos = next;
        return true;
    }
    const float radius = (std::min)(body_radius, 0.5f * capsule_height);
    std::unordered_set<std::string> self_names;
    self_names.insert(id);
    if (!character.empty()) {
        for (const auto& ctx : scene.importedModelContexts) {
            if (ctx.importName == character) {
                for (const auto& m : ctx.members) {
                    if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(m)) {
                        if (!mesh->nodeName.empty()) {
                            self_names.insert(mesh->nodeName);
                        }
                    }
                }
            }
        }
        const std::string prefix = character + "_";
        for (const auto& obj : scene.world.objects) {
            if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
                if (!mesh->nodeName.empty() && mesh->nodeName.rfind(prefix, 0) == 0) {
                    self_names.insert(mesh->nodeName);
                }
            }
        }
        for (const auto& att : BoneAttachment::list(character)) {
            if (!att.object_name.empty()) {
                self_names.insert(att.object_name);
            }
        }
    }
    std::vector<RayTrophiSim::JoltIntegration::JoltBodyHandle> ignore;
    for (const auto& body : scene.rigid_bodies) {
        if (body.created && self_names.count(body.source_name) > 0) {
            ignore.push_back(body.handle);
        }
    }
    std::vector<RayTrophiSim::JoltIntegration::RaycastHit> hits;
    // True when the capsule can travel from `from` to `to`. A body touched already at
    // the start blocks only a step that goes INTO it, so an agent that ended up grazing
    // a prop (turning in place is not swept) can always back away or slide along it.
    auto clear = [&](const Vec3& from, const Vec3& to, Vec3& block_normal) {
        const Vec3 d(to.x - from.x, 0.0f, to.z - from.z);
        const float len = d.length();
        if (len < 1e-5f) {
            return true;
        }
        const Vec3 dir = d / len;
        const Vec3 center(from.x, from.y + kAgentStepClearance + 0.5f * capsule_height, from.z);
        world->capsuleCastAll(center, radius, capsule_height, dir, len + kAgentSkin, ignore, hits);
        for (const auto& h : hits) {
            if (self_names.count(scene.rigid_body_system->sourceNameForHandle(h.body)) > 0) {
                continue;
            }
            Vec3 n(h.normal.x, 0.0f, h.normal.z);
            const float nl = n.length();
            n = nl > 1e-4f ? n / nl : Vec3(0.0f);
            if (h.distance <= 1e-4f) {
                if (nl > 1e-4f && dir.dot(n) < -0.05f) {
                    block_normal = n;
                    return false;
                }
                continue;
            }
            block_normal = n;
            return false;
        }
        return true;
    };
    Vec3 normal(0.0f);
    if (clear(pos, next, normal)) {
        pos = next;
        return true;
    }
    // Slide along the obstacle once (corridors, wall-following at corners).
    const Vec3 delta(next.x - pos.x, 0.0f, next.z - pos.z);
    if (normal.length() > 1e-4f) {
        const Vec3 tangent = delta - normal * delta.dot(normal);
        if (tangent.length() > 1e-4f) {
            Vec3 slid = pos;
            Vec3 ignored(0.0f);
            if (navigation().tryMoveAlongSurface(slid, pos.x + tangent.x, pos.z + tangent.z) &&
                clear(pos, slid, ignored)) {
                pos = slid;
                return true;
            }
        }
    }
    PhysicalAnimation::blocked(character, delta.x, delta.z, dt);
    return false;
}

} // namespace

const std::vector<std::string>& npcAnimationPoses() {
    static const std::vector<std::string> poses{
        "idle", "patrol", "chase", "flee", "move_to", "aim", "fire",
        "hit", "melee", "strafe", "backpedal", "crouch", "dead", "dead_prone",
        "dead_crouch", "dead_moving",
        "prone", "prone_fire", "crouch_fire", "aim_walk", "prone_enter", "prone_exit",
        "talk", "point"
    };
    return poses;
}

bool normalizeNpcAnimationsJson(const std::string& entity_id,
                                const nlohmann::json& spec,
                                nlohmann::json& out,
                                std::string& error) {
    if (!spec.is_object()) {
        error = "npc_animations_must_be_object: " + entity_id;
        return false;
    }
    const auto& poses = npcAnimationPoses();
    nlohmann::json normalized = nlohmann::json::object();
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        if (std::find(poses.begin(), poses.end(), it.key()) == poses.end()) {
            error = "invalid_npc_animation_pose: " + it.key();
            return false;
        }
        const nlohmann::json& entry = it.value();
        nlohmann::json clean = nlohmann::json::object();
        if (entry.is_string()) {
            clean["clip"] = entry.get<std::string>();
        } else if (entry.is_object() && entry.contains("clip") && entry["clip"].is_string()) {
            for (auto field = entry.begin(); field != entry.end(); ++field) {
                if (field.key() != "clip" && field.key() != "blend_s" && field.key() != "hold_s" &&
                    field.key() != "loop") {
                    error = "invalid_npc_animation_field: " + it.key() + "." + field.key();
                    return false;
                }
            }
            clean["clip"] = entry["clip"].get<std::string>();
        } else {
            error = "npc_animation_requires_clip: " + it.key();
            return false;
        }
        if (clean["clip"].get_ref<const std::string&>().empty()) {
            error = "npc_animation_requires_clip: " + it.key();
            return false;
        }
        const auto scalar = [&](const char* name, float lo, float hi, float fallback) {
            if (!entry.is_object() || !entry.contains(name)) {
                return fallback;
            }
            if (!entry[name].is_number() || !std::isfinite(entry[name].get<double>())) {
                error = std::string("invalid_npc_animation_") + name + ": " + it.key();
                return -1.0f;
            }
            return std::clamp(entry[name].get<float>(), lo, hi);
        };
        const float blend = scalar("blend_s", 0.0f, 5.0f, kDefaultAnimBlendS);
        if (blend < 0.0f) {
            return false;
        }
        clean["blend_s"] = blend;
        // One-shot poses hold their last frame (dead) or are restarted per trigger (fire/hit/melee).
        const bool one_shot = NpcMotion::transition(it.key()) ||
                              it.key() == "dead" || it.key() == "dead_prone" ||
                              it.key() == "dead_crouch" ||
                              it.key() == "dead_moving" ||
                              it.key() == "fire" ||
                              it.key() == "hit" || it.key() == "melee" ||
                              it.key() == "prone_fire" || it.key() == "crouch_fire";
        bool loop = !one_shot;
        if (entry.is_object() && entry.contains("loop")) {
            if (!entry["loop"].is_boolean()) {
                error = "invalid_npc_animation_loop: " + it.key();
                return false;
            }
            loop = entry["loop"].get<bool>();
        }
        if (loop && (it.key() == "dead_prone" || it.key() == "dead_crouch" ||
                     it.key() == "dead_moving")) {
            error = "npc_death_must_not_loop: " + it.key();
            return false;
        }
        if (loop && NpcMotion::transition(it.key())) {
            error = "npc_transition_must_not_loop: " + it.key();
            return false;
        }
        clean["loop"] = loop;
        if (it.key() == "fire" || it.key() == "hit" || it.key() == "melee") {
            const float default_hold =
                (it.key() == "fire") ? kDefaultFireHoldS : (it.key() == "hit" ? 0.65f : 0.75f);
            const float hold = scalar("hold_s", 0.02f, 10.0f, default_hold);
            if (hold < 0.0f) {
                return false;
            }
            clean["hold_s"] = hold;
        } else if (entry.is_object() && entry.contains("hold_s")) {
            error = "npc_animation_hold_only_for_fire: " + it.key();
            return false;
        }
        normalized[it.key()] = std::move(clean);
    }
    out = std::move(normalized);
    return true;
}

bool parseNpcAgentJson(const std::string& entity_id,
                       const nlohmann::json& spec,
                       NpcAgentComponent& out,
                       std::string& error) {
    if (!spec.is_object()) {
        error = "npc_agent_must_be_object: " + entity_id;
        return false;
    }
    NpcAgentComponent npc;
    npc.enabled = spec.value("enabled", true);
    if (spec.contains("role") && spec["role"].is_string()) {
        const std::string r = spec["role"].get<std::string>();
        if (!validNpcRole(r)) {
            error = "invalid_npc_role: " + r;
            return false;
        }
        npc.role = r;
    }
    if (spec.contains("move_speed") && spec["move_speed"].is_number()) {
        npc.move_speed = std::clamp(spec["move_speed"].get<float>(), 0.0f, 30.0f);
    }
    if (spec.contains("turn_speed_deg") && spec["turn_speed_deg"].is_number()) {
        npc.turn_speed_deg = std::clamp(spec["turn_speed_deg"].get<float>(), 10.0f, 1440.0f);
    }
    if (spec.contains("sight_range") && spec["sight_range"].is_number()) {
        npc.sight_range = std::clamp(spec["sight_range"].get<float>(), 0.0f, 200.0f);
    }
    if (spec.contains("sight_fov_deg") && spec["sight_fov_deg"].is_number()) {
        npc.sight_fov_deg = std::clamp(spec["sight_fov_deg"].get<float>(), 10.0f, 360.0f);
    }
    if (spec.contains("agent_radius") && spec["agent_radius"].is_number()) {
        const float v = spec["agent_radius"].get<float>();
        npc.agent_radius = std::isfinite(v) ? std::clamp(v, 0.0f, 4.0f) : 0.0f;
    }
    if (spec.contains("agent_height") && spec["agent_height"].is_number()) {
        const float v = spec["agent_height"].get<float>();
        npc.agent_height = std::isfinite(v) ? std::clamp(v, 0.0f, 8.0f) : 0.0f;
    }
    if (spec.contains("stop_distance") && spec["stop_distance"].is_number()) {
        npc.stop_distance = std::clamp(spec["stop_distance"].get<float>(), 0.2f, 20.0f);
    }
    if (spec.contains("lose_target_s") && spec["lose_target_s"].is_number()) {
        npc.lose_target_s = std::clamp(spec["lose_target_s"].get<float>(), 0.2f, 60.0f);
    }
    if (spec.contains("target_entity") && spec["target_entity"].is_string()) {
        npc.target_entity = spec["target_entity"].get<std::string>();
    }
    if (spec.contains("loop_patrol") && spec["loop_patrol"].is_boolean()) {
        npc.loop_patrol = spec["loop_patrol"].get<bool>();
    }
    if (spec.contains("on_spot_event") && spec["on_spot_event"].is_string()) {
        npc.on_spot_event = spec["on_spot_event"].get<std::string>();
    }
    if (spec.contains("on_lose_event") && spec["on_lose_event"].is_string()) {
        npc.on_lose_event = spec["on_lose_event"].get<std::string>();
    }
    if (spec.contains("on_reach_event") && spec["on_reach_event"].is_string()) {
        npc.on_reach_event = spec["on_reach_event"].get<std::string>();
    }
    if (spec.contains("on_hear_event") && spec["on_hear_event"].is_string()) {
        npc.on_hear_event = spec["on_hear_event"].get<std::string>();
    }
    if (spec.contains("atmosphere_enabled") && spec["atmosphere_enabled"].is_boolean()) {
        npc.atmosphere_enabled = spec["atmosphere_enabled"].get<bool>();
    }
    if (spec.contains("hearing_enabled") && spec["hearing_enabled"].is_boolean()) {
        npc.hearing_enabled = spec["hearing_enabled"].get<bool>();
    }
    if (spec.contains("hearing_range") && spec["hearing_range"].is_number()) {
        npc.hearing_range = std::clamp(spec["hearing_range"].get<float>(), 0.0f, 200.0f);
    }
    if (spec.contains("hearing_threshold") && spec["hearing_threshold"].is_number()) {
        npc.hearing_threshold = std::clamp(spec["hearing_threshold"].get<float>(), 0.01f, 1.0f);
    }
    if (spec.contains("investigate_sounds") && spec["investigate_sounds"].is_boolean()) {
        npc.investigate_sounds = spec["investigate_sounds"].get<bool>();
    }
    if (spec.contains("alert_duration_s") && spec["alert_duration_s"].is_number()) {
        npc.alert_duration_s = std::clamp(spec["alert_duration_s"].get<float>(), 0.0f, 120.0f);
    }
    if (spec.contains("alert_share_radius") && spec["alert_share_radius"].is_number()) {
        npc.alert_share_radius = std::clamp(spec["alert_share_radius"].get<float>(), 0.0f, 120.0f);
    }
    if (spec.contains("tactics_enabled") && spec["tactics_enabled"].is_boolean()) {
        npc.tactics_enabled = spec["tactics_enabled"].get<bool>();
    }
    if (spec.contains("melee_range") && spec["melee_range"].is_number()) {
        npc.melee_range = std::clamp(spec["melee_range"].get<float>(), 0.0f, 5.0f);
    }
    if (spec.contains("melee_damage") && spec["melee_damage"].is_number()) {
        npc.melee_damage = std::clamp(spec["melee_damage"].get<float>(), 0.0f, 200.0f);
    }
    if (spec.contains("backpedal_distance") && spec["backpedal_distance"].is_number()) {
        npc.backpedal_distance = std::clamp(spec["backpedal_distance"].get<float>(), 0.0f, 12.0f);
    }
    if (spec.contains("death_wall_clearance") && spec["death_wall_clearance"].is_number()) {
        npc.death_wall_clearance = std::clamp(spec["death_wall_clearance"].get<float>(), 0.0f, 3.0f);
    }
    if (spec.contains("physical_animation") && spec["physical_animation"].is_object()) {
        npc.physical_animation = spec["physical_animation"];
    }
    if (spec.contains("weapon") && !spec["weapon"].is_null()) {
        if (!normalizeNpcWeaponJson(entity_id, spec["weapon"], npc.weapon, error)) {
            return false;
        }
    }
    if (spec.contains("character") && !spec["character"].is_null()) {
        if (!spec["character"].is_string() || spec["character"].get_ref<const std::string&>().size() > 256) {
            error = "invalid_npc_character: " + entity_id;
            return false;
        }
        npc.character = spec["character"].get<std::string>();
    }
    if (spec.contains("animations") && !spec["animations"].is_null()) {
        if (!normalizeNpcAnimationsJson(entity_id, spec["animations"], npc.animations, error)) {
            return false;
        }
    }
    if (spec.contains("waypoints")) {
        if (!spec["waypoints"].is_array() || spec["waypoints"].size() > kMaxNpcWaypoints) {
            error = "invalid_npc_waypoints: " + entity_id;
            return false;
        }
        for (const auto& pt : spec["waypoints"]) {
            Vec3 v;
            if (!parseVec3Field(pt, v)) {
                error = "invalid_npc_waypoint_vec3: " + entity_id;
                return false;
            }
            npc.waypoints.push_back(v);
        }
    }
    npc.state = (npc.walksRoute()) ? "patrol" : "idle";
    out = std::move(npc);
    return true;
}

nlohmann::json serializeNpcAgentJson(const NpcAgentComponent& npc, bool include_runtime) {
    nlohmann::json j = nlohmann::json::object();
    j["enabled"] = true;
    j["role"] = npc.role;
    j["move_speed"] = npc.move_speed;
    j["turn_speed_deg"] = npc.turn_speed_deg;
    j["sight_range"] = npc.sight_range;
    j["sight_fov_deg"] = npc.sight_fov_deg;
    j["stop_distance"] = npc.stop_distance;
    j["agent_radius"] = npc.agent_radius;
    j["agent_height"] = npc.agent_height;
    j["lose_target_s"] = npc.lose_target_s;
    j["target_entity"] = npc.target_entity;
    nlohmann::json wps = nlohmann::json::array();
    for (const auto& pt : npc.waypoints) {
        wps.push_back(vec3ToJson(pt));
    }
    j["waypoints"] = std::move(wps);
    j["loop_patrol"] = npc.loop_patrol;
    j["on_spot_event"] = npc.on_spot_event;
    j["on_lose_event"] = npc.on_lose_event;
    j["on_reach_event"] = npc.on_reach_event;
    j["on_hear_event"] = npc.on_hear_event;
    j["atmosphere_enabled"] = npc.atmosphere_enabled;
    j["hearing_enabled"] = npc.hearing_enabled;
    j["hearing_range"] = npc.hearing_range;
    j["hearing_threshold"] = npc.hearing_threshold;
    j["investigate_sounds"] = npc.investigate_sounds;
    j["alert_duration_s"] = npc.alert_duration_s;
    j["alert_share_radius"] = npc.alert_share_radius;
    j["tactics_enabled"] = npc.tactics_enabled;
    j["melee_range"] = npc.melee_range;
    j["melee_damage"] = npc.melee_damage;
    j["backpedal_distance"] = npc.backpedal_distance;
    j["death_wall_clearance"] = npc.death_wall_clearance;
    if (npc.physical_animation.is_object() && !npc.physical_animation.empty()) {
        j["physical_animation"] = npc.physical_animation;
    }
    if (!npc.weapon.is_null()) {
        j["weapon"] = npc.weapon;
    }
    if (!npc.character.empty()) {
        j["character"] = npc.character;
    }
    if (npc.animations.is_object() && !npc.animations.empty()) {
        j["animations"] = npc.animations;
    }
    if (include_runtime) {
        j["state"] = npc.state;
        j["waypoint_index"] = npc.waypoint_index;
        j["has_target_sight"] = npc.has_target_sight;
        j["has_move_goal"] = npc.has_move_goal;
        if (npc.has_move_goal) {
            j["move_goal"] = vec3ToJson(npc.move_goal);
        }
        j["path_length"] = npc.current_path.size();
    }
    return j;
}

void tickNpcAgents(SceneData& scene,
                   std::map<std::string, EntityRecord, std::less<>>& entities,
                   double dt,
                   double current_time_s,
                   const Vec3* player_feet,
                   std::vector<Event>& emitted) {
    if (dt <= 0.0) {
        return;
    }
    const float fdt = static_cast<float>(dt);

    beginNpcAnimationFrame();
    navigation().beginAgentTick();
    // Auto-bake NavGrid once on first NPC tick (e.g. when a saved .rtp opens in RayTrophiPlayer).
    if (!navigation().isBaked() && !entities.empty() && !scene.world.objects.empty() &&
        scene.world.objects.size() != last_auto_bake_count && current_time_s >= retry_bake_at) {
        bool any_npc = false;
        for (const auto& kv : entities) {
            if (kv.second.npc_agent.enabled) {
                any_npc = true;
                break;
            }
        }
        // ★ Wait for the physics world. The bake reads Jolt colliders; on the first
        // NPC tick of a freshly opened project the rigid bodies are still being
        // created, so whole rooms fell back to the mesh-AABB path and baked closed
        // (Son Sinyal: the sentry room unwalkable after load, open after a manual
        // re-bake). Bake once every rigid body exists, or after ~2 s regardless.
        bool physics_ready = true;
        if (scene.rigid_body_system && scene.rigid_body_system->sharedWorld()) {
            for (const auto& body : scene.rigid_bodies) {
                if (!body.created) {
                    physics_ready = false;
                    break;
                }
            }
        }
        if (any_npc && !physics_ready && ++auto_bake_wait_ticks < 120) {
            any_npc = false;
        }
        if (any_npc) {
            auto_bake_wait_ticks = 0;
            NavGridConfig auto_cfg;
            std::string auto_err;
            if (navigation().bake(scene, auto_cfg, auto_err)) {
                last_auto_bake_count = scene.world.objects.size();
            } else {
                retry_bake_at = current_time_s + 3.0;
            }
        }
    }

    auto& crowd = npcCrowd();
    crowd.begin();
    const auto& controller = AppRuntime::characterController();
    if (player_feet && controller.ready()) {
        crowd.addPlayer(*player_feet, controller.config().capsule_radius,
                        controller.currentCapsuleHeight());
    }
    auto& team = npcDutyTeam();
    team.begin();
    // Release standing collision independently of animation, visibility and AI tier.
    auto* physics = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (physics) {
        std::vector<RayTrophiSim::JoltIntegration::JoltBodyHandle> suspended;
        for (const auto& body : scene.rigid_bodies) {
            if (!body.created || body.kind != RayTrophiSim::BodyKind::Rigid ||
                body.motion_type != RayTrophiSim::RigidBodyMotionType::Kinematic) {
                continue;
            }
            const auto it = entities.find(body.source_name);
            if (it != entities.end() && it->second.npc_agent.enabled &&
                it->second.health.enabled && it->second.health.dead) {
                suspended.push_back(body.handle);
            }
        }
        LiveWorld::setNpcSuspendedBodies(std::move(suspended));
    }
    for (const auto& kv : entities) {
        const auto& rec = kv.second;
        const auto& npc = rec.npc_agent;
        if (!npc.enabled) {
            continue;
        }
        const auto& geo = resolveCachedNpcGeometry(scene, rec.entity_id, npc.character);
        if (geo.meshes.empty()) {
            continue;
        }
        const Vec3 feet = geo.meshes.front()->transform->getFinal().transform_point(geo.local_foot);
        team.enroll(rec, feet);
        if (rec.health.enabled && rec.health.dead) {
            continue;
        }
        Fauna::alertFauna(feet, 0.4f, Fauna::AlertSource::Npc, 0.5);
        const float height = npc.agent_height > 0.f ? npc.agent_height : geo.mesh_height;
        // A standing rig's thin rest-pose depth underestimates shoulder clearance.
        const float padding = std::clamp(height * 0.2f, 0.08f, 0.36f);
        const float radius = npc.agent_radius > 0.f ? npc.agent_radius :
            (std::max)(geo.footprint_radius, padding);
        crowd.add(rec.entity_id, feet, radius, (std::max)(height, 0.1f));
    }

    team.resolve(current_time_s);
    bool any_npc_moved = false;
    for (auto& kv : entities) {
        auto& rec = kv.second;
        auto& npc = rec.npc_agent;
        if (!npc.enabled) {
            npc.stride_distance_m = 0.f;
            continue;
        }
        if (NpcBlast::step(scene, rec, fdt, moveAgent, applyNpcPose, extractYawRad)) {
            any_npc_moved = true;
            g_gpu_refit_pending = true;
            npc.stride_distance_m = 0.f;
            continue;
        }
        if (rec.health.enabled && rec.health.dead) {
            npc.stride_distance_m = 0.f;
            if (isNpcInternalGoal(rec.entity_id)) {
                npc.has_move_goal = false;
                npc.current_path.clear();
                npc.path_index = 0;
            }
            cancelNpcDecision(rec.entity_id);
            if (auto it = npcAnimRuntime().find(rec.entity_id); it != npcAnimRuntime().end()) {
                it->second.safety = {};
                it->second.injury = {};
            }
            // Once on death, nudge the falling body away from walls behind/beside it
            // so the dying clip lands cleanly inside the room instead of clipping walls.
            const auto pose = npcAnimRuntime().find(rec.entity_id);
            const bool grounded = pose != npcAnimRuntime().end() &&
                (pose->second.low_pose || pose->second.pose == "dead_prone" ||
                 pose->second.pose == "dead_crouch" || pose->second.pose == "prone_exit");
            if (npc.death_wall_clearance > 0.05f &&
                g_death_clamped.insert(rec.entity_id).second && !grounded) {
                const auto meshes = collectNpcMeshes(scene, rec.entity_id, npc.character);
                auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
                if (!meshes.empty() && world) {
                    const Matrix4x4 final_mat = meshes[0]->transform->getFinal();
                    const Vec3 local_foot = computeCombinedLocalFootCenter(meshes);
                    Vec3 pos = final_mat.transform_point(local_foot);
                    const float yaw = extractYawRad(final_mat);
                    const Vec3 fwd(std::sin(yaw), 0.0f, std::cos(yaw));
                    const Vec3 right(std::cos(yaw), 0.0f, -std::sin(yaw));

                    RayTrophiSim::JoltIntegration::JoltBodyHandle selfHandle{};
                    for (const auto& body : scene.rigid_bodies) {
                        if (body.created && body.source_name == rec.entity_id) {
                            selfHandle = body.handle;
                            break;
                        }
                    }

                    struct Probe { Vec3 dir; float clearance; };
                    const Probe probes[4] = {
                        {Vec3(-fwd.x, 0.0f, -fwd.z), npc.death_wall_clearance},
                        {fwd, (std::min)(0.65f, npc.death_wall_clearance)},
                        {right, (std::min)(0.65f, npc.death_wall_clearance)},
                        {Vec3(-right.x, 0.0f, -right.z), (std::min)(0.65f, npc.death_wall_clearance)},
                    };
                    Vec3 push(0.0f, 0.0f, 0.0f);
                    const Vec3 origin = pos + Vec3(0.0f, 0.9f, 0.0f);
                    for (const auto& pr : probes) {
                        RayTrophiSim::JoltIntegration::RaycastHit hit;
                        if (world->raycastIgnoring(origin, pr.dir, pr.clearance, selfHandle, hit, true)) {
                            const float deficit = pr.clearance - hit.distance;
                            if (deficit > 0.02f) {
                                push.x -= pr.dir.x * deficit;
                                push.z -= pr.dir.z * deficit;
                            }
                        }
                    }
                    bool death_pose_changed = false;
                    if (std::hypot(push.x, push.z) > 0.02f) {
                        const float body_radius = npc.agent_radius > 0.0f
                            ? npc.agent_radius
                            : computeCombinedFootprintRadius(meshes, final_mat);
                        const float body_height = npc.agent_height > 0.0f
                            ? npc.agent_height
                            : computeCombinedMeshHeight(meshes, final_mat);
                        const Vec3 prev = pos;
                        if (moveAgent(scene, rec.entity_id, pos, pos.x + push.x, pos.z + push.z,
                                      npc.character, fdt, body_radius, body_height) &&
                            std::hypot(pos.x - prev.x, pos.z - prev.z) > 1e-3f) {
                            death_pose_changed = true;
                        }
                    }
                    // Snap the dying body onto the real Jolt floor (never let coarse NavGrid
                    // pull an interior corpse down to buried terrain beneath the floor).
                    RayTrophiSim::JoltIntegration::RaycastHit floor_hit;
                    const Vec3 floor_origin(pos.x, pos.y + 0.85f, pos.z);
                    if (world->raycastIgnoring(floor_origin, Vec3(0.0f, -1.0f, 0.0f),
                                               1.80f, selfHandle, floor_hit, true) &&
                        floor_hit.normal.y >= 0.65f) {
                        const float target_y = floor_hit.point.y + 0.04f;
                        if (std::abs(target_y - pos.y) > 0.01f &&
                            std::abs(target_y - pos.y) <= 0.85f) {
                            pos.y = target_y;
                            death_pose_changed = true;
                        }
                    }
                    if (death_pose_changed) {
                        applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw);
                        any_npc_moved = true;
                        g_gpu_refit_pending = true;
                    }
                }
            }
            continue; // a dead NPC neither perceives nor moves until it is respawned
        }
        g_death_clamped.erase(rec.entity_id);
        ensureNpcPhysicalAnimation(scene, rec.entity_id, npc);
        if (!npc.character.empty() && PhysicalAnimation::holdsMovement(npc.character)) {
            continue;
        }
        const NpcCachedGeometry& cached_geo =
            resolveCachedNpcGeometry(scene, rec.entity_id, npc.character);
        if (cached_geo.meshes.empty()) {
            continue;
        }
        const auto& meshes = cached_geo.meshes;
        auto* mesh = meshes[0];

        const Matrix4x4 final_mat = mesh->transform->getFinal();
        const Vec3 local_foot = cached_geo.local_foot;
        Vec3 pos = final_mat.transform_point(local_foot);
        float yaw = extractYawRad(final_mat);
        auto* member = team.find(rec.entity_id);
        crowd.select(rec.entity_id, pos,
                     member && member->routeOnly() ? npc.stop_distance : 0.f);
        if (npc.move_speed > 0.f && npc.role != "idle" && !team.fixedPost(rec.entity_id) &&
            recoverNpcStart(scene, rec.entity_id, npc.character,
                            npc.agent_radius > 0.f ? npc.agent_radius : cached_geo.footprint_radius,
                            npc.agent_height > 0.f ? npc.agent_height : cached_geo.mesh_height,
                            pos)) {
            applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw);
            if (member) {
                member->home = member->feet = pos;
            }
            npc.current_path.clear();
            npc.path_index = 0;
            any_npc_moved = true;
            g_gpu_refit_pending = true;
        }

        const NpcTierDecision tier_dec = evaluateNpcSimTier(
            rec.entity_id, npc, pos, player_feet, false, dt, current_time_s);
        scheduleNpcPose(scene, npc, pos, tier_dec);
        if (!tier_dec.should_tick) {
            continue;
        }
        const float eff_dt = tier_dec.eff_dt > 1e-5f ? tier_dec.eff_dt : fdt;

        if (tier_dec.just_woke && !team.fixedPost(rec.entity_id) &&
            !(member && member->defending) &&
            !NpcMotion::transition(npcAnimRuntime()[rec.entity_id].pose)) {
            if (fastForwardSleepingNpc(
                    scene, npc, tier_dec.sleep_elapsed_s, npc.move_speed, pos, yaw)) {
                applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw);
                any_npc_moved = true;
                g_gpu_refit_pending = true;
            }
        }

        const auto stepOrigin = pos;
        const auto emitStep = [&]() {
            if (tier_dec.tier != NpcSimTier::Full) {
                return;
            }
            const float travel = std::hypot(pos.x - stepOrigin.x, pos.z - stepOrigin.z);
            if (travel <= 1.e-4f || travel > 2.5f) {
                return;
            }
            constexpr float stride = 0.65f;
            npc.stride_distance_m += travel;
            if (npc.stride_distance_m < stride) {
                return;
            }
            npc.stride_distance_m = std::fmod(npc.stride_distance_m, stride);
            recordNpcFootContact(rec.entity_id, pos, (pos.x - stepOrigin.x) / travel,
                                 (pos.z - stepOrigin.z) / travel);
            Event stepEvent;
            stepEvent.type = "npc.footstep";
            stepEvent.target = rec.entity_id;
            stepEvent.time_s = current_time_s;
            stepEvent.position[0] = pos.x;
            stepEvent.position[1] = pos.y;
            stepEvent.position[2] = pos.z;
            stepEvent.value = travel / eff_dt;
            emitted.push_back(std::move(stepEvent));
        };
        const float body_radius = npc.agent_radius > 0.0f
            ? npc.agent_radius
            : cached_geo.footprint_radius;
        const float body_height = npc.agent_height > 0.0f
            ? npc.agent_height
            : cached_geo.mesh_height;
        Vec3 forward(std::sin(yaw), 0.0f, std::cos(yaw));

        const NpcAtmosphereState atmos = evaluateNpcAtmosphere(
            scene, rec.entity_id, pos, current_time_s, npc.atmosphere_enabled);
        const float effective_sight_range = npc.sight_range * atmos.sight_scale;
        float effective_move_speed = npc.move_speed * atmos.speed_scale;

        // 1. Resolve target position & perception (ignore dead targets).
        bool has_target_pos = false;
        Vec3 target_pos(0.0f, 0.0f, 0.0f);
        const std::string resolved_target =
            npc.target_entity.empty() ? std::string("player") : npc.target_entity;
        bool target_dead = false;
        if (const auto* trec = components().find(resolved_target)) {
            target_dead = trec->health.enabled && trec->health.dead;
        }
        if (!target_dead) {
            if (resolved_target == "player") {
                if (player_feet) {
                    target_pos = *player_feet;
                    has_target_pos = true;
                }
            } else if (const auto* target_mesh = scene.getFlatNodeMesh(resolved_target)) {
                if (target_mesh->transform) {
                    const Matrix4x4 tm = target_mesh->transform->getFinal();
                    target_pos = Vec3(tm.m[0][3], tm.m[1][3], tm.m[2][3]);
                    has_target_pos = true;
                }
            }
        }

        const bool alerted = current_time_s < npc.alert_until_s;
        const float effective_fov_deg = alerted
            ? (std::min)(360.0f, (std::max)(npc.sight_fov_deg * 1.35f, 200.0f))
            : npc.sight_fov_deg;

        bool sees_target = false;
        float target_dist = 0.0f;
        if (has_target_pos && effective_sight_range > 0.0f && npc.role != "idle") {
            Vec3 to_target = target_pos - pos;
            Vec3 flat_to(to_target.x, 0.0f, to_target.z);
            target_dist = flat_to.length();
            if (target_dist <= effective_sight_range) {
                bool in_fov = true;
                if (target_dist > 1e-3f && effective_fov_deg < 359.0f) {
                    Vec3 dir = flat_to / target_dist;
                    const float cos_half = std::cos((effective_fov_deg * 0.5f) * (kPi / 180.0f));
                    in_fov = (forward.x * dir.x + forward.z * dir.z) >= cos_half;
                }
                if (in_fov) {
                    sees_target = npcSegmentClear(
                        scene,
                        rec.entity_id,
                        npc.target_entity,
                        pos + Vec3(0.0f, 1.2f, 0.0f),
                        target_pos + Vec3(0.0f, 1.0f, 0.0f)
                    );
                }
            }
        }

        if (sees_target) {
            if (!npc.has_target_sight && !npc.on_spot_event.empty()) {
                Event ev;
                ev.type = npc.on_spot_event;
                ev.target = rec.entity_id;
                ev.other = npc.target_entity;
                ev.value = static_cast<float>(target_dist);
                ev.time_s = current_time_s;
                emitted.push_back(std::move(ev));
            }
            const bool friendly = npc.role == "friend";
            if (!friendly && !npc.has_target_sight && npc.alert_share_radius > 0.1f && has_target_pos) {
                propagateNpcAlert(rec.entity_id, target_pos, npc.alert_share_radius, current_time_s);
            }
            npc.has_target_sight = true;
            npc.last_seen_time_s = current_time_s;
            if (!friendly && npc.alert_duration_s > 0.0f) {
                npc.alert_until_s = current_time_s + static_cast<double>(npc.alert_duration_s);
                if (has_target_pos) {
                    npc.alert_pos = target_pos;
                    npc.has_alert_pos = true;
                }
            }
            if (npc.role == "flee") {
                npc.state = "flee";
            } else if (npc.role == "chase" || npc.role == "guard" || npc.role == "patrol") {
                npc.state = "chase";
            }
        } else if (npc.has_target_sight &&
                   (current_time_s - npc.last_seen_time_s) >= static_cast<double>(npc.lose_target_s)) {
            npc.has_target_sight = false;
            if (!npc.on_lose_event.empty()) {
                Event ev;
                ev.type = npc.on_lose_event;
                ev.target = rec.entity_id;
                ev.other = npc.target_entity;
                ev.time_s = current_time_s;
                emitted.push_back(std::move(ev));
            }
            if (!npc.has_move_goal) {
                npc.state = (npc.walksRoute()) ? "patrol" : "idle";
            }
        }

        // 1b. 3D Sound perception (attenuation + wall occlusion + weather ambient masking).
        const bool heard = processNpcHearing(
            scene, rec.entity_id, npc, pos, atmos, current_time_s, emitted);
        {
            NpcBeliefInput belief;
            belief.id = &rec.entity_id;
            belief.feet = pos;
            belief.visible = sees_target;
            belief.observed = target_pos;
            belief.sight_range = effective_sight_range;
            belief.has_health = rec.health.enabled && rec.health.max > 0.0f;
            belief.hp_ratio = belief.has_health ? rec.health.current / rec.health.max : 1.0f;
            belief.now = current_time_s;
            updateNpcBelief(belief);
        }
        updateNpcDecision(rec.entity_id, rec.tags, npc, pos, yaw, sees_target,
                          target_pos, heard, current_time_s);
        auto& anim = npcAnimRuntime()[rec.entity_id];
        auto& motion = anim.motion;
        const bool manualGoal = npc.has_move_goal && !isNpcInternalGoal(rec.entity_id);
        anim.injury.update(rec, pos, sees_target ? &target_pos :
            (npc.has_alert_pos && current_time_s < npc.alert_until_s ? &npc.alert_pos : nullptr),
            yaw, current_time_s, manualGoal);
        const bool retreat = anim.injury.retreating;
        if (anim.injury.limping) {
            effective_move_speed = (std::min)(1.32f, effective_move_speed * .68f);
        }
        // Do not alternate into a prone animation in open space. Hysteresis keeps
        // the stance from switching repeatedly near the animation distance gate.
        const float stanceDistance = anim.low_pose && anim.prone ? 12.f : 15.f;
        anim.permitProne = !retreat && sees_target && target_dist >= stanceDistance &&
            anim.safety.sheltered && !anim.safety.moving && current_time_s < anim.safety.until &&
            (anim.safety.observation - target_pos).length_squared() < 1.f;
        if (NpcMotion::transition(anim.pose)) {
            recordNpcStationary(rec.entity_id, pos, current_time_s);
            const auto pose = npcTacticalPoseOverride(rec.entity_id, current_time_s);
            recordNpcMoved(rec.entity_id, false, pose == "crouch" ? pose : std::string{});
            continue;
        }
        const float turnRate = (std::min)(npc.turn_speed_deg,
            anim.low_pose ? 55.f : npc.state == "patrol" ? 120.f : 155.f);
        // 1c. Tactical combat maneuvers (hit-react, melee, backpedal, strafe/crouch).
        const bool freeToMove = (!member || (member->duty != "post" &&
            (member->size <= 1 || member->responding))) &&
            (!npc.has_move_goal || isNpcInternalGoal(rec.entity_id));
        const bool defending = !retreat && member && member->defending;
        const bool tracking = !retreat && sees_target && freeToMove && !defending;
        NpcTacticalDecision tactics = evaluateNpcTactics(
            rec.entity_id, npc, pos, tracking, tracking, target_pos,
            target_dist, current_time_s, emitted);
        const bool canReact = npc.tactics_enabled && !npc.character.empty() &&
            (npc.animations.contains("crouch") || npc.animations.contains("prone"));
        if (defending && !anim.defending && canReact && current_time_s >= anim.safety.until) {
            anim.safety = {};
            anim.safety.observed = true;
            anim.safety.observation = target_pos;
            anim.safety.until = current_time_s + 3.4;
        }
        anim.defending = defending;
        const bool avoiding = !retreat && canReact && anim.safety.update(
            physics, pos, target_pos, sees_target,
            npc.move_speed > 0.f && !team.fixedPost(rec.entity_id),
            npc.has_move_goal && !isNpcInternalGoal(rec.entity_id), current_time_s, tactics);
        if (defending && !avoiding && tactics.pose_override != "hit") {
            tactics = {};
            tactics.active = true;
            tactics.hold_position = true;
            tactics.face_target = true;
            tactics.pose_override = canReact ? "crouch" : "aim";
        }
        float scan_yaw = yaw;
        if (!retreat && !avoiding && tactics.pose_override != "hit" &&
            npcScanHeading(rec.entity_id, current_time_s, scan_yaw)) {
            const float limit = turnRate * (kPi / 180.0f) * eff_dt;
            const float turn = std::clamp(wrapAngle(scan_yaw - yaw), -limit, limit);
            if (std::abs(turn) > 1e-5f) {
                applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw + turn);
                any_npc_moved = true;
                g_gpu_refit_pending = true;
            }
            recordNpcStationary(rec.entity_id, pos, current_time_s);
            recordNpcMoved(rec.entity_id, false, {});
            continue;
        }

        if ((anim.low_pose || current_time_s < motion.standUntil) &&
            !((avoiding || freeToMove) && tactics.active && tactics.hold_position)) {
            recordNpcStationary(rec.entity_id, pos, current_time_s);
            recordNpcMoved(rec.entity_id, false, {});
            continue;
        }
        if (tactics.active && (avoiding || freeToMove || tactics.pose_override == "hit")) {
            float next_yaw = yaw;
            if (tactics.face_target && has_target_pos && target_dist > 1e-3f) {
                const float desired = std::atan2(target_pos.x - pos.x, target_pos.z - pos.z);
                const float limit = turnRate * (kPi / 180.0f) * eff_dt;
                next_yaw = yaw + std::clamp(wrapAngle(desired - yaw), -limit, limit);
            }
            if (tactics.hold_position) {
                if (std::abs(next_yaw - yaw) > 1e-5f) {
                    applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, next_yaw);
                    any_npc_moved = true;
                    g_gpu_refit_pending = true;
                }
                recordNpcStationary(rec.entity_id, pos, current_time_s);
                recordNpcMoved(rec.entity_id, false, tactics.pose_override);
                continue;
            }
            if (tactics.override_move && effective_move_speed > 0.0f) {
                const Vec3 velocity = motion.lateral(tactics.desired_move_dir,
                    effective_move_speed * tactics.speed_scale, eff_dt, current_time_s);
                const float step = velocity.length() * eff_dt;
                const Vec3 prev_pos = pos;
                const NpcMoveResult move_res = moveNpcWithAvoidance(
                    scene, rec.entity_id, npc.character, tier_dec.tier, pos,
                    velocity, step, eff_dt, current_time_s,
                    body_radius, body_height);
                const NpcProgressReport prog = updateNpcLocomotionProgress(
                    rec.entity_id, npc, prev_pos, pos, target_pos, true, move_res.blocked,
                    effective_move_speed * tactics.speed_scale, eff_dt, current_time_s);
                motion.speed = prog.smoothed_speed_mps;
                if (avoiding && move_res.blocked && !move_res.moved) {
                    anim.safety.moveUntil = current_time_s;
                }
                if (move_res.moved && prog.is_moving_anim) {
                    emitStep();
                }
                if (move_res.moved || std::abs(next_yaw - yaw) > 1e-5f) {
                    applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, next_yaw);
                    any_npc_moved = true;
                    g_gpu_refit_pending = true;
                }
                recordNpcMoved(rec.entity_id, prog.is_moving_anim,
                               prog.is_moving_anim ? tactics.pose_override : std::string("aim"));
                continue;
            }
        }

        // A friend that notices its target, and any calm agent that is talking, stands and
        // turns to it. A pending move goal starts once the talk is over.
        const bool talking = current_time_s < npc.talk_until_s &&
            npc.state != "chase" && npc.state != "flee";
        if (!retreat && (talking || (npc.role == "friend" && sees_target && !npc.has_move_goal))) {
            if (has_target_pos) {
                const float dx = target_pos.x - pos.x;
                const float dz = target_pos.z - pos.z;
                if (std::hypot(dx, dz) > 0.2f) {
                    const float limit = turnRate * (kPi / 180.0f) * eff_dt;
                    const float turn =
                        std::clamp(wrapAngle(std::atan2(dx, dz) - yaw), -limit, limit);
                    if (std::abs(turn) > 1e-3f) {
                        applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw + turn);
                        any_npc_moved = true;
                        g_gpu_refit_pending = true;
                    }
                }
            }
            recordNpcStationary(rec.entity_id, pos, current_time_s);
            recordNpcMoved(rec.entity_id, false, {});
            continue;
        }

        // 2. Determine active goal position.
        bool want_move = false;
        Vec3 goal = pos;
        if (retreat) {
            goal = anim.injury.destination;
            want_move = true;
        } else if (npc.has_move_goal) {
            npc.state = "move_to";
            goal = npc.move_goal;
            want_move = true;
        } else if (npc.state == "chase" && has_target_pos && !defending) {
            goal = target_pos;
            want_move = (target_dist > npc.stop_distance);
        } else if (npc.state == "flee" && has_target_pos) {
            Vec3 away = pos - target_pos;
            away.y = 0.0f;
            const float len = away.length();
            if (len > 1e-3f) {
                goal = pos + (away / len) * 6.0f;
            } else {
                goal = pos + Vec3(6.0f, 0.0f, 0.0f);
            }
            want_move = true;
        } else if (npc.walksRoute() &&
                   !defending && !team.fixedPost(rec.entity_id)) {
            npc.state = "patrol";
            if (npc.waypoint_index < 0 ||
                npc.waypoint_index >= static_cast<int>(npc.waypoints.size())) {
                npc.waypoint_index = 0;
            }
            goal = npc.waypoints[static_cast<size_t>(npc.waypoint_index)];
            want_move = true;
        }

        if (sees_target && npc.state == "chase" && !npc.has_move_goal &&
            (!want_move || npc.move_speed <= 0.0f) && target_dist > 1e-3f) {
            const float desired = std::atan2(target_pos.x - pos.x, target_pos.z - pos.z);
            const float limit = turnRate * (kPi / 180.0f) * eff_dt;
            const float turn = std::clamp(wrapAngle(desired - yaw), -limit, limit);
            if (std::abs(turn) > 1e-5f) {
                applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw + turn);
                any_npc_moved = true;
                g_gpu_refit_pending = true;
            }
        }
        if (!sees_target && current_time_s < npc.alert_until_s && npc.has_alert_pos &&
            (!want_move || npc.move_speed <= 0.0f)) {
            const float adx = npc.alert_pos.x - pos.x;
            const float adz = npc.alert_pos.z - pos.z;
            if (std::hypot(adx, adz) > 1e-3f) {
                const float desired = std::atan2(adx, adz);
                const float limit = turnRate * (kPi / 180.0f) * eff_dt;
                const float turn = std::clamp(wrapAngle(desired - yaw), -limit, limit);
                if (std::abs(turn) > 1e-5f) {
                    applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw + turn);
                    any_npc_moved = true;
                    g_gpu_refit_pending = true;
                }
            }
        }
        if (!want_move || effective_move_speed <= 0.0f) {
            recordNpcStationary(rec.entity_id, pos, current_time_s);
            recordNpcMoved(rec.entity_id, false, {});
            continue;
        }

        // 2a. Calm patrol dwell / scanning / weather-driven shelter duty.
        const bool combat_or_alert = sees_target || alerted || npc.has_move_goal ||
                                     npc.state == "chase" || npc.state == "flee";
        const NpcDutyDecision duty = evaluateNpcPatrolDuty(
            scene, rec.entity_id, npc, atmos, pos, yaw, combat_or_alert, current_time_s);
        if (duty.hold_dwell) {
            const float diff = wrapAngle(duty.scan_yaw_rad - yaw);
            const float max_turn = 55.0f * (kPi / 180.0f) * eff_dt;
            const float turn = std::clamp(diff, -max_turn, max_turn);
            if (std::abs(turn) > 1e-5f) {
                applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw + turn);
                any_npc_moved = true;
                g_gpu_refit_pending = true;
            }
            recordNpcStationary(rec.entity_id, pos, current_time_s);
            recordNpcMoved(rec.entity_id, false, {});
            continue;
        }
        if (npc.state == "patrol" && !npc.waypoints.empty()) {
            const int wp_clamped = std::clamp(
                npc.waypoint_index, 0, static_cast<int>(npc.waypoints.size()) - 1);
            goal = npc.waypoints[static_cast<size_t>(wp_clamped)];
        }

        // 2b. Live PolicyBrain override when a trained MLP policy is attached to this NPC.
        float policy_move = 0.0f;
        float policy_turn = 0.0f;
        if (!retreat && rl().evaluateAttachedPolicy(
                scene, rec.entity_id, goal, player_feet, policy_move, policy_turn)) {
            const float turn_rad = turnRate * (kPi / 180.0f) * eff_dt;
            yaw = wrapAngle(yaw + policy_turn * turn_rad);
            const Vec3 pdir(std::sin(yaw), 0.0f, std::cos(yaw));
            const Vec3 prev_pos = pos;
            const float pstep = std::abs(policy_move) * effective_move_speed * eff_dt;
            const Vec3 step_dir = policy_move >= 0.0f ? pdir : Vec3(-pdir.x, 0.0f, -pdir.z);
            const NpcMoveResult pm = moveNpcWithAvoidance(
                scene, rec.entity_id, npc.character, tier_dec.tier, pos,
                step_dir, pstep, eff_dt, current_time_s, body_radius, body_height);
            const NpcProgressReport prog = updateNpcLocomotionProgress(
                rec.entity_id, npc, prev_pos, pos, goal, pstep > 1e-4f, pm.blocked,
                effective_move_speed, eff_dt, current_time_s);
            motion.speed = prog.smoothed_speed_mps;
            if (pm.moved && prog.is_moving_anim) {
                emitStep();
            }
            applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw);
            recordNpcMoved(rec.entity_id, prog.is_moving_anim, {});
            any_npc_moved = true;
            g_gpu_refit_pending = true;
            continue;
        }

        // 3. Pathfinding (NavGrid when baked, else direct steering).
        Vec3 steer_target = goal;
        if (navigation().isBaked()) {
            if (npc.current_path.empty() || current_time_s >= npc.next_repath_time_s) {
                std::vector<Vec3> path;
                std::string path_err;
                // Only trust the grid when it covers both ends. On a coarse grid that marks
                // the agent's room blocked, findPath snaps to the nearest open cell (another
                // room, a tunnel mouth) and drags the agent away from its own waypoints into
                // a wall. Direct steering plus the footprint probe is the safer fallback.
                const bool grid_covers = navigation().isWalkable(pos.x, pos.z) &&
                                         navigation().isWalkable(goal.x, goal.z);
                if (grid_covers && navigation().findPath(pos, goal, path, path_err) &&
                    !path.empty()) {
                    const bool currently_walkable = navigation().isWalkable(pos.x, pos.z);
                    npc.current_path = std::move(path);
                    npc.path_index = (currently_walkable && npc.current_path.size() > 1) ? 1 : 0;
                } else {
                    npc.current_path.clear();
                    npc.path_index = 0;
                }
                npc.next_repath_time_s =
                    current_time_s + (tier_dec.tier == NpcSimTier::Reduced ? 1.0 : 0.4);
            }
            if (npc.path_index < npc.current_path.size()) {
                steer_target = npc.current_path[npc.path_index];
                const Vec3 d = steer_target - pos;
                if (std::hypot(d.x, d.z) <= 0.45f && npc.path_index + 1 < npc.current_path.size()) {
                    ++npc.path_index;
                    steer_target = npc.current_path[npc.path_index];
                }
            }
        }

        // A* returns cell centres. Finish the final fraction directly for precise
        // commands, and accept a bounded cell error for patrol markers only.
        float patrolTolerance = 0.45f;
        if (navigation().isBaked() && npc.path_index < npc.current_path.size() &&
            npc.path_index + 1 == npc.current_path.size() &&
            std::hypot(steer_target.x - pos.x, steer_target.z - pos.z) <= 0.12f) {
            const float halfDiagonal = navigation().cellSize() * 0.7072f;
            if (npc.state == "patrol" && !npc.has_move_goal &&
                std::hypot(steer_target.x - goal.x, steer_target.z - goal.z) <= halfDiagonal) {
                patrolTolerance = std::clamp(halfDiagonal, 0.45f, 0.75f);
            }
            steer_target = goal;
        }
        Vec3 delta(steer_target.x - pos.x, 0.0f, steer_target.z - pos.z);
        const float dist_to_steer = delta.length();
        const float dist_to_goal = std::hypot(goal.x - pos.x, goal.z - pos.z);
        const float arrival = npc.state == "chase" ? npc.stop_distance : patrolTolerance;

        if (!retreat && dist_to_goal <= arrival) {
            npc.current_path.clear();
            npc.path_index = 0;
            if (npc.has_move_goal) {
                npc.has_move_goal = false;
                npc.state = (npc.walksRoute()) ? "patrol" : "idle";
                if (!npc.on_reach_event.empty() && !isNpcInternalGoal(rec.entity_id)) {
                    Event ev;
                    ev.type = npc.on_reach_event;
                    ev.target = rec.entity_id;
                    ev.time_s = current_time_s;
                    emitted.push_back(std::move(ev));
                }
            } else if (npc.state == "patrol" && !npc.waypoints.empty()) {
                if (npc.waypoint_index + 1 < static_cast<int>(npc.waypoints.size())) {
                    ++npc.waypoint_index;
                } else if (npc.loop_patrol) {
                    npc.waypoint_index = 0;
                } else {
                    npc.state = "idle";
                }
                onNpcReachedPatrolWaypoint(rec.entity_id, atmos, yaw, current_time_s);
                if (!npc.on_reach_event.empty()) {
                    Event ev;
                    ev.type = npc.on_reach_event;
                    ev.target = rec.entity_id;
                    ev.value = static_cast<float>(npc.waypoint_index);
                    ev.time_s = current_time_s;
                    emitted.push_back(std::move(ev));
                }
            }
            if (npc.state != "patrol") {
                recordNpcStationary(rec.entity_id, pos, current_time_s);
                recordNpcMoved(rec.entity_id, false, {});
            }
            continue;
        }

        if (dist_to_steer > 1e-4f) {
            const Vec3 dir = delta / dist_to_steer;
            const float heading = wrapAngle(std::atan2(dir.x, dir.z) - yaw);
            if (std::abs(heading) > 65.f * kPi / 180.f) {
                const float limit = turnRate * (kPi / 180.f) * eff_dt;
                applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos,
                             yaw + std::clamp(heading, -limit, limit));
                recordNpcStationary(rec.entity_id, pos, current_time_s);
                recordNpcMoved(rec.entity_id, false, {});
                any_npc_moved = true;
                g_gpu_refit_pending = true;
                continue;
            }
            const float step = (std::min)(dist_to_steer,
                effective_move_speed * eff_dt * std::cos(heading));
            const Vec3 prev_pos = pos;
            const NpcMoveResult move_res = moveNpcWithAvoidance(
                scene, rec.entity_id, npc.character, tier_dec.tier, pos,
                dir, step, eff_dt, current_time_s, body_radius, body_height);
            const NpcProgressReport prog = updateNpcLocomotionProgress(
                rec.entity_id, npc, prev_pos, pos, goal, true, move_res.blocked,
                effective_move_speed, eff_dt, current_time_s);
            motion.speed = prog.smoothed_speed_mps;

            std::vector<Vec3> fine_path;
            std::string fine_err;
            if (prog.request_fine_nav && tier_dec.tier == NpcSimTier::Full &&
                navigation().cellSize() > 0.35f &&
                navigation().findLocalFinePath(scene, pos, goal, fine_path, fine_err) &&
                !fine_path.empty()) {
                npc.current_path = std::move(fine_path);
                npc.path_index = (npc.current_path.size() > 1) ? 1 : 0;
                npc.next_repath_time_s = current_time_s + 1.2;
            } else if (prog.request_repath) {  // also when the fine tile was deferred
                npc.current_path.clear();
                npc.path_index = 0;
                npc.next_repath_time_s = current_time_s + 0.35;
            }

            if (prog.skip_waypoint && npc.state == "patrol" && !npc.waypoints.empty()) {
                const int count = static_cast<int>(npc.waypoints.size());
                if (npc.loop_patrol || npc.waypoint_index + 1 < count) {
                    npc.waypoint_index = (npc.waypoint_index + 1) % count;
                }
                npc.current_path.clear();
                npc.path_index = 0;
            } else if (!retreat && prog.abandon_goal && npc.has_move_goal) {
                npc.has_move_goal = false;
                npc.state = (npc.walksRoute()) ? "patrol" : "idle";
                npc.current_path.clear();
                npc.path_index = 0;
            }

            if (!move_res.moved) {
                // Even if movement is blocked by cover/barriers, turn toward the goal or sound
                // when investigating or alerted so the guard visually acquires the threat.
                if (npc.state == "move_to" || current_time_s < npc.alert_until_s) {
                    const float desired_yaw = std::atan2(dir.x, dir.z);
                    const float diff = wrapAngle(desired_yaw - yaw);
                    const float max_turn = turnRate * (kPi / 180.0f) * eff_dt;
                    const float turn = std::clamp(diff, -max_turn, max_turn);
                    if (std::abs(turn) > 1e-5f) {
                        applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw + turn);
                        any_npc_moved = true;
                        g_gpu_refit_pending = true;
                    }
                }
                recordNpcMoved(rec.entity_id, false, {});
                continue;
            }

            const Vec3 heading_dir =
                (move_res.move_dir.x * move_res.move_dir.x +
                 move_res.move_dir.z * move_res.move_dir.z) > 1e-4f
                    ? move_res.move_dir
                    : dir;
            const float desired_yaw = std::atan2(heading_dir.x, heading_dir.z);
            if (prog.is_moving_anim) {
                emitStep();
            }
            const float diff = wrapAngle(desired_yaw - yaw);
            const bool calm_turn = (npc.state == "patrol" && !sees_target) || move_res.used_avoidance;
            const float turn_rate_deg = calm_turn ? (std::min)(turnRate, 120.f) : turnRate;
            const float max_turn = turn_rate_deg * (kPi / 180.0f) * eff_dt;
            yaw += std::clamp(diff, -max_turn, max_turn);

            applyNpcPose(scene, rec.entity_id, meshes, local_foot, pos, yaw);
            recordNpcMoved(rec.entity_id, prog.is_moving_anim, {});
            any_npc_moved = true;
            g_gpu_refit_pending = true;
        }
    }
    if (any_npc_moved && BoneAttachment::hasAny()) {
        BoneAttachment::apply(scene);
    }
    pruneNpcSounds(current_time_s);
    tickNpcAnimations(entities);
}

void resetNpcRuntimeState() {
    NpcBlast::flights.clear();
    last_auto_bake_count = 0;
    auto_bake_wait_ticks = 0;
    retry_bake_at = 0;
    resetNpcDecisions();
    resetNpcBelief();
    clearNpcAnimationGate();
    npcAnimRuntime().clear();
    g_phys_configured.clear();
    g_death_clamped.clear();
    resetNpcLocomotionRuntime();
}

bool npcWorldPose(SceneData& scene, const std::string& entity_id, Vec3& feet, float& yaw) {
    std::string character_id;
    if (const auto* rec = components().find(entity_id)) {
        character_id = rec->npc_agent.character;
    }
    const auto meshes = collectNpcMeshes(scene, entity_id, character_id);
    if (meshes.empty()) {
        return false;
    }
    const Matrix4x4 final_mat = meshes[0]->transform->getFinal();
    feet = final_mat.transform_point(computeCombinedLocalFootCenter(meshes));
    yaw = extractYawRad(final_mat);
    return true;
}

nlohmann::json npcStatusJson(std::string_view entity_filter) {
    nlohmann::json agents = nlohmann::json::object();
    const auto snap = components().snapshot(entity_filter);
    if (snap.is_object() && snap.contains("entities") && snap["entities"].is_object()) {
        for (auto it = snap["entities"].begin(); it != snap["entities"].end(); ++it) {
            if (it.value().is_object() && it.value().contains("npc_agent")) {
                agents[it.key()] = it.value()["npc_agent"];
                const auto& runtime = npcAnimRuntime();
                if (const auto rt = runtime.find(it.key()); rt != runtime.end()) {
                    agents[it.key()]["animation"] = {{"pose", rt->second.pose},
                                                     {"clip", rt->second.clip},
                                                     {"transition_progress",
                                                      rt->second.transition_progress},
                                                     {"prone_eligible", rt->second.permitProne},
                                                     {"limping", rt->second.injury.limping},
                                                     {"retreating", rt->second.injury.retreating},
                                                     {"speed", rt->second.motion.appliedRate},
                                                     {"blend_s", rt->second.motion.lastBlend},
                                                     {"error", rt->second.error}};
                }
                const auto atmos = cachedNpcAtmosphere(it.key());
                agents[it.key()]["atmosphere"] = {
                    {"sheltered", atmos.sheltered},
                    {"sight_scale", atmos.sight_scale},
                    {"speed_scale", atmos.speed_scale},
                    {"spread_add_deg", atmos.spread_add_deg},
                    {"aim_time_scale", atmos.aim_time_scale},
                    {"ambient_noise", atmos.ambient_noise},
                    {"fog_extinction", atmos.fog_extinction},
                    {"precip_mm_h", atmos.precip_mm_h},
                    {"snow", atmos.snow},
                    {"hail", atmos.hail},
                    {"storm_intensity", atmos.storm_intensity},
                    {"temperature_c", atmos.temperature_c},
                    {"wind_mps", atmos.wind_mps},
                    {"night_factor", atmos.night_factor},
                    {"daylight", atmos.daylight},
                    {"shelter_urgency", atmos.shelter_urgency},
                    {"dwell_scale", atmos.dwell_scale},
                    {"weather_behavior", atmos.weather_behavior}
                };
                const auto heard = cachedNpcHearing(it.key());
                if (heard.last_heard_time_s > -1e8) {
                    agents[it.key()]["hearing"] = {
                        {"last_heard_time_s", heard.last_heard_time_s},
                        {"last_heard_type", heard.last_heard_type},
                        {"last_heard_level", heard.last_heard_level},
                        {"last_heard_pos", vec3ToJson(heard.last_heard_pos)}
                    };
                }
                agents[it.key()]["tactics"] = npcTacticsStatusJson(it.key(), runtimeClockSeconds());
                if (const auto rt = runtime.find(it.key()); rt != runtime.end()) {
                    agents[it.key()]["tactics"]["safety"] =
                        rt->second.safety.state(runtimeClockSeconds());
                }
                agents[it.key()]["locomotion"] = npcLocomotionStatusJson(it.key());
                agents[it.key()]["decision"] = npcDecisionStatus(it.key(), runtimeClockSeconds());
                agents[it.key()]["belief"] = npcBeliefStatus(it.key(), runtimeClockSeconds());
            }
        }
    }
    return nlohmann::json{
        {"count", agents.size()},
        {"nav_baked", navigation().isBaked()},
        {"player_rejected_probes", npcCrowd().playerRefused},
        {"sim_lod", npcSimLodStatusJson()},
        {"agents", std::move(agents)}
    };
}

bool setNpcGoal(const std::string& entity_id, const Vec3& goal, std::string& error) {
    if (!std::isfinite(goal.x) || !std::isfinite(goal.y) || !std::isfinite(goal.z)) {
        error = "invalid_npc_goal";
        return false;
    }
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    cancelNpcDecision(entity_id);
    rec->npc_agent.move_goal = goal;
    rec->npc_agent.has_move_goal = true;
    rec->npc_agent.state = "move_to";
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    rec->npc_agent.next_repath_time_s = 0.0;
    return true;
}

bool setNpcTalk(const std::string& entity_id, float seconds, const std::string& pose,
                std::string& error) {
    if (!std::isfinite(seconds) || seconds < 0.f || seconds > 600.f ||
        (pose != "talk" && pose != "point")) {
        error = "invalid_npc_talk";
        return false;
    }
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    rec->npc_agent.talk_pose = pose;
    rec->npc_agent.talk_until_s = seconds > 0.f ? runtimeClockSeconds() + seconds : -1e9;
    return true;
}

bool clearNpcGoal(const std::string& entity_id, std::string& error) {
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    cancelNpcDecision(entity_id);
    rec->npc_agent.has_move_goal = false;
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    rec->npc_agent.state = rec->npc_agent.walksRoute()
                               ? "patrol"
                               : "idle";
    return true;
}

bool setNpcState(const std::string& entity_id, const std::string& state, std::string& error) {
    if (!validNpcState(state)) {
        error = "invalid_npc_state: " + state;
        return false;
    }
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    cancelNpcDecision(entity_id);
    rec->npc_agent.state = state;
    if (state != "move_to") {
        rec->npc_agent.has_move_goal = false;
    }
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    return true;
}

bool setNpcWaypoints(const std::string& entity_id,
                     const std::vector<Vec3>& waypoints,
                     bool loop_patrol,
                     std::string& error) {
    if (waypoints.size() > kMaxNpcWaypoints) {
        error = "too_many_waypoints";
        return false;
    }
    for (const auto& point : waypoints) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
            error = "invalid_npc_waypoint_vec3";
            return false;
        }
    }
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    rec->npc_agent.waypoints = waypoints;
    rec->npc_agent.loop_patrol = loop_patrol;
    rec->npc_agent.waypoint_index = 0;
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    return true;
}

} // namespace Game
