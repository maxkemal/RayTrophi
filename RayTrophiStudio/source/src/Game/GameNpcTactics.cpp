#include "Game/GameNpcTactics.h"

#include "Game/GameComponents.h"
#include "Game/GameNpc.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace Game {
namespace {

constexpr double kDefaultHitHoldS = 0.65;
constexpr double kDefaultMeleeHoldS = 0.75;
constexpr double kMeleeCooldownS = 1.6;
constexpr double kUnderFireDurationS = 4.5;
constexpr double kManeuverPeriodS = 2.4;

struct TacticalRuntime {
    double hit_until_s = -1e9;
    double leg_cripple_until_s = -1e9;
    double melee_until_s = -1e9;
    double next_melee_s = -1e9;
    double under_fire_until_s = -1e9;
    double next_maneuver_s = -1e9;
    int strafe_dir = 1;
    bool crouching = false;
    bool moved_last_tick = false;
    std::string mode = "normal";
    std::string pose_override;
};

std::mutex g_tactics_mutex;
std::unordered_map<std::string, TacticalRuntime> g_tactics;

float poseHoldSeconds(const NpcAgentComponent& npc, const char* pose, float fallback) {
    if (npc.animations.is_object() && npc.animations.contains(pose)) {
        const auto& entry = npc.animations[pose];
        if (entry.is_object()) {
            return entry.value("hold_s", fallback);
        }
    }
    return fallback;
}

} // namespace

void observeNpcTacticsEvent(const Event& event) {
    if (event.type != "entity.damaged" || event.target.empty()) {
        return;
    }
    const auto* rec = components().find(event.target);
    if (!rec || !rec->npc_agent.enabled || !rec->npc_agent.tactics_enabled) {
        return;
    }
    if (rec->health.enabled && rec->health.dead) {
        return;
    }

    const double now = event.time_s;
    float hitHold = poseHoldSeconds(
        rec->npc_agent, "hit", static_cast<float>(kDefaultHitHoldS));
    if (event.other == "head") {
        hitHold *= 1.35f;
    }

    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    TacticalRuntime& rt = g_tactics[event.target];
    rt.hit_until_s = (std::max)(rt.hit_until_s, now + static_cast<double>(hitHold));
    if (event.other == "leg") {
        rt.leg_cripple_until_s = (std::max)(rt.leg_cripple_until_s, now + 2.5);
    }
    rt.under_fire_until_s = now + kUnderFireDurationS;
    rt.strafe_dir = -rt.strafe_dir;
    rt.next_maneuver_s = now + 0.35;
}

NpcTacticalDecision evaluateNpcTactics(const std::string& entity_id,
                                       const NpcAgentComponent& npc,
                                       const Vec3& npc_pos,
                                       bool has_target,
                                       bool sees_target,
                                       const Vec3& target_pos,
                                       float target_dist,
                                       double current_time_s,
                                       std::vector<Event>& emitted) {
    NpcTacticalDecision out;
    const auto* actor = components().find(entity_id);
    if (!npc.tactics_enabled || (actor && actor->health.enabled && actor->health.dead)) {
        return out;
    }

    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    TacticalRuntime& rt = g_tactics[entity_id];

    // 1. Active hit reaction holds movement briefly and plays HitReaction.
    if (current_time_s < rt.hit_until_s) {
        rt.mode = "hit";
        out.active = true;
        out.hold_position = true;
        out.face_target = has_target;
        out.pose_override = "hit";
        return out;
    }

    // 2. Active melee strike swing holds position and faces target.
    if (current_time_s < rt.melee_until_s) {
        rt.mode = "melee";
        out.active = true;
        out.hold_position = true;
        out.face_target = has_target;
        out.pose_override = "melee";
        return out;
    }

    if (!has_target || npc.state != "chase" || !sees_target) {
        rt.mode = "normal";
        rt.crouching = false;
        return out;
    }

    // 3. Close-quarters melee trigger (e.g. Pistol Whip < 2.0 m).
    if (npc.melee_range > 0.1f && target_dist <= npc.melee_range &&
        current_time_s >= rt.next_melee_s) {
        const float meleeHold = poseHoldSeconds(
            npc, "melee", static_cast<float>(kDefaultMeleeHoldS));
        rt.melee_until_s = current_time_s + static_cast<double>(meleeHold);
        rt.next_melee_s = current_time_s + kMeleeCooldownS;
        rt.mode = "melee";

        if (npc.melee_damage > 0.0f && !npc.target_entity.empty()) {
            std::string dmg_err;
            const auto first = emitted.size();
            (void)components().applyDamage(
                npc.target_entity, npc.melee_damage, current_time_s, emitted, dmg_err);
            for (auto i = first; i < emitted.size(); ++i) {
                emitted[i].other = entity_id;
            }
        }
        Event ev;
        ev.type = "npc.melee";
        ev.target = entity_id;
        ev.other = npc.target_entity;
        ev.position[0] = target_pos.x;
        ev.position[1] = target_pos.y;
        ev.position[2] = target_pos.z;
        ev.value = npc.melee_damage;
        ev.time_s = current_time_s;
        emitted.push_back(std::move(ev));

        out.active = true;
        out.hold_position = true;
        out.face_target = true;
        out.pose_override = "melee";
        return out;
    }

    // 4. Backpedal when target rushes too close (between melee_range and backpedal_distance).
    Vec3 to_target(target_pos.x - npc_pos.x, 0.0f, target_pos.z - npc_pos.z);
    const float flat_len = to_target.length();
    if (flat_len > 1e-4f) {
        to_target = to_target * (1.0f / flat_len);
    }

    if (npc.backpedal_distance > npc.melee_range &&
        target_dist < npc.backpedal_distance && flat_len > 1e-4f) {
        rt.mode = "backpedal";
        rt.crouching = false;
        out.active = true;
        out.override_move = true;
        out.face_target = true;
        out.desired_move_dir = Vec3(-to_target.x, 0.0f, -to_target.z);
        out.speed_scale = 0.72f;
        out.pose_override = "backpedal";
        return out;
    }

    // 5. Firefight tactics within engagement range (or while taking fire):
    // alternate between lateral strafe and crouched firing stance.
    const bool under_fire = current_time_s < rt.under_fire_until_s;
    const bool in_firefight = (target_dist <= npc.stop_distance + 1.5f) || under_fire;
    if (in_firefight && flat_len > 1e-4f) {
        if (current_time_s >= rt.next_maneuver_s) {
            rt.next_maneuver_s = current_time_s + kManeuverPeriodS;
            rt.crouching = !rt.crouching;
            if (!rt.crouching) {
                rt.strafe_dir = -rt.strafe_dir;
            }
        }

        if (rt.crouching) {
            rt.mode = "crouch";
            out.active = true;
            out.hold_position = true;
            out.face_target = true;
            out.pose_override = "crouch";
            return out;
        }

        // Lateral strafe perpendicular to target direction while facing target.
        const Vec3 right(to_target.z * static_cast<float>(rt.strafe_dir),
                         0.0f,
                         -to_target.x * static_cast<float>(rt.strafe_dir));
        const bool crippled = current_time_s < rt.leg_cripple_until_s;
        rt.mode = crippled ? "limp_strafe" : "strafe";
        out.active = true;
        out.override_move = true;
        out.face_target = true;
        out.desired_move_dir = right;
        out.speed_scale = crippled ? 0.36f : 0.65f;
        out.pose_override = "strafe";
        return out;
    }

    rt.mode = "normal";
    rt.crouching = false;
    return out;
}

void recordNpcMoved(const std::string& entity_id,
                    bool moved,
                    const std::string& pose_override) {
    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    TacticalRuntime& rt = g_tactics[entity_id];
    rt.moved_last_tick = moved;
    rt.pose_override = pose_override;
}

bool npcMovedLastTick(const std::string& entity_id) {
    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    const auto it = g_tactics.find(entity_id);
    return it != g_tactics.end() && it->second.moved_last_tick;
}

std::string npcTacticalPoseOverride(const std::string& entity_id, double current_time_s) {
    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    const auto it = g_tactics.find(entity_id);
    if (it == g_tactics.end()) {
        return {};
    }
    const auto& rt = it->second;
    if (current_time_s < rt.hit_until_s) {
        return "hit";
    }
    if (current_time_s < rt.melee_until_s) {
        return "melee";
    }
    return rt.pose_override;
}

nlohmann::json npcTacticsStatusJson(const std::string& entity_id, double current_time_s) {
    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    const auto it = g_tactics.find(entity_id);
    if (it == g_tactics.end()) {
        return nlohmann::json{
            {"mode", "normal"},
            {"under_fire", false},
            {"crouching", false},
            {"hit_reacting", false},
            {"strafe_dir", 1},
            {"melee_cooldown_s", 0.0}
        };
    }
    const auto& rt = it->second;
    return nlohmann::json{
        {"mode", rt.mode},
        {"under_fire", current_time_s < rt.under_fire_until_s},
        {"crouching", rt.crouching},
        {"hit_reacting", current_time_s < rt.hit_until_s},
        {"strafe_dir", rt.strafe_dir},
        {"melee_cooldown_s", (std::max)(0.0, rt.next_melee_s - current_time_s)}
    };
}

void resetNpcTactics() {
    std::lock_guard<std::mutex> lock(g_tactics_mutex);
    g_tactics.clear();
}

} // namespace Game
