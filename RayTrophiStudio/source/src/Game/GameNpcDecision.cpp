#include "GameNpcDecision.h"
#include "NpcDutyTeam.h"
#include "NpcBelief.h"

#include "Game/GameNavigation.h"
#include "Game/GameNpcPerception.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace Game {
namespace {

enum class Phase { Duty, Command, Track, Inspect, Scan, Return, FaceHome, Cover };

const char* phaseName(Phase value) {
    switch (value) {
        case Phase::Duty: return "duty";
        case Phase::Command: return "command";
        case Phase::Track: return "track";
        case Phase::Inspect: return "investigate";
        case Phase::Scan: return "scan";
        case Phase::Cover: return "cover_post";
        case Phase::Return: return "return";
        case Phase::FaceHome: return "face_home";
    }
    return "unknown";
}

struct Decision {
    Phase phase = Phase::Duty;
    bool initialized = false;
    bool visible = false;
    Vec3 home{0, 0, 0};
    Vec3 feet{0, 0, 0};
    Vec3 evidence{0, 0, 0};
    float home_yaw = 0;
    float scan_yaw = 0;
    double observed_at = -1;
    double deadline = 0;
    double scan_start = 0;
    double bid_at = -1;
    std::string group;
    std::string source = "none";
    std::string reason = "initial";
    int probes = 0;
    std::string coverId;
    double nextCover = 0;
};

// Give agents on a staggered simulation tick a chance to hear the same cue.
// One investigation at a time per explicitly tagged group.
struct Assignment {
    std::string owner;
    double opened = -1;
    double expires = -1;
    float distance = 0;
};

std::unordered_map<std::string, Decision> decisions;
std::unordered_map<std::string, Assignment> assignments;

float distanceXZ(const Vec3& a, const Vec3& b) {
    return std::hypot(a.x - b.x, a.z - b.z);
}

void release(const std::string& id, Decision& d) {
    d.bid_at = -1;
    const auto it = assignments.find(d.group);
    if (it != assignments.end() && it->second.owner == id) {
        assignments.erase(it);
    }
}

void setDestination(NpcAgentComponent& npc, const Vec3* point) {
    npc.current_path.clear();
    npc.path_index = 0;
    npc.next_repath_time_s = 0;
    npc.has_move_goal = point != nullptr;
    if (point) {
        npc.move_goal = *point;
        npc.state = "move_to";
    } else {
        npc.state = npc.role == "patrol" && !npc.waypoints.empty() ? "patrol" : "idle";
    }
}

void investigate(Decision& d, NpcAgentComponent& npc, const Vec3& feet, double now) {
    d.phase = Phase::Inspect;
    d.probes = 0;
    d.reason = "check_evidence";
    const float travel = distanceXZ(feet, d.evidence) / (std::max)(0.5f, npc.move_speed);
    d.deadline = now + std::clamp(travel + 5.0f, 6.0f, 24.0f);
    setDestination(npc, &d.evidence);
}

void resume(const std::string& id, Decision& d, NpcAgentComponent& npc, double now) {
    release(id, d);
    d.deadline = 0;
    setDestination(npc, nullptr);
    if (npc.role == "guard") {
        d.phase = Phase::Return;
        d.reason = "return_to_post";
        d.deadline = now + 30.0;
        setDestination(npc, &d.home);
    } else {
        d.phase = Phase::Duty;
        d.reason = "resume_route";
    }
}

} // namespace

void updateNpcDecision(const std::string& id, const std::vector<std::string>& tags,
                       NpcAgentComponent& npc, const Vec3& feet, float yaw,
                       bool visible, const Vec3& observed, bool heard, double now) {
    auto& d = decisions[id];
    if (!d.initialized) {
        d.initialized = true;
        d.home = feet;
        d.home_yaw = yaw;
    }
    d.feet = feet;
    d.visible = visible;
    std::string group;
    for (const auto& tag : tags) {
        if (tag.size() > 10 && tag.compare(0, 10, "npc_group:") == 0) {
            group = tag.substr(10);
            break;
        }
    }
    if (d.group != group) {
        release(id, d);
        d.group = group;
    }
    if (npc.role == "idle" || npc.role == "flee" || npc.role == "friend") {
        return;
    }
    auto* member = npcDutyTeam().find(id);
    if (member) {
        member->defending = false;
    }
    if (d.phase == Phase::Duty && npc.has_move_goal) {
        d.phase = Phase::Command;
        d.reason = "explicit_goal";
    }
    if (d.phase == Phase::Command) {
        if (npc.has_move_goal) {
            npc.state = "move_to";
            return;
        }
        d.phase = Phase::Duty;
        d.reason = "command_finished";
    }
    const bool fixed = member && member->duty == "post";
    if (member && visible) {
        if (now - member->lastContact > 0.35) {
            member->firstContact = now;
        }
        member->lastContact = now;
        member->contact = observed;
    }
    // An explicit patrol assignment only leaves the route on a designer command.
    // Do not create an investigation goal at the player's last position on loss.
    if (member && member->routeOnly()) {
        const bool defend = member->responding && visible;
        if (d.phase != Phase::Duty && d.phase != Phase::Track) {
            setDestination(npc, nullptr);
        }
        if (d.bid_at >= 0 || d.source == "sound") {
            release(id, d);
        }
        member->defending = defend;
        d.phase = defend ? Phase::Track : Phase::Duty;
        d.source = defend ? "vision" : "none";
        d.reason = defend ? "defend_sector" : "maintain_sector";
        d.deadline = 0;
        if (defend) {
            d.evidence = observed;
            d.observed_at = now;
            npc.state = "chase";
        } else {
            npc.state = npc.role == "patrol" && !npc.waypoints.empty() ? "patrol" : "idle";
        }
        return;
    }
    // Do not send another member to an incident already being handled.
    if (d.source == "sound" && NpcDutyTeam::handling(member, d.evidence) &&
        (d.bid_at >= 0 || d.phase == Phase::Inspect || d.phase == Phase::Scan)) {
        release(id, d);
        setDestination(npc, nullptr);
        d.phase = Phase::Duty;
        d.source = "none";
        d.reason = "maintain_sector";
        d.deadline = 0;
    }
    if (d.phase == Phase::Cover &&
        (!member || member->covering != d.coverId || !npc.has_move_goal || now >= d.deadline)) {
        setDestination(npc, nullptr);
        d.phase = Phase::Duty;
        d.reason = "resume_route";
        d.nextCover = now + 25.0;
    }
    if (fixed || (member && member->size > 1 && !member->responding &&
                  (visible || d.phase == Phase::Track || d.source == "vision"))) {
        if (d.phase != Phase::Duty && d.phase != Phase::Cover &&
            (fixed || d.source == "vision")) {
            release(id, d);
            setDestination(npc, nullptr);
            d.phase = Phase::Duty;
            d.deadline = 0;
        }
        if (d.phase == Phase::Duty) {
            npc.state = fixed ? "idle" : (npc.role == "patrol" ? "patrol" : "idle");
            d.reason = fixed ? "hold_post" : "maintain_sector";
            d.source = "none";
        }
        if (fixed || visible) {
            return;
        }
    }
    if (visible) {
        if (d.phase != Phase::Track) {
            release(id, d);
            setDestination(npc, nullptr);
        }
        d.phase = Phase::Track;
        d.evidence = observed;
        d.observed_at = now;
        d.deadline = 0;
        d.source = "vision";
        d.reason = "visible";
        npc.state = "chase";
        return;
    }
    if (d.phase == Phase::Track) {
        // The delayed lost event is independent of instantaneous visibility.
        investigate(d, npc, feet, now);
        // Head for where a moving contact was going. last_position stays the
        // last sighting; only the first destination is extrapolated.
        Vec3 predicted;
        if (npcBeliefPursuitPoint(id, now, predicted)) {
            setDestination(npc, &predicted);
            d.reason = "check_predicted";
        }
    }
    if (heard && npc.investigate_sounds && !npc.has_target_sight &&
        (!member || d.phase == Phase::Duty)) {
        const auto sound = cachedNpcHearing(id);
        if (NpcDutyTeam::handling(member, sound.last_heard_pos)) {
            d.reason = "maintain_sector";
            return;
        }
        if (d.group.empty()) {
            d.evidence = sound.last_heard_pos;
            d.observed_at = now;
            d.source = "sound";
            investigate(d, npc, feet, now);
        } else {
            auto& job = assignments[d.group];
            float distance = distanceXZ(feet, sound.last_heard_pos);
            if (member) {
                // Prefer the designated investigator and leave the coordinator
                // available when equally close colleagues can check the cue.
                distance *= member->duty == "scout" ? 0.55f : 1.f;
                if (member->leader == id && member->size > 1) {
                    distance += 3.f;
                }
            }
            if (now >= job.expires) {
                job = {id, now, now + 25.0, distance};
            } else if (now - job.opened < 0.2 && distance < job.distance) {
                job.owner = id;
                job.distance = distance;
            }
            if (now - job.opened < 0.2) {
                d.bid_at = job.opened;
                d.evidence = sound.last_heard_pos;
                d.observed_at = now;
                d.source = "sound";
                d.reason = "group_pending";
            }
        }
    }
    if (d.bid_at >= 0 && now - d.bid_at >= 0.2) {
        const auto it = assignments.find(d.group);
        if (it != assignments.end() && it->second.opened == d.bid_at &&
            it->second.owner == id && now < it->second.expires) {
            investigate(d, npc, feet, now);
            d.reason = "group_investigator";
        } else {
            d.reason = "maintain_duty";
        }
        d.bid_at = -1;
    }
    if (member && d.phase == Phase::Duty && d.bid_at < 0 &&
        !member->covering.empty() && now >= d.nextCover && !npc.has_target_sight) {
        d.coverId = member->covering;
        d.phase = Phase::Cover;
        d.reason = "relieve_absent_member";
        d.source = "team";
        d.deadline = now + 24.0;
        setDestination(npc, &member->coverPoint);
    }
    if (d.phase == Phase::Inspect || d.phase == Phase::Scan) {
        if (now >= d.deadline) {
            resume(id, d, npc, now);
            return;
        }
        if (d.phase == Phase::Inspect && !npc.has_move_goal) {
            d.phase = Phase::Scan;
            d.scan_start = now;
            d.scan_yaw = yaw;
            d.reason = "look_around";
        }
        if (d.phase == Phase::Scan && now - d.scan_start >= 1.5) {
            while (d.probes < 2) {
                const float side = d.probes++ == 0 ? 1.0f : -1.0f;
                Vec3 next = d.evidence;
                next.x += side * 1.8f * std::cos(d.scan_yaw);
                next.z -= side * 1.8f * std::sin(d.scan_yaw);
                if (!navigation().isWalkable(next.x, next.z)) {
                    continue;
                }
                d.phase = Phase::Inspect;
                d.reason = "nearby_check";
                setDestination(npc, &next);
                return;
            }
            resume(id, d, npc, now);
        }
    } else if (d.phase == Phase::Return && (!npc.has_move_goal || now >= d.deadline)) {
        setDestination(npc, nullptr);
        if (distanceXZ(feet, d.home) <= 0.6f) {
            d.phase = Phase::FaceHome;
            d.deadline = now + 4;
            d.reason = "restore_heading";
        } else {
            d.phase = Phase::Duty;
            d.reason = "post_unreachable";
            d.deadline = 0;
        }
    } else if (d.phase == Phase::FaceHome &&
               (now >= d.deadline || std::cos(yaw - d.home_yaw) > 0.9999f)) {
        d.phase = Phase::Duty;
        d.reason = "at_post";
        d.deadline = 0;
    }
}

bool npcScanHeading(const std::string& id, double now, float& yaw) {
    const auto it = decisions.find(id);
    if (it == decisions.end()) {
        return false;
    }
    const auto& d = it->second;
    if (d.phase == Phase::Scan) {
        yaw = d.scan_yaw + 0.85f * std::sin(static_cast<float>(now - d.scan_start) * 4.19f);
        return true;
    }
    if (d.phase == Phase::FaceHome) {
        yaw = d.home_yaw;
        return true;
    }
    if (d.phase == Phase::Duty && !d.visible && npcBeliefGlanceYaw(id, now, yaw)) {
        return true;
    }
    return false;
}

bool isNpcInternalGoal(const std::string& id) {
    const auto it = decisions.find(id);
    if (it == decisions.end()) {
        return false;
    }
    const auto& d = it->second;
    return d.phase == Phase::Return || d.phase == Phase::Cover ||
           (d.phase == Phase::Inspect && (d.probes > 0 || d.source == "vision"));
}

void cancelNpcDecision(const std::string& id) {
    const auto it = decisions.find(id);
    if (it != decisions.end()) {
        auto& d = it->second;
        release(id, d);
        d.phase = Phase::Duty;
        if (auto* member = npcDutyTeam().find(id)) {
            member->defending = false;
            member->responding = false;
            member->lastContact = -100;
        }
        d.reason = "cancelled";
        d.deadline = 0;
    }
}

void resetNpcDecisions() {
    npcDutyTeam() = NpcDutyTeam{};
    decisions.clear();
    assignments.clear();
}

nlohmann::json npcDecisionStatus(const std::string& id, double now) {
    const auto it = decisions.find(id);
    if (it == decisions.end()) {
        const auto team = npcDutyTeam().status(id);
        if (team.is_null()) {
            return nullptr;
        }
        return {{"team", team}, {"phase", "duty"}, {"reason", "pending"}};
    }
    const auto& d = it->second;
    const auto job = assignments.find(d.group);
    const bool active = job != assignments.end() && now < job->second.expires;
    return {
        {"team", npcDutyTeam().status(id)},
        {"phase", phaseName(d.phase)}, {"source", d.source}, {"reason", d.reason},
        {"visible_now", d.visible}, {"feet", {d.feet.x, d.feet.y, d.feet.z}},
        {"home", {d.home.x, d.home.y, d.home.z}},
        {"last_position", {d.evidence.x, d.evidence.y, d.evidence.z}},
        {"age_s", d.observed_at < 0 ? -1.0 : (std::max)(0.0, now - d.observed_at)},
        {"remaining_s", (std::max)(0.0, d.deadline - now)},
        {"group", d.group}, {"investigator", active ? job->second.owner : std::string{}}
    };
}

} // namespace Game
