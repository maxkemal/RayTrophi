#include "NpcBelief.h"
#include "NpcDutyTeam.h"

#include "Game/GameNavigation.h"
#include "Game/GameNpcPerception.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace Game {
namespace {

constexpr int kMemorySlots = 4;
constexpr float kVisionGainPerS = 1.4f;
constexpr float kDecayPerS = 0.12f;
constexpr float kStressDecayPerS = 0.05f;
constexpr float kPredictHorizonS = 1.8f;
constexpr float kMinPursuitSpeed = 0.5f;
constexpr float kMaxPursuitSpeed = 8.0f;
constexpr double kClueLifetimeS = 10.0;
constexpr double kGlanceDurationS = 2.2;
constexpr double kGlanceCooldownS = 5.0;

enum class Kind { Vision, Sound, Clue };

const char* kindName(Kind kind) {
    switch (kind) {
        case Kind::Vision: return "vision";
        case Kind::Sound: return "sound";
        case Kind::Clue: return "clue";
    }
    return "unknown";
}

struct Memory {
    bool valid = false;
    Kind kind = Kind::Vision;
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Vec3 vel{0.0f, 0.0f, 0.0f};
    float strength = 0.0f;
    double at = -1.0;
};

struct Belief {
    float suspicion = 0.0f;
    float stress = 0.0f;
    float hp_prev = 1.0f;
    int max_team = 1;
    double last_update = -1.0;
    double last_heard = -1e9;
    Vec3 feet{0.0f, 0.0f, 0.0f};
    double glance_until = -1.0;
    double glance_next = 0.0;
    unsigned last_clue = 0;
    unsigned clues_seen = 0;
    std::array<Memory, kMemorySlots> memory{};
};

struct Clue {
    unsigned serial = 0;
    Vec3 pos{0.0f, 0.0f, 0.0f};
    float radius = 12.0f;
    float severity = 0.5f;
    double at = 0.0;
};

std::unordered_map<std::string, Belief> beliefs;
std::vector<Clue> clues;
unsigned clueSerial = 0;

float distanceXZ(const Vec3& a, const Vec3& b) {
    return std::hypot(a.x - b.x, a.z - b.z);
}

const char* levelName(float suspicion) {
    if (suspicion >= 0.85f) {
        return "combat";
    }
    if (suspicion >= 0.60f) {
        return "alert";
    }
    if (suspicion >= 0.25f) {
        return "curious";
    }
    return "calm";
}

void remember(Belief& b, Kind kind, const Vec3& pos, float strength, double now) {
    Memory& head = b.memory[0];
    const bool refresh = head.valid && head.kind == kind &&
        now - head.at < 1.0 && distanceXZ(head.pos, pos) < 2.5f;
    if (!refresh) {
        for (int i = kMemorySlots - 1; i > 0; --i) {
            b.memory[static_cast<size_t>(i)] = b.memory[static_cast<size_t>(i - 1)];
        }
        head = Memory{};
    }
    if (head.valid && kind == Kind::Vision && head.kind == Kind::Vision) {
        const double dt = now - head.at;
        if (dt > 0.02) {
            const float inv = 1.0f / static_cast<float>(dt);
            Vec3 v((pos.x - head.pos.x) * inv, 0.0f, (pos.z - head.pos.z) * inv);
            const float speed = v.length();
            if (speed > kMaxPursuitSpeed) {
                v = v * (kMaxPursuitSpeed / speed);
            }
            head.vel = head.vel * 0.5f + v * 0.5f;
        }
    } else if (!head.valid) {
        head.vel = Vec3(0.0f, 0.0f, 0.0f);
    }
    head.valid = true;
    head.kind = kind;
    head.pos = pos;
    head.strength = std::max(head.strength, std::clamp(strength, 0.0f, 1.0f));
    head.at = now;
}

float confidence(const Memory& m, double now) {
    return m.valid ? m.strength * std::exp(-static_cast<float>(now - m.at) / 12.0f) : 0.0f;
}

void applyClues(const std::string& id, Belief& b, const Vec3& feet, double now) {
    clues.erase(std::remove_if(clues.begin(), clues.end(), [now](const Clue& c) {
        return now - c.at > kClueLifetimeS;
    }), clues.end());
    for (const auto& clue : clues) {
        if (clue.serial <= b.last_clue) {
            continue;
        }
        b.last_clue = clue.serial;
        if (distanceXZ(feet, clue.pos) > clue.radius) {
            continue;
        }
        ++b.clues_seen;
        b.suspicion = std::min(1.0f, b.suspicion + clue.severity * 0.6f);
        remember(b, Kind::Clue, clue.pos, clue.severity, now);
    }
    (void)id;
}

bool parsePoint(const nlohmann::json& j, Vec3& out) {
    if (!j.is_array() || j.size() != 3) {
        return false;
    }
    for (const auto& v : j) {
        if (!v.is_number()) {
            return false;
        }
    }
    out = Vec3(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
}

} // namespace

void updateNpcBelief(const NpcBeliefInput& in) {
    if (!in.id || in.id->empty()) {
        return;
    }
    const std::string& id = *in.id;
    auto& b = beliefs[id];
    const double now = in.now;
    const float dt = b.last_update < 0.0 ? 0.0f
        : static_cast<float>(std::clamp(now - b.last_update, 0.0, 0.5));
    b.last_update = now;
    b.feet = in.feet;

    if (in.visible) {
        const float range = std::max(1.0f, in.sight_range);
        const float closeness = 1.0f -
            0.5f * std::clamp(distanceXZ(in.feet, in.observed) / range, 0.0f, 1.0f);
        b.suspicion = std::min(1.0f, b.suspicion + kVisionGainPerS * closeness * dt);
        remember(b, Kind::Vision, in.observed, 1.0f, now);
    } else {
        b.suspicion = std::max(0.0f, b.suspicion - kDecayPerS * dt);
    }

    const NpcHearingRuntime heard = cachedNpcHearing(id);
    if (heard.last_heard_time_s > b.last_heard && heard.last_heard_time_s > -1e8) {
        b.last_heard = heard.last_heard_time_s;
        const float level = std::clamp(heard.last_heard_level, 0.0f, 1.0f);
        b.suspicion = std::min(1.0f, b.suspicion + 0.15f + 0.7f * level);
        remember(b, Kind::Sound, heard.last_heard_pos, level, now);
    }
    applyClues(id, b, in.feet, now);
    if (const auto* member = npcDutyTeam().find(id)) {
        b.max_team = std::max(b.max_team, member->size);
    }

    if (in.has_health) {
        if (in.hp_ratio < b.hp_prev) {
            b.stress = std::min(1.0f, b.stress + (b.hp_prev - in.hp_ratio) * 2.0f);
        }
        b.hp_prev = in.hp_ratio;
    }
    b.stress = std::max(0.0f, b.stress - kStressDecayPerS * dt);
}

bool npcBeliefPursuitPoint(const std::string& id, double now, Vec3& out) {
    const auto it = beliefs.find(id);
    if (it == beliefs.end()) {
        return false;
    }
    const Memory& m = it->second.memory[0];
    if (!m.valid || m.kind != Kind::Vision) {
        return false;
    }
    const float speed = m.vel.length();
    if (speed < kMinPursuitSpeed) {
        return false;
    }
    const float horizon = std::min(kPredictHorizonS,
                                   static_cast<float>(std::max(0.5, now - m.at + 0.5)));
    // Walk the prediction back toward the last sighting until it is walkable.
    for (int i = 0; i < 4; ++i) {
        const float scale = horizon * (1.0f - 0.25f * static_cast<float>(i));
        Vec3 p(m.pos.x + m.vel.x * scale, m.pos.y, m.pos.z + m.vel.z * scale);
        if (scale > 0.2f && navigation().isWalkable(p.x, p.z)) {
            out = p;
            return true;
        }
    }
    return false;
}

bool npcBeliefGlanceYaw(const std::string& id, double now, float& yaw) {
    const auto it = beliefs.find(id);
    if (it == beliefs.end()) {
        return false;
    }
    Belief& b = it->second;
    const Memory& m = b.memory[0];
    if (!m.valid || m.kind == Kind::Vision || now - m.at > 3.0 ||
        b.suspicion < 0.25f) {
        return false;
    }
    if (now >= b.glance_until) {
        if (now < b.glance_next) {
            return false;
        }
        b.glance_until = now + kGlanceDurationS;
        b.glance_next = b.glance_until + kGlanceCooldownS;
    }
    const float dx = m.pos.x - b.feet.x;
    const float dz = m.pos.z - b.feet.z;
    if (std::hypot(dx, dz) < 0.5f) {
        return false;
    }
    yaw = std::atan2(dx, dz);
    return true;
}

bool emitNpcClueFromJson(const nlohmann::json& config,
                         double now,
                         nlohmann::json& output,
                         std::string& error) {
    Clue clue;
    if (!config.contains("position") || !parsePoint(config["position"], clue.pos)) {
        error = "position must be [x, y, z]";
        return false;
    }
    if (config.contains("radius")) {
        if (!config["radius"].is_number()) {
            error = "radius must be a number";
            return false;
        }
        clue.radius = config["radius"].get<float>();
    }
    if (config.contains("severity")) {
        if (!config["severity"].is_number()) {
            error = "severity must be a number";
            return false;
        }
        clue.severity = config["severity"].get<float>();
    }
    if (!(clue.radius > 0.0f && clue.radius <= 500.0f)) {
        error = "radius must be in (0, 500]";
        return false;
    }
    if (!(clue.severity > 0.0f && clue.severity <= 1.0f)) {
        error = "severity must be in (0, 1]";
        return false;
    }
    clue.serial = ++clueSerial;
    clue.at = now;
    clues.push_back(clue);
    const bool investigate = !config.contains("investigate") ||
        !config["investigate"].is_boolean() || config["investigate"].get<bool>();
    if (investigate) {
        NpcSoundStimulus sound;
        sound.position = clue.pos;
        sound.radius_m = clue.radius;
        sound.loudness = clue.severity;
        sound.category = "clue";
        sound.source_entity = "clue";
        sound.time_s = now;
        emitNpcSound(sound);
    }
    output = {{"serial", clue.serial}, {"radius", clue.radius},
              {"severity", clue.severity}, {"investigate", investigate}};
    return true;
}

nlohmann::json npcBeliefStatus(const std::string& id, double now) {
    const auto it = beliefs.find(id);
    if (it == beliefs.end()) {
        return nullptr;
    }
    const Belief& b = it->second;
    float teamFactor = 1.0f;
    if (const auto* member = npcDutyTeam().find(id)) {
        teamFactor = std::clamp(static_cast<float>(member->size) /
                                static_cast<float>(std::max(1, b.max_team)), 0.0f, 1.0f);
    }
    const float morale = std::clamp(1.0f - 0.5f * b.stress - 0.5f * (1.0f - teamFactor),
                                    0.0f, 1.0f);
    nlohmann::json mem = nlohmann::json::array();
    for (const auto& m : b.memory) {
        if (!m.valid) {
            continue;
        }
        mem.push_back({{"kind", kindName(m.kind)},
                       {"position", {m.pos.x, m.pos.y, m.pos.z}},
                       {"velocity", {m.vel.x, m.vel.z}},
                       {"confidence", confidence(m, now)},
                       {"age_s", std::max(0.0, now - m.at)}});
    }
    nlohmann::json out = {{"suspicion", b.suspicion}, {"level", levelName(b.suspicion)},
                          {"stress", b.stress}, {"morale", morale},
                          {"clues_seen", b.clues_seen}, {"memories", std::move(mem)}};
    Vec3 predicted;
    if (npcBeliefPursuitPoint(id, now, predicted)) {
        out["predicted_position"] = {predicted.x, predicted.y, predicted.z};
    }
    return out;
}

void resetNpcBelief() {
    beliefs.clear();
    clues.clear();
    clueSerial = 0;
}

} // namespace Game
