#pragma once

#include "Game/GameEvents.h"
#include "Game/GameNpc.h"
#include "Game/GameModule.h"
#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

struct SceneData;

namespace Game {

struct InteractionTarget;

struct InteractableComponent {
    bool enabled = false;
    float radius = 2.5f;
    float cone_deg = 60.0f;
    std::string prompt;
    double cooldown_s = 0.25;
    std::string event_name = "interaction.use";
    nlohmann::json payload = nlohmann::json::object();
    bool reach_animation = false;
    double last_used_s = -1e9;
};

struct TriggerVolumeComponent {
    bool enabled = false;
    std::string shape = "box"; // "box" | "sphere" | "capsule"
    Vec3 center{0.0f};
    Vec3 half_extents{1.0f, 1.0f, 1.0f};
    float radius = 1.0f;
    float half_height = 1.0f;
    bool local_to_entity = true;
    std::vector<std::string> filter_tags;
    // When true, rigid bodies of the physics world entering/leaving the volume also raise
    // on_enter_event/on_exit_event (target = this entity, other = body name). Authored.
    bool detect_bodies = false;
    // Runtime only: bodies currently inside (by scene node name).
    std::set<std::string> bodies_inside;
    std::string on_enter_event = "zone.enter";
    std::string on_exit_event = "zone.exit";
    bool player_inside = false;
    // Optional press feedback: while the player is inside, the entity translation eases
    // to base + press_offset over press_time_s and eases back on exit. Authored.
    Vec3 press_offset{0.0f};
    float press_time_s = 0.1f;
    // Runtime only (never authored): 0 = rest, 1 = fully pressed; base captured at press start.
    float press_amount = 0.0f;
    Vec3 press_base{0.0f};
    bool press_base_valid = false;
};

struct MoverComponent {
    bool enabled = false;
    std::vector<Vec3> targets;
    float duration_s = 2.0f;
    bool loop = false;
    bool ping_pong = true;
    bool active = true;
    int segment_index = 0;
    float elapsed_s = 0.0f;
    int direction = 1;
};

struct HealthComponent {
    bool enabled = false;
    float current = 100.0f;
    float max = 100.0f;
    float invulnerable_s = 0.0f;
    std::string on_damage_event = "entity.damaged";
    std::string on_death_event = "entity.died";
    double invulnerable_until_s = -1e9;
    bool dead = false;
};

struct EntityRecord {
    std::string entity_id;
    InteractableComponent interactable;
    TriggerVolumeComponent trigger_volume;
    MoverComponent mover;
    HealthComponent health;
    NpcAgentComponent npc_agent;
    std::vector<std::string> tags;
};

class EntityComponentRegistry {
public:
    bool configureFromJson(const nlohmann::json &spec, std::string &error);
    bool setEntity(const std::string &entity_id, const nlohmann::json &spec, std::string &error);
    bool removeEntity(std::string_view entity_id);
    void clear();
    bool empty() const;
    std::uint64_t revision() const { return revision_; }

    const EntityRecord *find(std::string_view entity_id) const;
    EntityRecord *findMutable(std::string_view entity_id);
    const MoverComponent *findMoverPath(SceneData &scene,
                                        std::string_view entity_id) const;
    void visitMoverPaths(SceneData &scene,
                         const std::function<void(const EntityRecord &)> &visit) const;
    void visitNpcAgents(const std::function<void(const EntityRecord &)> &visit) const;

    bool hasTag(std::string_view entity_id, std::string_view tag) const;
    bool addTag(const std::string &entity_id, const std::string &tag, std::string &error);
    bool removeTag(std::string_view entity_id, std::string_view tag);
    bool isPlayerInZone(std::string_view entity_id) const;

    bool applyDamage(const std::string &entity_id, float amount, double current_time_s,
                     std::vector<Event> &emitted, std::string &error);
    bool heal(const std::string &entity_id, float amount, std::string &error);

    void tick(SceneData &scene, double dt, double current_time_s, const Vec3 *player_feet,
              std::vector<Event> &emitted);

    void visitInteractables(SceneData &scene,
                            const std::function<void(const InteractionCandidate &)> &visit);
    bool activateInteractable(SceneData &scene, const InteractionTarget &target,
                              double current_time_s);

    nlohmann::json snapshot(std::string_view entity_filter = {}) const;
    nlohmann::json toAuthoredJson() const;

private:
    std::map<std::string, EntityRecord, std::less<>> entities_;
    std::vector<std::string> interactable_index_;
    std::uint64_t revision_ = 1;

    void rebuildInteractableIndex();
    static bool parseEntitySpec(const std::string &entity_id, const nlohmann::json &spec,
                                EntityRecord &out, std::string &error);
    static nlohmann::json serializeEntity(const EntityRecord &rec, bool include_runtime);
};

EntityComponentRegistry &components();

} // namespace Game
