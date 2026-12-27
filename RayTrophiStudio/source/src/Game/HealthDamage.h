#pragma once
#include "Game/GameComponents.h"
#include <algorithm>

namespace Game {
// Caller resolves the target and validates the amount.
inline bool damageHealth(HealthComponent& health, const std::string& entity_id,
                         float amount, double current_time_s, std::vector<Event>& emitted) {
    if (health.dead) {
        return true;
    }
    if (current_time_s < health.invulnerable_until_s) {
        return true;
    }
    health.current = (std::max)(0.0f, health.current - amount);
    if (health.invulnerable_s > 0.0f) {
        health.invulnerable_until_s = current_time_s + health.invulnerable_s;
    }
    if (!health.on_damage_event.empty()) {
        Event ev;
        ev.type = health.on_damage_event;
        ev.target = entity_id;
        ev.value = amount;
        ev.time_s = current_time_s;
        emitted.push_back(std::move(ev));
    }
    if (health.current <= 0.0f && !health.dead) {
        health.dead = true;
        if (!health.on_death_event.empty()) {
            Event ev;
            ev.type = health.on_death_event;
            ev.target = entity_id;
            ev.value = 0.0f;
            ev.time_s = current_time_s;
            emitted.push_back(std::move(ev));
        }
    }
    return true;
}
}
