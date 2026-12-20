#pragma once

#include "Game/GameComponents.h"
#include "Game/GameNpcLocomotion.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace Game::NpcBlast {

// Kinematic agents share the normal swept capsule and floor constraints.
// Keep the ballistic offset separate from the navigation surface.
struct Flight {
    Vec3 velocity{0.f};
    float lift = 0.f;
    float elapsed = 0.f;
};

inline std::unordered_map<std::string, Flight> flights;

template<class Move, class Pose, class Yaw>
bool step(SceneData& scene, const EntityRecord& rec, float dt,
          Move move, Pose pose, Yaw yaw) {
    if (flights.empty()) {
        return false;
    }
    const auto it = flights.find(rec.entity_id);
    if (it == flights.end()) {
        return false;
    }
    const auto& npc = rec.npc_agent;
    const auto& geo = resolveCachedNpcGeometry(scene, rec.entity_id, npc.character);
    if (geo.meshes.empty()) {
        flights.erase(it);
        return false;
    }
    auto& flight = it->second;
    const auto matrix = geo.meshes.front()->transform->getFinal();
    Vec3 feet = matrix.transform_point(geo.local_foot);
    feet.y -= flight.lift;
    const float radius = npc.agent_radius > 0.f ? npc.agent_radius : geo.footprint_radius;
    const float height = npc.agent_height > 0.f ? npc.agent_height : geo.mesh_height;
    float remaining = (std::min)(dt, .1f);
    while (remaining > 0.f) {
        const float h = (std::min)(remaining, 1.f / 60.f);
        remaining -= h;
        flight.elapsed += h;
        auto& v = flight.velocity;
        if (!move(scene, rec.entity_id, feet, feet.x + v.x * h, feet.z + v.z * h,
                  npc.character, h, radius, height)) {
            v.x = v.z = 0.f;
        }
        flight.lift = (std::max)(0.f, flight.lift + h * (v.y - 4.905f * h));
        v.y -= 9.81f * h;
        const float damping = std::exp(-(flight.lift > 0.f ? 1.4f : 9.f) * h);
        v.x *= damping;
        v.z *= damping;
    }
    feet.y += flight.lift;
    pose(scene, rec.entity_id, geo.meshes, geo.local_foot, feet, yaw(matrix));
    if (flight.lift <= 0.f && (flight.elapsed > 1.1f ||
        std::hypot(flight.velocity.x, flight.velocity.z) < .15f)) {
        flights.erase(it);
    }
    return true;
}

} // namespace Game::NpcBlast
