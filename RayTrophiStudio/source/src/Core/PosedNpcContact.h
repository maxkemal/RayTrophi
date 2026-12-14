#pragma once

#include "AABB.h"
#include "Core/SkinnedImpactPoint.h"
#include "Core/ContactPoseScope.h"
#include "Game/GameComponents.h"
#include "../Physics/Jolt/JoltWorld.h"

#include <algorithm>

namespace AppRuntime {

// Controller colliders can keep the standing bind pose after animation changes.
// Resolve the visible contact against flat posed vertices, including the held
// final pose. Keep the nearest environment contact as the occlusion limit.
template<class Record, class ResolveName>
void resolvePosedContact(const SceneData* scene, RayTrophiSim::JoltIntegration::JoltWorld& world,
                         Record& record, ResolveName resolveName) {
    using namespace RayTrophiSim::JoltIntegration;
    const Ray ray(record.origin, record.direction);
    RaycastHit physics;
    bool blocked = world.raycast(record.origin, record.direction, record.distance, physics);
    std::string name = blocked ? resolveName(physics.body) : std::string{};
    bool replaceProxy = false;
    if (scene && !name.empty()) {
        const auto* actor = Game::components().find(name);
        if (actor && actor->npc_agent.enabled) {
            for (const auto& item : scene->world.objects) {
                const auto* mesh = dynamic_cast<const TriangleMesh*>(item.get());
                if (mesh && mesh->nodeName == name && mesh->hasSkinWeights()) {
                    replaceProxy = true;
                    break;
                }
            }
        }
    }
    if (replaceProxy) {
        const auto ignored = physics.body;
        blocked = world.raycastIgnoring(record.origin, record.direction, record.distance,
                                        ignored, physics);
        name = blocked ? resolveName(physics.body) : std::string{};
    }
    if (blocked) {
        record.hit = true;
        record.object = name;
        record.point = physics.point;
        record.normal = physics.normal;
        record.distance = physics.distance;
        SkinnedImpact::refine(scene, name, record.origin, record.direction,
                              record.point, record.normal, record.distance);
    }
    if (!scene) {
        return;
    }
    for (const auto& item : scene->world.objects) {
        auto* mesh = dynamic_cast<TriangleMesh*>(item.get());
        if (!mesh || !mesh->visible || !mesh->hasSkinWeights()) {
            continue;
        }
        const auto* actor = Game::components().find(mesh->nodeName);
        if (!actor || !actor->npc_agent.enabled) {
            continue;
        }
        ContactPoseScope::sync(*mesh);
        AABB bounds;
        if (!mesh->bounding_box(0.f, 0.f, bounds)) {
            continue;
        }
        // A conservative sphere also works for axis-parallel camera rays.
        const Vec3 center = (bounds.min + bounds.max) * .5f;
        const float t = std::clamp((center - record.origin).dot(record.direction),
                                   0.f, record.distance);
        if ((ray.at(t) - center).length_squared() >
            (bounds.max - center).length_squared()) {
            continue;
        }
        HitRecord hit;
        if (mesh->hit(ray, 0.001f, record.distance, hit)) {
            record.hit = true;
            record.object = mesh->nodeName;
            record.point = hit.point;
            record.normal = hit.normal;
            record.distance = hit.t;
        }
    }
}

} // namespace AppRuntime
