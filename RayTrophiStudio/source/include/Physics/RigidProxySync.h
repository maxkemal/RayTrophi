#pragma once

#include "ParticleSimulation.h"
#include "RigidBodySystem.h"
#include "PerfProfile.h"

#include <string>
#include <vector>

namespace RayTrophiSim::RigidProxySync {

// Keep profiler keys bounded even for named domains and user-authored sources.
inline void recordConfigChange(const std::string& part) {
    const char* tag = "sim.timeline.changed.other";
    if (part == "rigid bodies") {
        tag = "sim.timeline.changed.bodies";
    } else if (part == "emitters / colliders") {
        tag = "sim.timeline.changed.particles";
    } else if (part == "gas volumes / fluid objects / force fields") {
        tag = "sim.timeline.changed.world";
    } else if (part == "flow sources") {
        tag = "sim.timeline.changed.sources";
    }
    rtperf::recordFast(tag, 0.0);
}

// The fit is a property of the scene node. Every particle system must see the
// same live bounds. Never reuse a fit across steps or a change of transform.
template<class Scene>
ParticleColliderDesc fit(Scene& scene, const RigidBodyObject& body,
                         const std::string& proxyName) {
    ParticleColliderDesc desc;
    desc.source_mode = ParticleColliderSourceMode::ObjectOBB;
    desc.source_name = body.source_name;
    desc.enabled = body.enabled;
    desc.restitution = body.restitution;
    desc.friction = body.friction;
    desc.thickness = 0.02f;
    scene.fitParticleColliderToObjectBounds(desc, body.source_name, true);
    desc.name = proxyName;
    return desc;
}

template<class Scene>
void sync(Scene& scene) {
    RTPERF_FRAME_SCOPE("sim.timeline.proxy_sync");
    std::vector<ParticleSimulationSystem*> systems;
    systems.reserve(scene.particle_systems.size());
    for (auto& entry : scene.particle_systems) {
        if (entry.runtime) {
            systems.push_back(entry.runtime.get());
        }
    }

    for (auto& body : scene.rigid_bodies) {
        if (!body.enabled || body.kind != BodyKind::Rigid) {
            scene.removeRigidBodyProxyColliders(body.source_name);
            continue;
        }

        // Do not allocate the proxy name inside the body x collider scan.
        // A named binding wins across ALL systems, then the first source
        // match. In the absence of either, the last proxy supplies physics.
        const auto name = scene.rigidBodyProxyColliderName(body.source_name);
        const ParticleColliderDesc* byName = nullptr;
        const ParticleColliderDesc* bySource = nullptr;
        const ParticleColliderDesc* lastProxy = nullptr;
        for (auto* system : systems) {
            for (const auto& c : system->colliders()) {
                const bool sameSource = c.source_name == body.source_name;
                if (sameSource && c.name == name) {
                    lastProxy = &c;
                    if (!body.source_name.empty()) {
                        continue;
                    }
                }
                if (!c.enabled) {
                    continue;
                }
                if (!body.collider_name.empty() && c.name == body.collider_name) {
                    byName = &c;
                    break;
                }
                if (!bySource && sameSource && !body.source_name.empty()) {
                    bySource = &c;
                }
            }
            if (byName) {
                break;
            }
        }

        if (const auto* authored = byName ? byName : bySource) {
            // Removing a proxy may invalidate the selected element.
            body.collider_name = authored->name;
            body.friction = authored->friction;
            body.restitution = authored->restitution;
            scene.removeRigidBodyProxyColliders(body.source_name);
            continue;
        }
        if (lastProxy) {
            body.friction = lastProxy->friction;
            body.restitution = lastProxy->restitution;
        }
        body.collider_name = name;
        if (systems.empty() || body.source_name.empty()) {
            continue;
        }
        const auto desc = fit(scene, body, name);
        for (auto* system : systems) {
            bool found = false;
            for (auto& c : system->colliders()) {
                if (c.source_name == body.source_name && c.name == name) {
                    c = desc;
                    found = true;
                    break;
                }
            }
            if (!found) {
                system->addCollider(desc);
            }
        }
    }
}

} // namespace RayTrophiSim::RigidProxySync
