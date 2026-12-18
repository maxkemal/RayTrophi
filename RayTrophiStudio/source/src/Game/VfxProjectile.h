#pragma once

#include "Game/TransientVfx.h"
#include "Game/VfxAsset.h"
#include "Core/PlayerCharacterController.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "scene_data.h"
#ifndef RT_PLAYER
#include "Api/RtApiScene.h"
#endif
#include <algorithm>

namespace Game::TransientVfx {

// The flight and impact share one pool slot. Never retain a world pointer or
// invoke a physics query from the renderer's wall-clock preview refresh.
struct VfxProjectile {
    using World = RayTrophiSim::JoltIntegration::JoltWorld;
    using Hit = RayTrophiSim::JoltIntegration::RaycastHit;

    Vec3 origin{0.f};
    Vec3 velocity{0.f};
    Vec3 normal{0.f};
    float impactRadius = 1.25f;
    float hitTime = -1.f;
    bool sceneRay = false;
    std::shared_ptr<const Asset> gas;
    std::shared_ptr<const Asset> grains;
    std::string gasIssue;
    std::string grainIssue;

    static void loadClip(const char* path, uint32_t kind, std::shared_ptr<const Asset>& clip,
                         std::string& issue) {
        if (auto reason = openAsset(path, clip)) {
            issue = reason;
        } else if (clip->kind != kind || clip->loop || clip->stream) {
            issue = "vfx_invalid_impact_clip";
            clip.reset();
        }
    }

    void loadImpact() {
        loadClip("fx/plasma/gas.rtvfx", 2u, gas, gasIssue);
        loadClip("fx/plasma/dem.rtvfx", 9u, grains, grainIssue);
    }

    static World* world(const SceneData* scene) {
        auto* w = AppRuntime::characterController().collisionWorld();
        if (w && w->isInitialized()) {
            return w;
        }
        w = scene && scene->rigid_body_system ? scene->rigid_body_system->sharedWorld() : nullptr;
        return w && w->isInitialized() ? w : nullptr;
    }

    void sweep(World& w, float radius, float start, float end) {
        const float speed = velocity.length();
        Hit hit;
        if (end > start && w.sphereCast(origin + velocity * start, radius,
                                        velocity / speed, speed * (end - start), hit)) {
            hitTime = std::clamp(start + hit.distance / speed, start, end);
            normal = hit.normal.length_squared() > 1.e-8f
                ? hit.normal : velocity * (-1.f / speed);
        }
    }

    bool prepare(Instance& fx, const nlohmann::json& action, const SceneData* scene) {
        origin = Vec3(fx.center[0], fx.center[1], fx.center[2]);
        const auto v = action.at("velocity").get<std::array<float, 3>>();
        velocity = Vec3(v[0], v[1], v[2]);
        fx.wind = v;
        impactRadius = action.value("impact_radius", 1.25f);
        if (auto* w = world(scene)) {
            if (fx.preview) {
                sweep(*w, fx.radius, 0.f, fx.duration);
            }
            return true;
        }
#ifndef RT_PLAYER
        if (fx.preview) {
            rtapi::RaycastHit hit;
            if (!rtapi::raycastScene(origin, velocity, "mesh_and_terrain", hit).ok) {
                return false;
            }
            sceneRay = true;
            if (hit.hit && hit.kind != "ground_plane") {
                const float t = (std::max)(0.f, hit.distance - fx.radius) / velocity.length();
                if (t <= fx.duration) {
                    hitTime = t;
                    normal = hit.normal.length_squared() > 1.e-8f
                        ? hit.normal.normalize() : velocity.normalize() * -1.f;
                }
            }
            return true;
        }
#endif
        return false;
    }

    void step(Instance& fx, float previous, const SceneData* scene) {
        if (fx.age < 0.f) {
            return;
        }
        if (!fx.preview) {
            auto* w = world(scene);
            if (!w) {
                fx.age = fx.duration;
                return;
            }
            sweep(*w, fx.radius, (std::max)(0.f, previous), (std::min)(fx.age, fx.duration));
        }
        const bool impact = hitTime >= 0.f && hitTime <= fx.age;
        Vec3 point = origin + velocity * (impact ? hitTime : fx.age);
        if (impact) {
            // Position the plume just outside the struck surface, including on a long frame.
            point += normal * (.18f * impactRadius - fx.radius);
            fx.kind = 2u;
            fx.age -= hitTime;
            fx.duration = .92f;
            fx.heatDistortion = .85f;
            if (gas) {
                fx.asset = gas;
                fx.assetPath = gas->path;
                fx.playback = "cache";
            }
            fx.radius = impactRadius;
            fx.wind = {normal.x * .45f, normal.y * .45f, normal.z * .45f};
            fx.particles = fx.quality == "low" ? 24u : 64u;
            fx.embers = fx.quality == "low" ? 6u : 18u;
            fx.lightGain = (std::min)(4.f, fx.lightGain * 1.8f);
        }
        fx.center = {point.x, point.y, point.z};
    }
};

} // namespace Game::TransientVfx
