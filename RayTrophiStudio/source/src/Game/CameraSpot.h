#pragma once

#include "Camera.h"
#include "Light.h"
#include "globals.h"
#include "scene_data.h"

#include <memory>
#include <string>

namespace Game::CameraSpot {

// One view per game runtime. The light remains owned by the scene.
struct Binding {
    std::weak_ptr<Light> light;
    Vec3 original_position;
    Vec3 original_direction;
    Vec3 offset;
    float original_intensity = 0.0f;
    float focus = 5.0f;
    bool original_visible = false;
};

inline Binding& binding() {
    static Binding active;
    return active;
}

inline void reset() {
    auto& active = binding();
    if (auto light = active.light.lock()) {
        light->position = active.original_position;
        light->direction = active.original_direction;
        light->intensity = active.original_intensity;
        light->visible = active.original_visible;
        g_lights_dirty = true;
    }
    active = {};
}

inline bool pose(const SceneData& scene, const Vec3& offset, float focus,
                 Vec3& position, Vec3& direction) {
    if (!scene.camera) {
        return false;
    }
    const auto& camera = *scene.camera;
    const Vec3 axis = camera.lookat - camera.lookfrom;
    if (!(axis.length_squared() > 1.e-10f)) {
        return false;
    }
    const Vec3 forward = axis.normalize();
    const Vec3 side = forward.cross(camera.vup);
    if (!(side.length_squared() > 1.e-10f)) {
        return false;
    }
    const Vec3 right = side.normalize();
    const Vec3 up = right.cross(forward);
    position = camera.lookfrom + right * offset.x + up * offset.y + forward * offset.z;
    direction = (camera.lookfrom + forward * focus - position).normalize();
    return true;
}

inline void tick(const SceneData& scene) {
    const auto& active = binding();
    auto light = active.light.lock();
    if (!light || !light->visible || light->intensity <= 0.0f) {
        return;
    }
    Vec3 position, direction;
    if (!pose(scene, active.offset, active.focus, position, direction)) {
        return;
    }
    if ((position - light->position).length_squared() > 1.e-8f ||
        (direction - light->direction).length_squared() > 1.e-9f) {
        light->position = position;
        light->direction = direction;
        g_lights_dirty = true;
    }
}

inline bool apply(SceneData& scene, const std::string& name, const std::string& mode,
                  const Vec3& offset, float focus, float intensity, std::string& error) {
    std::shared_ptr<Light> target;
    for (const auto& light : scene.lights) {
        if (light && light->nodeName == name) {
            target = light;
            break;
        }
    }
    if (!target || target->type() != LightType::Spot) {
        error = "camera_spot_requires_named_spot";
        return false;
    }
    auto& active = binding();
    const bool attached = active.light.lock() == target;
    if (mode == "off" || (mode == "toggle" && attached)) {
        if (attached) {
            reset();
        }
        return true;
    }
    Vec3 position, direction;
    if (!pose(scene, offset, focus, position, direction)) {
        error = "camera_spot_invalid_camera";
        return false;
    }
    if (!attached) {
        reset();
        active.light = target;
        active.original_position = target->position;
        active.original_direction = target->direction;
        active.original_intensity = target->intensity;
        active.original_visible = target->visible;
    }
    active.offset = offset;
    active.focus = focus;
    target->position = position;
    target->direction = direction;
    target->visible = true;
    target->intensity = intensity;
    g_lights_dirty = true;
    return true;
}

} // namespace Game::CameraSpot
