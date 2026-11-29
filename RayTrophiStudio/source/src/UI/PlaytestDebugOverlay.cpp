#include "UI/PlaytestDebugOverlay.h"

#include "../Physics/Jolt/JoltWorld.h"
#include "AABB.h"
#include "Camera.h"
#include "Game/GameComponents.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "UIContext.h"
#include "Vec3.h"
#include "globals.h"
#include "imgui.h"
#include "scene_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>

namespace PlaytestDebugOverlay {
namespace {

struct Projection {
    const Camera& camera;
    Vec3 forward;
    Vec3 right;
    Vec3 up;
    float width;
    float height;
    float aspect;

    bool point(const Vec3& world, ImVec2& screen) const {
        const Vec3 delta = world - camera.lookfrom;
        const float depth = delta.dot(forward);
        if (!camera.orthographic && depth <= 0.01f) return false;
        const float tangent = std::tan(camera.vfov * 3.14159265359f / 360.0f);
        const float half_height = camera.orthographic
            ? std::max(0.0001f, camera.ortho_height) * 0.5f
            : depth * tangent;
        if (!std::isfinite(half_height) || half_height <= 1.0e-8f) return false;
        screen = ImVec2(
            (delta.dot(right) / (half_height * aspect) * 0.5f + 0.5f) * width,
            (0.5f - delta.dot(up) / half_height * 0.5f) * height);
        return std::isfinite(screen.x) && std::isfinite(screen.y);
    }

    float radius(const Vec3& center, float world_radius) const {
        ImVec2 a;
        ImVec2 b;
        if (!point(center, a) || !point(center + right * world_radius, b)) return 0.0f;
        return std::min(500.0f, std::hypot(b.x - a.x, b.y - a.y));
    }
};

std::optional<Projection> projectionFor(const UIContext& context) {
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    if (!context.scene.camera || size.x <= 0.0f || size.y <= 0.0f) {
        return std::nullopt;
    }
    const Camera& camera = *context.scene.camera;
    const Vec3 forward = (camera.lookat - camera.lookfrom).normalize();
    const Vec3 right = forward.cross(camera.vup).normalize();
    const Vec3 up = right.cross(forward).normalize();
    const float aspect = image_height > 0
        ? static_cast<float>(image_width) / static_cast<float>(image_height)
        : size.x / size.y;
    if (!std::isfinite(aspect) || aspect <= 0.0f) {
        return std::nullopt;
    }
    return Projection{camera, forward, right, up, size.x, size.y, aspect};
}

void drawAabb(ImDrawList& draw, const Projection& projection,
              const Vec3& minimum, const Vec3& maximum, ImU32 color) {
    const std::array<Vec3, 8> corners = {
        Vec3(minimum.x, minimum.y, minimum.z), Vec3(maximum.x, minimum.y, minimum.z),
        Vec3(maximum.x, maximum.y, minimum.z), Vec3(minimum.x, maximum.y, minimum.z),
        Vec3(minimum.x, minimum.y, maximum.z), Vec3(maximum.x, minimum.y, maximum.z),
        Vec3(maximum.x, maximum.y, maximum.z), Vec3(minimum.x, maximum.y, maximum.z)};
    std::array<ImVec2, 8> screen{};
    std::array<bool, 8> visible{};
    for (std::size_t i = 0; i < corners.size(); ++i) visible[i] = projection.point(corners[i], screen[i]);
    constexpr int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},
                                  {0,4},{1,5},{2,6},{3,7}};
    for (const auto& edge : edges) {
        if (visible[edge[0]] && visible[edge[1]]) draw.AddLine(screen[edge[0]], screen[edge[1]], color, 1.5f);
    }
}

bool objectBounds(SceneData& scene, const std::string& name, Vec3& minimum, Vec3& maximum) {
    const TriangleMesh* mesh = scene.getFlatNodeMesh(name);
    if (!mesh) return false;
    AABB bounds;
    if (!mesh->bounding_box(0.0f, 0.0f, bounds)) return false;
    minimum = bounds.min;
    maximum = bounds.max;
    return true;
}

void drawColliderOverlay(ImDrawList& draw, const Projection& projection, SceneData& scene) {
    const auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    for (const auto& body : scene.rigid_bodies) {
        if (!body.enabled || body.kind != RayTrophiSim::BodyKind::Rigid) {
            continue;
        }
        Vec3 minimum;
        Vec3 maximum;
        if (world && body.created && world->getBodyWorldBounds(body.handle, minimum, maximum)) {
            drawAabb(draw, projection, minimum, maximum, IM_COL32(255, 180, 55, 205));
        } else if (!body.source_name.empty() &&
                   objectBounds(scene, body.source_name, minimum, maximum)) {
            drawAabb(draw, projection, minimum, maximum, IM_COL32(255, 180, 55, 100));
        }
    }
}

void drawTriggerOverlay(ImDrawList& draw, const Projection& projection, SceneData& scene) {
    const auto authored = Game::components().toAuthoredJson();
    for (auto it = authored.begin(); it != authored.end(); ++it) {
        const Game::EntityRecord* record = Game::components().find(it.key());
        if (!record || !record->trigger_volume.enabled) continue;
        const auto& trigger = record->trigger_volume;
        Vec3 center = trigger.center;
        if (trigger.local_to_entity) {
            const TriangleMesh* mesh = scene.getFlatNodeMesh(it.key());
            if (mesh && mesh->transform) {
                center = mesh->transform->getFinal().transform_point(center);
            }
        }
        if (trigger.shape == "sphere") {
            ImVec2 point;
            if (projection.point(center, point)) {
                draw.AddCircle(point, projection.radius(center, trigger.radius),
                               IM_COL32(255, 80, 180, 210), 24, 1.5f);
            }
        } else {
            const Vec3 extents = trigger.shape == "capsule"
                ? Vec3(trigger.radius, trigger.half_height + trigger.radius, trigger.radius)
                : trigger.half_extents;
            drawAabb(draw, projection, center - extents, center + extents,
                     IM_COL32(255, 80, 180, 210));
        }
    }
}

void drawDomainOverlay(ImDrawList& draw, const Projection& projection, const SceneData& scene) {
    for (const auto& system : scene.particle_systems) {
        if (!system.runtime) {
            continue;
        }
        for (const auto& state : system.runtime->gridDomainStates()) {
            if (!state.valid || !state.logical_bounds_valid) {
                continue;
            }
            drawAabb(draw, projection, state.logical_bounds_min, state.logical_bounds_max,
                     IM_COL32(80, 220, 140, 180));
        }
    }
}

} // namespace

void draw(const UIContext& context, bool colliders, bool triggers, bool domains) {
    if (!colliders && !triggers && !domains) {
        return;
    }
    const auto projection = projectionFor(context);
    if (!projection) {
        return;
    }
    ImDrawList& draw_list = *ImGui::GetBackgroundDrawList();
    if (colliders) {
        drawColliderOverlay(draw_list, *projection, context.scene);
    }
    if (triggers) {
        drawTriggerOverlay(draw_list, *projection, context.scene);
    }
    if (domains) {
        drawDomainOverlay(draw_list, *projection, context.scene);
    }
}

} // namespace PlaytestDebugOverlay
