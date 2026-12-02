#include "UI/PlaytestDebugOverlay.h"

#include "../Physics/Jolt/JoltWorld.h"
#include "AABB.h"
#include "Camera.h"
#include "Game/GameComponents.h"
#include "Game/GameNavigation.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "UI/AuthoringKit.h"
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
    static constexpr float near_depth = 0.01f;
    const Camera& camera;
    Vec3 forward;
    Vec3 right;
    Vec3 up;
    float width;
    float height;
    float aspect;
    float tangent;

    bool point(const Vec3& world, ImVec2& screen) const {
        const Vec3 delta = world - camera.lookfrom;
        const float depth = delta.dot(forward);
        if (!camera.orthographic && depth <= near_depth) return false;
        const float half_height = camera.orthographic
            ? std::max(0.0001f, camera.ortho_height) * 0.5f
            : depth * tangent;
        if (!std::isfinite(half_height) || half_height <= 1.0e-8f) return false;
        screen = ImVec2(
            (delta.dot(right) / (half_height * aspect) * 0.5f + 0.5f) * width,
            (0.5f - delta.dot(up) / half_height * 0.5f) * height);
        return std::isfinite(screen.x) && std::isfinite(screen.y);
    }

    bool maySeeBounds(const Vec3& minimum, const Vec3& maximum) const {
        const Vec3 center = (minimum + maximum) * 0.5f - camera.lookfrom;
        const Vec3 extent = (maximum - minimum) * 0.5f;
        const auto projectedExtent = [&](const Vec3& axis) {
            return std::abs(axis.x) * extent.x + std::abs(axis.y) * extent.y +
                   std::abs(axis.z) * extent.z;
        };
        float viewHalfHeight = std::max(0.0001f, camera.ortho_height) * 0.5f;
        if (!camera.orthographic) {
            const float farDepth = center.dot(forward) + projectedExtent(forward);
            if (farDepth <= near_depth) {
                return false;
            }
            viewHalfHeight = farDepth * tangent;
        }
        return std::abs(center.dot(right)) <= viewHalfHeight * aspect + projectedExtent(right) &&
               std::abs(center.dot(up)) <= viewHalfHeight + projectedExtent(up);
    }

    bool segment(Vec3 a, Vec3 b, ImVec2& start, ImVec2& end) const {
        if (!camera.orthographic) {
            const float aDepth = (a - camera.lookfrom).dot(forward);
            const float bDepth = (b - camera.lookfrom).dot(forward);
            constexpr float clipDepth = near_depth * 1.1f;
            if (aDepth < clipDepth && bDepth < clipDepth) {
                return false;
            }
            if (aDepth < clipDepth) {
                a = a + (b - a) * ((clipDepth - aDepth) / (bDepth - aDepth));
            } else if (bDepth < clipDepth) {
                b = b + (a - b) * ((clipDepth - bDepth) / (aDepth - bDepth));
            }
        }

        return point(a, start) && point(b, end) &&
               !((start.x < 0.0f && end.x < 0.0f) || (start.x > width && end.x > width) ||
                 (start.y < 0.0f && end.y < 0.0f) || (start.y > height && end.y > height));
    }

    void line(ImDrawList& draw, const Vec3& a, const Vec3& b, ImU32 color) const {
        ImVec2 start;
        ImVec2 end;
        if (segment(a, b, start, end)) {
            draw.AddLine(start, end, color);
        }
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
    const float tangent = std::tan(camera.vfov * 3.14159265359f / 360.0f);
    return Projection{camera, forward, right, up, size.x, size.y, aspect, tangent};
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
    RayTrophiSim::JoltIntegration::JoltColliderGeometry geometry;
    constexpr auto perBodyBudget = decltype(geometry)::maxDebugTriangles;
    std::size_t remaining = 8192;
    const auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    for (const auto& body : scene.rigid_bodies) {
        if (!body.enabled || body.kind != RayTrophiSim::BodyKind::Rigid) {
            continue;
        }
        Vec3 minimum;
        Vec3 maximum;
        if (world && body.created) {
            if (remaining == 0) {
                continue;
            }
            if (world->getBodyWorldBounds(body.handle, minimum, maximum) &&
                !projection.maySeeBounds(minimum, maximum)) {
                continue;
            }
            if (world->getBodyColliderGeometry(body.handle, std::min(remaining, perBodyBudget),
                                               geometry)) {
                remaining -= geometry.triangles.size();
                const ImU32 color = geometry.truncated ? IM_COL32(255, 180, 55, 135)
                                                       : IM_COL32(255, 180, 55, 205);
                for (const auto& triangle : geometry.triangles) {
                    projection.line(draw, triangle[0], triangle[1], color);
                    projection.line(draw, triangle[1], triangle[2], color);
                    projection.line(draw, triangle[2], triangle[0], color);
                }
                continue;
            }
        }
        if (!body.source_name.empty() && objectBounds(scene, body.source_name, minimum, maximum)) {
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

void drawPathOverlay(ImDrawList& draw, const Projection& projection, SceneData& scene) {
    constexpr ImU32 currentColor = IM_COL32(107, 223, 255, 255);
    constexpr ImU32 routeColor = IM_COL32(93, 170, 225, 175);
    constexpr ImU32 idleColor = IM_COL32(154, 168, 186, 165);
    std::size_t remaining = 4096;
    Game::components().visitMoverPaths(scene, [&](const Game::EntityRecord& record) {
        const auto& mover = record.mover;
        const ImU32 color = mover.active ? routeColor : idleColor;
        for (std::size_t i = 1; i < mover.targets.size() && remaining > 0; ++i, --remaining) {
            ImVec2 start;
            ImVec2 end;
            if (!projection.segment(mover.targets[i - 1], mover.targets[i], start, end)) {
                continue;
            }
            const bool current = mover.active && mover.segment_index == static_cast<int>(i - 1);
            draw.AddLine(start, end, current ? currentColor : color, current ? 2.0f : 1.25f);
            if (current) {
                const float sign = mover.direction < 0 ? -1.0f : 1.0f;
                const float dx = (end.x - start.x) * sign;
                const float dy = (end.y - start.y) * sign;
                const float length = std::hypot(dx, dy);
                if (length >= 12.0f) {
                    const ImVec2 tip((start.x + end.x) * 0.5f, (start.y + end.y) * 0.5f);
                    const ImVec2 axis(dx / length, dy / length);
                    const ImVec2 tail(tip.x - 8.0f * axis.x, tip.y - 8.0f * axis.y);
                    draw.AddTriangleFilled(tip, {tail.x - 4.0f * axis.y, tail.y + 4.0f * axis.x},
                        {tail.x + 4.0f * axis.y, tail.y - 4.0f * axis.x}, currentColor);
                }
            }
            const auto marker = [&](const Vec3& world, bool first) {
                ImVec2 point;
                if (!projection.point(world, point) || point.x < 0.0f ||
                    point.x > projection.width || point.y < 0.0f ||
                    point.y > projection.height) {
                    return;
                }
                draw.AddCircleFilled(point, first ? 4.0f : 3.0f, color);
                if (first) {
                    draw.AddText({point.x + 6.0f, point.y - 5.0f}, color,
                                 record.entity_id.c_str());
                }
            };
            if (i == 1) {
                marker(mover.targets.front(), true);
            }
            marker(mover.targets[i], false);
        }
    });

    const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
    auto toCol = [](const ImVec4& c, float alpha) -> ImU32 {
        return ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, alpha));
    };

    // 1. 2.5D NavGrid overlay (walkable = green '+', high-cost = orange '+', blocked = red 'x')
    if (Game::navigation().isBaked()) {
        const ImU32 walkCol = toCol(tokens.success, 0.78f);
        const ImU32 costCol = toCol(tokens.warning, 0.80f);
        const ImU32 blockCol = toCol(tokens.error, 0.65f);
        Game::navigation().visitCells(
            [&](const Vec3& center, float cell_size, bool walkable, std::uint8_t cost) {
                const Vec3 p(center.x, center.y + 0.06f, center.z);
                ImVec2 sp;
                if (!projection.point(p, sp) || sp.x < 0.0f || sp.x > projection.width ||
                    sp.y < 0.0f || sp.y > projection.height) {
                    return;
                }
                const float r = 3.5f;
                if (walkable) {
                    const ImU32 col = (cost > 1) ? costCol : walkCol;
                    draw.AddLine(ImVec2(sp.x - r, sp.y), ImVec2(sp.x + r, sp.y), col, 1.4f);
                    draw.AddLine(ImVec2(sp.x, sp.y - r), ImVec2(sp.x, sp.y + r), col, 1.4f);
                } else {
                    draw.AddLine(ImVec2(sp.x - r, sp.y - r), ImVec2(sp.x + r, sp.y + r), blockCol, 1.4f);
                    draw.AddLine(ImVec2(sp.x - r, sp.y + r), ImVec2(sp.x + r, sp.y - r), blockCol, 1.4f);
                }
                (void)cell_size;
            },
            1400
        );
    }

    // 2. NPC Agent vision cones, patrol waypoints, and live A* paths
    const ImU32 coneIdleCol = toCol(tokens.warning, 0.70f);
    const ImU32 coneAlertCol = toCol(tokens.error, 0.90f);
    const ImU32 wpCol = toCol(tokens.accent, 0.80f);
    const ImU32 pathCol = toCol(tokens.success, 0.95f);
    const ImU32 labelCol = toCol(tokens.text, 0.95f);

    Game::components().visitNpcAgents([&](const Game::EntityRecord& record) {
        const auto& npc = record.npc_agent;
        const auto* mesh = scene.getFlatNodeMesh(record.entity_id);
        if (!mesh || !mesh->transform) {
            return;
        }
        const Matrix4x4 m = mesh->transform->getFinal();
        Vec3 local_foot(0.0f, 0.0f, 0.0f);
        if (mesh->geometry && mesh->geometry->get_positions_orig_count() > 0 &&
            mesh->geometry->get_positions_orig()) {
            const Vec3* pts = mesh->geometry->get_positions_orig();
            const size_t cnt = mesh->geometry->get_positions_orig_count();
            Vec3 lo = pts[0];
            Vec3 hi = pts[0];
            for (size_t i = 1; i < cnt; ++i) {
                lo.x = (std::min)(lo.x, pts[i].x);
                lo.y = (std::min)(lo.y, pts[i].y);
                lo.z = (std::min)(lo.z, pts[i].z);
                hi.x = (std::max)(hi.x, pts[i].x);
                hi.y = (std::max)(hi.y, pts[i].y);
                hi.z = (std::max)(hi.z, pts[i].z);
            }
            local_foot = Vec3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
        }
        const Vec3 pos = m.transform_point(local_foot);
        const float yaw = std::atan2(m.m[0][2], m.m[2][2]);

        // Vision cone
        if (npc.sight_range > 0.2f) {
            const Vec3 eye(pos.x, pos.y + 0.25f, pos.z);
            const float half_fov = (npc.sight_fov_deg * 0.5f) * (3.14159265f / 180.0f);
            const ImU32 ccol = npc.has_target_sight ? coneAlertCol : coneIdleCol;
            const int segs = 8;
            Vec3 prev_arc;
            for (int i = 0; i <= segs; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(segs);
                const float a = (yaw - half_fov) + (2.0f * half_fov) * t;
                const Vec3 pt(eye.x + std::sin(a) * npc.sight_range,
                              eye.y,
                              eye.z + std::cos(a) * npc.sight_range);
                if (i == 0 || i == segs) {
                    projection.line(draw, eye, pt, ccol);
                }
                if (i > 0) {
                    projection.line(draw, prev_arc, pt, ccol);
                }
                prev_arc = pt;
            }
        }

        // Patrol waypoints
        for (std::size_t i = 0; i < npc.waypoints.size(); ++i) {
            const Vec3 wp(npc.waypoints[i].x, npc.waypoints[i].y + 0.12f, npc.waypoints[i].z);
            ImVec2 sp;
            if (projection.point(wp, sp) && sp.x >= 0.0f && sp.x <= projection.width &&
                sp.y >= 0.0f && sp.y <= projection.height) {
                draw.AddCircleFilled(sp, 3.5f, wpCol);
            }
            if (i + 1 < npc.waypoints.size()) {
                const Vec3 nxt(npc.waypoints[i + 1].x, npc.waypoints[i + 1].y + 0.12f, npc.waypoints[i + 1].z);
                projection.line(draw, wp, nxt, wpCol);
            } else if (npc.loop_patrol && npc.waypoints.size() > 2) {
                const Vec3 fst(npc.waypoints.front().x, npc.waypoints.front().y + 0.12f, npc.waypoints.front().z);
                projection.line(draw, wp, fst, wpCol);
            }
        }

        // Live A* path
        for (std::size_t i = 1; i < npc.current_path.size(); ++i) {
            ImVec2 sa, sb;
            const Vec3 a(npc.current_path[i - 1].x, npc.current_path[i - 1].y + 0.18f, npc.current_path[i - 1].z);
            const Vec3 b(npc.current_path[i].x, npc.current_path[i].y + 0.18f, npc.current_path[i].z);
            if (projection.segment(a, b, sa, sb)) {
                draw.AddLine(sa, sb, pathCol, 2.2f);
            }
        }

        // Floating NPC label
        ImVec2 lblPos;
        if (projection.point(Vec3(pos.x, pos.y + 2.1f, pos.z), lblPos) &&
            lblPos.x >= 0.0f && lblPos.x <= projection.width &&
            lblPos.y >= 0.0f && lblPos.y <= projection.height) {
            const std::string tag = record.entity_id + " [" + npc.state + "]";
            draw.AddText(ImVec2(lblPos.x + 4.0f, lblPos.y - 6.0f), labelCol, tag.c_str());
        }
    });
}

} // namespace

void draw(const UIContext& context, bool colliders, bool triggers, bool domains, bool paths) {
    if (!colliders && !triggers && !domains && !paths) {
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
    if (paths) {
        drawPathOverlay(draw_list, *projection, context.scene);
    }
}

} // namespace PlaytestDebugOverlay
