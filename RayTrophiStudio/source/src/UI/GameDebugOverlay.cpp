#include "UI/GameDebugOverlay.h"

#include "AABB.h"
#include "Camera.h"
#include "Game/GameBlackboard.h"
#include "Game/GameDebugState.h"
#include "Game/GameDesign.h"
#include "Game/GameHazards.h"
#include "Game/GameNpc.h"
#include "Game/GameRuntime.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "UI/AuthoringKit.h"
#include "UI/PlaytestDebugOverlay.h"
#include "UIContext.h"
#include "Vec3.h"
#include "globals.h"
#include "imgui.h"
#include "json.hpp"
#include "scene_data.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <optional>
#include <string>

namespace GameDebugOverlay {
namespace {

using json = nlohmann::json;

// Same pinhole mapping as PlaytestDebugOverlay (kept local: that one is file-private).
struct View {
    const Camera &camera;
    Vec3 forward, right, up;
    float width, height, aspect, tangent;

    bool point(const Vec3 &world, ImVec2 &screen) const {
        const Vec3 delta = world - camera.lookfrom;
        const float depth = delta.dot(forward);
        if (!camera.orthographic && depth <= 0.01f) return false;
        const float half_height = camera.orthographic ? std::max(0.0001f, camera.ortho_height) * 0.5f
                                                      : depth * tangent;
        if (!std::isfinite(half_height) || half_height <= 1.0e-8f) return false;
        screen = ImVec2((delta.dot(right) / (half_height * aspect) * 0.5f + 0.5f) * width,
                        (0.5f - delta.dot(up) / half_height * 0.5f) * height);
        return std::isfinite(screen.x) && std::isfinite(screen.y);
    }
    void line(ImDrawList &draw, const Vec3 &a, const Vec3 &b, ImU32 color) const {
        ImVec2 sa, sb;
        if (point(a, sa) && point(b, sb)) draw.AddLine(sa, sb, color, 1.5f);
    }
    float radius(const Vec3 &center, float world_radius) const {
        ImVec2 a, b;
        if (!point(center, a) || !point(center + right * world_radius, b)) return 0.0f;
        return std::min(500.0f, std::hypot(b.x - a.x, b.y - a.y));
    }
};

std::optional<View> viewFor(const UIContext &context) {
    const ImVec2 size = ImGui::GetIO().DisplaySize;
    if (!context.scene.camera || size.x <= 0.0f || size.y <= 0.0f) return std::nullopt;
    const Camera &camera = *context.scene.camera;
    const Vec3 forward = (camera.lookat - camera.lookfrom).normalize();
    const Vec3 right = forward.cross(camera.vup).normalize();
    const Vec3 up = right.cross(forward).normalize();
    const float aspect = image_height > 0 ? static_cast<float>(image_width) / image_height
                                          : size.x / size.y;
    if (!std::isfinite(aspect) || aspect <= 0.0f) return std::nullopt;
    return View{camera, forward, right, up, size.x, size.y, aspect,
                std::tan(camera.vfov * 3.14159265359f / 360.0f)};
}

void drawBox(ImDrawList &draw, const View &view, const Vec3 &lo, const Vec3 &hi, ImU32 color) {
    const std::array<Vec3, 8> c = {Vec3(lo.x, lo.y, lo.z), Vec3(hi.x, lo.y, lo.z),
                                   Vec3(hi.x, hi.y, lo.z), Vec3(lo.x, hi.y, lo.z),
                                   Vec3(lo.x, lo.y, hi.z), Vec3(hi.x, lo.y, hi.z),
                                   Vec3(hi.x, hi.y, hi.z), Vec3(lo.x, hi.y, hi.z)};
    constexpr int edges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                  {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    for (const auto &e : edges) view.line(draw, c[e[0]], c[e[1]], color);
}

void label(ImDrawList &draw, const View &view, const Vec3 &world, ImU32 color,
           const std::string &text) {
    ImVec2 p;
    if (view.point(world, p) && p.x >= 0 && p.x <= view.width && p.y >= 0 && p.y <= view.height)
        draw.AddText(ImVec2(p.x + 4.0f, p.y - 6.0f), color, text.c_str());
}

bool vec3Of(const json &value, Vec3 &out) {
    if (!value.is_array() || value.size() != 3) return false;
    for (int i = 0; i < 3; ++i)
        if (!value[i].is_number()) return false;
    out = Vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
    return true;
}

bool objectBounds(SceneData &scene, const std::string &name, Vec3 &lo, Vec3 &hi) {
    const TriangleMesh *mesh = scene.getFlatNodeMesh(name);
    AABB box;
    if (!mesh || !mesh->bounding_box(0.0f, 0.0f, box)) return false;
    lo = box.min;
    hi = box.max;
    return true;
}

ImU32 withAlpha(const ImVec4 &c, float alpha) {
    return ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, alpha));
}

void drawHazards(ImDrawList &draw, const View &view, SceneData &scene,
                 const UI::Authoring::ThemeTokens &tokens) {
    const json status = Game::hazardsStatus();
    if (!status.contains("zones") || !status["zones"].is_array()) return;
    for (const auto &zone : status["zones"]) {
        const std::string shape = zone.value("shape", std::string("box"));
        const std::string object = zone.value("object", std::string());
        const bool enabled = zone.value("enabled", true);
        const std::size_t occupied = zone.value("occupant_count", static_cast<std::size_t>(0));
        // Disabled = muted, occupied = warning, idle = accent.
        const ImU32 color = !enabled ? withAlpha(tokens.text_muted, 0.55f)
                            : occupied > 0 ? withAlpha(tokens.warning, 0.95f)
                                           : withAlpha(tokens.accent, 0.85f);
        Vec3 center(0.0f), half(0.0f), anchor(0.0f);
        vec3Of(zone.value("center", json()), center);
        vec3Of(zone.value("half_extents", json()), half);
        Vec3 lo, hi;
        if (shape == "object") {
            Vec3 box_lo, box_hi;
            if (!objectBounds(scene, object, box_lo, box_hi)) continue;
            lo = box_lo + center - half;
            hi = box_hi + center + half;
            drawBox(draw, view, lo, hi, color);
            anchor = (lo + hi) * 0.5f;
        } else {
            Vec3 origin = center;
            if (!object.empty()) {
                const TriangleMesh *mesh = scene.getFlatNodeMesh(object);
                if (!mesh || !mesh->transform) continue;
                origin = mesh->transform->getFinal().transform_point(center);
            }
            anchor = origin;
            if (shape == "sphere") {
                const float r = zone.value("radius", 1.0f);
                ImVec2 p;
                if (view.point(origin, p)) draw.AddCircle(p, view.radius(origin, r), color, 32, 1.5f);
                // Equator rings make the volume readable from any angle.
                const int segs = 24;
                for (int i = 0; i < segs; ++i) {
                    const float a0 = 6.2831853f * i / segs, a1 = 6.2831853f * (i + 1) / segs;
                    view.line(draw, origin + Vec3(std::cos(a0), 0, std::sin(a0)) * r,
                              origin + Vec3(std::cos(a1), 0, std::sin(a1)) * r, color);
                }
            } else {
                drawBox(draw, view, origin - half, origin + half, color);
            }
        }
        char text[160];
        std::snprintf(text, sizeof(text), "%s  %.1f dps%s%s", zone.value("id", std::string()).c_str(),
                      zone.value("damage_per_second", 0.0f), enabled ? "" : "  [off]",
                      occupied > 0 ? "  [occupied]" : "");
        label(draw, view, anchor, color, text);
    }
}

void drawInteractions(ImDrawList &draw, const View &view, SceneData &scene,
                      const UI::Authoring::ThemeTokens &tokens) {
    const json &targets = Game::authoredInteractionTargets();
    if (!targets.is_array()) return;
    const json doors = Game::doorStatusJson();
    for (const auto &target : targets) {
        if (!target.is_object() || !target.contains("object") || !target["object"].is_string())
            continue;
        const std::string object = target["object"].get<std::string>();
        Vec3 lo, hi;
        if (!objectBounds(scene, object, lo, hi)) continue;
        std::string state = target.value("type", std::string("target"));
        bool locked = false;
        for (const auto &door : doors) {
            if (door.value("object", std::string()) != object) continue;
            locked = door.value("locked", false);
            state = locked ? "door locked" : door.value("open", false) ? "door open" : "door closed";
        }
        const ImU32 color = locked ? withAlpha(tokens.error, 0.9f) : withAlpha(tokens.success, 0.85f);
        drawBox(draw, view, lo, hi, color);
        label(draw, view, Vec3((lo.x + hi.x) * 0.5f, hi.y, (lo.z + hi.z) * 0.5f), color,
              object + " [" + state + "]");
    }
}

void drawNpcs(ImDrawList &draw, const View &view, SceneData &scene,
              const UI::Authoring::ThemeTokens &tokens) {
    const json status = Game::npcStatusJson();
    if (!status.contains("agents") || !status["agents"].is_object()) return;
    for (auto it = status["agents"].begin(); it != status["agents"].end(); ++it) {
        const json &npc = it.value();
        Vec3 feet;
        float yaw = 0.0f;
        if (!npc.is_object() || !Game::npcWorldPose(scene, it.key(), feet, yaw)) continue;
        const bool alert = npc.value("has_target_sight", false);
        const ImU32 color = alert ? withAlpha(tokens.error, 0.95f) : withAlpha(tokens.warning, 0.8f);
        ImVec2 p;
        if (view.point(feet, p)) draw.AddCircleFilled(p, 4.0f, color);
        const float range = npc.value("sight_range", 0.0f);
        if (range > 0.2f) {
            const Vec3 eye(feet.x, feet.y + 0.25f, feet.z);
            const float half_fov = npc.value("sight_fov_deg", 110.0f) * 0.5f * 0.0174532925f;
            Vec3 prev;
            const int segs = 10;
            for (int i = 0; i <= segs; ++i) {
                const float a = yaw - half_fov + 2.0f * half_fov * i / segs;
                const Vec3 tip(eye.x + std::sin(a) * range, eye.y, eye.z + std::cos(a) * range);
                if (i == 0 || i == segs) view.line(draw, eye, tip, color);
                if (i > 0) view.line(draw, prev, tip, color);
                prev = tip;
            }
        }
        label(draw, view, Vec3(feet.x, feet.y + 2.1f, feet.z), color,
              it.key() + " [" + npc.value("state", std::string("?")) + "]");
    }
}

} // namespace

void draw(const UIContext &context) {
    if (!Game::debugOverlayEnabled()) return;
    const bool triggers = Game::debugLayerEnabled("triggers");
    const bool nav = Game::debugLayerEnabled("nav");
    if (triggers || nav) PlaytestDebugOverlay::draw(context, false, triggers, false, nav);
    const auto view = viewFor(context);
    if (!view) return;
    SceneData &scene = context.scene;
    const UI::Authoring::ThemeTokens tokens = UI::Authoring::tokens();
    ImDrawList &draw = *ImGui::GetBackgroundDrawList();
    if (Game::debugLayerEnabled("hazards")) drawHazards(draw, *view, scene, tokens);
    if (Game::debugLayerEnabled("interactions")) drawInteractions(draw, *view, scene, tokens);
    if (Game::debugLayerEnabled("npcs")) drawNpcs(draw, *view, scene, tokens);
    if (Game::debugLayerEnabled("checkpoints")) {
        // Checkpoint data arrives through the Blackboard only (no module dependency).
        const auto value = Game::blackboard().get("scene", "checkpoint.current");
        if (value) {
            const std::string text = "checkpoint: " + Game::Blackboard::asString(*value);
            draw.AddText(ImVec2(ImGui::GetMainViewport()->WorkPos.x + 12.0f,
                                ImGui::GetMainViewport()->WorkPos.y + 12.0f),
                         withAlpha(tokens.text, 0.9f), text.c_str());
        }
    }
}

} // namespace GameDebugOverlay
