#include "UI/RiverGizmoUI.h"

#include "Api/RtApiRender.h"
#include "Api/RtApiWater.h"
#include "Api/RtPython.h"
#include "Camera.h"
#include "MeshEdit/SplineSurfaceAuthoring.h"
#include "Water/WaterRiverCurve.h"
#include "Water/WaterRiverEdit.h"
#include "Water/WaterWorld.h"
#include "scene_ui.h"
#include "scene_data.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "ImGuizmo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace RiverGizmoUI {

namespace {

using json = nlohmann::json;

std::string error;

// A drag in progress: one undo step for all of it.
struct Drag {
    enum class Kind { None, Point, Bank } kind = Kind::None;
    uint64_t bodyId = 0;
    json before;
    float groundOffset = 0.0f;
    bool onGround = false;
};
Drag drag;

bool run(UIContext& ctx, json params) {
    json out;
    const rtapi::Result r = rtapi::waterRiverEdit(params, out);
    error = r.ok ? std::string{} : r.error;
    ctx.start_render = true;
    return r.ok;
}

void beginDrag(UIContext& ctx, Drag::Kind kind, uint64_t bodyId, const Vec3& at) {
    drag = Drag{};
    drag.kind = kind;
    drag.bodyId = bodyId;
    drag.before = rtapi::waterRiverPointsJson(bodyId);
    if (kind != Drag::Kind::Point || !Water::waterEditState().followGround) return;
    for (const float above : {3.0f, 100.0f}) {
        MeshEdit::SurfaceSnapResult ground;
        if (MeshEdit::raycastSurface(ctx.scene, Ray(Vec3(at.x, at.y + above, at.z), Vec3(0.0f, -1.0f, 0.0f)),
                                     MeshEdit::SurfaceFilter::MeshAndTerrain, ground) &&
            ground.kind != MeshEdit::SurfaceHitKind::GroundPlane && ground.hit()) {
            drag.groundOffset = at.y - ground.position.y;
            drag.onGround = true;
            return;
        }
    }
}

void endDrag() {
    if (drag.kind == Drag::Kind::None) return;
    rtapi::recordWaterRiverEdit(drag.bodyId, drag.kind == Drag::Kind::Bank ? "River width" : "Move river point",
                                drag.before);
    drag = Drag{};
}

float segmentDistance(const ImVec2& p, const ImVec2& a, const ImVec2& b, float& t) {
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float len2 = dx * dx + dy * dy;
    t = len2 > 1e-6f ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.0f, 1.0f) : 0.0f;
    const float ex = p.x - a.x - dx * t, ey = p.y - a.y - dy * t;
    return std::sqrt(ex * ex + ey * ey);
}

} // namespace

void drawViewport(UIContext& ctx, bool ortho, bool showGizmos, bool& hit) {
    Water::refreshWaterEditState();
    Water::WaterEditState& edit = Water::waterEditState();
    if (!edit.showRivers || !showGizmos || !ctx.scene.camera || rtpython::wantsInputCapture() ||
        rtapi::renderOutputPending()) {
        endDrag();
        return;
    }
    Water::WaterWorld& world = Water::WaterWorld::global();
    const auto curves = Water::acquireRiverCurves(world);
    if (curves->curves.empty()) {
        endDrag();
        return;
    }
    // An object picked elsewhere owns the gizmo and the Delete key.
    if (ctx.selection.hasSelection() && drag.kind == Drag::Kind::None) edit.point = -1;

    const auto& cam = *ctx.scene.camera;
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 size = io.DisplaySize;
    if (size.x <= 0 || size.y <= 0) return;
    const Vec3 f = (cam.lookat - cam.lookfrom).normalize();
    const Vec3 r = f.cross(cam.vup).normalize();
    const Vec3 u = r.cross(f);
    const float aspect = size.x / size.y;
    const float tangent = std::tan(cam.vfov * 0.00872664626f);
    auto project = [&](const Vec3& p, ImVec2& screen) {
        const Vec3 delta = p - cam.lookfrom;
        const float depth = delta.dot(f);
        if (!ortho && depth <= 0.1f) return false;
        const float half = ortho ? cam.ortho_height * 0.5f : depth * tangent;
        if (half <= 1e-6f) return false;
        screen = ImVec2((0.5f + delta.dot(r) / (2 * half * aspect)) * size.x,
                        (0.5f - delta.dot(u) / (2 * half)) * size.y);
        return true;
    };
    ImDrawList* draw = ImGui::GetBackgroundDrawList();
    const ImVec2 mouse = io.MousePos;
    const auto* hovered = ImGui::GetCurrentContext()->HoveredWindow;
    const bool viewportInput = !io.WantCaptureMouse ||
        (hovered && (std::strcmp(hovered->Name, "##ViewportAssetDropTarget") == 0 ||
                     std::strcmp(hovered->Name, "##RayTrophiDockHost") == 0));
    const bool pointer = viewportInput && drag.kind == Drag::Kind::None && !ImGuizmo::IsUsing();
    const bool clicked = pointer && ImGui::IsMouseClicked(0);

    // Lines. The nearest one under the pointer can be picked.
    float nearest = 8.0f, nearestAlong = 0.0f;
    uint64_t nearestBody = 0;
    ImVec2 nearestAt;
    for (const auto& curve : curves->curves) {
        const bool active = curve->bodyId == edit.bodyId;
        const ImU32 centre = active ? IM_COL32(90, 210, 255, 255) : IM_COL32(90, 170, 215, 120);
        const ImU32 bank = active ? IM_COL32(90, 210, 255, 130) : IM_COL32(90, 170, 215, 50);
        const size_t rings = curve->rings.size();
        const size_t step = (std::max)(rings / 512u, size_t{1});
        ImVec2 last[3];
        bool valid[3] = {};
        float lastAlong = 0.0f;
        for (size_t i = 0;; i = (std::min)(i + step, rings - 1u)) {
            const Water::RiverRing& ring = curve->rings[i];
            const Vec3 side = ring.right * (ring.width * 0.5f);
            const Vec3 at[3] = {ring.center, ring.center - side, ring.center + side};
            for (int k = 0; k < 3; ++k) {
                ImVec2 s;
                const bool ok = project(at[k], s);
                if (ok && valid[k]) {
                    draw->AddLine(last[k], s, k == 0 ? centre : bank, k == 0 ? (active ? 2.5f : 1.5f) : 1.0f);
                    if (k == 0 && pointer) {
                        float t = 0.0f;
                        const float d = segmentDistance(mouse, last[0], s, t);
                        if (d < nearest) {
                            nearest = d;
                            nearestBody = curve->bodyId;
                            nearestAlong = lastAlong + (ring.along - lastAlong) * t;
                            nearestAt = ImVec2(last[0].x + (s.x - last[0].x) * t, last[0].y + (s.y - last[0].y) * t);
                        }
                    }
                }
                last[k] = s;
                valid[k] = ok;
            }
            lastAlong = ring.along;
            if (i + 1u >= rings) break;
        }
        if (!active) continue;
        // Which way it runs.
        for (int k = 1; k <= 6; ++k) {
            const Water::RiverRing ring = curve->at(curve->length * (static_cast<float>(k) - 0.5f) / 6.0f);
            const float s = (std::clamp)(ring.width * 0.18f, 0.25f, 2.0f);
            ImVec2 tip, a, b;
            if (project(ring.center + ring.tangent * s, tip) &&
                project(ring.center - ring.tangent * (0.4f * s) + ring.right * (0.7f * s), a) &&
                project(ring.center - ring.tangent * (0.4f * s) - ring.right * (0.7f * s), b)) {
                draw->AddTriangleFilled(tip, a, b, IM_COL32(90, 210, 255, 190));
            }
        }
        for (const Water::RiverFall& fall : curve->falls) {
            ImVec2 s;
            if (!project((fall.lip + fall.base) * 0.5f, s)) continue;
            char label[48];
            std::snprintf(label, sizeof(label), "fall %.1f m", fall.drop);
            draw->AddText(ImVec2(s.x + 12, s.y - 7), IM_COL32(200, 235, 255, 230), label);
        }
    }

    const Water::WaterBody* body = world.findBody(edit.bodyId);
    const bool river = body && body->kind == Water::WaterBodyKind::River;
    bool overHandle = false;

    // Points of the selected river.
    if (river) {
        int over = -1;
        for (size_t i = 0; i < body->riverPoints.size(); ++i) {
            ImVec2 s;
            if (!project(body->riverPoints[i].position, s)) continue;
            const bool picked = static_cast<int32_t>(i) == edit.point;
            draw->AddCircleFilled(s, picked ? 8.0f : 6.0f, picked ? IM_COL32(255, 230, 120, 255) : IM_COL32(90, 210, 255, 255));
            draw->AddCircle(s, picked ? 8.0f : 6.0f, IM_COL32(10, 25, 35, 220), 0, 1.5f);
            char label[64];
            if (picked) {
                const auto& p = body->riverPoints[i];
                std::snprintf(label, sizeof(label), "%zu   %.1f m wide, %.1f m deep", i, p.width, p.depth);
            } else {
                std::snprintf(label, sizeof(label), "%zu", i);
            }
            draw->AddText(ImVec2(s.x + 11, s.y - 20), IM_COL32(225, 240, 250, 255), label);
            const float dx = mouse.x - s.x, dy = mouse.y - s.y;
            if (pointer && !picked && dx * dx + dy * dy < 144.0f) over = static_cast<int>(i);
        }
        if (over >= 0 && !ImGuizmo::IsOver()) {
            overHandle = hit = true;
            if (clicked) {
                ctx.selection.clearSelection();
                run(ctx, {{"op", "select"}, {"id", edit.bodyId}, {"point", over}});
            }
        }
    }

    // Banks at the selected point: how wide the river is there.
    if (river && edit.point >= 0) {
        const auto curve = curves->find(edit.bodyId);
        const size_t index = static_cast<size_t>(edit.point);
        if (curve && index < curve->pointAlong.size()) {
            const Water::WaterRiverPoint& p = body->riverPoints[index];
            const Water::RiverRing ring = curve->at(curve->pointAlong[index]);
            for (const float sign : {-1.0f, 1.0f}) {
                ImVec2 s;
                if (!project(p.position + ring.right * (sign * p.width * 0.5f), s)) continue;
                const float dx = mouse.x - s.x, dy = mouse.y - s.y;
                const bool on = pointer && !overHandle && !ImGuizmo::IsOver() && dx * dx + dy * dy < 100.0f;
                draw->AddRectFilled(ImVec2(s.x - 5, s.y - 5), ImVec2(s.x + 5, s.y + 5),
                                    on || drag.kind == Drag::Kind::Bank ? IM_COL32(255, 230, 120, 255)
                                                                       : IM_COL32(150, 225, 255, 255));
                if (on) {
                    overHandle = hit = true;
                    if (clicked) beginDrag(ctx, Drag::Kind::Bank, edit.bodyId, p.position);
                }
            }
            if (drag.kind == Drag::Kind::Bank) {
                hit = true;
                if (ImGui::IsMouseDown(0)) {
                    // Where the pointer meets the level of the water.
                    const float half = ortho ? cam.ortho_height * 0.5f : tangent;
                    const Vec3 offset = r * ((mouse.x / size.x - 0.5f) * 2.0f * half * aspect) +
                                        u * ((0.5f - mouse.y / size.y) * 2.0f * half);
                    const Vec3 origin = ortho ? cam.lookfrom + offset : cam.lookfrom;
                    const Vec3 dir = ortho ? f : f + offset;
                    const float t = std::fabs(dir.y) > 1e-4f ? (p.position.y - origin.y) / dir.y : -1.0f;
                    if (t > 0.0f) {
                        const float across = std::fabs((origin + dir * t - p.position).dot(ring.right));
                        const float width = std::clamp(across * 2.0f, 0.5f, 500.0f);
                        if (std::fabs(width - p.width) > 0.01f) {
                            run(ctx, {{"op", "set"}, {"id", edit.bodyId}, {"point", edit.point},
                                      {"width", width}, {"undo", false}});
                        }
                    }
                } else {
                    endDrag();
                }
            }
        }
    }

    // The point's arrows. The last edit may have moved the body in memory.
    body = world.findBody(edit.bodyId);
    if (body && body->kind == Water::WaterBodyKind::River && edit.point >= 0 &&
        edit.point < static_cast<int32_t>(body->riverPoints.size()) && drag.kind != Drag::Kind::Bank) {
        const Vec3 at = body->riverPoints[static_cast<size_t>(edit.point)].position;
        float view[16] = {r.x, u.x, -f.x, 0, r.y, u.y, -f.y, 0, r.z, u.z, -f.z, 0,
                          -r.dot(cam.lookfrom), -u.dot(cam.lookfrom), f.dot(cam.lookfrom), 1};
        float projection[16]{};
        const float zFar = 1.0e6f, zNear = 0.1f;
        if (ortho) {
            projection[0] = 2 / (cam.ortho_height * aspect);
            projection[5] = 2 / cam.ortho_height;
            projection[10] = -2 / (zFar - zNear);
            projection[14] = -(zFar + zNear) / (zFar - zNear);
            projection[15] = 1;
        } else {
            projection[0] = 1 / (aspect * tangent);
            projection[5] = 1 / tangent;
            projection[10] = -(zFar + zNear) / (zFar - zNear);
            projection[11] = -1;
            projection[14] = -2 * zFar * zNear / (zFar - zNear);
        }
        float matrix[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, at.x, at.y, at.z, 1};
        const float snap[3] = {0.5f, 0.5f, 0.5f};
        // On the ground the height follows from where the point is.
        const ImGuizmo::OPERATION operation = edit.followGround
            ? ImGuizmo::TRANSLATE_X | ImGuizmo::TRANSLATE_Z : ImGuizmo::TRANSLATE;
        ImGuizmo::PushID(8291);
        ImGuizmo::SetDrawlist(draw);
        ImGuizmo::SetOrthographic(ortho);
        ImGuizmo::SetRect(0, 0, size.x, size.y);
        const bool changed = ImGuizmo::Manipulate(view, projection, operation, ImGuizmo::WORLD, matrix, nullptr,
                                                  io.KeyCtrl ? snap : nullptr);
        const bool gizmoOver = ImGuizmo::IsOver(), gizmoUsing = ImGuizmo::IsUsing();
        ImGuizmo::PopID();
        if (gizmoOver || gizmoUsing) overHandle = hit = true;
        if (gizmoUsing && drag.kind == Drag::Kind::None) beginDrag(ctx, Drag::Kind::Point, edit.bodyId, at);
        if (changed && drag.kind == Drag::Kind::Point) {
            json move = {{"op", "set"}, {"id", edit.bodyId}, {"point", edit.point}, {"undo", false},
                         {"position", {matrix[12], matrix[13], matrix[14]}}};
            if (drag.onGround) move["ground_offset"] = drag.groundOffset;
            run(ctx, std::move(move));
        }
        if (!gizmoUsing && drag.kind == Drag::Kind::Point) endDrag();
        if (!error.empty()) {
            ImVec2 s;
            if (project(at, s)) draw->AddText(ImVec2(s.x + 11, s.y + 10), IM_COL32(255, 100, 80, 255), error.c_str());
        }
    } else if (drag.kind == Drag::Kind::Point) {
        endDrag();
    }

    // The line itself: select the river, or put a point into it.
    if (nearestBody != 0 && !overHandle && !edit.drawPoints) {
        const bool insert = io.KeyCtrl && nearestBody == edit.bodyId;
        hit = overHandle = true;
        draw->AddCircle(nearestAt, insert ? 7.0f : 5.0f, IM_COL32(255, 230, 120, 255), 0, 2.0f);
        if (insert) draw->AddText(ImVec2(nearestAt.x + 10, nearestAt.y - 8), IM_COL32(255, 230, 120, 255), "insert point");
        if (clicked) {
            ctx.selection.clearSelection();
            if (insert) {
                run(ctx, {{"op", "insert"}, {"id", nearestBody}, {"along", nearestAlong}});
            } else {
                run(ctx, {{"op", "select"}, {"id", nearestBody}, {"point", -1}});
            }
        }
    }

    // Draw Points: every click on the ground extends the river.
    if (edit.drawPoints && river) {
        draw->AddText(ImVec2(mouse.x + 16, mouse.y + 12), IM_COL32(255, 230, 120, 255), "click: add point   Esc: done");
        if (!io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) edit.drawPoints = false;
        if (viewportInput && !overHandle) {
            hit = true;
            MeshEdit::SurfaceSnapResult ground;
            if (clicked && MeshEdit::snapToSurface(ctx, mouse, MeshEdit::SurfaceFilter::MeshAndTerrain, ground)) {
                ctx.selection.clearSelection();
                const Water::WaterBody* now = world.findBody(edit.bodyId);
                const float depth = now && !now->riverPoints.empty() ? now->riverPoints.back().depth : 1.0f;
                // The water stands above the bed that was clicked.
                run(ctx, {{"op", "append"}, {"id", edit.bodyId},
                          {"position", {ground.position.x, ground.position.y + depth * 0.5f, ground.position.z}}});
            }
        }
    }

    if (clicked && !overHandle && !edit.drawPoints && !ImGuizmo::IsOver()) edit.point = -1;

    // Picking a point cleared the object selection, so this key is ours.
    if (edit.point >= 0 && !ctx.selection.hasSelection() && drag.kind == Drag::Kind::None && !io.WantTextInput &&
        !ImGui::IsAnyItemActive() && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) && viewportInput &&
        ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
        run(ctx, {{"op", "remove"}, {"id", edit.bodyId}, {"point", edit.point}});
    }
}

} // namespace RiverGizmoUI
