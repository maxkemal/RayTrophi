#include "UI/RigidConstraintsPanel.h"

#include "imgui.h"
#include "scene_data.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Api/RtApi.h"
#include "Api/RtApiPhysicsRuntime.h"
#include "json.hpp"

#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

// All joint writes go through rtapi::physicsRuntimeCommand so the panel, IPC and Python
// share one validation path. The panel only reads the definition list for display.

namespace RigidConstraintsUI {
namespace {

using RayTrophiSim::RigidConstraintSpec;
using RayTrophiSim::JoltIntegration::JoltConstraintType;
using RayTrophiSim::JoltIntegration::JoltMotorMode;

constexpr float kRadToDeg = 57.29577951308232f;
constexpr float kDegToRad = 0.017453292519943295f;

// Last operation outcome, shown as plain text. Feedback only, no joint data.
std::string g_message;

// Per-joint edit buffer: values being dragged are held here and only committed to the
// core when the drag is released (never remove+add every frame).
struct Draft {
    RigidConstraintSpec spec;
    JoltMotorMode motor_mode = JoltMotorMode::Off;
    float motor_target = 0.0f;
    bool dirty = false;
};
std::unordered_map<std::string, Draft> g_drafts;

const char* typeToken(JoltConstraintType t) {
    switch (t) {
    case JoltConstraintType::Fixed: return "fixed";
    case JoltConstraintType::Hinge: return "hinge";
    case JoltConstraintType::Slider: return "slider";
    case JoltConstraintType::Distance: return "distance";
    }
    return "fixed";
}

const char* modeToken(JoltMotorMode m) {
    switch (m) {
    case JoltMotorMode::Off: return "off";
    case JoltMotorMode::Velocity: return "velocity";
    case JoltMotorMode::Position: return "position";
    }
    return "off";
}

nlohmann::json specToJson(const RigidConstraintSpec& s) {
    nlohmann::json j = {{"id", s.id},
                        {"type", typeToken(s.type)},
                        {"body_a", s.body_a},
                        {"anchor", {s.anchor.x, s.anchor.y, s.anchor.z}},
                        {"motor_max_force", s.motor_max_force}};
    if (!s.body_b.empty()) j["body_b"] = s.body_b;
    if (s.type == JoltConstraintType::Distance) {
        j["anchor_b"] = {s.anchor_b.x, s.anchor_b.y, s.anchor_b.z};
        j["min_distance"] = s.min_distance;
        j["max_distance"] = s.max_distance;
    }
    if ((s.type == JoltConstraintType::Hinge || s.type == JoltConstraintType::Slider) &&
        s.axis.length() >= 1e-6f) {
        j["axis"] = {s.axis.x, s.axis.y, s.axis.z};
    }
    if (s.limits_enabled &&
        (s.type == JoltConstraintType::Hinge || s.type == JoltConstraintType::Slider)) {
        j["limits"] = {{"min", s.limit_min}, {"max", s.limit_max}};
    }
    return j;
}

bool runCommand(const char* op, const nlohmann::json& cfg, std::string& error) {
    nlohmann::json out;
    const auto result = rtapi::physicsRuntimeCommand(op, cfg, out);
    if (!result.ok) error = result.error;
    return result.ok;
}

bool sameSpec(const RigidConstraintSpec& a, const RigidConstraintSpec& b) {
    return a.body_a == b.body_a && a.body_b == b.body_b && a.type == b.type &&
           a.anchor.x == b.anchor.x && a.anchor.y == b.anchor.y && a.anchor.z == b.anchor.z &&
           a.anchor_b.x == b.anchor_b.x && a.anchor_b.y == b.anchor_b.y && a.anchor_b.z == b.anchor_b.z &&
           a.axis.x == b.axis.x && a.axis.y == b.axis.y && a.axis.z == b.axis.z &&
           a.limits_enabled == b.limits_enabled && a.limit_min == b.limit_min &&
           a.limit_max == b.limit_max && a.min_distance == b.min_distance &&
           a.max_distance == b.max_distance && a.motor_max_force == b.motor_max_force;
}

// Replace a definition: remove + add; on failure restore the original.
// The motor mode/target are not part of add_constraint, so they are re-applied after.
void replaceConstraint(const RigidConstraintSpec& before, const RigidConstraintSpec& after,
                       JoltMotorMode mode, float target) {
    std::string err;
    runCommand("remove_constraint", {{"id", before.id}}, err);
    err.clear();
    if (!runCommand("add_constraint", specToJson(after), err)) {
        std::string restore_err;
        runCommand("add_constraint", specToJson(before), restore_err);
        if (before.motor_mode != JoltMotorMode::Off) {
            runCommand("set_constraint_motor",
                       {{"id", before.id}, {"mode", modeToken(before.motor_mode)},
                        {"target", before.motor_target}},
                       restore_err);
        }
        g_message = "Joint '" + before.id + "' edit rejected: " + err;
        return;
    }
    g_message.clear();
    if (mode != JoltMotorMode::Off) {
        if (!runCommand("set_constraint_motor",
                        {{"id", after.id}, {"mode", modeToken(mode)}, {"target", target}}, err))
            g_message = "Motor change rejected: " + err;
    }
}

std::string uniqueJointId(const RayTrophiSim::RigidBodySystem& sys, const std::string& obj) {
    for (int n = 1; n < 100000; ++n) {
        const std::string id = obj + "_joint_" + std::to_string(n);
        bool taken = false;
        for (const auto& c : sys.constraints()) if (c.id == id) { taken = true; break; }
        if (!taken) return id;
    }
    return obj + "_joint";
}

void drawOne(SceneData& scene, const RigidConstraintSpec& c,
             const std::string& selected, bool& remove_requested) {
    // Edit buffer: re-seeded from the core every frame unless a drag is in progress.
    Draft& d = g_drafts[c.id];
    if (!d.dirty) {
        d.spec = c;
        d.motor_mode = c.motor_mode;
        d.motor_target = c.motor_target;
    }
    RigidConstraintSpec& e = d.spec;
    bool apply_now = false;
    // Drag widgets: mark dirty while dragging, commit only on release.
    auto edited = [&](bool changed) {
        if (changed) d.dirty = true;
        if (ImGui::IsItemDeactivatedAfterEdit()) apply_now = true;
    };
    const bool selected_is_a = (c.body_a == selected);
    const bool is_hinge = c.type == JoltConstraintType::Hinge;
    const bool is_slider = c.type == JoltConstraintType::Slider;
    const bool is_distance = c.type == JoltConstraintType::Distance;

    ImGui::PushID(c.id.c_str());
    ImGui::Text("%s", c.id.c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Remove##jrm")) remove_requested = true;

    // Type
    static const char* kTypes[] = {"Fixed", "Hinge", "Slider", "Distance"};
    int type_idx = static_cast<int>(c.type);
    ImGui::SetNextItemWidth(140);
    if (ImGui::Combo("Type##jt", &type_idx, kTypes, 4)) {
        e.type = static_cast<JoltConstraintType>(type_idx);
        d.dirty = true;
        apply_now = true;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Fixed: weld. Hinge: rotate about the axis. Slider: translate along the axis.\n"
                          "Distance: keep the two anchors between min and max distance.");

    // Other body
    const std::string& other = selected_is_a ? c.body_b : c.body_a;
    std::string other_label = other.empty() ? "World" : other;
    ImGui::SetNextItemWidth(180);
    if (ImGui::BeginCombo("Other body##jother", other_label.c_str())) {
        if (selected_is_a && ImGui::Selectable("World", other.empty())) {
            e.body_b.clear();
            d.dirty = true;
            apply_now = true;
        }
        for (const auto& rb : scene.rigid_bodies) {
            if (rb.source_name.empty() || rb.source_name == selected) continue;
            if (ImGui::Selectable(rb.source_name.c_str(), rb.source_name == other)) {
                if (selected_is_a) e.body_b = rb.source_name; else e.body_a = rb.source_name;
                d.dirty = true;
                apply_now = true;
            }
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("The body this joint connects to. \"World\" pins the selected body to static space.");

    ImGui::SetNextItemWidth(220);
    edited(ImGui::DragFloat3("Anchor (m)##ja", &e.anchor.x, 0.01f));
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("World-space pivot in metres (point on body A for Distance).");
    if (is_distance) {
        ImGui::SetNextItemWidth(220);
        edited(ImGui::DragFloat3("Anchor B (m)##jab", &e.anchor_b.x, 0.01f));
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("World-space point on body B (or the world) in metres.");
    }
    if (is_hinge || is_slider) {
        ImGui::SetNextItemWidth(220);
        edited(ImGui::DragFloat3("Axis##jax", &e.axis.x, 0.01f));
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("World-space hinge / slide axis (normalised by the solver).");
    }

    // Limits
    if (is_hinge || is_slider) {
        if (ImGui::Checkbox("Limits##jle", &e.limits_enabled)) {
            d.dirty = true;
            apply_now = true;
        }
        if (e.limits_enabled) {
            const float scale = is_hinge ? kRadToDeg : 1.0f;
            float lo = e.limit_min * scale, hi = e.limit_max * scale;
            const char* fmt = is_hinge ? "%.1f deg" : "%.3f m";
            const float speed = is_hinge ? 0.5f : 0.01f;
            ImGui::SetNextItemWidth(110);
            const bool lo_changed = ImGui::DragFloat("Min##jlo", &lo, speed, 0.0f, 0.0f, fmt);
            if (lo_changed) e.limit_min = lo / scale;
            edited(lo_changed);
            ImGui::SameLine();
            ImGui::SetNextItemWidth(110);
            const bool hi_changed = ImGui::DragFloat("Max##jhi", &hi, speed, 0.0f, 0.0f, fmt);
            if (hi_changed) e.limit_max = hi / scale;
            edited(hi_changed);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(is_hinge ? "Hinge angle limits in DEGREES (stored in radians)."
                                           : "Slider travel limits in metres.");
        }
    }
    if (is_distance) {
        ImGui::SetNextItemWidth(110);
        edited(ImGui::DragFloat("Min dist (m)##jmin", &e.min_distance, 0.01f, -1.0f, 1000.0f, "%.3f"));
        ImGui::SameLine();
        ImGui::SetNextItemWidth(110);
        edited(ImGui::DragFloat("Max dist (m)##jmax", &e.max_distance, 0.01f, -1.0f, 1000.0f, "%.3f"));
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Allowed distance range in metres. A negative value means: use the authored distance.");
    }

    // Motor (hinge / slider only)
    JoltMotorMode& motor_mode = d.motor_mode;
    float& motor_target = d.motor_target;
    if (is_hinge || is_slider) {
        static const char* kModes[] = {"Off", "Velocity", "Position"};
        int mode_idx = static_cast<int>(d.motor_mode);
        ImGui::SetNextItemWidth(120);
        if (ImGui::Combo("Motor##jm", &mode_idx, kModes, 3)) {
            motor_mode = static_cast<JoltMotorMode>(mode_idx);
            d.dirty = true;
            apply_now = true;
        }
        if (motor_mode != JoltMotorMode::Off) {
            const float scale = is_hinge ? kRadToDeg : 1.0f;
            const bool vel = motor_mode == JoltMotorMode::Velocity;
            const char* fmt = is_hinge ? (vel ? "%.1f deg/s" : "%.1f deg") : (vel ? "%.3f m/s" : "%.3f m");
            float t = motor_target * scale;
            ImGui::SetNextItemWidth(130);
            const bool t_changed = ImGui::DragFloat("Target##jmt", &t, is_hinge ? 0.5f : 0.01f, 0.0f, 0.0f, fmt);
            if (t_changed) motor_target = t / scale;
            edited(t_changed);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Velocity mode: speed to hold. Position mode: angle (deg) / travel (m) to reach.");
            ImGui::SetNextItemWidth(130);
            edited(ImGui::DragFloat("Max force##jmf", &e.motor_max_force, 1.0f, 0.0f, 1.0e7f, "%.1f"));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Maximum motor force (N) / torque (N*m).");
        }
    }

    ImGui::Separator();
    ImGui::PopID();

    // Apply. Structural edits (and max force) rebuild; motor mode/target use the dedicated call.
    if (apply_now) {
        if (!sameSpec(c, e)) {
            replaceConstraint(c, e, motor_mode, motor_target);
        } else if (motor_mode != c.motor_mode || motor_target != c.motor_target) {
            std::string err;
            if (!runCommand("set_constraint_motor",
                            {{"id", c.id}, {"mode", modeToken(motor_mode)}, {"target", motor_target}},
                            err))
                g_message = "Motor change rejected: " + err;
            else
                g_message.clear();
        }
        d.dirty = false;
    }
}

} // namespace

void drawJointsPanel(SceneData& scene, RayTrophiSim::RigidBodySystem& system,
                     const std::string& selected_body) {
    if (selected_body.empty()) {
        ImGui::TextDisabled("Select a rigid body to edit its joints.");
        return;
    }

    // Snapshot of the definitions that touch this body; edits below mutate the system's
    // list, so iterate a copy and re-read everything next frame.
    std::vector<RigidConstraintSpec> mine;
    for (const auto& c : system.constraints())
        if (c.body_a == selected_body || c.body_b == selected_body) mine.push_back(c);

    if (ImGui::Button("Add Joint##jadd")) {
        RigidConstraintSpec s;
        s.id = uniqueJointId(system, selected_body);
        s.body_a = selected_body;
        s.type = JoltConstraintType::Fixed;
        s.anchor = scene.nodeWorldCenter(selected_body);
        std::string err;
        if (runCommand("add_constraint", specToJson(s), err)) g_message.clear();
        else g_message = "Add joint failed: " + err;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Create a Fixed joint between this body and the World, anchored at the object's centre.\n"
                          "Change the type / other body below. Joints are saved with the project.");

    if (!g_message.empty()) {
        ImGui::TextWrapped("%s", g_message.c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Result of the last joint edit.");
    }

    if (mine.empty()) {
        ImGui::TextDisabled("No joints reference this body.");
        return;
    }
    ImGui::Separator();
    std::string to_remove;
    for (const auto& c : mine) {
        bool remove_requested = false;
        drawOne(scene, c, selected_body, remove_requested);
        if (remove_requested) to_remove = c.id;
    }
    if (!to_remove.empty()) {
        std::string err;
        if (!runCommand("remove_constraint", {{"id", to_remove}}, err))
            g_message = "Remove joint failed: " + err;
        g_drafts.erase(to_remove);
    }
}

} // namespace RigidConstraintsUI
