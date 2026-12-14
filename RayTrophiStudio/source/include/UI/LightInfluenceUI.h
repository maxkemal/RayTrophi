#pragma once

// Light inspector "Influence" group, shared by both light panels
// (scene_ui_lights.cpp and the hierarchy/properties panel).
// Pure value editing of Light::influence_* — the caller propagates the change.

#include "imgui.h"
#include "Light.h"
#include "LightInfluence.h"

#include <cstdio>

namespace LightInfluenceUI {

// Returns true when any influence field changed.
inline bool draw(Light& light) {
    if (light.type() == LightType::Directional) return false;

    bool changed = false;
    ImGui::PushID("light_influence");
    ImGui::TextDisabled("Influence");

    float range = light.influence_range;
    if (ImGui::DragFloat("Range (m)", &range, 0.1f, 0.0f, LightInfluence::kMaxRange, "%.2f")) {
        light.influence_range = range < 0.0f ? 0.0f : range;
        changed = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Realtime only. Beyond this distance the light contributes nothing "
                          "(smooth falloff to zero). 0 = automatic from intensity.");
    }
    ImGui::SameLine();
    const float effective = LightInfluence::effectiveRange(light);
    if (effective > 0.0f) {
        ImGui::TextDisabled(light.influence_range > 0.0f ? "%.1f m" : "auto: %.1f m", effective);
    } else {
        ImGui::TextDisabled("unbounded");
    }

    bool box_on = light.influence_box_enabled;
    if (ImGui::Checkbox("Confine to box", &box_on)) {
        light.influence_box_enabled = box_on;
        const bool empty = light.influence_box_min.x == 0.0f && light.influence_box_min.y == 0.0f &&
                           light.influence_box_min.z == 0.0f && light.influence_box_max.x == 0.0f &&
                           light.influence_box_max.y == 0.0f && light.influence_box_max.z == 0.0f;
        if (box_on && empty) {
            const float half = effective > 0.0f ? effective : 5.0f;
            light.influence_box_min = light.position - Vec3(half);
            light.influence_box_max = light.position + Vec3(half);
        }
        changed = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Realtime only. The light lights nothing outside this world box and is "
                          "culled when no visible pixel is inside it. Use for interior lights.");
    }

    ImGui::BeginDisabled(!light.influence_box_enabled);
    if (ImGui::DragFloat3("Box min", &light.influence_box_min.x, 0.1f)) changed = true;
    if (ImGui::DragFloat3("Box max", &light.influence_box_max.x, 0.1f)) changed = true;
    ImGui::EndDisabled();
    if (light.influence_box_enabled && !LightInfluence::boxValid(light)) {
        ImGui::TextDisabled("Box ignored: max must exceed min on every axis.");
    }

    ImGui::PopID();
    return changed;
}

} // namespace LightInfluenceUI
