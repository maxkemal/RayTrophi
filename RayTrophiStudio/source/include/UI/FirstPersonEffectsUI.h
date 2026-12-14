#pragma once

#include "Core/FireMode.h"
#include "Core/PlayerCharacterController.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"

namespace GameDesignUI {

inline void drawFireMode(AppRuntime::FireConfig& fire) {
    UI::Authoring::checkboxRow("fire_auto", "Automatic by default", &fire.automatic);
    UI::Authoring::textRow("fire_mode_var", "Fire mode variable", fire.mode_var, "Optional",
                          {.tooltip = "Scene boolean. True repeats while held; false fires once "
                                      "per press. Bind an Input Map action to var.toggle to let "
                                      "the player choose."});
    if (!AppRuntime::FireMode::validVariable(fire.mode_var)) {
        ImGui::TextWrapped("Use up to 128 letters, digits, dots, underscores, or hyphens.");
    }
}

// Fire cost: spends a named entity resource per shot. The resource itself (current/max) is
// authored in Entity Components -> Resources; reloading is a rule (character.reload ->
// resource.transfer). Nothing here is ammunition-specific.
inline void drawFireCost(AppRuntime::FireCost& cost) {
    UI::Authoring::textRow("fire_cost_resource", "Cost resource", cost.resource, "Free",
                           {.tooltip = "Entity resource spent per shot (Entity Components -> "
                                       "Resources). Empty = free fire."});
    if (!cost.resource.empty()) {
        UI::Authoring::textRow("fire_cost_entity", "Cost entity", cost.entity, "Shooter",
                               {.tooltip = "Components entity that pays; empty = the shooter."});
        UI::Authoring::floatRow("fire_cost_amount", "Cost per shot", &cost.amount,
                                .1f, 0.f, 1000.f, "%.2f");
    }
}

inline void drawFirstPersonEffects(AppRuntime::FirstPersonViewConfig& config,
                                   const std::string& selected_object) {
    auto& lean = config.lean;
    UI::Authoring::floatRow("fp_lean_distance", "Lean distance", &lean.distance_m,
                            .01f, 0.f, 1.f, "%.2f",
                            {.tooltip = "0 disables lean. Bind Lean left/right in Input Bindings.",
                             .unit = "m"});
    if (lean.distance_m > 0.f) {
        UI::Authoring::floatRow("fp_lean_transition", "Lean transition", &lean.transition_s,
                                .01f, 0.f, 1.f, "%.2f", {.unit = "s"});
        UI::Authoring::floatRow("fp_lean_roll", "Lean roll", &lean.roll_deg,
                                .5f, 0.f, 25.f, "%.1f", {.unit = "deg"});
        UI::Authoring::floatRow("fp_lean_clearance", "Lean wall clearance", &lean.clearance_m,
                                .005f, .03f, .3f, "%.3f", {.unit = "m"});
    }

    auto& vm = config.view_model;
    UI::Authoring::textRow("fp_flash_object", "Discharge mesh", vm.flash_object, "Off",
                           {.tooltip = "An emissive view-model part with the held object's prefix."});
    const bool valid_selection = !vm.object.empty() &&
        selected_object.rfind(vm.object + "_", 0) == 0 &&
        selected_object.size() > vm.object.size() + 1;
    ImGui::BeginDisabled(!valid_selection);
    if (ImGui::Button("Use selected part##fp_flash")) {
        vm.flash_object = selected_object;
    }
    ImGui::EndDisabled();
    if (!vm.flash_object.empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Clear##fp_flash")) {
            vm.flash_object.clear();
        }
        UI::Authoring::floatRow("fp_flash_duration", "Discharge duration", &vm.flash_duration_s,
                                .005f, .02f, .3f, "%.3f", {.unit = "s"});
    }
}

} // namespace GameDesignUI
