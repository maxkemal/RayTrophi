#include "PlayerOperatorWidgets.h"
#include <algorithm>

namespace PlayerConsole {
namespace {
struct Draft {
    std::string project;
    std::uint64_t revision = 0;
    json values = json::object();
    json patch = json::object();
    std::string message;
    std::string active_preset;
};
Draft draft;
float number(const char *key, float fallback) {
    return draft.values.contains(key) && draft.values[key].is_number()
               ? draft.values[key].get<float>()
               : fallback;
}
void change(const char *key, const json &value) {
    draft.values[key] = value;
    draft.patch[key] = value;
    draft.active_preset = "custom";
    ui.game_settings_dirty = true;
    draft.message.clear();
}
void hint(const char *text) {
    ImGui::PushStyleColor(ImGuiCol_Text, color(muted));
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}
void field(const char *key, const char *title, float low, float high, float fallback,
           const char *format, const char *explanation) {
    float value = number(key, fallback);
    label(title);
    ImGui::SetNextItemWidth(std::min(S(330.0f), ImGui::GetContentRegionAvail().x));
    const auto widget_id = std::string("##") + key;
    if (ImGui::SliderFloat(widget_id.c_str(), &value, low, high, format)) {
        change(key, value);
    }
    if (draft.values.contains(key) && draft.values[key].is_null()) {
        label(tr("player.mixed_across_surfaces_changing_this_applies_to_every_paint_surface",
                 "Mixed across surfaces; changing this applies to every paint surface."),
              violet);
    }
    hint(explanation);
}
void timer(const char *key, const char *title, float minimum, float maximum, float fallback,
           const char *explanation) {
    ImGui::PushID(key);
    bool enabled = number(key, 0) > 0;
    if (ImGui::Checkbox((std::string(title) + "###timer.enabled." + key).c_str(), &enabled)) {
        change(key, enabled ? fallback : 0.0f);
    }
    ImGui::BeginDisabled(!enabled);
    float seconds = std::max(minimum, number(key, fallback));
    ImGui::SetNextItemWidth(std::min(S(330.0f), ImGui::GetContentRegionAvail().x));
    if (ImGui::SliderFloat(trId("player.seconds", "Seconds"), &seconds, minimum, maximum,
                           tr("player.1f_s", "%.1f s"))) {
        change(key, enabled ? seconds : 0.0f);
    }
    ImGui::EndDisabled();
    hint(explanation);
    ImGui::PopID();
}
bool settingsCall(const std::string &operation, const json &config) {
    json output;
    const auto result = rtapi::playerOperator(operation, config, output);
    ui.next_refresh = 0;
    ui.error = result.ok ? "" : result.error;
    if (!result.ok) {
        return false;
    }
    draft.patch = json::object();
    ui.game_settings_dirty = false;
    draft.message = operation == "game.settings.save" ? "Saved for this game on this Player."
                                                      : "Applied to this session.";
    if (output.value("wet_paint_cleared", false)) {
        draft.message += " Wet paint was cleared.";
    }
    return true;
}
void presets() {
    label(tr("player.room_mood", "ROOM MOOD"), mint);
    const char *names[] = {"calm", "balanced", "lively", "custom"};
    const char *titles[] = {tr("player.calm", "Calm"), tr("player.balanced", "Balanced"),
                            tr("player.lively", "Lively"), tr("player.preset_custom", "Custom")};
    const char *notes[] = {tr("player.fewer_balloons", "Fewer balloons"),
                           tr("player.an_everyday_balance", "An everyday balance"),
                           tr("player.faster_returns", "Faster returns"),
                           tr("player.preset_custom_hint", "Manual tuning")};
    const ImU32 tints[] = {mint, violet, IM_COL32(246, 184, 135, 255),
                           IM_COL32(138, 198, 255, 255)};
    const float avail = ImGui::GetContentRegionAvail().x;
    const int cols = avail >= S(560.0f) ? 4 : 2;
    const float width = std::max(S(110.0f), (avail - S(10.0f) * static_cast<float>(cols - 1)) /
                                                static_cast<float>(cols));
    for (int i = 0; i < 4; ++i) {
        if (i % cols != 0) {
            ImGui::SameLine(0, S(10));
        }
        const bool isActive = (draft.active_preset == names[i]);
        if (presetCard(names[i], titles[i], notes[i], tints[i], isActive, width)) {
            if (i < 3) {
                json result;
                const auto applied =
                    rtapi::playerOperator("game.settings.preset", {{"name", names[i]}}, result);
                if (applied.ok) {
                    ui.game_settings_dirty = true;
                    draft.active_preset = names[i];
                    draft.patch.update(result["patch"]);
                    draft.values.update(result["patch"]);
                    draft.message = "Preset selected. Apply or save when ready.";
                } else {
                    ui.error = applied.error;
                }
            } else {
                draft.active_preset = "custom";
            }
        }
    }
    hint(tr("player.presets_do_not_turn_on_automatic_popping_or_change_texture_resolution",
            "Presets do not turn on automatic popping or change texture resolution."));
}
} // namespace
bool applyGameSettingsDraft(bool save) {
    const auto state = ui.status.value("game_settings", json::object());
    if (!state.value("ready", false) || draft.project != state.value("project", "") ||
        draft.revision != state.value("revision", std::uint64_t{0})) {
        ui.error = "Wait for this game's settings to finish loading";
        return false;
    }
    return settingsCall(save ? "game.settings.save" : "game.settings.apply", draft.patch);
}

void gameSettings() {
    heading(tr("player.game_settings", "Game settings"),
            tr("player.prepare_the_pace_and_paint_feel_for_today_s_group",
               "Prepare the pace and paint feel for today's group."));
    const auto status = ui.status.value("game_settings", json::object());
    if (!status.value("ready", false)) {
        hint(tr("player.open_a_prepared_paint_game_and_wait_for_loading_to_finish",
                "Open a prepared paint game and wait for loading to finish."));
        if (status.contains("error")) {
            ImGui::TextWrapped("%s", translatedMessage(status["error"].get<std::string>()).c_str());
        }
        return;
    }
    const auto project = status.value("project", "");
    const auto revision = status.value("revision", std::uint64_t{0});
    if (draft.project != project || draft.revision != revision) {
        draft = Draft{};
        draft.project = project;
        draft.revision = revision;
        ui.game_settings_dirty = false;
    }
    if (draft.patch.empty()) {
        draft.values = status["values"];
    }

    const bool has_balloons = draft.values.contains("autostart");
    const bool has_paint = draft.values.contains("lifetime_seconds");
    const bool has_reset = draft.values.contains("idle_reset_seconds");
    const bool supports_carry = status.value("supports_carry", false);

    pushSectionTabStyle();
    if (ImGui::BeginTabBar("GameSettingsTabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        if (ImGui::BeginTabItem(trId("player.tab_game_presets_mode", "Presets & Mode"))) {
            ImGui::Spacing();
            presets();
            if (has_balloons) {
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                label(tr("player.play_mode", "PLAY MODE"), mint);
                bool automatic = draft.values.value("autostart", false);
                if (ImGui::RadioButton(
                        trId("player.players_pop_the_balloons", "Players pop the balloons"),
                        !automatic)) {
                    change("autostart", false);
                }
                if (ImGui::GetContentRegionAvail().x >= S(430)) {
                    ImGui::SameLine();
                }
                if (ImGui::RadioButton(trId("player.automatic_demo", "Automatic demo"), automatic)) {
                    change("autostart", true);
                }
                hint(tr("player.player_mode_uses_mouse_or_body_input_automatic_demo_also_pops_"
                        "random_balloons",
                        "Player mode uses mouse or body input. Automatic demo also pops random "
                        "balloons."));

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                label(tr("player.balloon_controls", "BALLOON CONTROLS"), mint);
                const std::string mode =
                    supports_carry ? draft.values.value("interaction_mode", std::string("carry"))
                                   : std::string("pop");
                if (ImGui::RadioButton(trId("player.game_mode_pop", "Touch and pop"),
                                       mode == "pop")) {
                    change("interaction_mode", "pop");
                }
                if (ImGui::GetContentRegionAvail().x >= S(430)) {
                    ImGui::SameLine();
                }
                ImGui::BeginDisabled(!supports_carry);
                if (ImGui::RadioButton(trId("player.game_mode_carry", "Hold to carry"),
                                       mode == "carry")) {
                    change("interaction_mode", "carry");
                }
                ImGui::EndDisabled();
                if (mode == "carry") {
                    hint(tr("player.carry_help",
                            "Click to pop. Hold the left mouse button to carry. Wheel moves in/out. "
                            "Release pops. Escape or opening a menu cancels without popping."));
                } else {
                    hint(tr("player.touch_pop", "Touch and pop"));
                }
            }
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            label(tr("player.quick_room_actions", "QUICK ROOM ACTIONS"), mint);
            if (action(trId("player.clear_paint_f8", "Clear paint / F8"), ImVec2(180, 36))) {
                call("game.settings.clear_paint");
            }
            if (ImGui::GetContentRegionAvail().x >= S(400)) {
                ImGui::SameLine();
            }
            ImGui::BeginDisabled(!draft.values.contains("balloons"));
            if (action(trId("player.renew_popped_balloons", "Renew popped balloons"),
                       ImVec2(215, 36))) {
                call("game.settings.renew_balloons");
            }
            ImGui::EndDisabled();
            if (ImGui::GetContentRegionAvail().x >= S(600)) {
                ImGui::SameLine();
            }
            if (action(trId("player.reset_room_f9", "Reset room / F9"), ImVec2(180, 36))) {
                call("game.reset");
            }
            hint(tr("player.clear_paint_keeps_the_current_game_and_balloons_new_drops_can_still_"
                    "paint_a_0ba46c95",
                    "Clear paint keeps the current game and balloons. New drops can still paint as "
                    "they land."));
            ImGui::EndTabItem();
        }

        if (has_balloons &&
            ImGui::BeginTabItem(trId("player.tab_game_balloons_physics", "Balloons & Physics"))) {
            ImGui::Spacing();
            label(tr("player.balloons", "BALLOONS"), violet);
            int count = static_cast<int>(number("balloons", 5));
            label(tr("player.balloon_count", "Balloon count"));
            ImGui::SetNextItemWidth(std::min(S(330.0f), ImGui::GetContentRegionAvail().x));
            if (ImGui::SliderInt("##balloon_count", &count, 3,
                                 std::max(3, status.value("max_balloons", 3)))) {
                change("balloons", count);
            }
            hint(tr("player.limited_by_the_scene_s_prepared_balloon_meshes_and_particle_budget",
                    "Limited by the scene's prepared balloon meshes and particle budget."));

            const int max_particles = std::max(300, status.value("max_particles_per_balloon", 2400));
            int particles = std::clamp(static_cast<int>(number("particles_per_balloon", 1100.0f)),
                                       300, max_particles);
            label(tr("player.game_paint_amount", "Paint amount"));
            ImGui::SetNextItemWidth(std::min(S(330.0f), ImGui::GetContentRegionAvail().x));
            if (ImGui::SliderInt("##particles_per_balloon", &particles, 300, max_particles, "%d")) {
                change("particles_per_balloon", particles);
            }
            hint(tr("player.game_paint_amount_hint",
                    "Paint drops released by each popped balloon."));

            field("burst_speed", tr("player.game_burst_speed", "Burst speed / intensity"), 0.40f,
                  2.00f, 1.00f, "%.2fx",
                  tr("player.game_burst_speed_hint",
                     "Scales how fast and far paint droplets burst from a popped balloon."));
            field("drop_lifetime", tr("player.game_drop_lifetime", "Paint drop lifetime"), 1.0f,
                  6.0f, 3.0f, tr("player.1f_s", "%.1f s"),
                  tr("player.game_drop_lifetime_hint",
                     "How long mid-air paint drops live if they do not hit a surface."));
            field("confetti_lifetime", tr("player.game_confetti_lifetime", "Confetti lifetime"),
                  1.5f, 10.0f, 4.5f, tr("player.1f_s", "%.1f s"),
                  tr("player.game_confetti_lifetime_hint",
                     "How long celebration confetti stays visible."));

            field("balloon_wall_clearance",
                  tr("player.game_balloon_wall_clearance", "Distance from walls"), 0.0f, 3.0f,
                  0.90f, "%.2f m",
                  tr("player.game_balloon_wall_clearance_hint",
                     "Keeps balloon spawns and drift this far inward from room walls."));
            field("balloon_camera_clearance",
                  tr("player.game_balloon_camera_clearance", "Keep balloons away from camera"),
                  0.0f, 6.0f, 0.0f, "%.2f m",
                  tr("player.game_balloon_camera_clearance_hint",
                     "Minimum distance from the camera for balloon spawns and drift (0 = off)."));

            if (draft.values.contains("wind_strength")) {
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                label(tr("player.balloon_physics", "BALLOON PHYSICS"), mint);
                const bool jolt = draft.values.value("jolt_motion", false) ||
                                  draft.values.value("body_controls", false);
                bool enabled = draft.values.value("jolt_motion", false);
                if (ImGui::Checkbox(trId("player.jolt_motion", "Jolt physics"), &enabled)) {
                    change("jolt_motion", enabled);
                }
                ImGui::BeginDisabled(!jolt);
                field("wind_strength", tr("player.wind_strength", "Wind strength"), 0.0f, 1.0f,
                      0.25f, "%.2f",
                      tr("player.wind_strength_hint", "Set to 0 for still air."));
                bool drop_cycle = draft.values.value("jolt_drop_cycle", false);
                if (ImGui::Checkbox(trId("player.jolt_drop_cycle", "Balloons sometimes drop"),
                                    &drop_cycle)) {
                    change("jolt_drop_cycle", drop_cycle);
                }
                hint(tr("player.jolt_drop_cycle_help",
                        "Off: balloons hover and bob gently where they were born."));
                bool shells = draft.values.value("impact_soft_body", true);
                if (ImGui::Checkbox(trId("player.impact_soft_body", "Soft-body impacts"),
                                    &shells)) {
                    change("impact_soft_body", shells);
                }
                ImGui::EndDisabled();
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            label(tr("player.timing_section", "TIMING & PARK"), violet);
            field("respawn_seconds", tr("player.return_after_a_pop", "Return after a pop"), .25f,
                  60, 3.5f, tr("player.2f_s", "%.2f s"),
                  tr("player.how_long_a_popped_balloon_waits_before_appearing_again",
                     "How long a popped balloon waits before appearing again."));
            field("birth_seconds", tr("player.inflate_playful_birth", "Inflate / playful birth"), 0,
                  3, .75f, tr("player.2f_s", "%.2f s"),
                  tr("player.mesh_balloons_grow_from_tiny_bounce_and_settle_0_means_an_instant_"
                     "appearance",
                     "Mesh balloons grow from tiny, bounce and settle. 0 means an instant "
                     "appearance."));
            ImGui::BeginDisabled(!draft.values.value("autostart", false));
            field("interval_min", tr("player.automatic_pop_minimum", "Automatic pop / minimum"), 2,
                  30, 2.5f, tr("player.1f_s", "%.1f s"),
                  tr("player.only_used_in_automatic_demo_mode",
                     "Only used in automatic demo mode."));
            field("interval_max", tr("player.automatic_pop_maximum", "Automatic pop / maximum"), 2,
                  30, 5, tr("player.1f_s", "%.1f s"),
                  tr("player.must_be_at_least_the_minimum_interval",
                     "Must be at least the minimum interval."));
            ImGui::EndDisabled();

            if (draft.values.contains("park_flowers") || draft.values.contains("park_prop_blob") ||
                draft.values.contains("bounded_camera")) {
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                if (draft.values.contains("park_flowers")) {
                    bool park_flowers = draft.values.value("park_flowers", true);
                    if (ImGui::Checkbox(trId("player.park_flowers", "Park flowers"),
                                        &park_flowers)) {
                        change("park_flowers", park_flowers);
                    }
                    hint(tr("player.park_flowers_help",
                            "Stylized flowers bloom around the park as paint spreads."));
                }
                if (draft.values.contains("park_prop_blob")) {
                    bool park_prop_blob = draft.values.value("park_prop_blob", true);
                    if (ImGui::Checkbox(trId("player.park_prop_blob", "Living park objects (blob)"),
                                        &park_prop_blob)) {
                        change("park_prop_blob", park_prop_blob);
                    }
                    hint(tr("player.park_prop_blob_help",
                            "Park objects gently bounce when painted."));
                }
                if (draft.values.contains("bounded_camera")) {
                    bool bounded_cam = draft.values.value("bounded_camera", true);
                    if (ImGui::Checkbox(trId("player.game_bounded_camera", "Bounded camera look"),
                                        &bounded_cam)) {
                        change("bounded_camera", bounded_cam);
                    }
                    hint(tr("player.game_bounded_camera_help",
                            "Right-drag to look around, wheel to zoom (R to recenter)."));
                }
            }
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem(trId("player.tab_game_paint_surface", "Paint & Surface"))) {
            ImGui::Spacing();
            if (has_paint) {
                label(tr("player.paint_feel_all_surfaces", "PAINT FEEL / ALL SURFACES"), mint);
                field("lifetime_seconds", tr("player.drying_time", "Drying time"), .05f, 120, 12,
                      tr("player.2f_s", "%.2f s"),
                      tr("player.longer_keeps_paint_wet_for_longer_it_does_not_erase_the_dry_colour",
                         "Longer keeps paint wet for longer; it does not erase the dry colour."));
                field("paint_thickness", tr("player.paint_thickness", "Paint thickness"), 0.0f, 1.0f,
                      0.56f, "%.2f",
                      tr("player.paint_thickness_hint",
                         "Sets the relief limit for new paint on every paintable surface."));
                field("diffusion", tr("player.paint_spread", "Paint spread"), 0, 2, .24f, "%.2f",
                      tr("player.higher_lets_wet_colour_spread_farther",
                         "Higher lets wet colour spread farther."));
                field("runoff", tr("player.paint_flow", "Paint flow"), 0, 2, .35f, "%.2f",
                      tr("player.higher_makes_wet_paint_flow_more_strongly_along_surfaces",
                         "Higher makes wet paint flow more strongly along surfaces."));
                const int sizes[] = {512, 1024, 2048};
                const int max_resolution = status.value("max_resolution", 2048);
                const auto current = draft.values["resolution"];
                const auto title =
                    current.is_null()
                        ? std::string(tr("player.mixed_surface_sizes", "Mixed surface sizes"))
                        : std::to_string(current.get<int>());
                ImGui::SetNextItemWidth(std::min(S(240), ImGui::GetContentRegionAvail().x));
                if (ImGui::BeginCombo(trId("player.texture_resolution", "Texture resolution"),
                                      title.c_str())) {
                    for (int size : sizes) {
                        ImGui::BeginDisabled(size > max_resolution);
                        if (ImGui::Selectable(std::to_string(size).c_str(), current == size)) {
                            change("resolution", size);
                        }
                        ImGui::EndDisabled();
                    }
                    ImGui::EndCombo();
                }
                hint(tr("player.applies_to_every_paint_surface_changing_resolution_clears_"
                        "transient_wet_paint",
                        "Applies to every paint surface. Changing resolution clears transient wet "
                        "paint."));
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
            }
            hiddenObjects(draft.values, draft.patch);
            ImGui::EndTabItem();
        }

#ifndef __ANDROID__
        if (has_balloons &&
            ImGui::BeginTabItem(trId("player.tab_game_body_controls", "Body Controls"))) {
            ImGui::Spacing();
            bool body_controls = draft.values.value("body_controls", false);
            ImGui::BeginDisabled(!supports_carry);
            if (ImGui::Checkbox(trId("player.body_controls", "Body controls (camera tracking)"),
                                &body_controls)) {
                change("body_controls", body_controls);
            }
            ImGui::EndDisabled();
            hint(tr("player.two_hand_help",
                    "One hand touches to pop. Two hands hold and carry; separate to release. "
                    "Lost tracking cancels without popping."));
            ImGui::BeginDisabled(!supports_carry || !body_controls);
            float reach = number("body_reach_height", 1.7f);
            ImGui::SetNextItemWidth(std::min(S(220), ImGui::GetContentRegionAvail().x));
            if (ImGui::SliderFloat(trId("player.body_reach_height", "Highest balloon (m)"), &reach,
                                   0.8f, 2.5f, "%.2f m")) {
                change("body_reach_height", reach);
            }
            ImGui::EndDisabled();
            hint(tr("player.body_reach_height_help",
                    "With body controls, balloons are born inside the calibrated floor and up to "
                    "this height: about 1.7 m for adults, 1.3 m for children of 6-10."));
            if (draft.values.contains("body_pop_speed")) {
                ImGui::BeginDisabled(!supports_carry || !body_controls);
                field("body_pop_speed", tr("player.body_pop_speed", "Pop speed"), 0.3f, 6.0f, 1.8f,
                      "%.2f m/s",
                      tr("player.body_pop_speed_help",
                         "A body part that hits a balloon at least this fast pops it; slower "
                         "contact pushes the balloon away."));
                const std::string bones = draft.values.value("body_pop_bones", std::string("hands"));
                label(tr("player.body_pop_bones", "What pops"));
                if (ImGui::RadioButton(trId("player.body_pop_hands", "Hands"), bones == "hands")) {
                    change("body_pop_bones", "hands");
                }
                ImGui::SameLine();
                if (ImGui::RadioButton(trId("player.body_pop_hands_head", "Hands and head"),
                                       bones == "hands_head")) {
                    change("body_pop_bones", "hands_head");
                }
                ImGui::SameLine();
                if (ImGui::RadioButton(trId("player.body_pop_all", "Whole body"), bones == "all")) {
                    change("body_pop_bones", "all");
                }
                const std::string hands = draft.values.value("hand_contact", std::string("auto"));
                label(tr("player.hand_contact", "Hands push balloons"));
                if (ImGui::RadioButton(trId("player.hand_contact_auto", "Automatic"),
                                       hands == "auto")) {
                    change("hand_contact", "auto");
                }
                ImGui::SameLine();
                if (ImGui::RadioButton(trId("player.hand_contact_solid", "Yes"),
                                       hands == "solid")) {
                    change("hand_contact", "solid");
                }
                ImGui::SameLine();
                if (ImGui::RadioButton(trId("player.hand_contact_sensor", "No"),
                                       hands == "sensor")) {
                    change("hand_contact", "sensor");
                }
                ImGui::EndDisabled();
                hint(tr("player.hand_contact_help",
                        "Automatic: hands push in Touch and pop, and only touch in Hold to carry "
                        "(pushing hands would knock the balloon out of a two-hand grip). Body "
                        "controls always use Jolt physics."));
            }
            if (!body_controls && ui.status["camera"].value("state", "") == "tracking") {
                label(tr("player.tracking_but_body_controls_off",
                         "Camera tracking is running, but this game ignores it until Body controls "
                         "is on."),
                      IM_COL32(255, 173, 128, 255));
            }
            ImGui::EndTabItem();
        }
#endif

        if (ImGui::BeginTabItem(trId("player.tab_game_room_reset", "Room & Reset"))) {
            ImGui::Spacing();
            if (has_reset) {
                label(tr("player.room_reset", "ROOM RESET"), violet);
                timer("idle_reset_seconds",
                      tr("player.reset_after_inactivity", "Reset after inactivity"), 10, 3600, 60,
                      tr("player.restarts_the_room_after_this_long_without_a_player_pop_off_means_"
                         "no_idle_reset",
                         "Restarts the room after this long without a player pop. Off means no "
                         "idle reset."));
                timer("finale_reset_seconds",
                      tr("player.reset_after_the_finale", "Reset after the finale"), 3, 120, 10,
                      tr("player.delay_after_the_room_goal_celebration_off_keeps_the_finished_room",
                         "Delay after the room-goal celebration. Off keeps the finished room."));
                bool goal = number("room_goal", 0) > 0;
                if (ImGui::Checkbox(
                        trId("player.enable_room_progress_finale", "Enable room progress / finale"),
                        &goal)) {
                    change("room_goal", goal ? .5f : 0.0f);
                }
                ImGui::BeginDisabled(!goal);
                field("room_goal", tr("player.painted_coverage_goal", "Painted coverage goal"),
                      .05f, 1, .5f, "%.2f",
                      tr("player.the_finale_happens_when_this_fraction_of_the_paintable_area_has_"
                         "been_coloured",
                         "The finale happens when this fraction of the paintable area has been "
                         "coloured."));
                ImGui::EndDisabled();
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
            }
            if (ImGui::TreeNode(trId("player.restore_the_authored_game",
                                     "Restore the authored game"))) {
                hint(tr("player.removes_this_game_s_saved_player_profile_and_reloads_the_original_"
                        "scene_cur_94ac2970",
                        "Removes this game's saved Player profile and reloads the original scene. "
                        "Current paint and session changes are lost. Stop camera input first."));
                if (action(trId("player.restore_and_reload", "Restore and reload"),
                           ImVec2(205, 36))) {
                    if (call("game.settings.restore")) {
                        draft = Draft{};
                    }
                }
                ImGui::TreePop();
            }
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    popSectionTabStyle();

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    if (action(trId("player.apply_to_this_session", "Apply to this session"), ImVec2(205, 40),
               true)) {
        settingsCall("game.settings.apply", draft.patch);
    }
    if (ImGui::GetContentRegionAvail().x >= S(400)) {
        ImGui::SameLine();
    }
    if (action(trId("player.save_for_this_game", "Save for this game"), ImVec2(185, 40))) {
        settingsCall("game.settings.save", draft.patch);
    }
    if (!draft.patch.empty()) {
        if (ImGui::GetContentRegionAvail().x >= S(580)) {
            ImGui::SameLine();
        }
        if (action(trId("player.discard_edits", "Discard edits"), ImVec2(150, 40))) {
            draft.patch = json::object();
            draft.values = status["values"];
            draft.active_preset.clear();
            ui.game_settings_dirty = false;
            draft.message.clear();
        }
        label(tr("player.unapplied_edits_apply_or_save_before_playing",
                 "Unapplied edits / Apply or save before playing."),
              violet);
    }
    hint(tr("player.only_edited_fields_are_applied_demo_changes_renew_balloons_and_clear_in_fli_"
            "d0535529",
            "Only edited fields are applied. Demo changes renew balloons and clear in-flight "
            "effects; texture resizing clears wet paint."));
    if (!draft.message.empty()) {
        label(translatedMessage(draft.message).c_str(), mint);
    }
    if (status.value("saved", false)) {
        label(tr("player.saved_player_defaults_exist_for_this_game",
                 "Saved Player defaults exist for this game."),
              violet);
    }
    if (!status.value("error", "").empty()) {
        ImGui::TextWrapped("%s", translatedMessage(status["error"].get<std::string>()).c_str());
    }
}
} // namespace PlayerConsole
