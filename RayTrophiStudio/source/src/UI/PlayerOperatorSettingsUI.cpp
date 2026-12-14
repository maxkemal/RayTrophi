#include "PlayerOperatorWidgets.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiPresentationTier.h"
#include "Core/RuntimeFrameStep.h"
#include <fstream>

namespace PlayerConsole {
void players() {
    heading(tr("player.player_appearance", "Player appearance"),
            tr("player.use_a_live_camera_cutout_or_a_prepared_3d_character_driven_by_body_tracking",
               "Use a live camera cutout or a prepared 3D character driven by body tracking."));
    const bool active = ui.status["camera"].value("active", false);
    ImGui::BeginDisabled(active);
    if (action(trId("player.camera_card", "Camera card"), ImVec2(180, 60),
               ui.status["preferences"]["appearance"] == "camera")) {
        call("appearance.camera");
    }
    ImGui::SameLine();
    label(tr("player.cutout_from_the_camera_existing_video_card_renderer",
             "Cutout from the camera\nExisting video-card renderer"),
          muted);
    ImGui::Spacing();
    ImGui::Separator();
    label(tr("player.3d_avatars", "3D AVATARS"), violet);
    const auto characters = ui.status.value("characters", json::array());
    if (characters.empty()) {
        wrapped(tr("player.this_scene_has_no_character_prepare_a_rigged_character_in_"
                              "studio_and_save_t_5b1f2051",
                              "This scene has no character. Prepare a rigged character in Studio "
                              "and save the scene to use avatar mode."));
    }
    for (const auto &character : characters) {
        const auto name = character["name"].get<std::string>();
        const auto title = name + (character.value("ready", false)
                                       ? tr("player.prepared", "  / Prepared")
                                       : tr("player.needs_body_mapping", "  / Needs body mapping"));
        ImGui::PushID(name.c_str());
        if (ImGui::Selectable((title + "###avatar").c_str(), ui.avatar == name, 0, ImVec2(0, 34))) {
            ui.avatar = name;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", translatedMessage(character.value("reason", "")).c_str());
        }
        ImGui::PopID();
    }
    ImGui::SetNextItemWidth(S(160));
    ImGui::InputInt(trId("player.tracked_person_id", "Tracked person ID"), &ui.person_id);
    wrapped(tr("player.person_ids_appear_in_the_live_tracking_check_below_each_avatar_"
                          "binds_to_one_42cbe919",
                          "Person IDs appear in the live tracking check below. Each avatar binds "
                          "to one person; it is not copied for every player."));
    ImGui::BeginDisabled(ui.avatar.empty());
    if (action(trId("player.use_selected_avatar", "Use selected avatar"), ImVec2(210, 42), true)) {
        call("avatar.bind", {{"character", ui.avatar}, {"person_id", ui.person_id}});
    }
    ImGui::EndDisabled();
    if (ImGui::CollapsingHeader(trId("player.developer_import_prepared_rig_mapping",
                                     "Developer / import prepared rig mapping"))) {
        ImGui::InputTextWithHint(
            "##mapping", tr("player.path_to_body_mapping_json", "Path to body mapping JSON"),
            ui.mapping_path, sizeof(ui.mapping_path));
        if (action(trId("player.bind_from_mapping_file", "Bind from mapping file"))) {
            std::ifstream stream(AppRuntime::projectPathFromUtf8(ui.mapping_path),
                                 std::ios::binary);
            const auto document = json::parse(stream, nullptr, false);
            if (document.is_discarded() || !document.is_object()) {
                ui.error = "Choose a valid mapping JSON object";
            } else {
                call(
                    "avatar.bind",
                    {{"character", ui.avatar}, {"person_id", ui.person_id}, {"mapping", document}});
            }
        }
    }
    ImGui::EndDisabled();
    if (active) {
        label(tr("player.stop_camera_input_before_changing_appearance",
                 "Stop camera input before changing appearance."),
              muted);
    }
    ImGui::Spacing();
    label(tr("player.live_tracking_check", "LIVE TRACKING CHECK"), mint);
    const auto persons = ui.status["body"].value("persons", json::array());
    ImGui::TextUnformatted(Localization::format("player.tracked_count", "{count} player(s) tracked",
                                                {{"count", persons.size()}})
                               .c_str());
    for (const auto &person : persons) {
        ImGui::Text(tr("player.person_d_confidence_0f", "Person %d / confidence %.0f%%"),
                    person["id"].get<int>(), person["confidence"].get<double>() * 100);
    }
    if (persons.empty()) {
        wrapped(
            tr("player.start_tracking_in_camera_room_then_stand_inside_the_calibrated_floor_area",
               "Start tracking in Camera & room, then stand inside the calibrated floor area."));
    }
}

enum class RenderPreset {
    Performance = 0,
    Balanced = 1,
    Quality = 2,
    Custom = 3,
};

static RenderPreset detectRenderPreset(const json &render) {
    const std::string q = render.value("quality", std::string("auto"));
    const bool taa = render.value("taa", false);
    const bool dof = render.value("dof", false);
    const bool prepass = render.value("depth_prepass", true);
    const bool probes = render.value("probe_enabled", false);
    const bool rtShadow = render.value("rt_shadow", false);
    if (q == "performance" && !taa && !dof && prepass && !probes && !rtShadow) {
        return RenderPreset::Performance;
    }
    if (q == "balanced" && taa && !dof && prepass && !probes && !rtShadow) {
        return RenderPreset::Balanced;
    }
    if ((q == "quality" || q == "full") && taa && dof && prepass) {
        return RenderPreset::Quality;
    }
    return RenderPreset::Custom;
}

static void renderSettings(const json &render) {
    json presentation;
    const bool hasPresentation = rtapi::getPresentationStatus(presentation).ok;
    const std::string requested = hasPresentation
        ? presentation.value("requested_tier", std::string("fast_raster")) : std::string();
    const std::string active = hasPresentation
        ? presentation.value("active_tier", std::string()) : std::string();
    const bool fullRt = active == "full_vulkan_rt";
    const bool hybrid = active == "hybrid_rayfusion_rt";
    const bool raster = active == "automatic" || active == "fast_raster" || hybrid;
    const bool rtPath = raster && active != "fast_raster" &&
        presentation.value("hardware_rt", false) && presentation.value("ray_query", false);
    const auto tierName = [](const std::string &tier) {
        if (tier == "fast_raster") {
            return std::string(tr("player.tier_fast_raster", "Fast Raster"));
        }
        if (tier == "hybrid_rayfusion_rt") {
            return std::string(tr("player.tier_hybrid", "Hybrid RT"));
        }
        if (tier == "full_vulkan_rt") {
            return std::string(tr("player.tier_full_rt", "Full RT"));
        }
        if (tier == "automatic") {
            return std::string(tr("player.tier_automatic", "Automatic"));
        }
        return tier.empty() ? std::string(tr("player.tier_unknown", "Unknown")) : tier;
    };
    const auto qualityLabel = [](const std::string &value) {
        return value == "native_aa"
            ? std::string(tr("player.render_upscale_native_aa", "Native AA")) : value;
    };
    const auto combo = [&](const char *key, const char *label, const char *field,
                           std::initializer_list<const char *> options,
                           const char *fallback = "auto") {
        const std::string current = render.value(field, std::string(fallback));
        const std::string preview = qualityLabel(current);
        ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
        if (ImGui::BeginCombo(trId(key, label), preview.c_str())) {
            for (const char *option : options) {
                const std::string display = qualityLabel(option);
                if (ImGui::Selectable(display.c_str(), current == option)) {
                    call("render.configure", {{field, option}});
                }
            }
            ImGui::EndCombo();
        }
    };
    const auto toggle = [&](const char *key, const char *label, const char *field,
                            bool fallback = false) {
        bool value = render.value(field, fallback);
        if (ImGui::Checkbox(trId(key, label), &value)) {
            call("render.configure", {{field, value}});
        }
        return value;
    };

    const bool hasHardwareRt = hasPresentation && presentation.value("hardware_rt", false);
    const bool hasRayQuery = hasPresentation && presentation.value("ray_query", false);
    const bool hybridSupported = hasHardwareRt && hasRayQuery;
#ifdef _WIN32
    const bool fullRtSupported = hasHardwareRt;
#else
    const bool fullRtSupported = false;
#endif
    const auto tierSupported = [&](const std::string &tier) {
        if (tier == "hybrid_rayfusion_rt") {
            return hybridSupported;
        }
        if (tier == "full_vulkan_rt") {
            return fullRtSupported;
        }
        return true;
    };
    const auto friendlyFallback = [](const std::string &raw) -> std::string {
        if (raw.find("hardware RT") != std::string::npos ||
            raw.find("ray query") != std::string::npos) {
            return tr("player.fallback_no_hw_rt",
                      "This graphics card does not support hardware Ray Tracing. Using Fast Raster instead.");
        }
        if (raw.find("Vulkan 1.3") != std::string::npos ||
            raw.find("swapchain") != std::string::npos) {
            return tr("player.fallback_needs_vk13",
                      "Full Ray Tracing requires Windows with a Vulkan 1.3 graphics driver.");
        }
        if (raw.find("acceleration structure") != std::string::npos) {
            return tr("player.fallback_no_scene_as",
                      "Ray Tracing could not prepare the scene on this GPU. Switched back to Fast Raster.");
        }
        if (raw.find("waiting for the first") != std::string::npos) {
            return tr("player.fallback_starting_rt", "Starting Full Ray Tracing...");
        }
        if (raw.find("did not publish") != std::string::npos) {
            return tr("player.fallback_rt_frame_failed",
                      "Full Ray Tracing could not render a frame. Switched back to Fast Raster.");
        }
        if (raw.find("interactive presentation target") != std::string::npos) {
            return tr("player.fallback_rt_not_owner",
                      "Full Ray Tracing is not available in this display mode. Using Hybrid RT instead.");
        }
        return raw;
    };

    static bool showCustomGraphics = false;
    const RenderPreset currentPreset = detectRenderPreset(render);
    if (currentPreset == RenderPreset::Custom) {
        showCustomGraphics = true;
    }

    label(tr("player.graphics_presets", "GRAPHICS PRESETS"), mint);
    const float avail = ImGui::GetContentRegionAvail().x;
    const int cols = avail >= S(560.0f) ? 4 : 2;
    const float cardW = std::max(S(110.0f), (avail - S(10.0f) * static_cast<float>(cols - 1)) /
                                                static_cast<float>(cols));
    struct PresetDef {
        const char *id;
        const char *title;
        const char *subtitle;
        ImU32 tint;
        RenderPreset kind;
    };
    const PresetDef defs[4] = {
        {"perf", tr("player.preset_performance", "Performance"),
         tr("player.preset_performance_hint", "Max FPS / iGPU"), mint, RenderPreset::Performance},
        {"bal", tr("player.preset_balanced", "Balanced"),
         tr("player.preset_balanced_hint", "Smooth + TAA"), violet, RenderPreset::Balanced},
        {"qual", tr("player.preset_quality", "Quality"),
         tr("player.preset_quality_hint", "TAA + DoF"), IM_COL32(246, 184, 135, 255),
         RenderPreset::Quality},
        {"custom", tr("player.preset_custom", "Custom"),
         tr("player.preset_custom_hint", "Manual tuning"), IM_COL32(138, 198, 255, 255),
         RenderPreset::Custom},
    };
    for (int i = 0; i < 4; ++i) {
        if (i % cols != 0) {
            ImGui::SameLine(0, S(10));
        }
        const bool isActive = (currentPreset == defs[i].kind) ||
                              (defs[i].kind == RenderPreset::Custom && showCustomGraphics &&
                               currentPreset == RenderPreset::Custom);
        if (presetCard(defs[i].id, defs[i].title, defs[i].subtitle, defs[i].tint, isActive,
                       cardW)) {
            if (defs[i].kind == RenderPreset::Performance) {
                showCustomGraphics = false;
                call("render.configure",
                     {{"quality", "performance"},
                      {"taa", false},
                      {"dof", false},
                      {"depth_prepass", true},
                      {"surface_normal_maps", true},
                      {"probe_enabled", false},
                      {"rt_shadow", false}});
            } else if (defs[i].kind == RenderPreset::Balanced) {
                showCustomGraphics = false;
                call("render.configure",
                     {{"quality", "balanced"},
                      {"taa", true},
                      {"dof", false},
                      {"depth_prepass", true},
                      {"surface_normal_maps", true},
                      {"probe_enabled", false}});
            } else if (defs[i].kind == RenderPreset::Quality) {
                showCustomGraphics = false;
                call("render.configure",
                     {{"quality", "quality"},
                      {"taa", true},
                      {"dof", true},
                      {"depth_prepass", true},
                      {"surface_normal_maps", true}});
            } else {
                showCustomGraphics = true;
            }
        }
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    label(tr("player.render_lighting", "RENDERER"), violet);
    ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
    const std::string selectedLabel = tierName(requested.empty() ? active : requested);
    if (ImGui::BeginCombo(trId("player.presentation_tier", "Renderer"), selectedLabel.c_str())) {
        const std::string unsupportedSuffix =
            std::string(" (") + tr("player.tier_unsupported", "Unsupported") + ")";
        for (const char *tier : {"automatic", "fast_raster", "hybrid_rayfusion_rt", "full_vulkan_rt"}) {
            const bool supported = tierSupported(tier);
            const std::string itemLabel =
                supported ? tierName(tier) : (tierName(tier) + unsupportedSuffix);
            ImGui::BeginDisabled(!supported);
            if (ImGui::Selectable(itemLabel.c_str(), requested == tier)) {
                call("render.configure", {{"presentation_tier", tier}});
            }
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
    label(tr("player.presentation_session_only", "Renderer choice applies to this session."), muted);
    if (hasPresentation && !hybridSupported && !fullRtSupported) {
        label(tr("player.presentation_rt_unsupported_note",
                 "This graphics card does not support hardware Ray Tracing; Fast Raster is used."),
              muted);
    }
    if (!raster && !fullRt) {
        label(tr("player.presentation_unknown", "Active renderer is unavailable."), muted);
    } else if (requested != active && !requested.empty()) {
        const std::string status =
            std::string(tr("player.presentation_active", "Active renderer")) + " · " +
            tierName(active);
        label(status.c_str(), muted);
        const auto fallback = presentation.value("fallback_reason", std::string{});
        if (!fallback.empty()) {
            const std::string friendly = friendlyFallback(fallback);
            ImGui::PushStyleColor(ImGuiCol_Text, muted);
            ImGui::TextWrapped("%s", friendly.c_str());
            ImGui::PopStyleColor();
        }
    }

    const bool sceneLighting = render.value("preview_lighting", std::string("scene")) == "scene";
    if (showCustomGraphics || currentPreset == RenderPreset::Custom) {
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        label(tr("player.custom_graphics_controls", "CUSTOM GRAPHICS CONTROLS"), mint);
        if (raster) {
            combo("player.render_quality", "Quality preset", "quality",
                  {"auto", "performance", "balanced", "quality", "full"});
            combo("player.render_lighting_mode", "Lighting mode", "preview_lighting",
                  {"scene", "three_point"}, "scene");
            toggle("player.render_taa", "Temporal anti-aliasing (TAA)", "taa");
            toggle("player.render_dof", "Depth of field (DoF)", "dof");
            toggle("player.render_depth_prepass", "Depth prepass", "depth_prepass", true);
#ifdef __ANDROID__
            toggle("player.render_surface_normal_maps", "Surface normal maps",
                   "surface_normal_maps", false);
#else
            toggle("player.render_surface_normal_maps", "Surface normal maps",
                   "surface_normal_maps", true);
#endif
        }
#ifdef _WIN32
        if (hybrid || fullRt) {
            const auto upscale = render.value("upscale", std::string("auto"));
            if (hybrid && !render.value("taa", false)) {
                label(tr("player.render_fsr_requires_taa", "Enable TAA to use FSR in Hybrid RT."),
                      muted);
            } else {
                combo("player.render_upscale", "Upscaling (FSR)", "upscale",
                      {"auto", "off", "fsr"});
                if (upscale != "off") {
                    combo("player.render_upscale_quality", "Upscaler quality", "upscale_quality",
                          {"auto", "quality", "balanced", "performance", "ultra_performance",
                           "native_aa"});
                    const bool fsrActive = render.value("fsr_active", false);
                    label(fsrActive ? tr("player.render_fsr_active", "FSR active")
                                    : tr("player.render_fsr_inactive", "FSR inactive"),
                          muted);
                }
            }
        }
#endif
        if (fullRt) {
            combo("player.render_denoiser", "RT denoiser (SVGF)", "denoiser",
                  {"auto", "off", "svgf"});
        }
        if (raster) {
            if (rtPath && sceneLighting && render.value("rt_shadow_supported", false)) {
                toggle("player.render_rt_shadow", "RT hardware shadows", "rt_shadow");
            }
            if (toggle("player.render_light_probes", "Light probes (GI)", "probe_enabled")) {
                ImGui::Indent(S(16));
                toggle("player.render_probe_follow_camera", "Probes follow active camera",
                       "probe_follow_camera");
                if (rtPath) {
                    bool traced =
                        render.value("probe_producer", std::string("sky_bake")) == "traced";
                    if (ImGui::Checkbox(trId("player.render_probe_traced", "Ray-traced probes"),
                                        &traced)) {
                        call("render.configure",
                             {{"probe_producer", traced ? "traced" : "sky_bake"}});
                    }
                    if (traced) {
                        toggle("player.render_probe_bounce", "Probe multi-bounce", "probe_bounce");
                    }
                }
                ImGui::Unindent(S(16));
            }
            if (hybrid && presentation.contains("skin_min_screen_px")) {
                float minPx = presentation.value("skin_min_screen_px", 8.0f);
                ImGui::SetNextItemWidth(S(180));
                if (ImGui::SliderFloat(trId("player.skin_min_screen_px", "Skinned RT min size (px)"),
                                       &minPx, 0.0f, 256.0f, "%.0f")) {
                    json ignored;
                    const auto result = rtapi::setSkinnedAsPolicy(static_cast<double>(minPx),
                                                                  std::nullopt, ignored);
                    ui.error = result.ok ? "" : result.error;
                }
                int defer = presentation.value("skin_max_defer_frames", 15);
                ImGui::SetNextItemWidth(S(180));
                if (ImGui::SliderInt(
                        trId("player.skin_max_defer_frames", "Skinned RT max defer (frames)"),
                        &defer, 0, 120)) {
                    json ignored;
                    const auto result = rtapi::setSkinnedAsPolicy(
                        std::nullopt, static_cast<int64_t>(defer), ignored);
                    ui.error = result.ok ? "" : result.error;
                }
            }
        }
    }
    ImGui::Spacing();
    if (action(trId("player.render_reset_defaults", "Reset render defaults"), ImVec2(S(240), 38))) {
        showCustomGraphics = false;
        call("render.reset", json::object());
    }
}

static void sceneLightsTab() {
    label(tr("player.scene_lights_shadows", "SCENE LIGHTS"), violet);
    bool any = false;
    for (const auto &light : rtapi::listLights()) {
        if (!light.visible) {
            continue;
        }
        any = true;
        ImGui::PushID(light.index);
        bool shadows = light.cast_shadows;
        if (ImGui::Checkbox(trId("player.light_cast_shadows", "Cast Shadows"), &shadows)) {
            const auto result = rtapi::setLightCastShadows(light.index, shadows);
            ui.error = result.ok ? "" : result.error;
        }
        ImGui::SameLine();
        const auto name = light.name.empty() ? "Light #" + std::to_string(light.index) : light.name;
        label(name.c_str());
        if (light.type == "point" || light.type == "spot" || light.type == "area") {
            float falloff = light.distance_falloff;
            ImGui::SetNextItemWidth(S(160));
            if (ImGui::SliderFloat(trId("player.light_distance_falloff", "Falloff"), &falloff,
                                   0.0f, 2.0f, "%.2f")) {
                const auto result = rtapi::setLightDistanceFalloff(light.index, falloff);
                ui.error = result.ok ? "" : result.error;
            }
        }
        ImGui::PopID();
    }
    if (!any) {
        label(tr("player.no_visible_scene_lights", "No visible scene lights."), muted);
    }
}

static void toneMapping(const json &tone) {
    struct Option {
        const char *mode;
        const char *label;
    };
    const Option options[] = {
        {"scene", tr("player.tone_mapping_scene", "Scene default")},
        {"agx", "AgX"},
        {"aces_fitted", "ACES Fitted"},
        {"uncharted", "Uncharted"},
        {"filmic", "Hejl Filmic"},
        {"linear", tr("player.tone_mapping_linear", "Linear (clip)")},
        {"reinhard", "Reinhard"},
    };
    const auto optionLabel = [&](const std::string &mode) {
        for (const auto &option : options) {
            if (mode == option.mode) {
                return std::string(option.label);
            }
        }
        return mode;
    };
    const auto mode = tone.value("mode", std::string("scene"));
    const auto active = tone.value("active", std::string());
    const auto scene = tone.value("scene", std::string());
    const auto preview = mode == "scene" ? optionLabel(mode) + " · " + optionLabel(scene)
                                         : optionLabel(mode);
    label(tr("player.tone_mapping", "Tone mapping"));
    ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##tone_mapping", preview.c_str())) {
        for (const auto &option : options) {
            const bool selected = mode == option.mode;
            if (ImGui::Selectable(option.label, selected)) {
                call("render.tone_mapping", {{"mode", option.mode}});
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    if ((!active.empty()) && active != (mode == "scene" ? scene : mode)) {
        ImGui::TextWrapped("%s · %s", tr("player.active_transform", "Active transform"),
                           optionLabel(active).c_str());
    }
}

static void advancedColor(const json &render) {
    label(tr("player.color_advanced", "COLOR ADJUSTMENTS"), mint);
    const auto color = render.value("color", json::object());
    const auto slider = [&](const char *key, const char *title, float fallback, float minimum,
                            float maximum, const char *format) {
        float value = color.value(key, fallback);
        ImGui::PushID(key);
        label(title);
        ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
        if (ImGui::SliderFloat("##value", &value, minimum, maximum, format,
                               ImGuiSliderFlags_AlwaysClamp)) {
            call("render.color", {{key, value}});
        }
        ImGui::PopID();
    };
    slider("ev_compensation", tr("player.color_ev_compensation", "Exposure compensation"),
           0.0f, -4.0f, 4.0f, "%.2f EV");
    slider("saturation", tr("player.color_saturation", "Saturation"), 1.0f, 0.0f, 4.0f, "%.2f");
    slider("gamma", tr("player.color_gamma", "Gamma"), 1.0f, 0.1f, 10.0f, "%.2f");

    const auto tone = render.value("tone_mapping", json::object());
    const bool hasOverride = !color.value("saved", json::object()).empty() ||
                             tone.value("mode", std::string("scene")) != "scene";
    ImGui::BeginDisabled(!hasOverride);
    if (ImGui::Button(trId("player.color_reset_rtp", "Restore RTP colors"))) {
        call("render.color", {{"reset", true}});
    }
    ImGui::EndDisabled();
}

void display() {
    heading(tr("player.display_performance", "Display & performance"),
            tr("player.set_up_the_game_screen_or_projector_then_choose_the_render_size",
               "Set up the game screen or projector, then choose the render size."));

    const auto status = ui.status["display"];
    const bool hasRender = ui.status.contains("render") && ui.status["render"].is_object();

    pushSectionTabStyle();
    if (ImGui::BeginTabBar("DisplaySettingsTabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
        if (hasRender &&
            ImGui::BeginTabItem(trId("player.tab_graphics_performance", "Graphics & Performance"))) {
            ImGui::Spacing();
            renderSettings(ui.status["render"]);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem(trId("player.tab_screen_resolution", "Screen & Resolution"))) {
            ImGui::Spacing();
            label(tr("common.language", "Language / Dil"));
            languagePicker(230);
            const auto locale_error = ui.status.value("language", json::object()).value("error", "");
            if (!locale_error.empty()) {
                ImGui::TextWrapped("%s", translatedMessage(locale_error).c_str());
            }
            ImGui::TextWrapped("%s", tr("common.language_help",
                                        "The interface language changes immediately and is remembered."));
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            label(tr("player.monitors_section", "MONITORS"), mint);
            for (const auto &monitor : ui.status.value("monitors", json::array())) {
                const int index = monitor["index"];
                const auto title =
                    std::string(tr("player.screen", "Screen ")) + std::to_string(index + 1) +
                    " / " + monitor.value("name", tr("player.display", "Display")) +
                    (monitor.value("selected", false) ? tr("player.active", "  / Active") : "");
                if (action((title + "###monitor." + std::to_string(index)).c_str(),
                           ImVec2(-1, 38))) {
                    call("display.monitor", {{"index", index}});
                }
            }
            ImGui::Spacing();
            bool fullscreen = status.value("fullscreen", false);
            if (ImGui::Checkbox(trId("player.fullscreen_presentation", "Fullscreen presentation"),
                                &fullscreen)) {
                call("display.configure", {{"fullscreen", fullscreen}});
            }
            const auto size = status.value("render_base", json::array({0, 0}));
            const auto title =
                std::to_string(size[0].get<int>()) + " x " + std::to_string(size[1].get<int>());
            ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
            if (ImGui::BeginCombo(trId("player.game_resolution", "Game resolution"),
                                  title.c_str())) {
                for (const auto &mode : status.value("resolutions", json::array())) {
                    const auto name = std::to_string(mode[0].get<int>()) + " x " +
                                      std::to_string(mode[1].get<int>());
                    if (ImGui::Selectable(name.c_str(), mode == size)) {
                        call("display.configure",
                             {{"render_width", mode[0]}, {"render_height", mode[1]}});
                    }
                }
                ImGui::EndCombo();
            }
            float scale = status.value("render_scale", 1.0f);
            ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
            if (ImGui::SliderFloat(trId("player.render_scale", "Render scale"), &scale, .25f, 1,
                                   "%.2f")) {
                call("display.configure", {{"render_scale", scale}});
            }
            const int pacing = status.value("pacing_hz", 60);
            ImGui::SetNextItemWidth(std::min(S(260), ImGui::GetContentRegionAvail().x));
            if (ImGui::BeginCombo(trId("player.frame_pacing", "Frame pacing"),
                                  pacing ? (std::to_string(pacing) + " Hz").c_str()
                                         : tr("player.uncapped", "Uncapped"))) {
                for (int hz : {30, 60, 120, 0}) {
                    const auto name =
                        hz ? std::to_string(hz) + " Hz" : tr("player.uncapped", "Uncapped");
                    if (ImGui::Selectable(name.c_str(), hz == pacing)) {
                        call("display.configure", {{"pacing_hz", hz}});
                    }
                }
                ImGui::EndCombo();
            }
            bool hud = status.value("hud", true);
            if (ImGui::Checkbox(trId("player.developer_performance_hud",
                                     "Developer performance HUD"),
                                &hud)) {
                call("display.configure", {{"hud", hud}});
            }
            label(tr("player.window_resizing_keeps_the_chosen_game_resolution",
                     "Window resizing keeps the chosen game resolution."),
                  muted);
            ImGui::EndTabItem();
        }
        if (hasRender &&
            ImGui::BeginTabItem(trId("player.tab_color_lights", "Color & Lights"))) {
            ImGui::Spacing();
            toneMapping(ui.status["render"].value("tone_mapping", json::object()));
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            advancedColor(ui.status["render"]);
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            sceneLightsTab();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    popSectionTabStyle();
}

void audio() {
    heading(tr("player.room_audio", "Room audio"),
            tr("player.set_a_comfortable_level_before_the_children_enter_the_play_area",
               "Set a comfortable level before the children enter the play area."));
    if (!ui.status.contains("audio")) {
        label(tr("player.audio_service_unavailable", "Audio service unavailable"), muted);
        return;
    }
    for (const auto &bus : ui.status["audio"].value("buses", json::array())) {
        if (bus.value("name", "") != "Master") {
            continue;
        }
        float gain = bus.value("gain", 1.0f);
        bool muted = bus.value("muted", false);
        ImGui::SetNextItemWidth(S(320));
        if (ImGui::SliderFloat(trId("player.master_volume", "Master volume"), &gain, 0, 1,
                               "%.2f")) {
            call("audio.configure", {{"gain", gain}});
        }
        if (ImGui::Checkbox(trId("player.mute_room_audio", "Mute room audio"), &muted)) {
            call("audio.configure", {{"muted", muted}});
        }
    }
    ImGui::Spacing();
#ifdef _WIN32
    label(tr("player.output_device_windows_default", "Output device: Windows default"), mint);
    wrapped(
        tr("player.select_speakers_or_hdmi_audio_in_windows_player_uses_the_shared_audio_service",
           "Select speakers or HDMI audio in Windows. Player uses the shared audio service."));
#else
    label(tr("player.output_device_android_default", "Output device: system default"), mint);
    ImGui::TextWrapped("%s", tr("player.select_output_in_android",
                                "Choose speakers or headphones with the device volume controls. "
                                "Player uses the shared audio service."));
#endif
}
} // namespace PlayerConsole
