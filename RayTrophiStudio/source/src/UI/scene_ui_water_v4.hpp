#pragma once

// Focused Water V4 authoring panel.
// All mutations route through rtapi::water* (canonical service shared with
// Python rt.water.* and IPC water.*). No UI-only business logic lives here.

#include "Api/RtApiWater.h"
#include "Water/WaterRiverCurve.h"
#include "Water/WaterRiverEdit.h"
#include "Water/WaterRiverFlow.h"
#include "Water/WaterShoreline.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterVulkanRenderer.h"
#include "Water/WaterWaveSet.h"
#include "Water/WaterWorld.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace WaterUI {

struct WaterV4PanelState {
    std::string lastError;
    bool hasError = false;
};

inline void recordResult(WaterV4PanelState& state,
                         const rtapi::Result& res,
                         const nlohmann::json& out) {
    if (res.ok) {
        state.hasError = false;
        state.lastError.clear();
        return;
    }
    state.hasError = true;
    state.lastError = res.error;
    if (out.is_object() && out.contains("field") && out["field"].is_string()) {
        state.lastError += " [" + out["field"].get<std::string>() + "]";
    }
}

inline bool drawWaterV4Panel(WaterV4PanelState& state) {
    bool modified = false;
    Water::WaterWorld& world = Water::WaterWorld::global();

    if (state.hasError) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.40f, 1.0f));
        ImGui::TextWrapped("Validation: %s", state.lastError.c_str());
        ImGui::PopStyleColor();
        if (ImGui::SmallButton("Dismiss")) {
            state.hasError = false;
            state.lastError.clear();
        }
        ImGui::Separator();
    }

    // --- Cascade & Time Bar ---
    const Water::WaterCascadeConfig& cfg = world.cascadeConfig();
    int tierIdx = static_cast<int>(cfg.qualityTier);
    const char* tierNames[] = {"Cinematic RT", "Game Raster", "Mobile"};
    if (ImGui::Combo("Quality Tier", &tierIdx, tierNames, 3)) {
        const char* tierKeys[] = {"cinematic_rt", "game_raster", "mobile"};
        nlohmann::json out;
        const rtapi::Result r = rtapi::waterSetCascade({{"quality_tier", tierKeys[tierIdx]}}, out);
        recordResult(state, r, out);
        modified |= r.ok;
    }

    int slices = cfg.sliceCount;
    if (ImGui::SliderInt("LOD Slices", &slices, 1, 12)) {
        nlohmann::json out;
        const rtapi::Result r = rtapi::waterSetCascade({{"slice_count", slices}}, out);
        recordResult(state, r, out);
        modified |= r.ok;
    }

    int timeModeIdx = static_cast<int>(world.timeMode());
    const char* timeModes[] = {"Realtime", "Timeline", "Static"};
    if (ImGui::Combo("Time Mode", &timeModeIdx, timeModes, 3)) {
        const char* timeKeys[] = {"realtime", "timeline", "static"};
        nlohmann::json out;
        const rtapi::Result r = rtapi::waterSetTime({{"time_mode", timeKeys[timeModeIdx]}}, out);
        recordResult(state, r, out);
        modified |= r.ok;
    }
    int riverCount = 0;
    int clipCount = 0;
    for (const Water::WaterBody& b : world.bodies()) {
        if (b.kind == Water::WaterBodyKind::River) ++riverCount;
        else if (b.kind == Water::WaterBodyKind::Volume &&
                 b.volumeMode == Water::WaterVolumeMode::Clip) ++clipCount;
    }
    ImGui::TextDisabled("Time: %.2f s  |  Bodies: %zu (River %d, Clip %d)  |  Layout v%llu",
                        world.timeSeconds(),
                        world.bodies().size(),
                        riverCount,
                        clipCount,
                        static_cast<unsigned long long>(world.layoutVersion()));
    ImGui::TextDisabled("Cascade: %d slices  |  Base %.1f m  |  FFT %d px",
                        cfg.sliceCount,
                        cfg.baseScaleMeters,
                        cfg.resolution);
    {
        // What the last raster frame gave the water (water.status raster_sky / raster_frame).
        const Water::WaterSkyLighting sky = Water::lastRasterWaterSky();
        const Water::WaterRasterFrameInfo frame = Water::lastRasterWaterFrame();
        if (frame.drawn) {
            ImGui::TextDisabled("Sun shadow: %s  |  Cloud shadow: %s  |  Smoothing: %s",
                                sky.sunCascadeCount > 0 ? "on" : "none",
                                sky.cloudShadowMap != VK_NULL_HANDLE ? "on" : "none",
                                frame.temporal);
        } else if (frame.outOfView) {
            ImGui::TextDisabled("No water in view: surface pass skipped");
        }
        if (frame.wavesHeld) {
            ImGui::TextDisabled("Sea hidden: waves update 5 times a second");
        }
    }

    ImGui::Separator();

    // --- Quick Create Actions ---
    auto quickCreate = [&](const nlohmann::json& spec) {
        nlohmann::json out;
        const rtapi::Result res = rtapi::waterCreate(spec, out);
        recordResult(state, res, out);
        if (res.ok && out.contains("body") && out["body"].contains("id")) {
            Water::waterEditState().bodyId = out["body"]["id"].get<uint64_t>();
            Water::waterEditState().point = -1;
            modified = true;
        }
    };

    if (ImGui::Button("+ Ocean")) {
        quickCreate({
            {"name", "Ocean"}, {"kind", "ocean"}, {"preset", "tropical_ocean"},
            {"is_infinite", true}, {"elevation", 0.0f}
        });
    }
    ImGui::SameLine();
    if (ImGui::Button("+ Lake")) {
        quickCreate({
            {"name", "Lake"}, {"kind", "lake"}, {"preset", "lake"},
            {"bounds_min", {-35.0f, -12.0f, -35.0f}},
            {"bounds_max", {35.0f, 1.0f, 35.0f}},
            {"elevation", 0.0f}
        });
    }
    ImGui::SameLine();
    if (ImGui::Button("+ River")) {
        quickCreate({
            {"name", "River"}, {"kind", "river"}, {"preset", "river"},
            {"input_priority", 10},
            {"river_points", {
                {{"position", {-25.0f, 2.0f, 0.0f}}, {"width", 8.0f}, {"depth", 2.0f}, {"flow_speed", 2.2f}},
                {{"position", {25.0f, 0.5f, 0.0f}}, {"width", 10.0f}, {"depth", 2.2f}, {"flow_speed", 2.0f}}
            }}
        });
    }
    ImGui::SameLine();
    if (ImGui::Button("+ Clip")) {
        quickCreate({
            {"name", "ClipVolume"}, {"kind", "volume"}, {"volume_mode", "clip"},
            {"bounds_min", {-3.0f, -2.0f, -3.0f}},
            {"bounds_max", {3.0f, 2.0f, 3.0f}}
        });
    }

    ImGui::Separator();

    // --- Body List ---
    const auto& bodies = world.bodies();
    if (bodies.empty()) {
        ImGui::TextDisabled("No Water V4 bodies yet. Add an Ocean, Lake, River, or Clip Volume.");
        return modified;
    }

    if (Water::waterEditState().bodyId == 0 || !world.findBody(Water::waterEditState().bodyId)) {
        Water::waterEditState().bodyId = bodies.front().id;
    }

    for (const Water::WaterBody& b : bodies) {
        char label[160];
        std::snprintf(label, sizeof(label), "%s  [%s]##water_v4_%llu",
                      b.name.c_str(),
                      Water::waterBodyKindToString(b.kind),
                      static_cast<unsigned long long>(b.id));
        if (ImGui::Selectable(label, Water::waterEditState().bodyId == b.id)) {
            Water::waterEditState().bodyId = b.id;
            Water::waterEditState().point = -1;
        }
    }

    Water::WaterBody* selected = world.findBody(Water::waterEditState().bodyId);
    if (!selected) {
        return modified;
    }

    auto applyPatch = [&](const nlohmann::json& patch) {
        nlohmann::json out;
        const rtapi::Result r = rtapi::waterUpdate({{"id", selected->id}, {"patch", patch}}, out);
        recordResult(state, r, out);
        modified |= r.ok;
    };

    ImGui::Separator();

    const char* presetLabels[] = {
        "Custom", "Calm Ocean", "Stormy Ocean", "Tropical Ocean",
        "Lake", "Pond", "River", "Pool"
    };
    const char* presetKeys[] = {
        "custom", "calm_ocean", "stormy_ocean", "tropical_ocean",
        "lake", "pond", "river", "pool"
    };
    int presetIdx = std::clamp(static_cast<int>(selected->preset), 0, 7);
    if (ImGui::Combo("Preset", &presetIdx, presetLabels, 8)) {
        nlohmann::json out;
        const rtapi::Result r = rtapi::waterSetPreset({
            {"id", selected->id}, {"preset", presetKeys[presetIdx]}
        }, out);
        recordResult(state, r, out);
        modified |= r.ok;
    }

    bool bodyEnabled = selected->enabled;
    if (ImGui::Checkbox("Enabled", &bodyEnabled)) {
        applyPatch({{"enabled", bodyEnabled}});
    }
    ImGui::SameLine();
    int priority = selected->inputPriority;
    ImGui::SetNextItemWidth(100.0f);
    if (ImGui::DragInt("Priority", &priority, 1.0f, -100, 100)) {
        applyPatch({{"input_priority", priority}});
    }

    float elev = selected->elevation;
    if (ImGui::DragFloat("Elevation (m)", &elev, 0.05f, -500.0f, 5000.0f)) {
        applyPatch({{"elevation", elev}});
    }

    float depth = selected->defaultDepth;
    if (ImGui::DragFloat("Default Depth (m)", &depth, 0.25f, 0.1f, 500.0f)) {
        applyPatch({{"default_depth", depth}});
    }

    if (ImGui::CollapsingHeader("Bounds & Volume Mask")) {
        bool isInf = selected->isInfinite;
        if (ImGui::Checkbox("Infinite Extent", &isInf)) {
            applyPatch({{"is_infinite", isInf}});
        }
        if (selected->kind == Water::WaterBodyKind::Volume) {
            const char* volModes[] = {"None", "Volume", "FlyThrough", "Tunnel", "Portal", "Clip"};
            const char* volKeys[] = {"none", "volume", "fly_through", "tunnel", "portal", "clip"};
            int volIdx = std::clamp(static_cast<int>(selected->volumeMode), 0, 5);
            if (ImGui::Combo("Volume Mode", &volIdx, volModes, 6)) {
                applyPatch({{"volume_mode", volKeys[volIdx]}});
            }
        }
        if (!selected->isInfinite) {
            float bmin[3] = {selected->boundsMin.x, selected->boundsMin.y, selected->boundsMin.z};
            float bmax[3] = {selected->boundsMax.x, selected->boundsMax.y, selected->boundsMax.z};
            if (ImGui::DragFloat3("Bounds Min", bmin, 0.25f)) {
                applyPatch({{"bounds_min", {bmin[0], bmin[1], bmin[2]}}});
            }
            if (ImGui::DragFloat3("Bounds Max", bmax, 0.25f)) {
                applyPatch({{"bounds_max", {bmax[0], bmax[1], bmax[2]}}});
            }
        }
    }

    if (selected->kind == Water::WaterBodyKind::River &&
        ImGui::CollapsingHeader("River Spline & Rapids", ImGuiTreeNodeFlags_DefaultOpen)) {
        // W6d: the same calls the viewport handles and water.river_edit make.
        Water::WaterEditState& edit = Water::waterEditState();
        Water::refreshWaterEditState();
        auto riverEdit = [&](nlohmann::json params) {
            params["id"] = selected->id;
            nlohmann::json out;
            const rtapi::Result r = rtapi::waterRiverEdit(params, out);
            recordResult(state, r, out);
            modified |= r.ok;
        };
        const std::vector<Water::WaterRiverPoint> pts = selected->riverPoints;

        ImGui::Checkbox("Show in Viewport", &edit.showRivers);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Click a point or the line to select it, drag the arrows to move.\n"
                              "Squares on the banks set the width. Ctrl+click the line inserts a point,\n"
                              "Delete removes the selected one.");
        }
        ImGui::SameLine();
        ImGui::Checkbox("Draw Points", &edit.drawPoints);
        if (edit.drawPoints) edit.showRivers = true;
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Every click on the ground in the viewport extends the river there. Esc ends.");
        }
        ImGui::SameLine();
        ImGui::Checkbox("Follow Ground", &edit.followGround);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("A point dragged in the viewport keeps its height above the ground.");
        }

        if (ImGui::Button("+ Add Point") && !pts.empty()) {
            // Straight on from the last two points.
            const Vec3 end = pts.back().position;
            Vec3 on = pts.size() >= 2u ? end - pts[pts.size() - 2u].position : Vec3(1.0f, 0.0f, 0.0f);
            on.y = 0.0f;
            const float len = on.length();
            on = len > 1e-3f ? on / len : Vec3(1.0f, 0.0f, 0.0f);
            riverEdit({{"op", "append"}, {"position", {end.x + on.x * 12.0f, end.y - 0.5f, end.z + on.z * 12.0f}}});
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(edit.point < 0 || pts.size() <= 2u);
        if (ImGui::Button("- Remove Point")) riverEdit({{"op", "remove"}});
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Reverse Flow")) riverEdit({{"op", "reverse"}});

        // W6b: the falls the renderer, the pool, the spray and the sound use.
        {
            const auto curve = Water::acquireRiverCurves(world)->find(selected->id);
            const size_t falls = curve ? curve->falls.size() : 0u;
            if (falls == 0) {
                ImGui::TextDisabled("Points: %zu  |  No waterfall", pts.size());
            }
            for (size_t i = 0; i < falls; ++i) {
                const Water::RiverFall& f = curve->falls[i];
                ImGui::TextDisabled("Fall %zu: %.1f m drop, %.1f m wide, lands at %.1f m/s",
                                    i + 1u, f.drop, f.width, f.impactSpeed);
            }
            float threshold = selected->waterfallThresholdSlope;
            if (ImGui::SliderFloat("Fall Slope", &threshold, 0.2f, 3.0f, "%.2f")) {
                applyPatch({{"waterfall_threshold_slope", threshold}});
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Drop per metre from which the water leaves the ground and falls free.\n"
                                  "Drops under %.1f m stay rapids.", Water::kRiverMinFallDrop);
            }
            float spray = selected->waterfallSpray;
            if (ImGui::SliderFloat("Spray", &spray, 0.0f, 2.0f, "%.2f")) {
                applyPatch({{"waterfall_spray", spray}});
            }
            float sound = selected->riverSoundGain;
            if (ImGui::SliderFloat("Water Sound", &sound, 0.0f, 4.0f, "%.2f")) {
                applyPatch({{"river_sound_gain", sound}});
            }
        }

        // W6a: what the flow bake found under this river (same numbers as
        // water.river_flow). It follows the scene on its own.
        {
            const auto flow = Water::RiverFlowRegistry::global().find(selected->id);
            if (!flow) {
                ImGui::TextDisabled("Flow around bed and rocks: not baked yet");
            } else {
                const Water::RiverFlowStats& st = flow->stats;
                ImGui::TextDisabled("Flow: %u rocks, top %.1f m/s, pile-up %.0f cm",
                                    st.obstacles, st.maxSpeed, st.maxPileUpMeters * 100.0f);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Grid %u x %u, %u meshes, %u scattered rocks, %u terrains read, "
                                      "%.0f ms.\nThe authored flow speed is the speed of the reach; "
                                      "rocks and shallows redistribute it.",
                                      st.rows, st.cols, st.meshesRead, st.instancesRead,
                                      st.terrainsRead, st.milliseconds);
                }
                if (st.blockedRows > 0) {
                    ImGui::TextWrapped("%u sections lie completely under the ground: raise the river "
                                       "or carve its bed there.", st.blockedRows);
                }
                if (!st.lastIssue.empty()) ImGui::TextWrapped("%s", st.lastIssue.c_str());
            }
            if (ImGui::Button("Rebuild Flow")) {
                nlohmann::json ignored;
                rtapi::waterRebuildRiverFlow(ignored);
            }
        }

        for (size_t i = 0; i < pts.size(); ++i) {
            char label[80];
            std::snprintf(label, sizeof(label), "Point %zu   (%.1f, %.1f, %.1f)##river_point_%zu", i,
                          pts[i].position.x, pts[i].position.y, pts[i].position.z, i);
            if (ImGui::Selectable(label, edit.point == static_cast<int32_t>(i))) {
                riverEdit({{"op", "select"}, {"point", i}});
            }
        }
        if (edit.point >= 0 && edit.point < static_cast<int32_t>(pts.size())) {
            const Water::WaterRiverPoint& p = pts[static_cast<size_t>(edit.point)];
            // One undo step per drag: the points before it are kept until it ends.
            static nlohmann::json before;
            auto field = [&](bool changed, nlohmann::json values) {
                if (ImGui::IsItemActivated()) before = rtapi::waterRiverPointsJson(selected->id);
                if (changed) {
                    values["op"] = "set";
                    values["undo"] = false;
                    riverEdit(std::move(values));
                }
                if (ImGui::IsItemDeactivatedAfterEdit()) {
                    rtapi::recordWaterRiverEdit(selected->id, "Edit river point", before);
                    before = nlohmann::json();
                }
            };
            ImGui::Separator();
            float pos[3] = {p.position.x, p.position.y, p.position.z};
            float width = p.width, depth = p.depth, speed = p.flowSpeed, foam = p.foamPotential;
            const bool moved = ImGui::DragFloat3("Position", pos, 0.1f);
            field(moved, {{"position", {pos[0], pos[1], pos[2]}}});
            const bool wide = ImGui::DragFloat("Width (m)", &width, 0.1f, 0.5f, 500.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            field(wide, {{"width", width}});
            const bool deep = ImGui::DragFloat("Depth (m)", &depth, 0.05f, 0.05f, 50.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            field(deep, {{"depth", depth}});
            const bool fast = ImGui::DragFloat("Flow Speed (m/s)", &speed, 0.05f, 0.0f, 25.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            field(fast, {{"flow_speed", speed}});
            const bool foamy = ImGui::SliderFloat("Foam", &foam, 0.0f, 1.0f, "%.2f");
            field(foamy, {{"foam_potential", foam}});
        }
    }

    if (ImGui::CollapsingHeader("Waves & Spectrum", ImGuiTreeNodeFlags_DefaultOpen)) {
        float wind = selected->waves.windSpeedMps;
        if (ImGui::SliderFloat("Wind Speed (m/s)", &wind, 0.0f, 35.0f)) {
            applyPatch({{"waves", {{"wind_speed_mps", wind}}}});
        }
        float windDeg = selected->waves.windDirectionRad * 57.2957795f;
        if (ImGui::SliderFloat("Wind Direction (deg)", &windDeg, -180.0f, 180.0f)) {
            applyPatch({{"waves", {{"wind_direction_rad", windDeg * 0.01745329f}}}});
        }
        float fetch = selected->waves.fetchKm;
        if (ImGui::SliderFloat("Fetch (km)", &fetch, 0.01f, 500.0f, "%.2f",
                               ImGuiSliderFlags_Logarithmic)) {
            applyPatch({{"waves", {{"fetch_km", (std::max)(fetch, 0.01f)}}}});
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Open-water distance the wind blows over. Short fetch = "
                              "short, low waves (pond, lake); long fetch = developed sea.");
        }
        float hScale = selected->waves.heightScale;
        if (ImGui::SliderFloat("Height Scale", &hScale, 0.0f, 4.0f, "%.2f")) {
            applyPatch({{"waves", {{"height_scale", hScale}}}});
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Multiplier on the PHYSICAL spectrum. 1 = the height that "
                              "wind, fetch and depth produce; artistic override only.");
        }
        // Derived sea state: the same numbers water.get reports as 'derived'.
        // Recomputed only when the waves change (the panel draws every frame).
        {
            static uint64_t statsLayout = ~0ull;
            static uint64_t statsBody = ~0ull;
            static Water::WaterSpectrumStats stats;
            if (statsLayout != world.layoutVersion() || statsBody != selected->id) {
                stats = Water::computeWaterSpectrumStats(selected->waves,
                                                         selected->defaultDepth, 128u);
                statsLayout = world.layoutVersion();
                statsBody = selected->id;
            }
            ImGui::TextDisabled("Hm0 %.2f m   Tp %.1f s   peak wavelength %.0f m",
                                stats.hm0Spectrum, stats.peakPeriodSeconds,
                                stats.peakWavelengthMeters);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Significant wave height (4 sigma) and peak period of the "
                                  "JONSWAP+TMA spectrum at %.1f m depth. The FFT grid "
                                  "represents %.2f m of it.",
                                  selected->defaultDepth, stats.hm0Grid);
            }
        }
        float chop = selected->waves.choppiness;
        if (ImGui::SliderFloat("Choppiness", &chop, 0.0f, 2.5f)) {
            applyPatch({{"waves", {{"choppiness", chop}}}});
        }
        float tScale = selected->waves.timeScale;
        if (ImGui::SliderFloat("Time Scale", &tScale, 0.0f, 3.0f)) {
            applyPatch({{"waves", {{"time_scale", tScale}}}});
        }
        int seed = static_cast<int>(selected->waves.seed & 0x7FFFFFFFu);
        if (ImGui::InputInt("Wave Seed", &seed)) {
            applyPatch({{"waves", {{"seed", (std::max)(seed, 0)}}}});
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Phases of the sea. Same seed = the same waves at every FFT "
                              "resolution (desktop and Android) and in the CPU wave query.");
        }

        ImGui::SeparatorText("Swell");
        float swellHm0 = selected->waves.swellHm0Meters;
        if (ImGui::SliderFloat("Swell Height Hm0 (m)", &swellHm0, 0.0f, 8.0f, "%.2f")) {
            applyPatch({{"waves", {{"swell_hm0_m", (std::max)(swellHm0, 0.0f)}}}});
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Long waves from a distant storm, independent of the local "
                              "wind. 0 = no swell.");
        }
        if (selected->waves.swellHm0Meters > 0.0f) {
            float swellT = selected->waves.swellPeriodSeconds;
            if (ImGui::SliderFloat("Swell Period (s)", &swellT, 4.0f, 25.0f, "%.1f")) {
                applyPatch({{"waves", {{"swell_period_s", swellT}}}});
            }
            float swellDeg = selected->waves.swellDirectionRad * 57.2957795f;
            if (ImGui::SliderFloat("Swell Direction (deg)", &swellDeg, -180.0f, 180.0f)) {
                applyPatch({{"waves", {{"swell_direction_rad", swellDeg * 0.01745329f}}}});
            }
        }
        // Wave set (W1): which bodies share this sea, and the platform limit.
        {
            const auto sets = Water::acquireWaterWaveSets(world);
            const int setIndex = sets->setForBody(selected->id);
            if (setIndex >= 0) {
                const bool overflow =
                    std::find(sets->overflowBodies.begin(), sets->overflowBodies.end(),
                              selected->id) != sets->overflowBodies.end();
                ImGui::TextDisabled("Wave set %d of %u%s", setIndex + 1,
                                    Water::kWaterMaxWaveSets,
                                    overflow ? "  (limit reached: using set 1's waves)" : "");
            }
        }
    }

    if (ImGui::CollapsingHeader("Optical Body & Absorption", ImGuiTreeNodeFlags_DefaultOpen)) {
        float absRgb[3] = {
            selected->material.absorptionRgb.x,
            selected->material.absorptionRgb.y,
            selected->material.absorptionRgb.z
        };
        if (ImGui::ColorEdit3("Absorption RGB", absRgb)) {
            applyPatch({{"material", {{"absorption_rgb", {absRgb[0], absRgb[1], absRgb[2]}}}}});
        }
        float turbidity = selected->material.turbidity;
        if (ImGui::SliderFloat("Turbidity", &turbidity, 0.0f, 1.0f, "%.3f")) {
            applyPatch({{"material", {{"turbidity", turbidity}}}});
        }
        float absDens = selected->material.absorptionDensity;
        if (ImGui::SliderFloat("Absorption Density", &absDens, 0.01f, 2.0f)) {
            applyPatch({{"material", {{"absorption_density", absDens}}}});
        }
        float scatRgb[3] = {
            selected->material.scatteringRgb.x,
            selected->material.scatteringRgb.y,
            selected->material.scatteringRgb.z
        };
        if (ImGui::ColorEdit3("Scattering RGB", scatRgb)) {
            applyPatch({{"material", {{"scattering_rgb", {scatRgb[0], scatRgb[1], scatRgb[2]}}}}});
        }
        float rough = selected->material.roughness;
        if (ImGui::SliderFloat("Roughness", &rough, 0.005f, 0.25f)) {
            applyPatch({{"material", {{"roughness", rough}}}});
        }
        float caustics = selected->material.causticIntensity;
        if (ImGui::SliderFloat("Caustics", &caustics, 0.0f, 2.0f)) {
            applyPatch({{"material", {{"caustic_intensity", caustics}}}});
        }
    }

    if (ImGui::CollapsingHeader("Shoreline & Foam")) {
        float foamAmt = selected->foam.amount;
        if (ImGui::SliderFloat("Crest Foam", &foamAmt, 0.0f, 1.0f)) {
            applyPatch({{"foam", {{"amount", foamAmt}}}});
        }
        float shoreDist = selected->foam.shoreDistance;
        if (ImGui::SliderFloat("Shore Foam Dist (m)", &shoreDist, 0.1f, 12.0f)) {
            applyPatch({{"foam", {{"shore_distance", shoreDist}}}});
        }
        float shoreInt = selected->foam.shoreIntensity;
        if (ImGui::SliderFloat("Shore Swash", &shoreInt, 0.0f, 1.5f)) {
            applyPatch({{"foam", {{"shore_intensity", shoreInt}}}});
        }
    }

    if (ImGui::CollapsingHeader("Underwater Optics")) {
        bool uwOn = selected->underwater.enabled;
        if (ImGui::Checkbox("Enable Underwater", &uwOn)) {
            applyPatch({{"underwater", {{"enabled", uwOn}}}});
        }
        float fogDens = selected->underwater.fogDensity;
        if (ImGui::SliderFloat("Underwater Fog", &fogDens, 0.005f, 0.5f)) {
            applyPatch({{"underwater", {{"fog_density", fogDens}}}});
        }
        float lowPass = selected->underwater.audioLowPassHz;
        if (ImGui::SliderFloat("Audio Low-Pass (Hz)", &lowPass, 180.0f, 4000.0f)) {
            applyPatch({{"underwater", {{"audio_low_pass_hz", lowPass}}}});
        }
    }

    ImGui::Spacing();
    if (ImGui::Button("Remove Water Body")) {
        nlohmann::json out;
        const rtapi::Result rem = rtapi::waterRemove({{"id", selected->id}}, out);
        recordResult(state, rem, out);
        if (rem.ok) {
            Water::waterEditState().bodyId = 0;
            modified = true;
        }
    }

    return modified;
}

} // namespace WaterUI
