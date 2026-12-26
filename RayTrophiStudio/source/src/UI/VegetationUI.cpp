#include "UI/VegetationUI.h"
#include "../Vegetation/PlantCatalog.h"
#include "../Api/PlantDrawAxes.h"
#include <string_view>
#include "Camera.h"
#include "Vegetation/PttCurve.h"

#include "Api/RtApiVegetation.h"
#include "Api/RtApiCamera.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiScatter.h"
#include "Api/RtApiViewport.h"
#include "../Vegetation/PlantWindClock.h"
#include "../Atmosphere/StudioAtmosphere.h"
#include "InstanceGroup.h"
#include "InstanceManager.h"
#include "Api/RtApiTerrain.h"
#include "Vegetation/VegetationScatter.h"
#include "ProjectManager.h"
#include "UI/AuthoringKit.h"
#include "Vegetation/VegetationAsset.h"
#include "../Vegetation/PlantTexturePaint.h"
#include "../Vegetation/PlantGrowthVolume.h"
#include "Vegetation/VegetationDraft.h"
#include <SDL.h>
#include "imgui.h"
#include "imgui_internal.h"
#include "ui_modern.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <string>
#include <utility>
#include <vector>
#include "BiomePopulationPanel.h"

extern SDL_Renderer* renderer;

namespace VegetationUI {
namespace {

using json = nlohmann::json;
namespace Form = UI::Authoring;

struct Finished {
    std::shared_ptr<Vegetation::PreviewCache> scene;
    rtapi::Result result = rtapi::Result::success();
    json out;
    bool place = false;
    Vec3 position{0.0f};
};

struct State {
    json target;
    json pendingVariants;
    std::string pendingProject;
    std::string catalogPlacement;
    std::string pendingSpecies;
    bool visible = false;
    bool openRequested = false;
    bool checkLibrary = true;
    bool focusPanels = false;
    bool focusWasActive = false;
    bool loaded = false;
    std::vector<std::string> species_names;
    std::vector<std::string> groups;
    std::string schemaSpecies;
    json schema = json::array(); // vegetationParameters
    Vegetation::Draft& draft = Vegetation::editorDraft();
    const std::string& species = draft.species;
    const json& values = draft.parameters();
    std::string search;
    std::string catalogSearch;
    json growthForms = json::object();
    bool grid = true;
    bool centralAvailable = true;
    std::string presetName;
    std::string presetFilter;
    std::vector<std::string> presets;
    bool presetsLoaded = false;
    json rejectedPresets;
    bool modifiedOnly = false;
    json saved = json::array();   // vegetationList
    std::string name;
    bool overwrite = false;
    bool place = false;
    float position[3] = {0.0f, 0.0f, 0.0f};
    std::string message;
    bool failed = false;
    json stats;
};
State state;

// Declared after the state it reports to, so it is joined first at exit.
std::atomic<bool> cancel{false};
std::future<Finished> running;

#include "PlantPreviewTiming.h"

struct PreviewPane {
    Vegetation::PreviewCache cache;
    SDL_Texture* image = nullptr;
    json recipe;
    double buildMs = 0;
    std::string metrics;
    std::vector<float> annualHeight;
    size_t triangles = 0;
    ImU32 skyTop = 0;
    ImU32 skyBottom = 0;
    size_t wood = 0;
    size_t leaves = 0;

    void releaseImage(SDL_Renderer* owner) {
        if (image && owner == renderer) {
            SDL_DestroyTexture(image);
        }
        image = nullptr;
        recipe = nullptr;
        metrics.clear();
    }

    bool upload(const json& result) {
        const auto uploadStart = PlantPreviewTiming::Clock::now();
        constexpr int size = Vegetation::PreviewCache::rasterSize;
        if (!renderer || cache.rgb.size() != size * size * 3u) {
            SDL_SetError("Renderer unavailable or incomplete preview");
            return false;
        }
        if (!image) {
            image = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24,
                                      SDL_TEXTUREACCESS_STATIC, size, size);
        }
        if (!image || SDL_UpdateTexture(image, nullptr, cache.rgb.data(), size * 3)) {
            return false;
        }
        const auto uploadEnd = PlantPreviewTiming::Clock::now();
        const auto pixel = [&](size_t offset) {
            return IM_COL32(cache.rgb[offset], cache.rgb[offset + 1], cache.rgb[offset + 2], 255);
        };
        skyTop = pixel(0);
        skyBottom = pixel(cache.rgb.size() - 3);
        const auto& stats = result["stats"];
        triangles = stats.at("triangles").get<size_t>();
        wood = stats.at("wood_triangles").get<size_t>();
        leaves = stats.at("leaf_triangles").get<size_t>();
        // Camera-only refreshes reuse the model. Keep its original generation time.
        if (recipe != result["recipe"]) {
            recipe = result["recipe"];
            buildMs = stats["build_ms"].get<double>();
        }
        char text[256];
        std::snprintf(text, sizeof(text),
                      "%s #%d   %.2f m\n%lld tris   %lld leaves\nBuild %.0f ms   View %.0f ms",
                      result["species"].get_ref<const std::string&>().c_str(),
                      recipe["seed"].get<int>(),
                      stats["bounds_max"][1].get<double>() - stats["bounds_min"][1].get<double>(),
                      stats["triangles"].get<long long>(), stats["leaves"].get<long long>(),
                      buildMs, result["preview_ms"].get<double>());
        metrics = text + PlantPreviewTiming::upload(result, uploadStart, uploadEnd);
        annualHeight.clear();
        if (stats.contains("growth")) {
            const auto& g = stats.at("growth");
            annualHeight = g.at("annual_height").get<std::vector<float>>();
            char summary[128];
            std::snprintf(summary, sizeof(summary), "\n%s / %d yr\nGrowth %.2f m/yr\nStress %.0f%%",
                          g.at("stage").get_ref<const std::string&>().c_str(),
                          g.at("age").get<int>(), g.at("increment").get<double>(),
                          g.at("stress").get<double>() * 100);
            metrics += summary;
        }
        return true;
    }
};

struct LiveView {
    PreviewPane a;
    PreviewPane b;
    json reference;
    bool trueScale = false;
    bool ready = false;
    std::atomic<bool> stop{false};
    std::future<Finished> job;
    json requested;
    uint64_t revision = 0;
    uint64_t submitted = 0;
    double lastStart = -1.0;
    float yaw = 32.0f;
    float pitch = 0.0f;
    bool perspective = false;
    bool impostor = false;
    bool atlas = false;
    int mip = 0;
    float zoom = 1.0f;
    bool enabled = true;
    bool dirty = false;
    SDL_Renderer* owner = nullptr;
    std::string error;
};
LiveView live;

void releasePlantBrush();

void releasePreview() {
    releasePlantBrush();
    live.a.releaseImage(live.owner);
    live.b.releaseImage(live.owner);
    live.reference = nullptr;
    live.ready = false;
    live.owner = nullptr;
    live.requested = nullptr;
    live.error.clear();
    live.dirty = false;
    if (live.job.valid()) {
        live.stop = true;
        ++live.revision;
    } else {
        live.a.cache = {};
        live.b.cache = {};
    }
}

void collectPreview() {
    if (!live.job.valid() ||
        live.job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    Finished frame = live.job.get();
    plantTiming.collect(frame.out);
    if (live.stop || !state.visible) {
        return;
    }
    if (live.submitted != live.revision) {
        // Only continuous edits may finish an intermediate frame. Keep the
        // counters and Pin A disabled until the latest recipe completes.
        if (frame.result.ok && renderer) {
            live.owner = renderer;
            live.b.upload(frame.out);
        }
        return;
    }
    live.ready = false;
    if (!frame.result.ok) {
        live.error = frame.result.error;
        return;
    }
    live.owner = renderer;
    if (!live.b.upload(frame.out) ||
        (frame.out.contains("reference") && !live.a.upload(frame.out["reference"]))) {
        live.error = SDL_GetError();
        return;
    }
    live.ready = true;
    live.error.clear();
}

bool capturePaintSurface();
bool paintPreviewInput(ImVec2 origin, float side);

void schedulePreview() {
    if (live.reference.is_null() && !live.job.valid() && !live.a.cache.plant.parts.empty()) {
        live.a.cache = {};
    }
    if (!live.enabled || state.species.empty()) {
        return;
    }
    json request = {{"species", state.species}, {"parameters", state.values}, {"save", false},
                    {"preview", {{"yaw", live.yaw}, {"zoom", live.zoom}}}};
    if (live.impostor) {
        // Keep orbit input continuous, but submit only a change of baked view.
        using Cache = Vegetation::PreviewCache;
        const auto yaw = Cache::directionIndex(live.yaw) * Cache::directionStep;
        request["preview"] = {{"yaw", live.atlas ? 0.f : yaw}, {"impostor", true},
                              {"atlas", live.atlas}, {"mip", live.mip}};
    } else {
        request["preview"]["pitch"] = live.pitch;
        request["preview"]["perspective"] = live.perspective;
        if (capturePaintSurface()) {
            request["preview"]["surface"] = json::array();
        }
    }
    if (!live.reference.is_null()) {
        request["preview"]["reference"] = live.reference;
        request["preview"]["true_scale"] = live.trueScale;
    }
    const bool dragging = ImGui::IsAnyItemActive() && ImGui::IsMouseDragging(0);
    if (request != live.requested) {
        const bool leavingAtlas = live.requested.is_object() &&
                                  live.requested.contains("preview") &&
                                  live.requested.at("preview").value("atlas", false) &&
                                  !request.at("preview").value("atlas", false);
        if (leavingAtlas && live.job.valid()) {
            live.stop = true;
        }
        const bool sameSpecies = live.requested.is_object() &&
                                 live.requested["species"] == state.species;
        if (!sameSpecies || live.requested["parameters"] != state.values) {
            live.ready = false;
            ++live.revision;
            if (live.job.valid() && (!sameSpecies || !dragging)) {
                live.stop = true;
            }
        }
        live.requested = request;
        live.dirty = true;
        live.error.clear();
    }
    // Keep a single pending recipe. Throttle from the last start, never from
    // the latest input event. Releasing the slider bypasses the throttle.
    if (!live.dirty || live.job.valid() || running.valid() ||
        (dragging && ImGui::GetTime() - live.lastStart < 0.06)) {
        return;
    }
    live.lastStart = ImGui::GetTime();
    live.stop = false;
    live.dirty = false;
    live.submitted = live.revision;
    plantTiming.submitted = PlantPreviewTiming::Clock::now();
    live.job = std::async(std::launch::async, [request = std::move(request)] {
        plantTiming.started = PlantPreviewTiming::Clock::now();
        Finished frame;
        try {
            frame.result = rtapi::vegetationBuild(request, frame.out, &live.stop,
                                                 &live.b.cache, &live.a.cache);
        } catch (const std::exception& error) {
            frame.result = rtapi::Result::fail(error.what());
        }
        plantTiming.finished = PlantPreviewTiming::Clock::now();
        return frame;
    });
}

void drawPane(const char* id, const PreviewPane& pane, float side, bool beside, bool compact = false) {
    ImGui::PushID(id);
    ImGui::BeginGroup();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##plant_view", ImVec2(side, side));
    const ImVec2 end(origin.x + side, origin.y + side);
    auto* draw = ImGui::GetWindowDrawList();
    if (live.owner == renderer && pane.image) {
        // Keep the last image during debounce, but never attribute its statistics
        // to the pending recipe. The texture belongs to the UI thread.
        const auto tint = live.ready ? IM_COL32_WHITE : IM_COL32(255, 255, 255, 150);
        draw->AddImage((ImTextureID)(intptr_t)pane.image, origin, end, {0, 0}, {1, 1}, tint);
    } else {
        draw->AddRectFilled(origin, end, ImGui::GetColorU32(ImGuiCol_FrameBg));
    }
    const bool painting = &pane == &live.b && paintPreviewInput(origin, side);
    if (!painting && live.enabled && !(live.impostor && live.atlas) &&
        ImGui::IsItemActive() && ImGui::IsMouseDragging(0)) {
        const auto delta = ImGui::GetIO().MouseDelta;
        live.yaw = std::remainder(live.yaw + delta.x * 0.8f, 360.0f);
        if (!live.impostor) {
            live.pitch = std::clamp(live.pitch + delta.y * 0.5f, -90.0f, 90.0f);
        }
    }
    if (!painting && ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        if (live.ready) {
            ImGui::TextUnformatted(pane.metrics.c_str());
        }
        if (live.impostor && live.atlas) {
            ImGui::TextUnformatted("Top row  0, 45, 90, 135 degrees");
            ImGui::TextUnformatted("Bottom row  180, 225, 270, 315 degrees");
        } else {
            ImGui::TextUnformatted(live.impostor ? "Drag horizontally through eight baked views."
                                                 : "Drag to orbit. View... sets exact angles.");
        }
        ImGui::EndTooltip();
    }
    if (compact && !live.reference.is_null()) {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + side);
        const auto quality = live.ready ? pane.recipe.value("meshQuality", "reference") : "...";
        ImGui::Text("%c / %s", id[0], quality.c_str());
        ImGui::PopTextWrapPos();
    }
    if (!compact && live.ready) {
        if (beside) {
            ImGui::SameLine();
        }
        ImGui::BeginGroup();
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() +
                               (beside ? 12.0f * ImGui::GetFontSize() : side));
        if (!live.reference.is_null()) {
            ImGui::Text("%s / %s", id, pane.recipe.value("meshQuality", "reference").c_str());
        }
        ImGui::TextUnformatted(pane.metrics.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
    }
    ImGui::EndGroup();
    ImGui::PopID();
}

void changeReference(json reference) {
    live.stop = true;
    ++live.revision;
    live.requested = nullptr;
    live.ready = false;
    live.reference = std::move(reference);
    live.a.releaseImage(live.owner);
    if (!live.reference.is_null()) {
        live.a.recipe = live.b.recipe;
        live.a.buildMs = live.b.buildMs;
    }
}

void drawViewTools();

void drawViewSettings() {
    if (ImGui::Checkbox("Live preview", &live.enabled)) {
        live.stop = true;
        live.requested = nullptr;
        ++live.revision;
    }
    const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float em = ImGui::GetFontSize();
    if (width > 17 * em) {
        ImGui::SameLine();
    }
    if (ImGui::Button("Reset view")) {
        live.yaw = 32.0f;
        live.pitch = 0.0f;
        live.perspective = false;
        live.impostor = false;
        live.atlas = false;
        live.zoom = 1.0f;
    }

    const bool pair = !live.reference.is_null();
    ImGui::BeginDisabled(!live.enabled);
    if (pair) {
        ImGui::Checkbox("True scale", &live.trueScale);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Match pixels per metre at each orbit centre. Clear to fit separately.");
        }
    }
    if (!live.impostor || !live.atlas) {
        ImGui::SliderFloat("Yaw", &live.yaw, -180, 180, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    }
    if (!pair) {
        ImGui::Checkbox("Impostor preview (8 views)", &live.impostor);
        if (live.impostor) {
            ImGui::Checkbox("Show 4 x 2 atlas", &live.atlas);
            using Cache = Vegetation::PreviewCache;
            ImGui::SliderInt("Card mip", &live.mip, 0, Cache::maxMip, "%d",
                             ImGuiSliderFlags_AlwaysClamp);
            ImGui::TextDisabled("%d px per view. Set 0 for full size.", Cache::tileSize >> live.mip);
            if (live.atlas) {
                ImGui::TextWrapped("Starts at 0 degrees. Each view advances 45 degrees.");
            }
        }
    }
    if (!live.impostor) {
        ImGui::Checkbox("Perspective", &live.perspective);
        ImGui::SliderFloat("Pitch", &live.pitch, -90, 90, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Zoom", &live.zoom, 0.5f, 3.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
    }
    ImGui::EndDisabled();
}

void drawComparisonButtons() {
    const float width = ImGui::GetContentRegionAvail().x;
    const float em = ImGui::GetFontSize();
    // The library or scatter menu can open another recipe before this panel draws.
    const bool current = live.enabled && live.ready && !live.dirty && !live.job.valid() &&
                         live.requested.is_object() && live.requested["species"] == state.species &&
                         live.requested["parameters"] == state.values;
    ImGui::BeginDisabled(!current || live.impostor);
    if (ImGui::Button(live.reference.is_null() ? "Pin A" : "Replace A")) {
        changeReference({{"species", state.species}, {"parameters", state.values}});
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip(live.impostor ? "Exit impostor preview to pin a tree."
                                       : "Pin the finished preview, then edit the live tree to compare.");
    }
    if (!live.reference.is_null()) {
        if (width > 16 * em) {
            ImGui::SameLine();
        }
        if (ImGui::Button("Unpin A")) {
            changeReference(nullptr);
        }
    }
}

void drawPreviewStatus() {
    if (!live.enabled) {
        ImGui::TextDisabled("Paused");
    } else if (!live.error.empty()) {
        ImGui::TextWrapped("%s", live.error.c_str());
        if (ImGui::Button("Retry")) {
            live.requested = nullptr;
        }
    } else if (live.dirty || live.job.valid() || !live.ready) {
        ImGui::TextDisabled("Updating preview...");
    } else {
        ImGui::TextDisabled("Drag to rotate");
    }
}

void drawPreview() {
    const float fullWidth = ImGui::GetContentRegionAvail().x;
    const float em = ImGui::GetFontSize();
    const bool horizontal = fullWidth >= 36.0f * em;
    if (horizontal) {
        const float controls = std::clamp(fullWidth * 0.30f, 16.0f * em, 22.0f * em);
        ImGui::BeginChild("ViewControls", ImVec2(controls, 0));
    }
    drawViewTools();
    drawViewSettings();
    drawComparisonButtons();
    drawPreviewStatus();
    if (live.ready && !live.dirty && !live.job.valid() && !live.reference.is_null()) {
        plantTiming.draw();
    }
    const bool pair = !live.reference.is_null();
    if (horizontal) {
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("PreviewCanvas");
    }
    const float canvasWidth = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const bool across = pair && canvasWidth >= 24 * em;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float available = across ? (canvasWidth - gap) * 0.5f : canvasWidth;
    const float rows = pair && !across ? 2.0f : 1.0f;
    const float height = ImGui::GetContentRegionAvail().y / rows;
    const float limit = available;
    // A shallow bottom dock can still show the complete tree and its statistics.
    const bool beside = height < 21 * em && available > height + 13 * em;
    const float labelWidth = beside ? 12 * em + gap : 0.0f;
    const float side = std::max(1.0f, std::min({available - labelWidth, limit,
        std::max(6 * em, height - (beside ? 0.25f : 5.0f) * em)}));
    const float span = across ? (side + labelWidth) * 2 + gap : side + labelWidth;
    const float left = ImGui::GetCursorPosX() + (canvasWidth - span) * 0.5f;
    if (pair) {
        ImGui::SetCursorPosX(left);
        drawPane("A  Pinned", live.a, side, beside);
        if (across) {
            ImGui::SameLine();
        }
    }
    if (!across) {
        ImGui::SetCursorPosX(left);
    }
    drawPane("B  Live", live.b, side, beside);
    if (horizontal) {
        ImGui::EndChild();
    }
}

void drawMeshWorkspace() {
    const float em = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    if (ImGui::Button(live.impostor ? "Exit impostor" : "Fit")) {
        live.impostor = false;
        live.atlas = false;
        live.zoom = 1.0f;
    }
    ImGui::SameLine();
    if (ImGui::Button("View...")) {
        ImGui::OpenPopup("MeshCamera");
    }
    ImGui::SetNextWindowSizeConstraints({18 * em, 0}, {30 * em, 30 * em});
    if (ImGui::BeginPopup("MeshCamera")) {
        drawViewSettings();
        ImGui::EndPopup();
    }
    if (width > 28 * em) {
        ImGui::SameLine();
    }
    drawComparisonButtons();
    if (width > 48 * em) {
        ImGui::SameLine();
    }
    drawViewTools();
    if (width > 66 * em && live.error.empty()) {
        ImGui::SameLine();
    }
    drawPreviewStatus();

    const bool pair = !live.reference.is_null();
    const float available = pair ? (width - gap) * 0.5f : width;
    const float height = ImGui::GetContentRegionAvail().y - (pair ? 4 : 2) * em;
    const float side = std::max(1.0f, std::min(height, available));
    const float span = pair ? 2 * side + gap : side;
    const auto origin = ImGui::GetCursorScreenPos();
    if (!pair && !live.impostor && live.ready && width > side && live.zoom <= 1.0f) {
        // Extend the neutral sky beyond the square raster without stretching the tree.
        ImGui::GetWindowDrawList()->AddRectFilledMultiColor(
            origin, {origin.x + width, origin.y + side},
            live.b.skyTop, live.b.skyTop, live.b.skyBottom, live.b.skyBottom);
    }
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (width - span) * 0.5f);
    if (pair) {
        drawPane("A  Pinned", live.a, side, false, true);
        ImGui::SameLine();
    }
    drawPane("B  Live", live.b, side, false, true);
    if (live.ready) {
        ImGui::TextWrapped("%s   /   %s   /   %zu triangles   /   %.0f ms",
                            live.b.recipe.at("species").get_ref<const std::string&>().c_str(),
                            live.b.recipe.value("meshQuality", "reference").c_str(),
                            live.b.triangles, live.b.buildMs);
    }
}

void report(const rtapi::Result& result, std::string success) {
    state.failed = !result.ok;
    state.message = result.ok ? std::move(success) : result.error;
}

bool loadSchema(const std::string& species) {
    if (state.schemaSpecies == species) {
        return true;
    }
    json out;
    const rtapi::Result result = rtapi::vegetationParameters(species, out);
    if (!result.ok) {
        report(result, {});
        return false;
    }
    state.schemaSpecies = species;
    state.groups = out.at("groups").get<std::vector<std::string>>();
    state.schema = out["parameters"];
    state.search.clear();
    state.modifiedOnly = false;
    state.overwrite = false;
    state.stats = nullptr;
    return true;
}

void cancelSceneEdit();
void start(bool save, bool scene = false, const std::string& placement = {});

void selectSpecies(const std::string& species) {
    if (!state.draft.meshView) {
        if (!running.valid() && !state.draft.busy) {
            if (state.draft.undoCount() || state.draft.redoCount()) {
                state.pendingSpecies = species;
            } else {
                start(false, true, species);
            }
        }
    } else if (species != state.species && loadSchema(species)) {
        state.draft.replaceRecipe(species, json::object());
    }
}

std::string searchKey(const std::string& text);

#include "PlantCatalogPanel.h"
#include "PlantTextureBrush.h"

void releasePlantBrush() {
    textureBrush.release();
}

void refreshSaved() {
    json out;
    if (rtapi::vegetationList(out).ok) state.saved = out["assets"];
}

void load() {
    json out;
    const rtapi::Result result = rtapi::vegetationSpecies(out);
    if (!result.ok) return report(result, {});
    state.species_names = out["species"].get<std::vector<std::string>>();
    state.growthForms = out.at("growth_forms");
    if (state.species.empty() && !state.species_names.empty()) {
        state.draft.begin(state.species_names.front(), json::object());
    }
    loadSchema(state.species);
    refreshSaved();
    state.loaded = true;
}

void openRecipe(const std::string& asset, bool scene = false) {
    json out;
    const auto result = scene ? rtapi::vegetationSceneGet(asset, out)
                              : rtapi::vegetationRecipe(asset, out);
    if (!result.ok) return report(result, {});
    if (std::find(state.species_names.begin(), state.species_names.end(),
                  out["species"].get<std::string>()) == state.species_names.end()) {
        return report(rtapi::Result::fail("Species unavailable in this build."), {});
    }
    const auto species = out["species"].get<std::string>();
    if (!loadSchema(species)) {
        return;
    }
    state.search.clear();
    state.modifiedOnly = false;
    json overrides = json::object();
    for (const json& field : state.schema) {
        const std::string& name = field["name"].get_ref<const std::string&>();
        if (out["parameters"].contains(name) && out["parameters"][name] != field["default"])
            overrides[name] = out["parameters"][name];
    }
    if (out["parameters"].contains("texturePaint")) {
        overrides["texturePaint"] = out["parameters"]["texturePaint"];
    }
    if (out["parameters"].contains("branchEdits")) {
        overrides["branchEdits"] = out["parameters"]["branchEdits"];
    }
    if (out["parameters"].contains("branchSplines")) {
        overrides["branchSplines"] = out["parameters"]["branchSplines"];
    }
    cancelSceneEdit();
    state.draft.begin(species, std::move(overrides));
    state.target = scene ? out : json();
    state.name = out[scene ? "display_name" : "name"].get<std::string>();
    state.overwrite = false;
    report(rtapi::Result::success(), "Opened the recipe of " + state.name);
}

void place(const std::string& asset, const Vec3& at) {
    json out;
    report(rtapi::vegetationAddToScene(asset, at, out), "Placed in the scene");
}

void start(bool save, bool scene, const std::string& placement) {
    cancelSceneEdit();
    state.catalogPlacement = placement;
    json request = {{"species", state.species}, {"name", state.name}, {"overwrite", state.overwrite}, {"save", save}};
    request["parameters"] = state.values;
    cancel = false;
    state.message.clear();
    const bool add = save && state.place;
    const Vec3 at(state.position[0], state.position[1], state.position[2]);
    if (scene) {
        state.pendingProject = ProjectManager::getInstance().getCurrentFilePath();
        request = {{"species", state.species}, {"parameters", state.values}};
        if (!placement.empty()) {
            request = {{"species", placement}, {"parameters", json::object()},
                       {"position", {state.position[0], state.position[1], state.position[2]}}};
        } else if (state.target.is_object()) {
            for (auto key : {"object", "source_id", "revision"}) {
                request[key] = state.target.at(key);
            }
        } else {
            request["name"] = state.name;
            request["position"] = {state.position[0], state.position[1], state.position[2]};
        }
    }
    state.draft.busy = true;
    // Transfer ownership only while the preview worker is idle. prepare() checks
    // the complete canonical recipe before reusing any geometry or materials.
    std::shared_ptr<Vegetation::PreviewCache> prepared;
    if (scene && !live.job.valid()) {
        prepared = std::make_shared<Vegetation::PreviewCache>(std::move(live.b.cache));
        live.b.cache = {};
    }
    running = std::async(std::launch::async, [request = std::move(request), add, at, scene, prepared] {
        Finished finished;
        finished.place = add;
        finished.position = at;
        try {
            if (scene) {
                finished.scene = prepared ? prepared : std::make_shared<Vegetation::PreviewCache>();
                finished.result = rtapi::vegetationPrepareScene(
                    request, *finished.scene, finished.out, &cancel);
            } else {
                finished.result = rtapi::vegetationBuild(request, finished.out, &cancel);
            }
        } catch (const std::exception& error) {
            finished.result = rtapi::Result::fail(error.what());
        }
        return finished;
    });
}

void finish() {
    if (!running.valid() || running.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    state.draft.busy = false;
    Finished finished = running.get();
    const bool restore = finished.scene && state.visible && !live.job.valid();
    if (restore) {
        // The UI owns this cache again. No preview can start while running is valid.
        live.b.cache = std::move(*finished.scene);
    }
    if (finished.scene && cancel.load()) {
        return report(rtapi::Result::success(), "Cancelled. Scene unchanged.");
    }
    if (!finished.result.ok) return report(finished.result, {});
    state.stats = finished.out["stats"];
    if (finished.scene) {
        if (state.pendingProject != ProjectManager::getInstance().getCurrentFilePath()) {
            return report(rtapi::Result::fail("Project changed. Generate again."), {});
        }
        const auto& applied = restore ? live.b.cache : *finished.scene;
        auto result = rtapi::vegetationCommitScene(applied, finished.out);
        if (!result.ok) {
            return report(result, {});
        }
        state.target = finished.out;
        state.name = state.target["display_name"].get<std::string>();
        if (!state.catalogPlacement.empty()) {
            state.draft.begin(state.catalogPlacement, json::object());
            loadSchema(state.catalogPlacement);
            state.stats = state.target["stats"];
            const auto selected = rtapi::selectObject(state.name);
            if (!selected.ok) {
                return report(selected, {});
            }
            return report(result, "Added " + state.name + ". Scene Undo removes it.");
        }
        state.draft.begin(state.species, state.values);
        return report(result, "Applied to " + state.name);
    }
    if (!finished.out.contains("asset")) return report(finished.result, "Measured; nothing was saved");
    const std::string asset = finished.out["asset"].get<std::string>();
    report(finished.result, "Saved " + asset);
    rtapi::vegetationPublish();
    refreshSaved();
    if (finished.place && !cancel.load()) {
        place(asset, finished.position);
    }
}

#include "PlantLiveScene.h"

// "trunkNoiseScale" -> "Trunk noise scale"
std::string label(const std::string& name) {
    std::string out;
    for (const char c : name) {
        const bool upper = c >= 'A' && c <= 'Z';
        if (out.empty()) out += upper || c < 'a' || c > 'z' ? c : static_cast<char>(c - 'a' + 'A');
        else if (upper) (out += ' ') += static_cast<char>(c - 'A' + 'a');
        else out += c;
    }
    return out;
}

#include "PlantGrowthControls.h"
#include "PlantWindControls.h"

std::string fieldTitle(const std::string& name) {
    if (name == "seasonDay") return "Day of year (0 = off)";
    if (name == "growthAge") return "Age (years)";
    if (name == "growthWater") return "Water (mm/week)";
    if (name == "growthSunAngle") return "Sun azimuth (deg)";
    if (name == "growthSoil") return "Soil";
    if (name == "growthTerrain") return "Terrain";
    if (name == "growthSunlight") return "Sunlight (%)";
    if (name == "growthFertility") return "Fertility (%)";
    if (name == "growthWind") return "Exposure to wind (%)";
    if (name == "heightCap") return "Height (m)";
    if (name == "widthCap") return "Width (m)";
    if (name == "depthCap") return "Depth (m)";
    if (name == "cutHeight") return "Cut height (m)";
    if (name == "regrowthYears") return "Years since cut";
    if (name == "spread") {
        return "Crown spread";
    }
    if (name == "density") {
        return "Leaf density";
    }
    return label(name);
}

const json* fieldOptions(const json& field) {
    if (field.contains("available")) {
        return &field["available"];
    }
    return field.contains("choices") ? &field["choices"] : nullptr;
}

#include "PlantPathPanel.h"

void drawField(const json& field) {
    const std::string name = field["name"].get<std::string>();
    const std::string type = field["type"].get<std::string>();
    const json& standard = field["default"];
    const bool changed = state.values.contains(name);
    json value = changed ? state.values[name] : standard;
    if (name == "path") {
        drawPlantPath(value, standard);
        return;
    }

    const json* options = fieldOptions(field);

    bool reset = false;
    Form::FieldMeta meta;
    meta.tooltip = plantFieldHelp(name);
    meta.modified = changed;
    meta.on_reset = [&reset] { reset = true; };
    const std::string title = fieldTitle(name);
    const char* id = name.c_str();
    bool edited = false;

    if (type == "choice") {
        std::vector<std::string> texts;
        int current = 0;
        for (const json& option : *options) {
            if (option == value) current = static_cast<int>(texts.size());
            texts.push_back(option.is_string() ? label(option.get<std::string>()) : option.dump());
        }
        std::vector<const char*> items;
        for (const std::string& text : texts) items.push_back(text.c_str());
        const int count = static_cast<int>(items.size());
        const bool segmented = name == "meshQuality" &&
                               ImGui::GetContentRegionAvail().x >= 22 * ImGui::GetFontSize();
        const bool changedChoice = segmented
            ? Form::segmentedRow(id, title.c_str(), &current, items.data(), count, meta)
            : Form::comboRow(id, title.c_str(), &current, items.data(), count, meta);
        if (changedChoice) {
            value = (*options)[static_cast<size_t>(current)];
            edited = true;
        }
    } else if (type == "colour") {
        unsigned r = 255, g = 255, b = 255;
        const std::string text = value.is_string() ? value.get<std::string>() : std::string();
        std::sscanf(text.c_str(), "#%2x%2x%2x", &r, &g, &b);
        float colour[3] = {r / 255.0f, g / 255.0f, b / 255.0f};
        ImGui::PushID(id);
        if (ImGui::ColorEdit3(title.c_str(), colour, ImGuiColorEditFlags_NoInputs)) {
            char hex[8];
            const auto byte = [](float v) { return static_cast<unsigned>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
            std::snprintf(hex, sizeof(hex), "#%02x%02x%02x", byte(colour[0]), byte(colour[1]), byte(colour[2]));
            value = std::string(hex);
            edited = true;
        }
        if (changed) {
            ImGui::SameLine();
            reset = ImGui::SmallButton("Reset");
        }
        ImGui::PopID();
    } else {
        const double lo = field["min"].get<double>(), hi = field["max"].get<double>();
        if (type == "optional_number") {
            bool custom = !value.is_null();
            if (Form::checkboxRow((name + "_custom").c_str(), ("Custom " + name).c_str(), &custom)) {
                value = custom ? json((lo + hi) * 0.5) : json();
                edited = true;
            }
            if (!custom && !edited) return;
        }
        if (value.is_number() && field["integer"].get<bool>()) {
            int number = static_cast<int>(value.get<double>());
            if (Form::intRow(id, title.c_str(), &number, static_cast<int>(lo), static_cast<int>(hi), meta)) {
                value = std::clamp(number, static_cast<int>(lo), static_cast<int>(hi));
                edited = true;
            }
        } else if (value.is_number()) {
            float number = value.get<float>();
            if (Form::sliderFloatRow(id, title.c_str(), &number, static_cast<float>(lo), static_cast<float>(hi), "%.3f", meta)) {
                value = std::clamp(static_cast<double>(number), lo, hi);
                edited = true;
            }
        }
    }
    if (name == "meshQuality") {
        qualityHint();
    }
    if (reset || edited) {
        json next = state.values;
        if (reset || value == standard) {
            next.erase(name);
        } else {
            next[name] = std::move(value);
        }
        state.draft.replace(std::move(next), reset ? std::string() : name);
    }
}

std::string searchKey(const std::string& text) {
    std::string key;
    for (char c : text) {
        if (c != ' ') {
            key += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        }
    }
    return key;
}

void refreshPresets() {
    json catalog;
    const auto result = rtapi::vegetationPresets(catalog);
    state.presetsLoaded = true;
    state.rejectedPresets = catalog.is_object() ? catalog.value("rejected", json::object())
                                               : json::object();
    if (!result.ok) {
        state.presets.clear();
        report(result, {});
        return;
    }
    state.presets = catalog.at("presets").get<std::vector<std::string>>();
}

void drawPresets() {
    Form::CardOptions options;
    options.default_open = true;
    if (!Form::beginCard("plantPresets", "Recipe presets", options)) {
        return;
    }
    if (!state.presetsLoaded) {
        refreshPresets();
    }
    ImGui::TextWrapped("Save settings without geometry. Loading changes the draft only.");
    Form::textRow("presetName", "Name", state.presetName, "Oak_summer_01");
    ImGui::BeginDisabled(state.presetName.empty());
    const bool save = ImGui::Button("Save new");
    ImGui::EndDisabled();
    if (save) {
        json out;
        const auto result = rtapi::vegetationSavePreset(
            {{"preset", state.presetName}, {"revision", state.draft.revision}}, out);
        report(result, "Saved recipe " + state.presetName);
        if (result.ok) {
            state.presetFilter.clear();
            refreshPresets();
        }
    }
    if (ImGui::GetContentRegionAvail().x > ImGui::GetFontSize() * 12.0f) {
        ImGui::SameLine();
    }
    if (ImGui::Button("Refresh")) {
        refreshPresets();
    }
    if (!state.rejectedPresets.empty() && ImGui::TreeNode("Unavailable recipes")) {
        for (const auto& [name, reason] : state.rejectedPresets.items()) {
            ImGui::TextWrapped("%s - %s", name.c_str(), reason.get_ref<const std::string&>().c_str());
        }
        ImGui::TextWrapped("Correct the files and click Refresh.");
        ImGui::TreePop();
    }
    if (!state.presets.empty()) {
        Form::textRow("presetFilter", "Find", state.presetFilter, "Filter recipes");
        const auto query = searchKey(state.presetFilter);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##loadPreset", "Load recipe...")) {
            bool found = false;
            for (const auto& name : state.presets) {
                if (searchKey(name).find(query) == std::string::npos) {
                    continue;
                }
                found = true;
                if (ImGui::Selectable(name.c_str())) {
                    json out;
                    const auto result = rtapi::vegetationLoadPreset(
                        {{"preset", name}, {"revision", state.draft.revision}}, out);
                    report(result, "Loaded " + name + ". Undo restores the previous draft.");
                    if (result.ok) {
                        state.presetName = name;
                        state.stats = nullptr;
                        state.search.clear();
                        state.modifiedOnly = false;
                        loadSchema(state.species);
                    }
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("%s", name.c_str());
                }
            }
            if (!found) {
                ImGui::TextDisabled("Clear the filter to see all recipes.");
            }
            ImGui::EndCombo();
        }
    }
    Form::endCard();
}

void drawDraftHistory() {
    auto& draft = state.draft;
    ImGui::PushID("PlantDraft");
    ImGui::TextDisabled("Draft   %zu undo   %zu redo", draft.undoCount(), draft.redoCount());
    const float width = ImGui::GetContentRegionAvail().x;
    const auto button = [](const char* title, bool enabled, const char* hint) {
        ImGui::BeginDisabled(!enabled);
        const bool clicked = ImGui::Button(title);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", hint);
        }
        return clicked;
    };
    if (button("Undo", draft.undoCount() > 0, "Undo a draft edit. Live mode also updates the tree.")) {
        draft.step(false);
    }
    if (width > 8 * ImGui::GetFontSize()) {
        ImGui::SameLine();
    }
    if (button("Redo", draft.redoCount() > 0, "Restore the last undone draft edit.")) {
        draft.step(true);
    }
    if (width > 15 * ImGui::GetFontSize()) {
        ImGui::SameLine();
    }
    if (button("Defaults", !state.values.empty(), "Reset all recipe fields. Undo restores them.")) {
        draft.replace(json::object());
    }
    ImGui::PopID();
}

void drawViewTools() {
    auto& draft = state.draft;
    const float width = ImGui::GetContentRegionAvail().x;
    if (draft.focused) {
        ImGui::TextWrapped("Vegetation Studio  /  %s", state.species.c_str());
    }
    const float em = ImGui::GetFontSize();
    const bool escape = draft.focused &&
                        ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                        !ImGui::IsAnyItemActive() && !ImGui::GetIO().WantTextInput &&
                        ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    ImGui::PushID("PlantViewTools");
    if (ImGui::Button(draft.focused ? "Show panels" : "Focus view") || escape) {
        draft.setFocused(!draft.focused);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Toggle the library and inspector. Esc returns to editing.");
    }
    if (width > 17 * em) {
        ImGui::SameLine();
    }
    ImGui::BeginDisabled(draft.busy || draft.species.empty());
    if (ImGui::Button("Shuffle seed")) {
        json out;
        const auto result = rtapi::vegetationDraft(
            {{"action", "shuffle"}, {"revision", draft.revision}}, out);
        if (!result.ok) {
            report(result, {});
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Try a different seed. Undo restores the previous tree.");
    }
    if (draft.focused) {
        if (width > 26 * em) {
            ImGui::SameLine();
        }
        ImGui::BeginDisabled(draft.undoCount() == 0);
        if (ImGui::Button("Undo")) {
            draft.step(false);
        }
        ImGui::EndDisabled();
        if (width > 8 * em) {
            ImGui::SameLine();
        }
        ImGui::BeginDisabled(draft.redoCount() == 0);
        if (ImGui::Button("Redo")) {
            draft.step(true);
        }
        ImGui::EndDisabled();
        loadSchema(state.species);
        for (const auto& field : state.schema) {
            if (field["name"] == "seed") {
                drawField(field);
                break;
            }
        }
    }
    ImGui::EndDisabled();
    ImGui::PopID();
}

// Keep the controls stationary during the preview debounce and worker job.
// The rail can be collapsed while the inspector remains visible.
void drawMeshStats() {
    const bool pinned = !live.reference.is_null();
    const bool current = live.enabled && live.ready && live.requested.is_object() &&
                         live.requested["species"] == state.species &&
                         live.requested["parameters"] == state.values;
    if (!current) {
        const char* status = "Updating mesh...";
        if (!live.enabled) {
            status = "Live preview paused";
        } else if (!live.error.empty()) {
            status = "Retry in Preview";
        }
        ImGui::TextDisabled("%s", status);
        ImGui::TextDisabled("Wood --   Leaves --");
        if (pinned) {
            ImGui::TextDisabled("Against A: --");
        }
        return;
    }
    ImGui::Text("%zu triangles", live.b.triangles);
    ImGui::TextDisabled("Wood %zu   Leaves %zu", live.b.wood, live.b.leaves);
    if (pinned && live.a.triangles > 0) {
        const double delta = 100.0 * (double(live.b.triangles) / live.a.triangles - 1.0);
        ImGui::Text("Against A: %+.1f%%", delta);
    }
}

bool wideWorkspace() {
    return ImGui::GetMainViewport()->WorkSize.x >= 72.0f * ImGui::GetFontSize();
}

void drawQuickEdit() {
    Form::CardOptions options;
    options.default_open = true;
    if (!Form::beginCard("plantQuick", "Quick edit", options)) {
        return;
    }
    for (const auto& field : state.schema) {
        if (field.at("group") == "Quick edit") {
            drawField(field);
        }
    }
    if (ImGui::Button("Shuffle seed")) {
        json out;
        const auto result = rtapi::vegetationDraft(
            {{"action", "shuffle"}, {"revision", state.draft.revision}}, out);
        if (!result.ok) {
            report(result, {});
        }
    }
    if (ImGui::GetContentRegionAvail().x > 16 * ImGui::GetFontSize()) {
        ImGui::SameLine();
    }
    if (ImGui::Button("Reset quick edit")) {
        json out;
        const auto result = rtapi::vegetationDraft(
            {{"action", "reset"}, {"group", "Quick edit"},
             {"revision", state.draft.revision}}, out);
        report(result, "Reset quick edit. Undo restores the previous settings.");
    }
    Form::endCard();
}

void drawParameters(bool material) {
    if (state.draft.meshView && state.centralAvailable) {
        drawMeshStats();
    }
    Form::textRow("findParameter", "Search", state.search, "Name or recipe key");
    ImGui::Checkbox("Modified only", &state.modifiedOnly);
    if (!state.search.empty() || state.modifiedOnly) {
        if (ImGui::SmallButton("Clear filters")) {
            state.search.clear();
            state.modifiedOnly = false;
        }
    }
    ImGui::TextWrapped("Ctrl+click a number to type an exact value.");
    const std::string query = searchKey(state.search);
    const bool filtered = !query.empty() || state.modifiedOnly;
    std::vector<const json*> fields;
    for (const json& field : state.schema) {
        const auto& name = field["name"].get_ref<const std::string&>();
        // Keep shortcuts discoverable in search and in the narrow Inspector tab.
        if (!filtered && field.at("group") == "Quick edit" && wideWorkspace()) {
            continue;
        }
        if (field.value("inspector", "shape") != (material ? "material" : "shape")) {
            continue;
        }
        const json* options = fieldOptions(field);
        if ((options && options->size() < 2u) ||
            (state.modifiedOnly && !state.values.contains(name))) {
            continue;
        }
        if (!query.empty() && searchKey(name).find(query) == std::string::npos &&
            searchKey(fieldTitle(name)).find(query) == std::string::npos) {
            continue;
        }
        fields.push_back(&field);
    }

    // Search results stay visible without changing the user's collapsed cards.
    if (filtered) {
        if (fields.empty()) {
            ImGui::TextWrapped("No matching parameters. Clear filters to see all settings.");
        }
        for (const json* field : fields) {
            drawField(*field);
        }
        return;
    }

    for (const auto& section : state.groups) {
        const auto belongs = [&section](const json* field) {
            return field->at("group") == section;
        };
        if (std::none_of(fields.begin(), fields.end(), belongs)) {
            continue;
        }
        const auto modified = std::count_if(fields.begin(), fields.end(), [&](const json* field) {
            return belongs(field) &&
                   state.values.contains(field->at("name").get_ref<const std::string&>());
        });
        const auto badge = std::to_string(modified) + " edited";
        Form::CardOptions options;
        options.badge = modified ? badge.c_str() : nullptr;
        options.default_open = material || section == "Quick edit" ||
                               (wideWorkspace() && section == "Trunk and branches");
        if (!Form::beginCard(section.c_str(), section.c_str(), options)) {
            continue;
        }
        if (section == "Volume pruning") {
            ImGui::TextWrapped("Zero leaves an axis free. Width and depth span the whole tree. "
                               "The outer 20%% bends inward. Roots can extend below ground.");
            ImGui::TextWrapped("Cut height 0 restores the crown. Set years to 0 for a fresh "
                               "cut. Below 0.6 m shoots spread from the stump.");
        } else if (section == "Season") {
            ImGui::TextWrapped("Day 1-365. Try 120 for spring, 190 for summer, "
                               "290 for autumn and 15 for winter. Zero restores the preset.");
            ImGui::BeginDisabled(growthControls.playing);
            seasonControls.draw();
            ImGui::EndDisabled();
        } else if (section == "Growth") {
            ImGui::TextWrapped("Set age to 1-500 years to apply site conditions. "
                               "Zero restores the original tree. Pin A to compare ages.");
            ImGui::BeginDisabled(seasonControls.playing);
            growthControls.draw();
            ImGui::EndDisabled();
        }
        if (modified && ImGui::SmallButton("Reset section")) {
            // The same recipe group may be split between Shape and Material.
            json next = state.values;
            for (const auto* field : fields) {
                if (belongs(field)) {
                    next.erase(field->at("name").get_ref<const std::string&>());
                }
            }
            json out;
            const auto result = rtapi::vegetationDraft(
                {{"action", "set"}, {"parameters", next}, {"revision", state.draft.revision}}, out);
            report(result, "Reset " + section + ". Undo restores the section.");
        }
        for (const json* field : fields) {
            if (belongs(field)) {
                drawField(*field);
            }
        }
        Form::endCard();
    }
}

#include "PlantRecoveryPanel.h"

void drawSaved() {
    if (!Form::beginCard("saved", "Saved plants")) return;
    recoveryPanel.draw();
    ImGui::BeginDisabled(running.valid());
    if (state.saved.empty()) ImGui::TextDisabled("Nothing generated yet.");
    std::string opened, placed;
    const bool scrollSaved = state.saved.size() > 4;
    if (scrollSaved) {
        ImGui::BeginChild("##SavedPlantRows", {0, 4.5f * ImGui::GetFrameHeightWithSpacing()});
    }
    for (const json& entry : state.saved) {
        const std::string asset = entry["asset"].get<std::string>();
        ImGui::PushID(asset.c_str());
        if (UIWidgets::SecondaryButton("Edit")) opened = asset;
        ImGui::SameLine();
        if (UIWidgets::SecondaryButton("Place GLB")) placed = asset;
        ImGui::SameLine();
        ImGui::TextUnformatted(entry["name"].get_ref<const std::string&>().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", asset.c_str());
        ImGui::PopID();
    }
    if (scrollSaved) {
        ImGui::EndChild();
    }
    ImGui::EndDisabled();
    Form::endCard();
    if (!opened.empty()) openRecipe(opened);
    if (!placed.empty()) {
        place(placed, Vec3(state.position[0], state.position[1], state.position[2]));
    }
}

struct DistributionPanel {
    int group = -1;
    std::string source;
    std::string title;
    json snapshot;
    json rules;
    bool confirm = false;
    std::string newGroup;
    std::string terrain;
};

DistributionPanel distribution;

void requestDistribution(const char* action) {
    auto& panel = distribution;
    json request = {{"action", action}, {"group", std::to_string(panel.group)},
                    {"source_id", panel.source}};
    const std::string op = action;
    if (op != "distribution") {
        request["expected"] = panel.snapshot.at("state");
    }
    if (op == "bind") {
        auto& patch = request["rules"] = json::object();
        for (const auto& item : panel.rules.items()) {
            if (item.value() != panel.snapshot["state"]["rules"].at(item.key())) {
                patch[item.key()] = item.value();
            }
        }
    }
    panel.confirm = false;
    json result;
    const auto status = rtapi::vegetationScatter(request, result);
    if (!status.ok) {
        if (op == "distribution") {
            panel.snapshot = nullptr;
        }
        report(status, {});
        return;
    }
    panel.snapshot = std::move(result);
    panel.rules = panel.snapshot.at("state").at("rules");
    if (op == "distribution") {
        state.message.clear();
        state.failed = false;
    } else if (op == "bind") {
        report(status, "Group linked. Existing placements kept. Scene Undo reverts this edit.");
    } else {
        report(status, "Terrain filled. Scene Undo restores previous placements.");
    }
}

void drawMaskChoice(const char* key, const char* title) {
    const auto& fields = distribution.snapshot.at("fields");
    auto& value = distribution.rules.at(key);
    const auto name = value.get<std::string>();
    const bool missing = !name.empty() && std::find(fields.begin(), fields.end(), value) == fields.end();
    std::vector<const char*> choices{"Off"};
    int index = 0;
    if (missing) {
        choices.push_back(name.c_str());
        index = 1;
    }
    for (const auto& field : fields) {
        if (field == value) {
            index = static_cast<int>(choices.size());
        }
        choices.push_back(field.get_ref<const std::string&>().c_str());
    }
    if (Form::comboRow(key, title, &index, choices.data(), static_cast<int>(choices.size()))) {
        value = index ? choices[index] : "";
    }
    if (missing) {
        ImGui::TextWrapped("Field missing: %s. Choose Off or another field.", name.c_str());
    }
}

void drawDistribution() {
    if (!state.target.is_object()) {
        ImGui::TextWrapped("Add the plant to the scene or edit an existing plant to distribute it.");
        if (UIWidgets::SecondaryButton("Edit selected")) {
            openRecipe("", true);
        }
        return;
    }
    const auto uuid = state.target.at("source_id").get<std::string>();
    auto& panel = distribution;
    if (panel.source != uuid) {
        panel = {};
        panel.source = uuid;
    }
    ImGui::TextWrapped("Source: %s", state.target.at("display_name").get_ref<const std::string&>().c_str());
    ImGui::TextWrapped("Uses the applied plant. Apply draft changes in Edit first.");
    const bool pending = panel.snapshot.is_object() &&
                         panel.rules != panel.snapshot.at("state").at("rules");
    ImGui::BeginDisabled(pending);
    ImGui::SetNextItemWidth(-1.0f);
    const char* title = panel.group < 0 ? "Choose group..." : panel.title.c_str();
    if (ImGui::BeginCombo("##targetGroup", title)) {
        // The full scatter summary counts every triangle in every placement.
        // This chooser needs only persistent group names and source identities.
        const auto& groups = InstanceManager::getInstance().getGroups();
        bool found = false;
        for (const auto& group : groups) {
            if (group.transient || group.point_sphere_mode || group.raster_sphere_candidate) {
                continue;
            }
            found = true;
            const bool linked = std::any_of(group.sources.begin(), group.sources.end(),
                [&](const ScatterSource& src) { return src.asset_id == "plant:" + uuid; });
            const bool terrain = group.target_type == InstanceGroup::TargetType::TERRAIN;
            const auto label = group.name + (terrain ? "  /  Terrain" : "  /  Mesh");
            ImGui::PushID(group.id);
            if (ImGui::Selectable(label.c_str(), panel.group == group.id)) {
                panel.group = group.id;
                panel.title = label;
                requestDistribution("distribution");
            }
            if (linked) {
                ImGui::TextDisabled("Linked here");
            }
            ImGui::PopID();
        }
        if (!found) {
            ImGui::TextWrapped("Create a terrain group below or use Scatter for a mesh.");
        }
        ImGui::EndCombo();
    }
    if (ImGui::TreeNode("New terrain group")) {
        std::vector<rtapi::TerrainInfo> terrains;
        const auto status = rtapi::listTerrains(terrains);
        if (!status.ok || terrains.empty()) {
            ImGui::TextWrapped("Add terrain in the Terrain panel first.");
        } else {
            std::vector<const char*> names;
            int index = 0;
            for (const auto& item : terrains) {
                if (item.name == panel.terrain) {
                    index = static_cast<int>(names.size());
                }
                names.push_back(item.name.c_str());
            }
            Form::comboRow("terrain", "Terrain", &index, names.data(), static_cast<int>(names.size()));
            panel.terrain = names[index];
            Form::textRow("groupName", "Group", panel.newGroup, "Forest edge");
            ImGui::TextWrapped("Creates an empty group. Link the plant after setting rules.");
            ImGui::BeginDisabled(panel.newGroup.empty());
            if (ImGui::Button("Create group")) {
                rtapi::ScatterGroupInfo created;
                const auto result = rtapi::createScatterGroup(
                    panel.newGroup, panel.terrain, "terrain", created);
                if (result.ok) {
                    panel.group = created.id;
                    panel.title = created.name + "  /  Terrain";
                    panel.newGroup.clear();
                    requestDistribution("distribution");
                } else {
                    report(result, {});
                }
            }
            ImGui::EndDisabled();
        }
        ImGui::TreePop();
    }
    ImGui::EndDisabled();
    if (pending) {
        ImGui::TextWrapped("Apply or discard your rule edits before switching groups.");
    }
    if (panel.group < 0) {
        return;
    }
    if (panel.snapshot.is_object() && !pending) {
        const auto* group = InstanceManager::getInstance().getGroup(panel.group);
        const auto& saved = panel.snapshot.at("state");
        if (!group || group->transform_revision != saved.at("generation") ||
            group->sources.size() != saved.at("sources").size()) {
            panel.snapshot = nullptr;
            panel.confirm = false;
            report(rtapi::Result::fail("Group changed. Refresh to inspect current placements."), {});
        }
    }
    ImGui::BeginDisabled(pending);
    if (ImGui::SmallButton("Refresh group")) {
        requestDistribution("distribution");
    }
    ImGui::EndDisabled();
    if (!panel.snapshot.is_object()) {
        return;
    }
    const auto& current = panel.snapshot.at("state");
    const bool terrain = current.at("terrain").get<bool>();
    const bool linked = current.at("linked").get<bool>();
    ImGui::TextWrapped("%s  /  %s", current.at("target").get_ref<const std::string&>().c_str(),
                       linked ? "Linked" : "Not linked");
    ImGui::TextDisabled("%zu sources   %zu instances", current.at("sources").size(),
                        current.at("instances").get<size_t>());
    ImGui::TextWrapped("Rules affect every source in this group.");
    auto& rules = panel.rules;
    if (terrain && Form::beginCard("biome", "Biome masks")) {
        if (panel.snapshot.at("fields").empty()) {
            ImGui::TextWrapped("Run the terrain graph to publish biome fields, then refresh.");
        }
        drawMaskChoice("density_mask", "Density");
        drawMaskChoice("exclusion_mask", "Exclude");
        drawMaskChoice("scale_mask", "Scale");
        Form::endCard();
    }
    if (Form::beginCard("placement", "Placement")) {
        auto integer = [&](const char* id, const char* title, int lo, int hi) {
            int value = rules.at(id).get<int>();
            if (Form::intRow(id, title, &value, lo, hi)) {
                rules[id] = value;
            }
        };
        auto number = [&](const char* id, const char* title, float lo, float hi) {
            float value = rules.at(id).get<float>();
            if (Form::floatRow(id, title, &value, 0.1f, lo, hi)) {
                rules[id] = value;
            }
        };
        integer("target_count", "Count", 0, 5000000);
        integer("seed", "Scatter seed", -1000000000, 1000000000);
        number("min_distance", "Spacing (m)", 0, 100000);
        number("slope_max", "Max slope (deg)", 0, 90);
        number("height_min", "Min height (m)", -100000, 100000);
        number("height_max", "Max height (m)", -100000, 100000);
        if (terrain && rules["exclusion_mask"] != "") {
            number("exclusion_threshold", "Exclude above", 0, 1);
        }
        if (terrain && rules["scale_mask"] != "") {
            number("scale_mask_influence", "Scale influence", 0, 1);
        }
        Form::endCard();
    }
    const bool dirty = rules != current.at("rules");
    const bool invalid = rules["height_min"] > rules["height_max"];
    if (invalid) {
        ImGui::TextWrapped("Minimum height exceeds maximum height.");
    }
    ImGui::BeginDisabled(invalid || (linked && !dirty));
    const bool apply = UIWidgets::PrimaryButton(linked ? "Apply rules" : "Link to group");
    ImGui::EndDisabled();
    if (apply) {
        requestDistribution("bind");
        return;
    }
    if (dirty) {
        panel.confirm = false;
        if (UIWidgets::SecondaryButton("Discard rule edits")) {
            panel.rules = current.at("rules");
        }
    } else if (linked && terrain) {
        if (!panel.confirm) {
            if (UIWidgets::SecondaryButton("Refill terrain...")) {
                panel.confirm = true;
            }
        } else {
            ImGui::TextWrapped("Replace all %zu placements, including painted instances?",
                               current.at("instances").get<size_t>());
            if (UIWidgets::PrimaryButton("Replace placements")) {
                requestDistribution("refill");
                return;
            }
            if (UIWidgets::SecondaryButton("Keep placements")) {
                panel.confirm = false;
            }
        }
    } else if (linked) {
        ImGui::TextWrapped("Use Scatter to paint or fill this mesh.");
    }
}

#include "PlantBranchStroke.h"
#include "PlantBranchPanel.h"
#include "PlantSelection.h"

void drawOutput() {
    if (!Form::beginCard("output", "Library export (optional GLB)")) return;
    ImGui::BeginDisabled(running.valid());
    if (state.target.is_object()) {
        Form::textRow("export_name", "Export name", state.name, "Species and seed");
        Form::vec3Row("position", "GLB position", state.position);
    }
    Form::checkboxRow("overwrite", "Replace existing", &state.overwrite);
    Form::checkboxRow("place", "Place GLB copy", &state.place);
    if (UIWidgets::PrimaryButton("Save to library")) start(true);
    if (UIWidgets::SecondaryButton("Measure")) start(false);
    ImGui::EndDisabled();
    if (state.stats.is_object())
        ImGui::TextDisabled("%lld triangles, %lld leaves, %.1f m high, %.0f ms", state.stats["triangles"].get<long long>(),
                            state.stats["leaves"].get<long long>(), state.stats["bounds_max"][1].get<double>(),
                            state.stats["build_ms"].get<double>());
    Form::endCard();
}

} // namespace

void open(bool checkLibrary) {
    state.checkLibrary = checkLibrary;
    state.presetsLoaded = false;
    state.pendingSpecies.clear();
    state.openRequested = true;
    state.focusPanels = true;
}

static void drawVariantOptions(int group, int slot, const ScatterSource& source) {
    if (!ImGui::BeginMenu("Create variants", !source.flat_meshes.empty())) {
        return;
    }
    static int count = 3;
    static float amount = 0.65f;
    static float shape = 1.0f;
    static float color = 1.0f;
    const auto clamp = ImGuiSliderFlags_AlwaysClamp;
    const float em = ImGui::GetFontSize();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 21 * em);
    ImGui::TextWrapped("%s", source.name.c_str());
    ImGui::PushItemWidth(12 * em);
    ImGui::SliderInt("Sources", &count, 2, 4, "%d", clamp);
    ImGui::SliderFloat("Diversity", &amount, 0, 1, "%.2f", clamp);
    ImGui::SliderFloat("Shape", &shape, 0, 1, "%.2f", clamp);
    ImGui::SliderFloat("Color", &color, 0, 1, "%.2f", clamp);
    ImGui::PopItemWidth();
    const bool enabled = amount > 0 && (shape > 0 || color > 0) && source.weight > 0;
    if (enabled) {
        ImGui::TextWrapped("Add %d independent sources. Each gets %.3f weight. "
                           "Keep placements and split this source only. Undo available.",
                           count - 1, source.weight / count);
    } else {
        ImGui::TextWrapped("Use a positive weight and diversity. Enable shape or color.");
    }
    ImGui::BeginDisabled(!enabled);
    if (ImGui::Button("Create and distribute")) {
        const auto binding = Vegetation::readBinding(source.flat_meshes.front());
        state.pendingVariants = {{"group", std::to_string(group)}, {"slot", slot},
                                 {"action", "variants"}, {"source_id", source.asset_id.substr(6)},
                                 {"revision", binding.is_object() ? binding.value("revision", 0) : 0},
                                 {"count", count}, {"amount", amount},
                                 {"shape", shape}, {"color", color}};
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndDisabled();
    ImGui::PopTextWrapPos();
    ImGui::EndMenu();
}

void sourceActions(int group, int slot, const ScatterSource& source) {
    if (source.asset_id.rfind("plant:", 0) != 0) {
        return;
    }
    ImGui::BeginDisabled(running.valid());
    if (ImGui::SmallButton("Plant...")) {
        ImGui::OpenPopup("PlantSource");
    }
    if (ImGui::BeginPopup("PlantSource")) {
        if (ImGui::MenuItem("Edit plant")) {
            open();
            state.draft.setFocused(false);
            if (!state.loaded) {
                load();
            }
            openRecipe(source.asset_id, true);
        }
        if (supportsVariants(source)) {
            drawVariantOptions(group, slot, source);
        }
        const bool refresh = ImGui::MenuItem("Refresh linked groups");
        const bool detach = ImGui::MenuItem("Make independent", "Undo available");
        if (refresh || detach) {
            json request = {{"group", std::to_string(group)}, {"slot", slot},
                            {"source_id", source.asset_id.substr(6)},
                            {"action", detach ? "detach" : "refresh"}};
            json result;
            auto status = rtapi::vegetationScatter(request, result);
            if (!status.ok) {
                open();
            }
            report(status, detach ? "Created independent plant source" : "Refreshed linked groups");
        }
        ImGui::EndPopup();
    }
    ImGui::EndDisabled();
}

void drawIcon(const ImVec2& pos, float size, unsigned color, float thickness) {
    auto* draw = ImGui::GetWindowDrawList();
    const auto pt = [&](float x, float y) {
        return ImVec2(pos.x + size * x, pos.y + size * y);
    };
    // Two leaves share a curved stem. Keep the rail's theme and hover tint.
    draw->AddBezierCubic(pt(.48f, .86f), pt(.48f, .61f), pt(.47f, .46f), pt(.69f, .29f),
                         color, thickness);
    draw->AddBezierCubic(pt(.50f, .55f), pt(.36f, .21f), pt(.73f, .20f), pt(.85f, .14f),
                         color, thickness);
    draw->AddBezierCubic(pt(.85f, .14f), pt(.84f, .43f), pt(.77f, .58f), pt(.50f, .55f),
                         color, thickness);
    draw->AddBezierCubic(pt(.48f, .68f), pt(.21f, .71f), pt(.17f, .53f), pt(.13f, .36f),
                         color, thickness);
    draw->AddBezierCubic(pt(.13f, .36f), pt(.37f, .36f), pt(.48f, .43f), pt(.48f, .68f),
                         color, thickness);
    draw->AddLine(pt(.48f, .68f), pt(.29f, .50f), color, thickness);
    draw->AddLine(pt(.31f, .86f), pt(.65f, .86f), color, thickness);
}

bool takeOpenRequest() {
    return std::exchange(state.openRequested, false);
}

static void drawInspector() {
    if (supportsBranches() && stroke.mode && sceneEdit.available()) {
        stroke.inspector();
        return;
    }
    ImGui::TextWrapped("%s", state.species.c_str());
    if (!ImGui::BeginTabBar("PlantTools", ImGuiTabBarFlags_FittingPolicyScroll)) {
        return;
    }
    for (bool material : {false, true}) {
        if (ImGui::BeginTabItem(material ? "Material" : "Shape")) {
            ImGui::BeginDisabled(running.valid());
            SceneEditGesture gesture;
            drawDraftHistory();
            if (loadSchema(state.species)) {
                if (material) {
                    textureBrush.draw();
                }
                drawParameters(material);
            }
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
    }
    if (ImGui::BeginTabItem("Scene")) {
        if (state.draft.meshView) {
            ImGui::TextWrapped("Show placements in the scene viewport.");
            ImGui::BeginDisabled(state.draft.busy);
            if (ImGui::Button("Show scene")) {
                state.draft.setMeshView(false);
            }
            ImGui::EndDisabled();
        }
        ImGui::BeginDisabled(running.valid());
        if (!state.draft.meshView) {
            drawPopulation();
            drawPlantWind();
        }
        drawDistribution();
        ImGui::EndDisabled();
        ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Export")) {
        drawOutput();
        ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
}

static void drawLibrary() {
    drawSpeciesLibrary();
    if (state.draft.meshView && !state.centralAvailable) {
        if (ImGui::Button("Focus view")) {
            state.draft.setFocused(true);
        }
    } else if (!state.draft.meshView) {
        sceneEdit.controls();
        ImGui::BeginDisabled(running.valid());
        drawPlantWind();
        ImGui::EndDisabled();
    }
    ImGui::BeginDisabled(running.valid());
    if (loadSchema(state.species)) {
        SceneEditGesture gesture;
        drawQuickEdit();
    }
    ImGui::EndDisabled();
    drawScene();
    ImGui::Separator();
    ImGui::BeginDisabled(running.valid());
    {
        SceneEditGesture gesture;
        drawPresets();
    }
    ImGui::EndDisabled();
    drawSaved();
}

void drawRail() {
    if (!state.loaded) {
        load();
    }
    followTreeSelection();
    ImGui::TextUnformatted("Vegetation Studio");
    ImGui::Separator();
    if (!state.message.empty()) {
        Form::validationBanner(state.failed ? Form::Severity::Error : Form::Severity::Success,
                               state.message.c_str());
    }
    if (state.draft.focused) {
        ImGui::TextWrapped("Preview focused. Press Esc in the preview to return.");
        if (ImGui::Button("Return to editing")) {
            state.draft.setFocused(false);
        }
        if (running.valid()) {
            drawScene();
        }
        return;
    }
    const char* modes[] = {"Scene", "Compare"};
    int workspace = state.draft.meshView ? 1 : 0;
    ImGui::BeginDisabled(state.draft.busy);
    if (Form::segmentedRow("plantWorkspace", "View", &workspace, modes, 2)) {
        json out;
        const auto result = rtapi::vegetationDraft(
            {{"action", workspace == 0 ? "scene" : "mesh"},
             {"revision", state.draft.revision}}, out);
        if (!result.ok) {
            report(result, {});
        }
    }
    ImGui::EndDisabled();
    if (wideWorkspace()) {
        drawLibrary();
    } else if (ImGui::BeginTabBar("CompactPlantWorkspace")) {
        if (ImGui::BeginTabItem("Library")) {
            drawLibrary();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Inspector")) {
            drawInspector();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

// The host can cache a parent split when restoring an old ImGui layout.
// Resolve a leaf beside the viewport without resetting the user's docking layout.
static unsigned inspectorDock(unsigned cached, unsigned dockspace) {
    if (!dockspace) {
        return 0;
    }
    const auto* node = cached ? ImGui::DockBuilderGetNode(cached) : nullptr;
    if (node && node->IsLeafNode() && !node->IsCentralNode()) {
        return cached;
    }
    const auto* central = ImGui::DockBuilderGetCentralNode(dockspace);
    for (auto* child = central; child && child->ParentNode; child = child->ParentNode) {
        const auto* parent = child->ParentNode;
        if (parent->SplitAxis == ImGuiAxis_X && parent->ChildNodes[0] == child) {
            auto* adjacent = parent->ChildNodes[1];
            while (adjacent && !adjacent->IsLeafNode()) {
                adjacent = adjacent->ChildNodes[0];
            }
            if (adjacent) {
                return adjacent->ID;
            }
        }
    }
    return 0;
}

static void placeInspector(unsigned id, bool entering) {
    const auto* view = ImGui::GetMainViewport();
    const auto* node = id ? ImGui::DockBuilderGetNode(id) : nullptr;
    if (node && !node->IsCentralNode()) {
        ImGui::SetNextWindowDockID(id, ImGuiCond_FirstUseEver);
    } else {
        const auto pos = view->WorkPos;
        const auto size = view->WorkSize;
        const float width = size.x * 0.24f;
        const float height = size.y * 0.56f;
        const float x = size.x - width;
        const float y = size.y * 0.08f;
        ImGui::SetNextWindowPos({pos.x + x, pos.y + y}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({width, height}, ImGuiCond_FirstUseEver);
    }
    if (entering) {
        ImGui::SetNextWindowCollapsed(false);
        ImGui::SetNextWindowFocus();
    }
}

bool branchTools(bool active, const Camera* camera, unsigned dockspace) {
    const auto* node = dockspace ? ImGui::DockBuilderGetCentralNode(dockspace) : nullptr;
    const auto* view = ImGui::GetMainViewport();
    if (!active || !camera || !supportsBranches() || !sceneEdit.available() ||
        state.target.value("object", "").rfind("plant:", 0) == 0) {
        stroke.reset();
        return false;
    }
    return stroke.draw(*camera, node ? node->Pos : view->WorkPos,
                       node ? node->Size : view->WorkSize);
}

void draw(bool active, unsigned rightDock, unsigned dockspace) {
    const bool entering = active && (!state.visible || state.focusPanels);
    state.visible = active;
    if (entering) {
        state.focusPanels = false;
        state.presetsLoaded = false;
    }
    finish(); // also when the window was closed meanwhile
    recoveryPanel.tick(entering && std::exchange(state.checkLibrary, true));
    sceneEdit.tick();
    // Both source tables hold references into group.sources while drawing rows.
    // Only append after the table has returned, even when Plant Generator is closed.
    if (state.pendingVariants.is_object()) {
        const auto request = std::exchange(state.pendingVariants, json());
        json result;
        const auto status = rtapi::vegetationScatter(request, result);
        if (!status.ok) {
            open();
        }
        report(status, "Created shared plant variants. Undo restores the original source.");
    }
    if (!growthControls.playing && !seasonControls.playing &&
        (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
        (!ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsAnyItemActive()))) {
        state.draft.finishGesture();
    }
    catalogCards.update(state.visible);
    if (live.owner && live.owner != renderer) {
        releasePreview();
    }
    collectPreview();
    growthControls.tick();
    seasonControls.tick();
    if (!state.visible) {
        if (live.owner || live.job.valid() || !live.b.cache.plant.parts.empty() ||
            !live.a.cache.plant.parts.empty() || !live.reference.is_null()) {
            releasePreview();
        }
        return;
    }
    if (!state.loaded) load();
    // Scripted edits and history can change the species between UI frames.
    loadSchema(state.species);
    const bool focus = state.draft.focused;
    if (wideWorkspace() && !focus) {
        placeInspector(inspectorDock(rightDock, dockspace), entering || state.focusWasActive);
        if (ImGui::Begin("Plant Inspector")) {
            UIWidgets::PushControlSurfaceStyle(ImVec4(0.55f, 0.84f, 0.57f, 1.0f));
            drawInspector();
            UIWidgets::PopControlSurfaceStyle();
        }
        ImGui::End();
    }
    const auto* central = dockspace ? ImGui::DockBuilderGetCentralNode(dockspace) : nullptr;
    state.centralAvailable = central && central->Size.x > 16 * ImGui::GetFontSize() &&
                             central->Size.y > 12 * ImGui::GetFontSize();
    if (focus || (state.draft.meshView && state.centralAvailable)) {
        const auto* view = ImGui::GetMainViewport();
        const auto origin = state.centralAvailable ? central->Pos : view->WorkPos;
        const auto size = state.centralAvailable ? central->Size : view->WorkSize;
        ImGui::SetNextWindowPos(origin);
        ImGui::SetNextWindowSize(size);
        const auto flags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoSavedSettings |
                           ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize;
        if (focus) {
            if (ImGui::Begin("Plant Focus", nullptr, flags)) {
                drawPreview();
            }
        } else if (ImGui::Begin("Plant Mesh", nullptr, flags | ImGuiWindowFlags_NoTitleBar |
                                                         ImGuiWindowFlags_NoFocusOnAppearing)) {
            drawMeshWorkspace();
        }
        ImGui::End();
    }
    if (focus || (state.draft.meshView && state.centralAvailable)) {
        schedulePreview();
    } else if (live.job.valid()) {
        // Scene mode uses the actual scene. Keep the pinned recipe for Mesh.
        live.stop = true;
        live.requested = nullptr;
        live.ready = false;
    }
    state.focusWasActive = focus;
}

} // namespace VegetationUI
