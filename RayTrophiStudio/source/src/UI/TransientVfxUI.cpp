#include "UI/TransientVfxUI.h"
#include "VfxTimeline.h"

#include "Api/RtApiGameEffects.h"
#include "Game/TransientVfx.h"
#include "../Game/VfxCurves.h"
#include <cmath>
#include "UI/AuthoringKit.h"
#include "UIContext.h"
#include "scene_data.h"
#include "Camera.h"
#include "imgui.h"

#include <array>
#include <algorithm>
#include <cstdio>
#include <map>
#include <string_view>
#include <utility>
#include "Api/RtApiCore.h"

namespace TransientVfxUI {
namespace {
using Json = nlohmann::json;
using Point = std::array<float, 3>;
constexpr const char* kinds[] = {"fire", "smoke", "explosion", "steam", "dust", "flash", "portal", "plasma"};

Point plasmaVelocity() {
    auto* context = rtapi::boundContext();
    if (context && context->scene.camera) {
        const auto& camera = *context->scene.camera;
        Vec3 aim = (camera.lookat - camera.lookfrom).normalize();
        aim.y -= .14f;
        aim = aim.normalize() * 7.0710678f;
        return {aim.x, aim.y, aim.z};
    }
    return {0.f, -1.f, -7.f};
}

Point cameraPoint() {
    auto* context = rtapi::boundContext();
    if (context && context->scene.camera) {
        const auto& c = *context->scene.camera;
        const Vec3 p = c.lookfrom + (c.lookat - c.lookfrom).normalize() * 3.f;
        return {p.x, p.y, p.z};
    }
    return {0.f, 1.f, 0.f};
}

bool vectorField(const char* label, Point& value, float limit) {
    ImGui::PushID(label);
    ImGui::TextUnformatted(label);
    bool changed = false;
    if (ImGui::GetContentRegionAvail().x < ImGui::GetFontSize() * 14.f) {
        for (int i = 0; i < 3; ++i) {
            ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 2.f);
            changed |= ImGui::DragFloat(i == 0 ? "X" : i == 1 ? "Y" : "Z",
                                        &value[i], .01f, -limit, limit, "%.3f",
                                        ImGuiSliderFlags_AlwaysClamp);
        }
    } else {
        ImGui::SetNextItemWidth(-1.f);
        changed = ImGui::DragFloat3("##xyz", value.data(), .01f, -limit, limit,
                                    "%.3f", ImGuiSliderFlags_AlwaysClamp);
    }
    ImGui::PopID();
    return changed;
}

bool number(Json& a, const char* key, const char* label, float fallback,
            float low, float high) {
    float f = a.value(key, fallback);
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.f);
    ImGui::PushID(key);
    const bool edited = ImGui::DragFloat("##value", &f, .01f, low, high, "%.3f",
                                         ImGuiSliderFlags_AlwaysClamp);
    ImGui::PopID();
    if (edited) {
        a[key] = f;
        return true;
    }
    return false;
}
} // namespace

bool add(std::vector<std::string>& actions) {
    if (ImGui::Button("Add layered VFX")) {
        const Json fire = {{"type", "vfx.spawn"}, {"kind", "fire"}, {"duration_s", 1.2f},
                           {"position", "$position"}, {"radius", .75f}};
        const Json smoke = {{"type", "vfx.spawn"}, {"kind", "smoke"}, {"duration_s", 2.f},
                            {"position", "$position"}, {"radius", 1.f}, {"delay_s", .35f}};
        const Json tracks = Json::array({Json{{"action", fire}}, Json{{"action", smoke}}});
        actions.push_back(Json{{"type", "vfx.spawn"}, {"kind", "layers"},
                               {"layers", tracks}}.dump(2));
        return true;
    }
    if (!ImGui::Button("Add VFX action")) {
        return false;
    }
    actions.push_back(Json{{"type", "vfx.spawn"}, {"kind", "fire"},
                           {"position", cameraPoint()}, {"radius", 1.f},
                           {"duration_s", 2.f}}.dump(2));
    return true;
}

static std::map<std::string, float> clipDurations;

static bool drawSingle(std::string& text, bool allowPreview, const Json* curves = nullptr) {
    auto action = Json::parse(text, nullptr, false);
    if (!action.is_object() || !action.contains("type") || action["type"] != "vfx.spawn") {
        return false;
    }
    std::string error;
    if (!Game::TransientVfx::validateAction(action, error)) {
        ImGui::TextWrapped("Check the action JSON below (%s).", error.c_str());
        return false;
    }
    bool changed = false;
    ImGui::TextUnformatted("Transient VFX");
    struct FileDraft {
        char file[241]{};
        std::string linkedPath;
        std::string feedback;
    };
    static std::map<ImGuiID, FileDraft> drafts;
    auto& draft = drafts[ImGui::GetID("##clip")];
    auto& file = draft.file;
    auto& feedback = draft.feedback;
    const auto current = action.value("cache_asset", std::string());
    if (draft.linkedPath != current) {
        draft.linkedPath = current;
        feedback.clear();
        std::snprintf(file, sizeof(file), "%s", current.c_str());
    }
    ImGui::TextUnformatted("Project effect file");
    ImGui::SetNextItemWidth(-1.f);
    const bool enter = ImGui::InputTextWithHint("##clip", "fx/name.rtvfx", file, sizeof(file),
                                                ImGuiInputTextFlags_EnterReturnsTrue);
    const bool attach = ImGui::Button("Use file");
    const bool linked = action.contains("cache_asset");
    bool reload = false;
    if (linked) {
        ImGui::TextWrapped("%s", action["cache_asset"].get_ref<const std::string&>().c_str());
        reload = ImGui::Button("Reload file");
        if (ImGui::Button("Detach file")) {
            action.erase("cache_asset");
            action.erase("playback");
            if (action["kind"] == "liquid" || action["kind"] == "dem") {
                action["kind"] = "dust";
            }
            file[0] = 0;
            feedback.clear();
            changed = true;
        }
    }
    if (enter || attach || reload) {
        Json info;
        const std::string path = reload ? action.value("cache_asset", "") : std::string(file);
        const auto result = rtapi::gameEffectsCommand(reload ? "asset_reload" : "asset_info",
                                                       {{"cache_asset", path}}, info);
        if (!result.ok) {
            feedback = result.error + " - Check the file under the project's fx folder.";
        } else {
            if (action["kind"] != info["kind"]) {
                for (auto key : {"embers", "heat_distortion", "flame_spread", "soot",
                                 "light_direction", "particles", "light_gain", "emission",
                                 "velocity", "impact_radius"}) {
                    action.erase(key);
                }
            }
            action["kind"] = info["kind"];
            action["cache_asset"] = path;
            clipDurations[path] = info.at("duration_s").get<float>();
            draft.linkedPath = path;
            action["playback"] = "cache";
            action.erase("duration_s");
            feedback = info["format"].get<std::string>() + " / " + info["frames"].dump() +
                       " frames / " + info["duration_s"].dump() + " s";
            changed = true;
        }
    }
    if (!feedback.empty()) {
        ImGui::TextWrapped("%s", feedback.c_str());
    }
    ImGui::BeginDisabled(action.contains("cache_asset"));
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##kind", action["kind"].get_ref<const std::string&>().c_str())) {
        for (const char* kind : kinds) {
            if (ImGui::Selectable(kind, action["kind"] == kind) && action["kind"] != kind) {
                if (action["kind"] != kind && std::string_view(kind) == "flash") {
                    const auto flash = Game::TransientVfx::defaults(kind);
                    action["radius"] = flash.radius;
                    action["duration_s"] = flash.duration;
                }
                if (action["kind"] == "portal" || action["kind"] == "plasma") {
                    action.erase("light_gain");
                    action.erase("impact_radius");
                    action.erase("velocity");
                }
                action["kind"] = kind;
                if (action["kind"] != "fire" && action["kind"] != "explosion") {
                    action.erase("heat_distortion");
                    action.erase("embers");
                }
                if (action["kind"] != "fire") {
                    action.erase("flame_spread");
                }
                if (action["kind"] != "smoke") {
                    action.erase("soot");
                }
                if (action["kind"] == "dust" || action["kind"] == "flash") {
                    action.erase("playback");
                    action.erase("light_direction");
                }
                if (action["kind"] == "portal") {
                    action["emission"] = 1.f;
                    action["bloom"] = .35f;
                    action.erase("wind");
                    action.erase("playback");
                    action.erase("cache_asset");
                    action.erase("light_direction");
                    action.erase("light_gain");
                    action.erase("particles");
                    action.erase("physics_response");
                    action.erase("min_impact");
                } else if (action["kind"] == "plasma") {
                    action.erase("light_gain");
                    action.erase("bloom");
                    action["radius"] = .24f;
                    action["duration_s"] = 2.f;
                    action["velocity"] = plasmaVelocity();
                    action["impact_radius"] = 1.25f;
                    action["emission"] = 1.f;
                    action.erase("wind");
                    action.erase("playback");
                    action.erase("cache_asset");
                    action.erase("light_direction");
                    action.erase("particles");
                    action.erase("physics_response");
                    action.erase("min_impact");
                } else {
                    action.erase("emission");
                    action["bloom"] = 0.f;
                }
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    if (!action.contains("cache_asset") && action["kind"] != "dust" &&
        action["kind"] != "flash" && action["kind"] != "portal" &&
        action["kind"] != "plasma") {
        ImGui::TextUnformatted("Playback");
        ImGui::SetNextItemWidth(-1.f);
        auto playback = action.value("playback", std::string("volume"));
        if (ImGui::BeginCombo("##playback", playback.c_str())) {
            for (const char* option : {"volume", "hybrid", "cache"}) {
                if (ImGui::Selectable(option, playback == option)) {
                    playback = option;
                    action["playback"] = playback;
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
        if (playback != "volume") {
            ImGui::TextWrapped(playback == "hybrid"
                ? "Volume up close. Cached frames beyond five radii."
                : "Cached frames beyond three radii. Volume inside the effect.");
            if (action["kind"] != "explosion") {
                ImGui::TextWrapped("Loops need the PC volume library. Otherwise the effect "
                                   "uses procedural playback.");
            }
            bool sun = action.contains("light_direction") && action["light_direction"] == "sun";
            const Point fallback{0.f, .8f, .6f};
            if (ImGui::Checkbox("Follow sky sun", &sun)) {
                action["light_direction"] = sun ? Json("sun") : Json(fallback);
                changed = true;
            }
            auto light = sun ? fallback : action.value("light_direction", fallback);
            if (!sun && vectorField("Direction toward light", light, 100.f)) {
                auto candidate = action;
                candidate["light_direction"] = light;
                if (!Game::TransientVfx::validateAction(candidate, error)) {
                    ImGui::TextWrapped("Enter a nonzero direction. Previous direction kept.");
                } else {
                    action["light_direction"] = light;
                    changed = true;
                }
            }
        }
    }
    bool fromEvent = !action.contains("position") || action["position"] == "$position";
    if (ImGui::Checkbox("At event position", &fromEvent)) {
        action["position"] = fromEvent ? Json("$position") : Json(cameraPoint());
        changed = true;
    }
    if (!fromEvent) {
        auto p = action["position"].get<Point>();
        if (vectorField("Center (m)", p, 1.e6f)) {
            action["position"] = p;
            changed = true;
        }
        if (ImGui::Button("Place 3 m ahead")) {
            action["position"] = cameraPoint();
            changed = true;
        }
    } else {
        ImGui::TextWrapped("Preview uses a point 3 m ahead of the camera.");
    }
    auto offset = action.value("offset", Point{});
    auto wind = action.value("wind", Point{});
    if (vectorField("Offset (m)", offset, 1000.f)) {
        action["offset"] = offset;
        changed = true;
    }
    const bool flash = action["kind"] == "flash";
    const bool portal = action["kind"] == "portal";
    const bool plasma = action["kind"] == "plasma";
    const bool points = action["kind"] == "liquid" || action["kind"] == "dem";
    if (!points && !portal && !plasma && vectorField(flash ? "Preview axis" : "Wind (m/s)", wind, 100.f)) {
        action["wind"] = wind;
        changed = true;
    }
    const auto preset = Game::TransientVfx::defaults(action["kind"].get<std::string>());
    changed |= number(action, "radius", "Radius (m)", preset.radius, .05f, 50.f);
    if (plasma) {
        ImGui::SetItemTooltip("Core and collision radius in meters.");
        auto velocity = action.value("velocity", plasmaVelocity());
        if (vectorField("Velocity (m/s)", velocity, 100.f)) {
            auto candidate = action;
            candidate["velocity"] = velocity;
            if (Game::TransientVfx::validateAction(candidate, error)) {
                action["velocity"] = velocity;
                changed = true;
            } else {
                ImGui::TextWrapped("Velocity must be nonzero and each component must be within ±100 m/s.");
            }
        }
        changed |= number(action, "impact_radius", "Impact radius (m)", 1.25f, .1f, 8.f);
        ImGui::SetItemTooltip("Burst radius on first contact. A miss expires without a burst.");
    }
    if (action.contains("cache_asset") && !action.contains("duration_s")) {
        if (ImGui::Button("Override file duration")) {
            action["duration_s"] = preset.duration;
            changed = true;
        }
    } else {
        changed |= number(action, "duration_s", "Duration (s)", preset.duration, .05f, 60.f);
        if (action.contains("cache_asset") && ImGui::Button("Use file duration")) {
            action.erase("duration_s");
            changed = true;
        }
    }
    changed |= number(action, "delay_s", "Delay (s)", 0.f, 0.f, 30.f);
    ImGui::BeginDisabled(points);
    changed |= number(action, "light_gain", "Surface light", preset.lightGain, 0.f, 4.f);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(points || portal || plasma);
    if (action["kind"] == "explosion" || action["kind"] == "fire") {
        changed |= number(action, "heat_distortion", "Heat distortion (PC)", 0.f, 0.f, 1.f);
        if (action["kind"] == "fire") {
            changed |= number(action, "flame_spread", "Flame spread", 0.f, 0.f, 1.f);
        }
        int embers = action.value("embers", 0);
        ImGui::TextUnformatted("Embers");
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::DragInt("##embers", &embers, 1.f, 0, 64, "%d", ImGuiSliderFlags_AlwaysClamp)) {
            action["embers"] = embers;
            changed = true;
        }
    } else if (action["kind"] == "smoke") {
        changed |= number(action, "soot", "Soot", 0.f, 0.f, 1.f);
    }
    int count = action.value("particles", static_cast<int>(preset.particles));
    ImGui::TextUnformatted("Particles");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::DragInt("##particles", &count, 1.f, 0, 96, "%d", ImGuiSliderFlags_AlwaysClamp)) {
        action["particles"] = count;
        changed = true;
    }
    ImGui::EndDisabled();
    if (portal || plasma) {
        ImGui::BeginDisabled(curves && curves->contains("emission"));
        changed |= number(action, "emission", "Emission", 1.f, 0.f, 8.f);
        ImGui::EndDisabled();
    }
    ImGui::BeginDisabled(curves && curves->contains("bloom"));
    changed |= number(action, "bloom", "Bloom", preset.bloom, 0.f, 2.f);
    ImGui::EndDisabled();
    const auto quality = action.value("quality", std::string("auto"));
    ImGui::TextUnformatted("Quality");
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##quality", quality.c_str())) {
        for (const char* option : {"auto", "low", "high"}) {
            if (ImGui::Selectable(option, quality == option)) {
                action["quality"] = option;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    bool response = portal || plasma ? false : action.value("physics_response", false);
    auto* storage = ImGui::GetStateStorage();
    const auto inputId = ImGui::GetID("##vfxInput");
    const auto modeId = ImGui::GetID("##vfxMode");
    float magnitude = storage->GetFloat(inputId, 12.f);
    bool fracture = storage->GetBool(modeId);
    if (!portal && !plasma && ImGui::Checkbox("Physics response", &response)) {
        action["physics_response"] = response;
        changed = true;
    }
    if (response) {
        ImGui::TextWrapped("Use physics.impact (N s) or fracture.broken (m/s) in Rules.");
        changed |= number(action, "min_impact", "Minimum impact", 0.f, 0.f, 100000.f);
    }
    if (response && allowPreview) {
        if (ImGui::Checkbox("Preview fracture", &fracture)) {
            storage->SetBool(modeId, fracture);
        }
        ImGui::TextUnformatted(fracture ? "Test speed (m/s)" : "Test impulse (N s)");
        ImGui::SetNextItemWidth(-1.f);
        if (ImGui::DragFloat("##impactTest", &magnitude, .1f, 0.f, 100000.f, "%.2f",
                             ImGuiSliderFlags_AlwaysClamp)) {
            storage->SetFloat(inputId, magnitude);
        }
        if (magnitude < action.value("min_impact", 0.f)) {
            ImGui::TextWrapped("Below threshold. Increase the test value to see the effect.");
        }
    }
    if (ImGui::Button("Reset VFX options")) {
        for (const char* key : {"light_gain", "particles", "quality", "playback", "light_direction",
                                "physics_response", "min_impact", "heat_distortion",
                                "embers", "soot", "flame_spread", "emission", "bloom",
                                "velocity", "impact_radius"}) {
            action.erase(key);
        }
        if (plasma) {
            action["velocity"] = plasmaVelocity();
        }
        response = false;
        changed = true;
    }
    int seed = action.value("seed", 1);
    ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 4.f);
    if (ImGui::DragInt("Seed", &seed, 1.f, 0, 16777215, "%d", ImGuiSliderFlags_AlwaysClamp)) {
        action["seed"] = seed;
        changed = true;
    }
    if (changed) {
        text = action.dump(2);
    }
    static std::string issue;
    static ImGuiID last = 0;
    const auto id = ImGui::GetID("##vfxFeedback");
    if (!allowPreview) {
        return changed;
    }
    const bool preview = ImGui::Button("Preview");
    if (ImGui::GetContentRegionAvail().x > ImGui::GetFontSize() * 16.f) {
        ImGui::SameLine();
    }
    const bool stop = ImGui::Button("Stop preview");
    if (preview || stop) {
        Json config = {{"action", action}};
        if (response) {
            config["event"] = {{"type", fracture ? "fracture.broken" : "physics.impact"},
                               {"value", magnitude}, {"position", cameraPoint()}};
        } else if (fromEvent) {
            config["action"]["position"] = cameraPoint();
        }
        Json output;
        const auto result = rtapi::gameEffectsCommand(
            preview ? "preview" : "stop_preview", config, output);
        issue = result.ok ? std::string() : result.error;
        last = id;
    }
    if (last == id) {
        const auto stats = Game::TransientVfx::status();
        ImGui::TextWrapped("HDR Bloom levels %u", stats.value("bloom_levels", 0u));
        ImGui::TextWrapped("Embers %u   Heat draws %u   Cache variants %u",
                           stats["draw_embers"].get<unsigned>(), stats["heat_draws"].get<unsigned>(),
                           stats["cache_variants"].get<unsigned>());
        if (action.contains("cache_asset") && stats.contains("assets")) {
            const auto& assets = stats["assets"];
            ImGui::TextWrapped("File draws %u   Resident clips %u",
                               assets.value("draws", 0u), assets.value("resident", 0u));
            const auto problem = assets.value("issue", std::string());
            if (!problem.empty()) {
                ImGui::TextWrapped("File fallback: %s", problem.c_str());
            }
        } else if (action.value("playback", std::string("volume")) != "volume") {
            const auto format = stats.value("cache_format", std::string());
            if (format == "projection_rgba8" && action["kind"] != "explosion") {
                ImGui::TextWrapped("Procedural fallback. Install transient_vfx_library.rtvfx.");
            } else if (stats["cache_ready"].get<bool>()) {
                ImGui::TextWrapped("Cache %s. Cached draws %u", format.c_str(),
                                   stats["cache_draws"].get<unsigned>());
            } else {
                ImGui::TextWrapped("Using fallback. Check the cache asset and shader. %s",
                                   stats["cache_issue"].get_ref<const std::string&>().c_str());
            }
        }
        const auto message = issue.empty() ? stats.value("issue", std::string()) : issue;
        if (!message.empty()) {
            UI::Authoring::validationBanner(UI::Authoring::Severity::Error, message.c_str());
        }
        ImGui::TextWrapped("Raster VFX active %zu   Field %llu KiB", stats["active"].size(),
                           stats["gpu_bytes"].get<unsigned long long>() / 1024);
        ImGui::TextWrapped("Lights %u   Particles %u   Max steps %u",
                           stats["draw_lights"].get<unsigned>(),
                           stats["draw_particles"].get<unsigned>(),
                           stats["peak_steps"].get<unsigned>());
    }
    ImGui::TextWrapped("Preview in RayFusion. Apply commits the draft to the project.");
    return changed;
}

#include "VfxLayerEditor.inl"
} // namespace TransientVfxUI
